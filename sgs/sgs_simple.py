"""SGS (Self-Guided Self-Play, arXiv 2604.20209), as in the authors' code (scripts/standard_sgs.py
of github.com/LukeBailey181/sgs), on sorting, lcm or preorder (--task), built on verl.

Three separate models, all full fine-tuning (no LoRA):
    Solver       (trained)  solves problems         -- task prompt from sgs/tasks.py
    Conjecturer  (trained)  proposes easier problems
    Guide        (frozen)   scores conjectures      -- paper §E.3 rubric, adapted to the task

Paper Algorithm 1 -> code (one call of `sgs_iteration` = one iteration t):

    B <- all targets (or --batch-size of them)                                 step 1
    for x in B_unsolved: x~ <- Conjecturer(x); drop invalid / duplicate x~      step 2
    for p in B + B_synth: k Solver rollouts from θ_old, v(y) = verifier          step 3
    keep x~ with 0 < s <= p70, p70 = rate at index int(0.7 n) of the sorted
        rates in (0, 1) (authors' "bottom 70%"; s = 0 and s = 1 never kept)
    R_guide(x, x~) <- Guide, on kept x~ only; unparsable -> batch mean          step 4
    Solver      <- correct rollouts of problems with 0 < s <= --solve-rate-max, step 6
                   weight 1: 0.5 = REINFORCE½ (authors' HARD), 1.0 = REINFORCE (ALL)
    Conjecturer <- kept x~, weight minmax(R_guide * (1 - s)) (all equal -> 1)   steps 5, 7

Both updates use verl's `gpg` policy loss (-w * log pi, no ratio/clip/KL/baseline) with
`token-mean` aggregation over the mini-batch (= the authors' WeightedTrainer: token-summed NLL
/ tokens in the batch). Correct samples longer than 0.8 * max length get the authors' DAPO
soft-overlong weight max(-1, -(n - 0.8L) / 0.2L). Each Solver mini-batch is one optimizer
step on the rollouts of θ_old (one shuffled pass, partial last batch kept);
--reset-optimizer gives both models fresh Adam state every iteration (authors' reset_trainer).

The loop is sgs.sgs_grpo.GRPORunner: --max-solver-steps stops the Solver mid-iteration once
the budget is spent (that iteration's Conjecturer update still runs), and --eval-every-steps
evaluates every N Solver steps.

Deviations from the authors' run: task + model (Qwen3-4B on sorting/lcm/preorder, not Lean
on DeepSeek-Prover-V2-7B); the Guide is the frozen init model, not their SFT'd guide; the
Lean-only "try" penalty is dropped; lengths, batch size and lr are CLI flags (authors: 8192
tokens, 32 sequences per step, lr 3e-6); fp32 FSDP + verl hybrid vLLM instead of bf16
DeepSpeed ZeRO-2 + HF Trainer.

Usage (2 GPUs; see files/scripts/sgs_steps_match/sgs_sorting_qwen3_4b.sbatch):
    python -m sgs.sgs_simple --task sorting --dataset data/sorting/sorting_1000_L128.jsonl \
        --out-dir runs/sgs --n-gpus 2 --mini-batch-size 256 --solve-rate-max 0.5 \
        --max-solver-steps 150 --eval-every 0 --eval-every-steps 10 --reset-optimizer
"""

import argparse
from contextlib import contextmanager
import json
import math
import os
import re

import numpy as np
import ray
import torch

from sgs.common import PatchedActorRolloutRefWorker, ray_runtime_env
from sgs.tasks import TASKS, Sorting, problem_key
from sgs.tasks import guide_messages  # noqa: F401  (re-exported for analysis/rerate_sgs_guide.py)


# =============================================================================
# §1 Args
# =============================================================================

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="SGS (authors' algorithm) with verl")
    ap.add_argument("--task", choices=sorted(TASKS), default="sorting",
                    help="prompts, verifier and data format (sgs/tasks.py)")
    ap.add_argument("--dataset", required=True, help="jsonl of targets (format per --task)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B",
                    help="init for Solver, Conjecturer and Guide (separate copies)")
    ap.add_argument("--n-gpus", type=int, default=4)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=0,
                    help="targets per iteration; 0 = full dataset (paper §4.1)")
    ap.add_argument("--k", type=int, default=8, help="Solver rollouts per problem")
    ap.add_argument("--lr", type=float, default=1e-6, help="Solver and Conjecturer lr")
    ap.add_argument("--mini-batch-size", type=int, default=32,
                    help="sequences per optimizer step (paper App. C)")
    ap.add_argument("--micro-batch-size-per-gpu", type=int, default=4)
    ap.add_argument("--solve-rate-max", type=float, default=0.5,
                    help="Solver trains on correct rollouts of problems with 0 < s <= this: "
                         "0.5 = REINFORCE½ (authors' HARD), 1.0 = REINFORCE (authors' ALL)")
    ap.add_argument("--too-easy-frac", type=float, default=0.3,
                    help="Conjecturer keeps 0 < s <= the rate at index int((1 - frac) n) of the "
                         "sorted synthetic rates in (0, 1)")
    ap.add_argument("--r-solve", choices=["percentile", "learnability", "rzero"],
                    default="percentile",
                    help="R_solve factor on kept conjectures: percentile = 1-s on 0 < s <= cut (Alg. 1); "
                         "learnability = s(1-s), rzero = 1-2|s-0.5| (R-Zero) on all 0 < s < 1")
    ap.add_argument("--lo", type=int, default=0, help="integer range shown to the sorting Conjecturer")
    ap.add_argument("--hi", type=int, default=10000)
    ap.add_argument("--thinking", action="store_true",
                    help="enable_thinking=True in the chat template (all three models)")
    ap.add_argument("--prompt-length", type=int, default=2048)
    ap.add_argument("--solver-response-length", type=int, default=1024)
    ap.add_argument("--conj-response-length", type=int, default=1024)
    ap.add_argument("--guide-response-length", type=int, default=1024)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    ap.add_argument("--no-offload", action="store_true",
                    help="keep FSDP params and optimizer on GPU (no CPU offload)")
    ap.add_argument("--model-dtype", choices=["fp32", "bf16"], default="fp32",
                    help="dtype of FSDP master weights, grads and optimizer state")
    ap.add_argument("--reset-optimizer", action="store_true",
                    help="fresh Adam state (m, v, step) before each update, i.e. every "
                         "iteration (authors' code: reset_trainer=True)")
    ap.add_argument("--save-every", type=int, default=5, help="0 = only at the end")
    ap.add_argument("--eval-every", type=int, default=1,
                    help="per-level evaluation every N iters (and at iter 0); 0 = off")
    ap.add_argument("--eval-n", type=int, default=5, help="samples per target for periodic evaluation")
    ap.add_argument("--val-eval-n", type=int, help="separate sample count for the held-out dataset")
    ap.add_argument("--max-solver-steps", type=int, default=0,
                    help="stop after this many Solver optimizer steps in total, mid-iteration if "
                         "needed; that iteration's Conjecturer update still runs. 0 = off")
    ap.add_argument("--eval-every-steps", type=int, default=0,
                    help="with --max-solver-steps: eval every N Solver steps (and at step 0)")
    ap.add_argument("--max-flops", type=float, default=0,
                    help="also stop once the training FLOPs estimate (sgs.common.train_flops; eval excluded) "
                         "reaches this, at the first Solver step or iteration end after it; 0 = off")
    ap.add_argument("--eval-every-flops", type=float, default=0,
                    help="eval at the first Solver step after each multiple of this many training FLOPs")
    ap.add_argument("--val-dataset", default=None,
                    help="jsonl of held-out targets to score at each evaluation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb-project", default="sgs")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args(argv)
    if args.eval_n < 1:
        ap.error("--eval-n must be positive")
    if args.val_eval_n is not None and (args.val_eval_n < 1 or not args.val_dataset):
        ap.error("--val-eval-n needs a positive count and --val-dataset")
    return args


# =============================================================================
# §2 Parsing + rewards
# =============================================================================

def parse_guide(text):
    """(relevance, redundancy, complexity) from the last tag of each kind, or None."""
    out = []
    for tag, hi in (("relevance", 5), ("redundancy", 1), ("complexity", 4)):
        found = re.findall(rf"<{tag}>\s*(\d+)\s*</{tag}>", text)
        if not found or not 0 <= int(found[-1]) <= hi:
            return None
        out.append(int(found[-1]))
    return tuple(out)


def guide_score(scores):
    """Paper Eq. 3: 0 if complexity >= 3 else max(0, rel + (2 - cx) + (1 - red)) in [0, 8]."""
    if scores is None:
        return 0.0
    rel, red, cx = scores
    if cx >= 3:
        return 0.0
    return float(max(0, rel + (2 - cx) + (1 - red)))


def overlong_weight(n_tokens, max_len):
    """Authors' DAPO soft-overlong weight of a correct sample: 1 up to 0.8 * max_len tokens,
    then max(-1, -(n - 0.8L) / 0.2L)."""
    cut = 0.8 * max_len
    return 1.0 if n_tokens <= cut else max(-1.0, -(n_tokens - cut) / (max_len - cut))


def conj_selection(rates, too_easy_frac, r_solve="percentile"):
    """Authors' Conjecturer filter (paper Alg. 1 line 13, "s != 0 and s in bottom 70%"):
    keep 0 < s <= the rate at index int((1 - frac) n) of the sorted rates in (0, 1), or
    nothing if there are none. So s = 0 and s = 1 are never kept, and ties at the cut are.
    learnability / rzero: no too-easy cut, keep every 0 < s < 1 (f(0) = f(1) = 0)."""
    if r_solve != "percentile":
        return [bool(0 < s < 1) for s in rates]
    mid = sorted(s for s in rates if 0 < s < 1)
    cut = mid[int((1 - too_easy_frac) * len(mid))] if mid else 0.0
    return [bool(0 < s <= cut) for s in rates]


def minmax_or_one(r):
    """Authors' linear normalization to [0, 1] within the batch; all-equal -> all 1."""
    r = np.asarray(r, dtype=float)
    span = r.max() - r.min()
    return (r - r.min()) / span if span > 0 else np.ones_like(r)


# =============================================================================
# §3 verl plumbing
# =============================================================================
# One `Policy` = one model: a verl ActorRolloutRefWorker group (FSDP training
# engine + hybrid vLLM server on the same GPUs), an AgentLoopManager that turns
# chat messages into rollouts, and a CheckpointEngineManager that syncs FSDP
# weights into vLLM (wake) and frees vLLM memory (sleep).
#
# verl names each hybrid vLLM server Ray actor "vllm_server_{replica}_{node}",
# so three models in one Ray job would collide. We give each model its own
# prefix ("vllm_{tag}_") on both sides of the lookup: the replica that creates
# the server (driver side) and the ServerAdapter that finds it (worker side).

from verl.single_controller.base.decorator import (Dispatch, make_nd_compute_dataproto_dispatch_fn,  # noqa: E402
                                                   register)


class TaggedActorRolloutWorker(PatchedActorRolloutRefWorker):
    """Patched worker whose vLLM ServerAdapter looks up `vllm_{tag}_server_*`."""

    def __init__(self, config, role, tag):
        super().__init__(config, role)
        self.server_tag = tag

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        prefix = f"vllm_{self.server_tag}_"
        self.rollout._get_server_name_prefix = lambda: prefix

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def reset_optimizer(self):
        # torch AdamW re-creates per-param state lazily when it's empty, and verl's
        # optimizer offload/load helpers skip an empty state.
        self.actor.engine.optimizer.state.clear()

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def last_hidden(self, data):
        """Last-layer (post final norm) hidden state at each row's last attended token, this rank's shard."""
        from tensordict import TensorDict
        engine, mb = self.actor.engine, self.config.rollout.log_prob_micro_batch_size_per_gpu
        out = []
        with engine.eval_mode(), torch.no_grad():
            for s in range(0, len(data), mb):   # equal shards -> same number of FSDP forwards on every rank
                mask = data["attention_mask"][s:s + mb]
                cols = mask.any(0).nonzero().squeeze(1)   # trim columns that are padding in every row
                ids, mask, pos = (data[key][s:s + mb, cols[0]:cols[-1] + 1].to("cuda")
                                  for key in ("input_ids", "attention_mask", "position_ids"))
                h = engine.module(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                                  output_hidden_states=True, logits_to_keep=1).hidden_states[-1]
                last = mask.shape[1] - 1 - mask.flip(1).float().argmax(1)   # prompt left-, response right-padded
                out.append(h[torch.arange(len(h)), last].float().cpu())
        return TensorDict({"hidden": torch.cat(out)}, batch_size=[len(data)])


def build_verl_config(args, tag, response_length):
    """verl's default ppo_trainer config with our overrides, one copy per model."""
    import verl
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    a, r = "actor_rollout_ref.actor", "actor_rollout_ref.rollout"
    overrides = [
        f"actor_rollout_ref.model.path={args.model}",
        # flash-attn is not installed in this env: use SDPA, and keep padding
        # (verl's packed "remove padding" path is only correct with flash-attn).
        "+actor_rollout_ref.model.override_config.attn_implementation=sdpa",
        "actor_rollout_ref.model.use_remove_padding=false",
        # --- optimizer: paper App. C (Adam b=(0.9,0.95), clip 1.0, constant lr) ---
        f"{a}.optim.lr={args.lr}",
        f"{a}.optim.betas=[0.9,0.95]",
        f"{a}.optim.weight_decay=0.0",
        f"{a}.optim.clip_grad=1.0",
        f"{a}.optim.lr_scheduler_type=constant",
        # --- loss: REINFORCE = -A * log pi, mean over tokens then sequences ---
        f"{a}.policy_loss.loss_mode=gpg",
        f"{a}.loss_agg_mode=seq-mean-token-mean",
        f"{a}.use_kl_loss=false",
        f"{a}.entropy_coeff=0",
        f"{a}.ppo_epochs=1",
        f"{a}.ppo_mini_batch_size={args.mini_batch_size}",
        f"{a}.ppo_micro_batch_size_per_gpu={args.micro_batch_size_per_gpu}",
        f"{a}.use_dynamic_bsz=false",
        # --- memory: three models share the GPUs, so offload when idle (unless --no-offload) ---
        f"{a}.fsdp_config.param_offload={not args.no_offload}",
        f"{a}.fsdp_config.optimizer_offload={not args.no_offload}",
        f"{a}.fsdp_config.model_dtype={args.model_dtype}",
        f"{a}.checkpoint.save_contents=[model,optimizer,extra,hf_model]",
        # --- rollout: hybrid vLLM, one replica per GPU ---
        f"{r}.name=vllm",
        f"{r}.mode=async",
        f"{r}.tensor_model_parallel_size=1",
        f"{r}.gpu_memory_utilization={args.gpu_memory_utilization}",
        f"{r}.n=1",  # we repeat prompts ourselves
        f"{r}.temperature=1.0",
        f"{r}.top_p=1.0",
        f"{r}.calculate_log_probs=true",
        f"{r}.free_cache_engine=true",
        f"{r}.checkpoint_engine.backend=naive",
        f"{r}.log_prob_micro_batch_size_per_gpu={args.micro_batch_size_per_gpu}",
        f"{r}.agent.num_workers=8",
        f"{r}.prompt_length={args.prompt_length}",
        f"{r}.response_length={response_length}",
        f"data.max_prompt_length={args.prompt_length}",
        f"data.max_response_length={response_length}",
        # --- chat template kwargs used by verl's agent loop ---
        f"+data.apply_chat_template_kwargs.enable_thinking={args.thinking}",
        f"trainer.n_gpus_per_node={args.n_gpus}",
        "trainer.nnodes=1",
        f"trainer.experiment_name=sgs_{tag}",
    ]
    config_dir = os.path.join(os.path.dirname(verl.__file__), "trainer", "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=overrides)
    OmegaConf.resolve(cfg)
    return cfg


def build_configs(args):
    """{tag: verl config}: build_verl_config per model, with the Solver and Conjecturer on
    token-mean (authors' WeightedTrainer: token-summed NLL / tokens in the batch)."""
    from omegaconf import OmegaConf

    cfgs = {tag: build_verl_config(args, tag, resp_len)
            for tag, resp_len in (("solver", args.solver_response_length),
                                  ("conj", args.conj_response_length),
                                  ("guide", args.guide_response_length))}
    for tag in ("solver", "conj"):
        OmegaConf.update(cfgs[tag], "actor_rollout_ref.actor.loss_agg_mode", "token-mean")
    return cfgs


class Policy:
    """One model (Solver, Conjecturer or Guide) living on the shared GPU pool."""

    def __init__(self, tag, cfg, pool, tokenizer):
        from verl.checkpoint_engine import CheckpointEngineManager
        from verl.experimental.agent_loop import AgentLoopManager
        from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup
        from verl.utils.config import omega_conf_to_dataclass
        from verl.workers.rollout.llm_server import LLMServerManager
        from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMReplica

        self.tag, self.cfg, self.tok = tag, cfg, tokenizer
        # Tokens (prompt + response) through forward-only passes (generation, log-probs) and through
        # training passes (forward + backward); eval generation is not counted (sgs.common.train_flops).
        self.fwd_tokens = self.train_tokens = 0
        self.num_agent_workers = cfg.actor_rollout_ref.rollout.agent.num_workers
        self.mini_batch_size = cfg.actor_rollout_ref.actor.ppo_mini_batch_size

        # 1) FSDP actor + rollout adapter in one worker group.
        self.wg = RayWorkerGroup(
            resource_pool=pool,
            ray_cls_with_init=RayClassWithInitArgs(
                cls=ray.remote(TaggedActorRolloutWorker),
                config=cfg.actor_rollout_ref, role="actor_rollout", tag=tag),
            name_prefix=f"{tag}_",
            device_name="cuda",
        )
        self.wg.init_model()

        # 2) vLLM servers (one per GPU), named with this model's prefix.
        prefix = f"vllm_{tag}_"
        replica_cls = type(f"vLLMReplica_{tag}", (vLLMReplica,),
                           {"_get_server_name_prefix": lambda self: prefix})
        manager_cls = type(f"LLMServerManager_{tag}", (LLMServerManager,),
                           {"rollout_replica_class": replica_cls})
        self.servers = manager_cls.create(config=cfg, worker_group=self.wg,
                                          rollout_resource_pool=pool)

        # 3) Agent loop (tokenizes chat messages, calls vLLM, pads outputs).
        self.agents = AgentLoopManager.create(
            config=cfg, llm_client=self.servers.get_client(),
            teacher_client=None, reward_loop_worker_handles=None)

        # 4) FSDP -> vLLM weight sync; start asleep so the next model has room.
        self.ckpt = CheckpointEngineManager(
            config=omega_conf_to_dataclass(cfg.actor_rollout_ref.rollout.checkpoint_engine),
            actor_wg=self.wg, replicas=self.servers.get_replicas())
        self.ckpt.sleep_replicas()

    # ---- generation --------------------------------------------------------
    def generate(self, messages, n, step, count=True):
        """Sample `n` responses per chat. Returns (DataProto rows, texts), interleaved
        so row i*n + j is sample j of messages[i]. count=False: not added to fwd_tokens (eval)."""
        from verl import DataProto
        from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

        chats = [m for m in messages for _ in range(n)]
        raw = np.empty(len(chats), dtype=object)
        for i, m in enumerate(chats):
            raw[i] = m
        batch = DataProto.from_single_dict(
            {"dummy_tensor": torch.zeros(len(chats), 1, dtype=torch.uint8), "raw_prompt": raw},
            meta_info={"global_steps": step})
        batch, pad = pad_dataproto_to_divisor(batch, self.num_agent_workers)

        self.ckpt.update_weights(step)   # wake: push current FSDP weights into vLLM
        out = self.agents.generate_sequences(batch)
        self.ckpt.sleep_replicas()       # free vLLM memory for the other models
        out = unpad_dataproto(out, pad)
        if count:
            self.fwd_tokens += int(out.batch["attention_mask"].sum())

        P = out.batch["prompts"].shape[1]
        resp_mask = out.batch["attention_mask"][:, P:].bool()
        texts = [self.tok.decode(out.batch["responses"][i][resp_mask[i]], skip_special_tokens=True)
                 for i in range(len(out))]
        return out, texts

    # ---- training ----------------------------------------------------------
    def log_probs(self, rollouts):
        """Per-token log-probs of `rollouts` under this model's current FSDP weights,
        shaped like `responses` (verl ray_trainer._compute_old_log_prob / _compute_ref_log_prob).
        Rows are padded to a multiple of n_gpus * micro-batch per GPU (required by
        verl's micro-batching) and the padding is sliced off after."""
        from verl import DataProto
        from verl.protocol import pad_dataproto_to_divisor
        from verl.utils import tensordict_utils as tu
        from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding

        keep = ["prompts", "responses", "response_mask", "input_ids", "attention_mask", "position_ids"]
        data = DataProto.from_dict(tensors={k: rollouts.batch[k] for k in keep},
                                   meta_info={"temperature": 1.0, "multi_turn": False})
        n = len(data)
        divisor = (self.cfg.trainer.n_gpus_per_node
                   * self.cfg.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu)
        data, _ = pad_dataproto_to_divisor(data, divisor)
        self.fwd_tokens += int(data.batch["attention_mask"].sum())
        td = left_right_2_no_padding(data.to_tensordict())
        tu.assign_non_tensor(td, calculate_entropy=False, compute_loss=False)
        out = self.wg.compute_log_prob(td)
        return no_padding_2_padding(tu.get(out, "log_probs"), td).float()[:n]

    def last_hidden(self, rollouts):
        """[n, hidden] float32 features of `rollouts` under the current FSDP weights."""
        from verl import DataProto
        from verl.protocol import pad_dataproto_to_divisor
        from verl.utils import tensordict_utils as tu

        data = DataProto.from_dict(tensors={k: rollouts.batch[k]
                                            for k in ("input_ids", "attention_mask", "position_ids")})
        n = len(data)
        divisor = (self.cfg.trainer.n_gpus_per_node   # as log_probs: equal shards and micro-batch counts per rank
                   * self.cfg.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu)
        data, _ = pad_dataproto_to_divisor(data, divisor)
        return tu.get(self.wg.last_hidden(data.to_tensordict()), "hidden")[:n].numpy()

    def update(self, rollouts, rows, advantages, ref_log_probs=None, mask_pad=False):
        """One policy-gradient pass over `rollouts[rows]` with per-sequence `advantages`.

        Rows are padded up to a multiple of the optimizer mini-batch with
        zero-advantage copies (no gradient). `ref_log_probs` (per-token, aligned
        with `rollouts`) feeds verl's KL loss when `use_kl_loss=true`.
        For ratio losses (anything but gpg), old log-probs are recomputed with the
        current FSDP weights before the update, as verl does, not taken from vLLM.
        mask_pad: also zero the pad rows' response_mask, so they add no tokens to a
        token-mean denominator (the authors' trainer keeps a short last batch as is).
        Returns verl's actor metrics.
        """
        from verl import DataProto
        from verl.protocol import pad_dataproto_to_divisor
        from verl.utils import tensordict_utils as tu
        from verl.workers.utils.padding import left_right_2_no_padding

        sel = rollouts.select_idxs(np.asarray(rows, dtype=np.int64))
        keep = ["prompts", "responses", "response_mask", "input_ids",
                "attention_mask", "position_ids"]
        tensors = {k: sel.batch[k] for k in keep}
        adv = torch.tensor(advantages, dtype=torch.float32)[:, None]
        tensors["advantages"] = adv * tensors["response_mask"].float()
        if self.cfg.actor_rollout_ref.actor.policy_loss.loss_mode == "gpg":
            # gpg ignores old_log_probs (no ratio), but verl's ppo_loss requires the key.
            tensors["old_log_probs"] = sel.batch["rollout_log_probs"].float()
        else:
            # PPO ratio anchor θ_old = current weights (verl _compute_old_log_prob).
            tensors["old_log_probs"] = self.log_probs(sel)
        if ref_log_probs is not None:
            tensors["ref_log_prob"] = ref_log_probs[torch.as_tensor(rows, dtype=torch.long)].float()
        data = DataProto.from_dict(tensors=tensors,
                                   meta_info={"temperature": 1.0, "multi_turn": False})
        data, pad = pad_dataproto_to_divisor(data, self.mini_batch_size)
        if pad:
            # Zero advantage kills only the PG term: pad rows are copies of the
            # first rows and still enter verl's KL loss (no advantage there), so
            # with use_kl_loss those rows get double KL weight.
            data.batch["advantages"][-pad:] = 0.0
            if mask_pad:
                data.batch["response_mask"][-pad:] = 0

        self.train_tokens += int(data.batch["attention_mask"].sum())
        td = left_right_2_no_padding(data.to_tensordict())
        tu.assign_non_tensor(
            td, calculate_entropy=False,
            global_batch_size=self.mini_batch_size, mini_batch_size=self.mini_batch_size,
            epochs=1, seed=42, dataloader_kwargs={"shuffle": True}, compute_loss=True)
        metrics = tu.get(self.wg.update_actor(td), "metrics")
        return {k: float(np.mean(v)) if isinstance(v, (list, tuple)) else float(v)
                for k, v in metrics.items()}

    def reset_optimizer(self):
        self.wg.reset_optimizer()

    def save(self, path, step):
        self.wg.save_checkpoint(local_path=str(path), global_step=step, max_ckpt_to_keep=None)


# =============================================================================
# §4 SGS iteration (paper Algorithm 1, authors' code)
# =============================================================================

from verl.utils.profiler.performance import simple_timer  # noqa: E402


@contextmanager
def phase(t, name, timing, msg):
    """Log start/end of one phase and accumulate its seconds into timing[name]."""
    print(f"[iter {t}] {name}: {msg}", flush=True)
    with simple_timer(name, timing):
        yield
    print(f"[iter {t}] {name} done in {timing[name]:.1f}s", flush=True)


def response_stats(rollouts):
    """(mean response length, fraction that hit the max response length)."""
    lens = rollouts.batch["response_mask"].sum(-1).float()
    max_len = rollouts.batch["responses"].shape[1]
    return float(lens.mean()), float((lens >= max_len).float().mean())


def solver_reinforce(t, args, solver, rollouts, v, rates, rng, timing, solver_step=None):
    """Step 6: REINFORCE½ / REINFORCE on correct rollouts of problems with s <= --solve-rate-max, weight 1
    (overlong-weighted), one optimizer step per mini-batch (partial kept). v: per-rollout correctness,
    rates: per-problem solve rate (k rollouts each). Returns solver/* metrics."""
    m, k = {}, args.k
    n_tok = rollouts.batch["response_mask"].sum(-1).tolist()
    rows = [j for j in range(len(v)) if v[j] and rates[j // k] <= args.solve_rate_max]
    rng.shuffle(rows)
    M = solver.mini_batch_size
    chunks = [rows[s:s + M] for s in range(0, len(rows), M)]   # authors keep the partial batch
    if chunks and args.reset_optimizer:
        solver.reset_optimizer()
    chunk_metrics = []
    for c_idx, chunk in enumerate(chunks):
        w = [overlong_weight(n_tok[j], args.solver_response_length) for j in chunk]
        with phase(t, "solver_update", timing,
                   f"step {c_idx + 1}/{len(chunks)}: {len(chunk)} rows (mini-batch {M})"):
            chunk_metrics.append(solver.update(rollouts, chunk, w, mask_pad=True))
        if solver_step is not None and solver_step(t):
            break
    keys = {key for cm in chunk_metrics for key in cm}
    m.update({f"solver/{key}": float(np.mean([cm[key] for cm in chunk_metrics if key in cm]))
              for key in keys})
    m["solver/n_opt_steps"] = len(chunk_metrics)
    m["solver/n_train_rollouts"] = len(rows)
    m["solver/n_trained_rollouts"] = sum(len(c) for c in chunks[:len(chunk_metrics)])
    m["solver/n_overlong"] = int(sum(n_tok[j] > 0.8 * args.solver_response_length for j in rows))
    return m


def sgs_iteration(t, args, targets, solved, solver, conj, guide, rng, solver_step=None):
    """One iteration of the authors' standard_sgs, in place on `solved`. Returns (metrics, samples).

    solver_step (--max-solver-steps, from GRPORunner): called after each Solver optimizer step;
    True = budget spent, so skip the remaining Solver steps (the Conjecturer still updates)."""
    m, timing = {}, {}
    task, k = TASKS[args.task], args.k

    # --- step 1: batch B; conjecture only for unsolved targets ---------------
    ids = list(range(len(targets)))
    if args.batch_size:
        ids = rng.sample(ids, min(args.batch_size, len(ids)))
    unsolved = [i for i in ids if not solved[i]]

    # --- step 2: one conjecture per unsolved target; drop invalid + duplicates
    conj_rollouts, conjs = None, []
    if unsolved:
        with phase(t, "conj_gen", timing, f"{len(unsolved)} prompts"):
            conj_rollouts, texts = conj.generate(
                [task.conj_messages(targets[i], args.lo, args.hi) for i in unsolved], n=1, step=t)
        seen = {problem_key(targets[i]) for i in ids}
        for row, (i, text) in enumerate(zip(unsolved, texts)):
            statement, problem = task.conjecture(text)   # None if unparsable / invalid
            if problem is not None and problem_key(problem) in seen:
                problem = None   # authors: drop exact duplicates of a conjecture or target
            if problem is not None:
                seen.add(problem_key(problem))
            conjs.append({"row": row, "target_idx": i, "target": targets[i], "completion": text,
                          "statement": statement, "problem": problem})
    synth = [c for c in conjs if c["problem"] is not None]

    # --- step 3: k Solver rollouts on B ∪ B_synth, all from θ_old ------------
    problems = [targets[i] for i in ids] + [c["problem"] for c in synth]
    with phase(t, "solver_gen", timing,
               f"{len(problems)} problems x {k} = {len(problems) * k} rollouts"):
        sol_rollouts, sol_texts = solver.generate([task.solver_messages(p) for p in problems],
                                                  n=k, step=t)
    v = np.array([float(task.verify(sol_texts[j], problems[j // k])) for j in range(len(sol_texts))])
    rates = v.reshape(len(problems), k).mean(axis=1)
    for pos, i in enumerate(ids):
        solved[i] = solved[i] or bool(rates[pos] > 0)
    synth_rates = rates[len(ids):]
    for c, s in zip(synth, synth_rates):
        c["solve_rate"] = float(s)

    # --- step 4: Guide reviews only the conjectures the Conjecturer trains on -
    picked = [c for c, keep in zip(synth, conj_selection(synth_rates, args.too_easy_frac, args.r_solve)) if keep]
    if picked:
        with phase(t, "guide_gen", timing, f"{len(picked)} pairs"):
            _, texts = guide.generate(
                [task.guide_messages(c["target"], c["statement"]) for c in picked], n=1, step=t)
        for c, text in zip(picked, texts):
            c["guide_completion"], c["guide_scores"] = text, parse_guide(text)
        parsed = [guide_score(c["guide_scores"]) for c in picked if c["guide_scores"] is not None]
        for c in picked:   # authors: an unparsable review gets the batch mean of parsed reviews
            c["r_guide"] = (guide_score(c["guide_scores"]) if c["guide_scores"] is not None
                            else float(np.mean(parsed)) if parsed else 0.0)

    # --- step 6: Solver REINFORCE½ / REINFORCE on correct rollouts -----------
    m.update(solver_reinforce(t, args, solver, sol_rollouts, v, rates, rng, timing, solver_step))

    # --- steps 5 + 7: Conjecturer REINFORCE, w = minmax(R_guide * R_solve(s)) ---
    m["conj/n_opt_steps"] = 0
    if picked:
        s = np.array([c["solve_rate"] for c in picked])
        f = {"percentile": 1 - s, "learnability": s * (1 - s),
             "rzero": 1 - 2 * np.abs(s - 0.5)}[args.r_solve]
        w = minmax_or_one([c["r_guide"] * fi for c, fi in zip(picked, f)])
        conj_tok = conj_rollouts.batch["response_mask"].sum(-1).tolist()
        for c, wi in zip(picked, w):
            ow = overlong_weight(conj_tok[c["row"]], args.conj_response_length)
            c["r_synth"] = float(wi if ow == 1.0 else ow)   # authors: overlong replaces the weight
        steps = math.ceil(len(picked) / conj.mini_batch_size)
        with phase(t, "conj_update", timing, f"{len(picked)} rows -> {steps} optimizer steps "
                   f"(mini-batch {conj.mini_batch_size})"):
            if args.reset_optimizer:
                conj.reset_optimizer()
            m.update({f"conj/{key}": val for key, val in conj.update(
                conj_rollouts, [c["row"] for c in picked], [c["r_synth"] for c in picked],
                mask_pad=True).items()})
        m["conj/n_opt_steps"] = steps

    # --- metrics -------------------------------------------------------------
    n_t = len(ids)
    m.update({f"timing_s/{key}": val for key, val in timing.items()})
    m["solver/response_len_mean"], m["solver/response_clip_frac"] = response_stats(sol_rollouts)
    if conj_rollouts is not None:
        m["conj/response_len_mean"], m["conj/response_clip_frac"] = response_stats(conj_rollouts)
    m.update({
        "cumulative_solve_rate": float(np.mean(solved)),
        "targets/batch_size": n_t,
        "targets/n_unsolved_before": len(unsolved),
        "targets/mean_solve_rate": float(rates[:n_t].mean()) if n_t else 0.0,
        "targets/frac_any_correct": float((rates[:n_t] > 0).mean()) if n_t else 0.0,
        "conj/n_generated": len(conjs),
        "conj/parse_rate": len(synth) / max(1, len(conjs)),
        "conj/n_picked": len(picked),
        # mean difficulty level: list length (sorting) / operand digits (lcm) / nodes (preorder)
        "conj/mean_len": float(np.mean([task.level(c["problem"]) for c in synth])) if synth else 0.0,
        "synth/mean_solve_rate": float(synth_rates.mean()) if synth else 0.0,
        "synth/frac_s0": float((synth_rates == 0).mean()) if synth else 0.0,
        "synth/frac_s1": float((synth_rates == 1).mean()) if synth else 0.0,
        "synth/mean_r_guide": float(np.mean([c["r_guide"] for c in picked])) if picked else 0.0,
        "guide/parse_rate": (float(np.mean([c["guide_scores"] is not None for c in picked]))
                             if picked else 0.0),
    })
    solver_examples = [{"problem": problems[j // k], "completion": sol_texts[j], "correct": bool(v[j])}
                       for j in range(0, len(sol_texts), max(1, len(sol_texts) // 8))]
    return m, {"conjectures": conjs, "solver_examples": solver_examples}


def evaluate(t, targets, solver, n=5, prefix="eval", task=Sorting):
    """Solver pass@n on all targets, overall and per difficulty level (sorting: list
    length; lcm: operand digits; preorder: nodes; logged as len_{L}).
    Returns (metrics, per-sample rows)."""
    _, texts = solver.generate([task.solver_messages(x) for x in targets], n=n, step=t, count=False)
    v = np.array([task.verify(texts[j], targets[j // n]) for j in range(len(texts))])
    passed = v.reshape(len(targets), n).any(axis=1)
    lens = np.array([task.level(x) for x in targets])
    m = {f"{prefix}/pass@{n}/len_{L}": float(passed[lens == L].mean()) for L in sorted(set(lens.tolist()))}
    m[f"{prefix}/pass@{n}/all"] = float(passed.mean())
    rows = [{"split": prefix, "list": targets[j // n], "completion": texts[j], "correct": bool(v[j])}
            for j in range(len(texts))]
    return m, rows


# =============================================================================
# §5 main
# =============================================================================

def main():
    from sgs.sgs_grpo import GRPORunner   # sgs_grpo imports this module

    args = parse_args()
    ray.init(runtime_env=ray_runtime_env())
    ray.get(GRPORunner.remote().run.remote(args, sgs_iteration, build_configs))


if __name__ == "__main__":
    # Re-import under the package name so Ray pickles our classes by reference
    # (`sgs.sgs_simple.X`) instead of by value from `__main__`.
    from sgs import sgs_simple
    sgs_simple.main()
