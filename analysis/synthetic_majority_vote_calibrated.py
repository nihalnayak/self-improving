"""Synthetic-label options on iter-1 synthetic problems (150-step SGS gold runs): MV variants vs. calibrated MV.

Per task: base --model k=8 samples on the calibration set and on every distinct iteration-1
synthetic problem. conf of a synthetic problem = calibration plurality-vote (MV) accuracy at its
closest level (ties -> harder level; as sgs.sgs_onpolicy_grpo_mv_calib), or, for "kNN conf", the
mean MV correctness of the KNN_K (10) calibration problems nearest to it (cosine on Qwen3-Embedding-0.6B
embeddings of the full chat-templated Solver prompt, as sgs.eval_sort feeds the Solver). Bars:

    MV, MV ≥ 0.5, MV ≥ 0.75   sgs.sgs_onpolicy_grpo_majority_vote.majority_vote (no gate):
                              correct / incorrect / below threshold
    MV × conf band (0.2–0.8)  as MV × conf, but weight 0 ("gated") when conf is outside BAND
    MV × conf, MV × kNN conf  plurality label weighted by conf; the remaining 1 - conf is "down-weighted"

Outputs (under --out-dir):
    calib_pass1.csv / .pdf / .png   per-(task, level) pass@1 and MV accuracy on the calibration set
    mv_calibrated.csv               per-(task, option) counts and fractions
    mv_calibrated.pdf / .png        stacked bars per task
    calib_samples_<task>.jsonl, mv_samples_<task>.jsonl   eval_sort rows (reused by --reuse-generations)

Usage:
    python -m analysis.synthetic_majority_vote_calibrated [--model Qwen/Qwen3-4B] [--reuse-generations]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM  # noqa: E402

from analysis.synthetic_difficulty import key  # noqa: E402
from analysis.synthetic_majority_vote import K, RUNS  # noqa: E402
from sgs import eval_sort  # noqa: E402
from sgs.sgs_onpolicy_grpo_majority_vote import majority_vote  # noqa: E402
from sgs.tasks import TASKS  # noqa: E402

CALIB = {"sorting": "data/sorting/sorting_calib_1600_step8_seed2.jsonl",
         "lcm_wo_coprime": "data/lcm_wo_coprime/lcm_wo_coprime_calib_1600_step2_seed2.jsonl",
         "preorder": "data/preorder/preorder_calib_1600_step8_seed2.jsonl"}
THRESHOLDS = {"MV": 0.0, "MV ≥ 0.5": 0.5, "MV ≥ 0.75": 0.75}
BAND = (0.2, 0.8)   # MV × conf band: weight conf inside, 0 outside
OUTCOMES = {"correct": "tab:green", "incorrect": "tab:red", "below": "tab:gray", "gated": "tab:orange",
            "down": "tab:purple"}
KNN_K = 10
KNN_ENCODER = "Qwen/Qwen3-Embedding-0.6B"   # 32k context: whole Solver prompts (long synthetic sorting lists > 2k tok)


def closest(levels, L):
    """Calibration level nearest to L; ties -> the harder (higher) level."""
    return min(levels, key=lambda c: (abs(c - L), -c))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-root", type=Path, default=Path("/n/netscratch/dam_lab/Lab/nnayak1/sgs/runs"))
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/sgs/synthetic_majority_vote_calibrated"))
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="base Solver for the k samples")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--reuse-generations", action="store_true",
                    help="load {calib,mv}_samples_<task>.jsonl from --out-dir when present instead of sampling")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    llm = encoder = None
    stats, calib_stats = [], []
    for task_name, (config, job) in RUNS.items():
        task = TASKS[task_name]
        (run,) = args.runs_root.glob(f"*/*-j{job}")
        with open(run / "synthetic.jsonl") as f:   # json, not load_dataset: lcm ints overflow float64
            problems = [r["synthetic"] for r in map(json.loads, f) if r["iter"] == 1]
        uniq = list({key(p): p for p in problems}.values())
        print(f"[load] {task_name}: {len(problems)} iter-1 rows, {len(uniq)} distinct from {run.name}")

        ev = eval_sort.parse_args(["--checkpoints", args.model, "--task", task_name, "--n", str(K),
                                   "--gpu-memory-utilization", str(args.gpu_memory_utilization)])

        def generate(kind, targets):   # eval_sort rows for targets; reuse <kind>_samples_<task>.jsonl if asked
            nonlocal llm
            path = args.out_dir / f"{kind}_samples_{task_name}.jsonl"
            if args.reuse_generations and path.exists():
                with open(path) as f:   # json, not load_dataset: lcm ints overflow float64
                    rows = [json.loads(line) for line in f]
                if [key(r["list"]) for r in rows] != [key(p) for p in targets]:
                    raise ValueError(f"{path}: saved problems differ from the current targets; "
                                     "rerun without --reuse-generations")
                print(f"[reuse] {path} ({len(rows)} rows)")
                return rows
            if llm is None:
                llm = LLM(model=args.model, dtype="bfloat16", max_model_len=ev.max_model_len,
                          gpu_memory_utilization=ev.gpu_memory_utilization,
                          enable_prefix_caching=True, disable_log_stats=True, seed=ev.seed)
            _, rows = eval_sort.evaluate(llm, tok, targets, ev)
            with open(path, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            return rows

        # --- calibration: pass@1 (mean over K samples) and MV correctness ---------
        calib = task.load(CALIB[task_name])
        calib_rows = generate("calib", calib)
        acc = pd.DataFrame({"level": [r["level"] for r in calib_rows],
                            "p": [np.mean(r["correct"]) for r in calib_rows]}).groupby("level")["p"].mean()
        # bin confidence of sgs.sgs_onpolicy_grpo_mv_calib: plurality vote correct, per level
        calib_texts = [t for r in calib_rows for t in r["completions"]]
        _, _, cpicks = majority_vote(calib_texts, K, 0.0, task)
        mv_ok = np.array([i is not None and task.verify(calib_texts[i], p) for p, i in zip(calib, cpicks)])
        mv_acc = pd.DataFrame({"level": [r["level"] for r in calib_rows], "p": mv_ok}).groupby("level")["p"].mean()
        calib_stats += [{"task": task_name, "level": L, "pass1": p, "mv_acc": mv_acc[L]} for L, p in acc.items()]
        print(f"[calib] {task_name}: " + ", ".join(f"{L}={p:.2f}/{mv_acc[L]:.2f}" for L, p in acc.items())
              + " (pass@1/MV acc)")

        # conf per distinct synthetic problem: calib MV accuracy at its closest level (sgs_onpolicy_grpo_mv_calib),
        # or over its KNN_K nearest calib problems (Qwen3-Embedding cosine on the full Solver prompt)
        encoder = encoder or SentenceTransformer(KNN_ENCODER, device="cuda")
        prompt = lambda p: tok.apply_chat_template(task.solver_messages(p), tokenize=False,  # noqa: E731
                                                   add_generation_prompt=True, enable_thinking=ev.thinking)
        calib_prompts, synth_prompts = [prompt(p) for p in calib], [prompt(p) for p in uniq]
        longest = max(len(encoder.tokenizer(t)["input_ids"]) for t in calib_prompts + synth_prompts)
        if longest > encoder.max_seq_length:   # encoder would silently truncate the end of the list/tree
            raise ValueError(f"{task_name}: Solver prompt of {longest} tokens > {KNN_ENCODER} max_seq_length "
                             f"{encoder.max_seq_length}")
        C = encoder.encode(calib_prompts, batch_size=64, normalize_embeddings=True)
        S = encoder.encode(synth_prompts, batch_size=64, normalize_embeddings=True)
        nn = np.argsort(-(S @ C.T), axis=1)[:, :KNN_K]
        confs = {"MV × conf": {key(p): mv_acc[closest(mv_acc.index, task.level(p))] for p in uniq},
                 "MV × kNN conf": {key(p): float(mv_ok[i].mean()) for p, i in zip(uniq, nn)}}
        print(f"[knn] {task_name}: longest prompt {longest} tok, "
              + ", ".join(f"{n} mean {np.mean(list(c.values())):.3f}" for n, c in confs.items()))

        # --- synthetic: MV labels ---------------------------------------------------
        rows = generate("mv", uniq)
        texts = [t for r in rows for t in r["completions"]]

        def add_row(label, n):   # n: outcome -> count (or weight mass) over all iter-1 rows
            stats.append({"task": task_name, "config": config, "threshold": label, "n": len(problems),
                          **{f"n_{o}": n.get(o, 0) for o in OUTCOMES},
                          **{f"frac_{o}": n.get(o, 0) / len(problems) for o in OUTCOMES}})
            print(f"[mv] {task_name} {label}: " + ", ".join(f"{o}={stats[-1][f'frac_{o}']:.3f}" for o in OUTCOMES))

        for label, ratio in THRESHOLDS.items():
            _, _, picks = majority_vote(texts, K, ratio, task)
            outcome = {key(p): "below" if i is None else "correct" if task.verify(texts[i], p) else "incorrect"
                       for p, i in zip(uniq, picks)}
            add_row(label, pd.Series([outcome[key(p)] for p in problems]).value_counts().astype(int).to_dict())

        # MV × conf / MV × kNN conf: plurality label, each row weighted by its conf;
        # MV × conf band: weight conf only if BAND[0] <= conf <= BAND[1], else 0 ("gated")
        _, _, picks = majority_vote(texts, K, 0.0, task)
        outcome = {key(p): "below" if i is None else "correct" if task.verify(texts[i], p) else "incorrect"
                   for p, i in zip(uniq, picks)}
        for label, w, band in (("MV × conf", confs["MV × conf"], False),
                               (f"MV × conf band ({BAND[0]}–{BAND[1]})", confs["MV × conf"], True),
                               ("MV × kNN conf", confs["MV × kNN conf"], False)):
            mass = dict.fromkeys(OUTCOMES, 0.0)
            for p in problems:
                c = w[key(p)]
                if band and not BAND[0] <= c <= BAND[1]:
                    mass["gated"] += 1
                    continue
                mass[outcome[key(p)]] += c
                mass["down"] += 1 - c
            add_row(label, mass)

    cdf = pd.DataFrame(calib_stats)
    cdf.to_csv(args.out_dir / "calib_pass1.csv", index=False)
    fig, axes = plt.subplots(1, len(RUNS), figsize=(4 * len(RUNS), 3.5), sharey=True)
    for ax, task_name in zip(axes, RUNS):
        d = cdf[cdf["task"] == task_name]
        ax.plot(d["level"], d["pass1"], marker="o", label="pass@1")
        ax.plot(d["level"], d["mv_acc"], marker="s", label="MV acc (conf)")
        for b in BAND:
            ax.axhline(b, color="k", ls="--", lw=1)
        ax.set_title(task_name)
        ax.set_xlabel(TASKS[task_name].level_name[0])
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(f"Calibration accuracy ({args.model.split('/')[-1]}, k={K})")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"calib_pass1.{ext}", dpi=300, bbox_inches="tight")

    df = pd.DataFrame(stats)
    df.to_csv(args.out_dir / "mv_calibrated.csv", index=False)
    legend = {"below": "below threshold", "gated": f"gated (conf ∉ [{BAND[0]}, {BAND[1]}])",
              "down": "down-weighted (1 − conf)"}
    fig, axes = plt.subplots(1, len(RUNS), figsize=(5 * len(RUNS), 4.5), sharey=True)
    for ax, (task_name, (config, _)) in zip(axes, RUNS.items()):
        d = df[df["task"] == task_name]
        bottom = 0
        for o, color in OUTCOMES.items():
            ax.bar(d["threshold"], d[f"frac_{o}"], bottom=bottom, color=color, label=legend.get(o, o))
            bottom = bottom + d[f"frac_{o}"].to_numpy()
        ax.set_title(f"{task_name} (train {config.removeprefix('L')})")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", labelrotation=30)
        plt.setp(ax.get_xticklabels(), ha="right")
    axes[0].set_ylabel(f"Fraction of iter-1 synthetic problems ({args.model.split('/')[-1]}, k={K})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"mv_calibrated.{ext}", dpi=300, bbox_inches="tight")
    print(f"[plot] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
