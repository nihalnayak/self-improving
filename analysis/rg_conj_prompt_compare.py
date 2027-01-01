"""Distribution of Conjecturer problems for an RG task under the open and the explicit (SSP) prompt, the RG
counterpart of analysis.sort_conj_prompt_compare; --task sorting runs the same comparison for sorting
(open: CONJ_PROMPT on [0, 10000]; explicit: sgs_calib_len's v1 prompt with an exact list length).

open:     task.conj_messages(x), --n rollouts per target.
explicit: task.ssp_messages(x, cell), one rollout per sampled cell, --n per target; cell ~ p (1 - p) of the
          base Solver's calibration pass@1 per ladder cell (--calib-k samples per calibration problem), as
          sgs.sgs_calib_len does with --len-temp 1.
Every rollout is parsed with task.conjecture (ladder cell + size features); failures are labelled
(no <problem> block / token limit / rejected by the task's checks).
Writes calib_pass1.csv, samples.jsonl and summary.csv to --out-dir/<task>; plots: visualize.rg_conj_prompt_dist.

Usage:
    python -m analysis.rg_conj_prompt_compare --task rg_countdown
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from sgs.sgs_calib_len import CALIB_CONJ_PROMPTS
from sgs.tasks import _PROBLEM_RE, TASKS, problem_key, user_msg

RG_TASKS = ("sorting", "rg_countdown", "dice", "rg_lcm", "string_manipulation")


def features(task, p):
    """Size features of a problem (the ladder's dimensions)."""
    if task == "sorting":
        return {"count": len(p), "max_value": max(p)}
    if task == "rg_countdown":
        return {"count": len(p["numbers"]), "max_value": max(p["numbers"]), "target": p["target"]}
    if task == "dice":
        return {"count": len(p["dice"]), "max_value": max(p["dice"]), "threshold": p["threshold"]}
    if task == "rg_lcm":
        return {"count": len(p["numbers"]), "max_digits": len(str(max(p["numbers"])))}
    return {"count": len(p["rules"]), "string_len": len(p["string"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", choices=RG_TASKS, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--calib-k", type=int, default=8, help="Solver samples per calibration problem")
    ap.add_argument("--n-targets", type=int, default=10)
    ap.add_argument("--n", type=int, default=8, help="rollouts per (prompt, target)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/analysis/rg_conj_prompt_compare"))
    args = ap.parse_args()

    task, t = TASKS[args.task], args.task
    out = args.out_dir / t
    out.mkdir(parents=True, exist_ok=True)
    if t == "sorting":
        targets = task.load("data/sorting/sorting_1000_L128.jsonl")[:args.n_targets]
        calib_path = "data/sorting/sorting_calib_160_step8_seed2.jsonl"
    else:
        targets = task.load(f"data/{t}/{t}_1000_L4.jsonl")[:args.n_targets]
        (calib_path,) = Path(f"data/{t}").glob(f"{t}_calib_*_ladder_seed2.jsonl")
    calib_rows = task.load(calib_path)

    tok = AutoTokenizer.from_pretrained(args.model)
    engine = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.9, max_model_len=8192,
                 disable_log_stats=True, enable_prefix_caching=True)
    chat = lambda msgs: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)

    # calibration: base Solver pass@1 per ladder cell -> learnability weights p (1 - p)
    outs = engine.generate([chat(task.solver_messages(p)) for p in calib_rows],
                           SamplingParams(n=args.calib_k, temperature=1.0, top_p=1.0, max_tokens=args.max_tokens,
                                          seed=args.seed))
    pass1 = [np.mean([task.verify(o.text, p) for o in req.outputs]) for p, req in zip(calib_rows, outs)]
    calib = pd.DataFrame({"level": [task.level(p) for p in calib_rows], "pass1": pass1}).groupby(
        "level", as_index=False).mean()
    w = calib["pass1"] * (1 - calib["pass1"])
    calib["weight"] = w / w.sum() if w.sum() > 0 else 1 / len(w)
    calib.to_csv(out / "calib_pass1.csv", index=False)
    print(calib.to_string(index=False, float_format="%.3f") + "\n", flush=True)

    # rollouts: open = one request per target with n rollouts; explicit = one request per sampled cell
    rng = np.random.default_rng(args.seed)
    keys = [("open", i, None) for i in range(len(targets))]
    keys += [("explicit", i, int(c)) for i in range(len(targets))
             for c in rng.choice(calib["level"], size=args.n, p=calib["weight"])]
    if t == "sorting":   # sgs_simple's --lo/--hi defaults
        msgs = [task.conj_messages(targets[i], 0, 10000) if c is None else user_msg(
            CALIB_CONJ_PROMPTS["v1"].format(lo=0, hi=10000, example_list=str(targets[i]), n=c)) for _, i, c in keys]
    else:
        msgs = [task.conj_messages(targets[i]) if c is None else task.ssp_messages(targets[i], c)
                for _, i, c in keys]
    sps = [SamplingParams(n=args.n if c is None else 1, temperature=1.0, top_p=1.0, max_tokens=args.max_tokens,
                          seed=args.seed + j) for j, (_, _, c) in enumerate(keys)]
    outs = engine.generate([chat(m) for m in msgs], sps)

    rows = []
    for (prompt, i, cell), req in zip(keys, outs):
        for o in req.outputs:
            _, prob = task.conjecture(o.text)
            if prob is not None:
                why = "parsed"
            elif o.finish_reason == "length":
                why = "token limit"
            elif not [b for b in _PROBLEM_RE.findall(o.text) if b.strip()]:
                why = "no <problem> block"
            else:
                why = "rejected by checks"
            rows.append({"prompt": prompt, "target": i, "n_req": cell, "why": why, "n_tokens": len(o.token_ids),
                         "problem": prob, "level": task.level(prob) if prob else None,
                         "features": features(t, prob) if prob else None,
                         "target_features": features(t, targets[i]),
                         "same_as_target": prob is not None and problem_key(prob) == problem_key(targets[i]),
                         "text": o.text})
    with (out / "samples.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    summary = []
    for prompt in ("open", "explicit"):
        rs = [r for r in rows if r["prompt"] == prompt]
        ok = [r for r in rs if r["problem"]]
        s = {"task": t, "prompt": prompt, "n": len(rs), "parsed": len(ok) / len(rs),
             **{f"why:{k}": v / len(rs) for k, v in pd.Series([r["why"] for r in rs]).value_counts().items()},
             "unique_problems": len({problem_key(r["problem"]) for r in ok}),
             "same_as_target": sum(r["same_as_target"] for r in ok) / max(1, len(ok)),
             "mean_level": np.mean([r["level"] for r in ok]) if ok else np.nan,
             "mean_tokens": np.mean([r["n_tokens"] for r in rs])}
        if ok:
            s |= {f"mean_{k}": np.mean([r["features"][k] for r in ok]) for k in ok[0]["features"]}
        if prompt == "explicit":
            s["on_cell"] = sum(r["level"] == r["n_req"] for r in ok) / max(1, len(ok))
        summary.append(s)
    df = pd.DataFrame(summary)
    df.to_csv(out / "summary.csv", index=False)
    print(df.round(3).T.to_string())


if __name__ == "__main__":
    main()
