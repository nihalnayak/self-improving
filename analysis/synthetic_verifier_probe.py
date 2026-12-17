"""Linear-probe verifier on base-Solver rollouts: does p(correct) separate correct from incorrect rollouts?

Per task: the saved k=8 base --model rollouts of analysis.synthetic_majority_vote_calibrated
(calib_samples_<task>.jsonl on the calibration set, mv_samples_<task>.jsonl on the distinct iter-1
synthetic problems). Feature of a rollout = frozen --model last_hidden_state (post final norm, i.e. the
LM head's input) at the last token of chat-templated Solver prompt + completion. A logistic regression
(the LM head swapped for a 1-logit classifier) is fit on 80% of the calibration problems (all 8 rollouts
of a problem on one side) with labels task.verify, and scored on the held-out 20% and on the synthetic rollouts.

Outputs (under --out-dir):
    verifier_probe.csv          per-(task, split) n, frac correct, AUROC, mean p | correct / incorrect
    verifier_probe.pdf / .png   p(correct) histograms, correct vs incorrect, per (split, task)
    verifier_scores_<task>_<split>.jsonl   per problem: list, completions, correct, p (k=8 each)

Usage:
    python -m analysis.synthetic_verifier_probe [--model Qwen/Qwen3-4B]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from analysis.synthetic_majority_vote import K, RUNS  # noqa: E402
from sgs.tasks import TASKS  # noqa: E402

SPLITS = ("calib_heldout", "synthetic")
HELDOUT = 0.2


@torch.no_grad()
def features(model, tok, texts, batch_size):
    """Last-token last_hidden_state per text (left-padded, length-sorted batches)."""
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    order = np.argsort([len(x) for x in ids])
    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        batch = tok.pad({"input_ids": [ids[i] for i in idx]}, padding_side="left", return_tensors="pt").to("cuda")
        h = model(**batch).last_hidden_state[:, -1]
        out[idx] = h.float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples-dir", type=Path, default=Path("files/results/sgs/synthetic_majority_vote_calibrated"))
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/sgs/synthetic_verifier_probe"))
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="base Solver that wrote the saved rollouts")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    stats, scores = [], {}
    for task_name in RUNS:
        task = TASKS[task_name]
        data = {}
        for kind in ("calib", "mv"):
            with open(args.samples_dir / f"{kind}_samples_{task_name}.jsonl") as f:   # json: lcm ints overflow float64
                rows = [json.loads(line) for line in f]
            assert all(len(r["completions"]) == K for r in rows)
            prompts = [tok.apply_chat_template(task.solver_messages(r["list"]), tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False) for r in rows]
            X = features(model, tok, [p + c for p, r in zip(prompts, rows) for c in r["completions"]], args.batch_size)
            y = np.array([ok for r in rows for ok in r["correct"]], dtype=int)
            data[kind] = (X, y, rows)
            print(f"[feat] {task_name} {kind}: X {X.shape}, frac correct {y.mean():.3f}")

        X, y, calib_rows = data["calib"]
        n = len(calib_rows)
        held = np.random.default_rng(0).permutation(n)[: int(HELDOUT * n)]
        is_held = np.isin(np.repeat(np.arange(n), K), held)
        print(f"[split] {task_name}: train {n - len(held)} problems ({(~is_held).sum()} rollouts), "
              f"held-out {len(held)} problems ({is_held.sum()} rollouts)")
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        probe.fit(X[~is_held], y[~is_held])

        mv_X, mv_y, mv_rows = data["mv"]
        split_rows = ([calib_rows[i] for i in np.sort(held)], mv_rows)   # is_held keeps calib row order
        for split, (Xs, ys), rows in zip(SPLITS, ((X[is_held], y[is_held]), (mv_X, mv_y)), split_rows):
            p = probe.predict_proba(Xs)[:, 1]
            scores[split, task_name] = (p, ys)
            with open(args.out_dir / f"verifier_scores_{task_name}_{split}.jsonl", "w") as f:
                for r, pr in zip(rows, p.reshape(-1, K)):
                    f.write(json.dumps({"list": r["list"], "completions": r["completions"],
                                        "correct": r["correct"], "p": pr.tolist()}) + "\n")
            auroc = roc_auc_score(ys, p) if 0 < ys.mean() < 1 else float("nan")
            stats.append({"task": task_name, "split": split, "n": len(ys), "frac_correct": ys.mean(), "auroc": auroc,
                          "mean_p_correct": p[ys == 1].mean() if ys.any() else float("nan"),
                          "mean_p_incorrect": p[ys == 0].mean() if (1 - ys).any() else float("nan")})
            print(f"[probe] {task_name} {split}: " + ", ".join(
                f"{k}={v:.3f}" for k, v in stats[-1].items() if k not in ("task", "split", "n")))

    pd.DataFrame(stats).to_csv(args.out_dir / "verifier_probe.csv", index=False)
    fig, axes = plt.subplots(len(SPLITS), len(RUNS), figsize=(4 * len(RUNS), 3.2 * len(SPLITS)), squeeze=False)
    bins = np.linspace(0, 1, 21)
    for (i, split), (j, task_name) in ((a, b) for a in enumerate(SPLITS) for b in enumerate(RUNS)):
        ax = axes[i, j]
        p, ys = scores[split, task_name]
        ax.hist(p[ys == 1], bins=bins, color="tab:green", alpha=0.6, label="correct")
        ax.hist(p[ys == 0], bins=bins, color="tab:red", alpha=0.6, label="incorrect")
        auroc = next(s["auroc"] for s in stats if s["task"] == task_name and s["split"] == split)
        ax.set_title(f"{task_name} {split} (AUROC {auroc:.2f})")
        ax.set_xlabel("verifier p(correct)")
        ax.grid(alpha=0.25)
    for i in range(len(SPLITS)):
        axes[i, 0].set_ylabel(f"# rollouts ({args.model.split('/')[-1]}, k={K})")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"verifier_probe.{ext}", dpi=300, bbox_inches="tight")
    print(f"[plot] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
