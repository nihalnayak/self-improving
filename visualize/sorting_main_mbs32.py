"""Sorting L128, 150 steps, main comparison at the authors' mini-batch (32 rows per optimizer step).

SGS REINFORCE½ (sgs.sgs_simple) and Simplified Self Play + REINFORCE½ (sgs.sgs_calib_len_reinforce), each with the
v1 (solid) and v2 (dashed) Conjecturer prompts. References: SGS (GRPO) v1/v2 (on-policy GRPO pre-filter with the
SGS-matched Conjecturer, sgs-grpo-conjmatch-v{1,2}-L128) and GRPO L128 from the sorting_matched sweep; Base (dotted)
is Qwen3-4B. Decomposed Self-Play (sgs.decomposed_sp, dsp-{grpo,reinforce-half}-conjv{1,2}-mbs32-L128): GRPO and
REINFORCE½ Solvers on their own calibration-selected, deduplicated per-bin tasks.
    main_mbs32.{pdf,png}                         val pass@1 / pass@5 / pass@8 (all lengths) vs. step 0..150
    main_mbs32_final_by_length_pass{1,5,8}.{pdf,png}  final val pass@k (step 150) vs. list length
    main_mbs32.csv                               periodic scores, and final val pass@1/5/8 at step 150
Reads <dir>/{periodic,final} written by eval_rsolve_mv_qwen3_4b_150steps.sbatch.

Usage:
    python -m visualize.sorting_main_mbs32 --results-dir files/results/sgs/sorting_main_mbs32_qwen3-4b_150steps_seed0 \
        --matched-dir files/results/sgs/sorting_matched_qwen3-4b_150steps_seed0
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from sgs.tasks import TASKS
from visualize.sort_curves import _TAB10, plt
from visualize.sort_steps_match_150 import LEVELS, STEPS, final_scores, key, periodic_scores

KS = (1, 5, 8)


def save(fig, path):
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--matched-dir", type=Path, required=True,
                    help="sorting_matched 150-step sweep (grpo-L128)")
    ap.add_argument("--validation", type=Path, default=Path("data/sorting/sorting_val_1600_step8.jsonl"))
    args = ap.parse_args()

    r, m = args.results_dir, args.matched_dir
    # label -> (run dir, periodic format, legend name, color, linestyle)
    series = {
        "sgs-v1": (r / "sgs-reinforce-half-conjv1-mbs32-L128", "sgs", "SGS (REINFORCE½)", _TAB10[4], "-"),
        "sgs-v2": (r / "sgs-reinforce-half-conjv2-mbs32-L128", "sgs", "SGS (REINFORCE½, v2 prompt)", _TAB10[4], "--"),
        "calib-v1": (r / "sgs-calib-len-reinforce-half-n1000-t1-conjv1-mbs32-L128", "sgs",
                     "Simplified Self Play + REINFORCE½", _TAB10[6], "-"),
        "calib-v2": (r / "sgs-calib-len-reinforce-half-n1000-t1-conjv2-mbs32-L128", "sgs",
                     "Simplified Self Play + REINFORCE½ (v2 prompt)", _TAB10[6], "--"),
        "grpo": (m / "grpo-L128", "grpo", "GRPO", "black", "-"),
        "sgs-grpo-v1": (r / "sgs-grpo-conjmatch-v1-L128", "sgs", "SGS (GRPO)", _TAB10[0], "-"),
        "sgs-grpo-v2": (r / "sgs-grpo-conjmatch-v2-L128", "sgs", "SGS (GRPO, v2 prompt)",
                    _TAB10[0], "--"),
        "dsp-grpo-v1": (r / "dsp-grpo-conjv1-mbs32-L128", "sgs", "DSP (GRPO)", _TAB10[2], "-"),
        "dsp-grpo-v2": (r / "dsp-grpo-conjv2-mbs32-L128", "sgs", "DSP (GRPO, v2 prompt)", _TAB10[2], "--"),
        "dsp-v1": (r / "dsp-reinforce-half-conjv1-mbs32-L128", "sgs", "DSP (REINFORCE½)", _TAB10[3], "-"),
        "dsp-v2": (r / "dsp-reinforce-half-conjv2-mbs32-L128", "sgs", "DSP (REINFORCE½, v2 prompt)",
                   _TAB10[3], "--"),
    }

    task = TASKS["sorting"]
    val = {key(p): (p, task.level(p)) for p in task.load(str(args.validation))}
    rows, done = [], {}
    for label, (run, method, *_) in series.items():
        if not (run / "final").is_dir():
            print(f"Skipping {run}: no final eval")
            continue
        done[label] = series[label]
        train = task.load(json.loads((run / "periodic" / "args.json").read_text())["dataset"])
        rows += [{"label": label, "kind": "periodic", **row}
                 for row in periodic_scores(run / "periodic", method, task, train, task, val)]
        rows += [{"label": label, "kind": "final", "step": STEPS[-1], "split": "val", **row}
                 for row in final_scores(run / "final", val)]
    base = pd.DataFrame(final_scores(r / "base" / "final", val))
    df = pd.DataFrame(rows)
    df.to_csv(r / "main_mbs32.csv", index=False)
    final = df[(df["split"] == "val") & (df["kind"] == "final") & (df["length"] != "all")]
    df = df[(df["split"] == "val") & (df["kind"] == "periodic")]

    fig, axes = plt.subplots(1, len(KS), figsize=(4.2 * len(KS), 4), sharey=True)
    for ax, k in zip(axes, KS):
        ax.axhline(base[(base["k"] == k) & (base["length"] == "all")]["pass"].item(), ls=":", color="gray",
                   label="Base")
        for label, (_, _, name, color, ls) in done.items():
            d = df[(df["label"] == label) & (df["k"] == k) & (df["length"] == "all")].sort_values("step")
            ax.plot(d["step"], d["pass"], marker="o", markersize=3, lw=2, ls=ls, color=color, label=name)
        ax.set(xlabel="Solver step", ylabel=f"Val pass@{k} (all lengths)", xticks=STEPS[::3], ylim=(0, 1))
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Sorting L128, Qwen3-4B: REINFORCE½ Solver at mini-batch 32 (authors')")
    fig.tight_layout()
    save(fig, r / "main_mbs32")

    for k in KS:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        b = base[(base["k"] == k) & (base["length"] != "all")]
        ax.plot(b["length"].astype(int), b["pass"], ls=":", marker="o", markersize=3, color="gray", label="Base")
        for label, (_, _, name, color, ls) in done.items():
            d = final[(final["label"] == label) & (final["k"] == k)]
            ax.plot(d["length"].astype(int), d["pass"], marker="o", markersize=3, lw=2, ls=ls, color=color,
                    label=name)
        ax.set(xlabel="Validation list length", ylabel=f"Val pass@{k} at step {STEPS[-1]}",
               xticks=LEVELS["sorting"], ylim=(0, 1), title="Sorting L128, mini-batch 32")
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(alpha=0.25)
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout()
        save(fig, r / f"main_mbs32_final_by_length_pass{k}")
    print(f"[plot] wrote {r}/main_mbs32{{,_final_by_length_pass1,5,8}}.{{pdf,png}} and main_mbs32.csv")


if __name__ == "__main__":
    main()
