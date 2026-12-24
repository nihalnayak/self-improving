"""Sorting L128, 150 steps: Solver-only SGS with calibration-weighted list lengths (sgs.sgs_calib_len).

The frozen init model writes the synthetic problems; list lengths are drawn with weights (p_L (1 - p_L))^(1/T)
from the Solver's calib pass@1, refreshed every round (eager: 320 problems = 10 steps; epoch: 1000; and
sgs.sgs_calib_len_reinforce: SGS REINFORCE½ Solver on targets + 1000 synthetic per round). References:
GRPO L128, SGS pre-filter (gold, percentile) L128 and MV × conf synth-only (dashed). Base (dotted) is Qwen3-4B.
    sgs_calib_len.{pdf,png}                      val pass@1 / pass@5 / pass@8 (all lengths) vs. step 0..150
    sgs_calib_len_by_length_pass{1,5,8}.{pdf,png}  one subplot per val list length (8..128), pass@k vs. step
    sgs_calib_len_final_by_length_pass{1,5,8}.{pdf,png}  final val pass@k (step 150) vs. list length: GRPO, SGS
                                                 (REINFORCE, REINFORCE½), SGS (GRPO) (on-policy GRPO pre-filter, gold), each SGS also with
                                                 the v2 Conjecturer prompt (sgs.tasks.CONJ_PROMPT_V2), Simplified Self Play
    sgs_calib_len_weights.{pdf,png}              per variant: length weight w_L at each calibration (Solver step)
    sgs_calib_len.csv                            periodic scores, and final val pass@1/5/8 at step 150
Reads <dir>/{periodic,final} written by eval_rsolve_mv_qwen3_4b_150steps.sbatch.

Usage:
    python -m visualize.sgs_calib_len --results-dir files/results/sgs/sorting_rsolve_mv_qwen3-4b_150steps_seed0 \
        --matched-dir files/results/sgs/sorting_matched_qwen3-4b_150steps_seed0
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import seaborn as sns

from sgs.tasks import TASKS
from visualize.sort_curves import _TAB10, plt
from visualize.sort_steps_match_150 import LEVELS, STEPS, final_scores, key, periodic_scores

NEW = {"sgs-calib-len-n320-t1-L128": "Calib-length SGS, eager (320 / round)",
       "sgs-calib-len-n1000-t1-L128": "Calib-length SGS, epoch (1000 / round)",
       "sgs-calib-len-reinforce-half-n1000-t1-L128": "Calib-length SGS, REINFORCE½ Solver (1000 / round)"}
KS = (1, 5, 8)


def save(fig, path):
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--matched-dir", type=Path, required=True,
                    help="sorting_matched 150-step sweep (grpo-L128, sgs-onpolicy-grpo-prefilter-L128)")
    ap.add_argument("--validation", type=Path, default=Path("data/sorting/sorting_val_1600_step8.jsonl"))
    args = ap.parse_args()

    # label -> (run dir, periodic format, legend name, color, linestyle)
    series = {label: (args.results_dir / label, "sgs", name, color, "-")
              for (label, name), color in zip(NEW.items(), (_TAB10[3], _TAB10[2], _TAB10[6]))}
    series |= {label.replace("-t1-", "-t1-conjv1-"): (args.results_dir / label.replace("-t1-", "-t1-conjv1-"), "sgs",
                                                     f"{name} (v1 prompt)", color, "--")
               for label, (_, _, name, color, _) in list(series.items())}
    series |= {"grpo-L128": (args.matched_dir / "grpo-L128", "grpo", "GRPO L128", "black", "--"),
               "sgs-prefilter-L128": (args.matched_dir / "sgs-onpolicy-grpo-prefilter-L128", "sgs",
                                      "SGS pre-filter (gold)", _TAB10[0], "--"),
               "mv-calib-synthonly": (args.results_dir / "sgs-onpolicy-grpo-prefilter-mv-calib-synthonly-percentile-L128-150steps",
                                      "sgs", "SGS MV × conf synth-only", _TAB10[1], "--")}

    task = TASKS["sorting"]
    val = {key(p): (p, task.level(p)) for p in task.load(str(args.validation))}
    rows, done = [], {}
    for label, (run, method, *_) in series.items():
        if not (run / "final").is_dir():
            print(f"Skipping {run}: no final eval")
            continue
        done[label] = series[label]
        train = task.load(json.loads((run / "periodic" / "args.json").read_text())["dataset"])
        rows += [{"label": label, "kind": "periodic", **r}
                 for r in periodic_scores(run / "periodic", method, task, train, task, val)]
        rows += [{"label": label, "kind": "final", "step": STEPS[-1], "split": "val", **r}
                 for r in final_scores(run / "final", val)]
    base = pd.DataFrame(final_scores(args.results_dir / "base" / "final", val))
    df = pd.DataFrame(rows)
    df.to_csv(args.results_dir / "sgs_calib_len.csv", index=False)

    final = df[(df["split"] == "val") & (df["kind"] == "final") & (df["length"] != "all")]
    df = df[(df["split"] == "val") & (df["kind"] == "periodic")]
    title = ("Sorting L128, Qwen3-4B: Solver-only SGS, frozen init model writes problems\n"
             "with list lengths ~ p(1-p) of the Solver's calib pass@1 (k=8, T=1)")
    xticks = STEPS[::3]

    fig, axes = plt.subplots(1, len(KS), figsize=(4.2 * len(KS), 4), sharey=True)
    for ax, k in zip(axes, KS):
        ax.axhline(base[(base["k"] == k) & (base["length"] == "all")]["pass"].item(), ls=":", color="gray",
                   label="Base")
        for label, (_, _, name, color, ls) in done.items():
            d = df[(df["label"] == label) & (df["k"] == k) & (df["length"] == "all")].sort_values("step")
            ax.plot(d["step"], d["pass"], marker="o", markersize=3, lw=2, ls=ls, color=color, label=name)
        ax.set(xlabel="Solver step", ylabel=f"Val pass@{k} (all lengths)", xticks=xticks, ylim=(0, 1))
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    save(fig, args.results_dir / "sgs_calib_len")

    final = pd.concat([final] + [pd.DataFrame([{"label": label, **r}
                                               for r in final_scores(args.matched_dir / label / "final", val)])
                                 for label in ("sgs-reinforce-L128", "sgs-reinforce-half-L128",
                                               "sgs-reinforce-half-conjv2-L128", "sgs-onpolicy-grpo-prefilter-conjv2-L128")
                                 if (args.matched_dir / label / "final").is_dir()])
    final = final[final["length"] != "all"]
    paper = {"grpo-L128": ("GRPO", "black"), "sgs-reinforce-L128": ("SGS (REINFORCE)", _TAB10[9]),
             "sgs-reinforce-half-L128": ("SGS (REINFORCE½)", _TAB10[4]),
             "sgs-reinforce-half-conjv2-L128": ("SGS (REINFORCE½, v2 prompt)", _TAB10[8]),
             "sgs-prefilter-L128": ("SGS (GRPO)", _TAB10[0]),
             "sgs-onpolicy-grpo-prefilter-conjv2-L128": ("SGS (GRPO, v2 prompt)", _TAB10[5]),
             "sgs-calib-len-n320-t1-L128": ("Simplified Self Play (eager, 320 / round)", _TAB10[3]),
             "sgs-calib-len-n1000-t1-L128": ("Simplified Self Play (epoch, 1000 / round)", _TAB10[2]),
             "sgs-calib-len-reinforce-half-n1000-t1-L128": ("Simplified Self Play + REINFORCE½ (1000 / round)",
                                                            _TAB10[6])}
    paper |= {label.replace("-t1-", "-t1-conjv1-"): (f"{name} (v1 prompt)", color, "--")
              for label, (name, color) in paper.items() if label.startswith("sgs-calib-len")}
    for k in KS:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        b = base[(base["k"] == k) & (base["length"] != "all")]
        ax.plot(b["length"].astype(int), b["pass"], ls=":", marker="o", markersize=3, color="gray", label="Base")
        for label, (name, color, *ls) in paper.items():
            d = final[(final["label"] == label) & (final["k"] == k)]
            if d.empty:   # run not evaluated yet
                continue
            ax.plot(d["length"].astype(int), d["pass"], marker="o", markersize=3, lw=2, ls=(ls or ["-"])[0], color=color,
                    label=name)
        ax.set(xlabel="Validation list length", ylabel=f"Val pass@{k} at step {STEPS[-1]}",
               xticks=LEVELS["sorting"], ylim=(0, 1), title="Sorting L128")
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(alpha=0.25)
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout()
        save(fig, args.results_dir / f"sgs_calib_len_final_by_length_pass{k}")

    for k in KS:
        fig, axes = plt.subplots(4, 4, figsize=(14, 12), sharex=True, sharey=True)
        for ax, length in zip(axes.flat, LEVELS["sorting"]):
            sel = lambda d: d[(d["k"] == k) & (d["length"].astype(str) == str(length))]
            ax.axhline(sel(base)["pass"].item(), ls=":", color="gray", label="Base")
            for label, (_, _, name, color, ls) in done.items():
                d = sel(df[df["label"] == label]).sort_values("step")
                ax.plot(d["step"], d["pass"], marker="o", markersize=2, lw=1.5, ls=ls, color=color, label=name)
            ax.set(title=f"L = {length}", xticks=xticks, ylim=(0, 1))
            ax.grid(alpha=0.25)
        for ax in axes[-1]:
            ax.set_xlabel("Solver step")
        for ax in axes[:, 0]:
            ax.set_ylabel(f"Val pass@{k}")
        axes[0, 0].legend(frameon=False, fontsize=7)
        fig.suptitle(f"{title}: val pass@{k} by list length", y=1.0)
        fig.tight_layout()
        save(fig, args.results_dir / f"sgs_calib_len_by_length_pass{k}")

    calibs = {label: [json.loads(line) for line in (series[label][0] / "periodic" / "calib.jsonl").open()]
              for label in NEW if label in done and (series[label][0] / "periodic" / "calib.jsonl").is_file()}
    if calibs:
        fig, axes = plt.subplots(1, len(calibs), figsize=(6 * len(calibs), 5), squeeze=False)
        for ax, (label, cal) in zip(axes[0], calibs.items()):
            w = pd.DataFrame({r["step"]: r["weight"] for r in cal})
            w.index = w.index.astype(int)
            sns.heatmap(w.sort_index(ascending=False), ax=ax, cmap="viridis", vmin=0, vmax=1,
                        cbar_kws={"label": "Length weight w_L"})
            ax.set(xlabel="Solver step at calibration", ylabel="List length L", title=NEW[label])
        fig.suptitle("Length sampling weights (p_L (1 - p_L), normalised) from the Solver's calib pass@1")
        fig.tight_layout()
        save(fig, args.results_dir / "sgs_calib_len_weights")
    print(f"[plot] wrote {args.results_dir}/sgs_calib_len{{,_by_length_pass1,5,8,_final_by_length_pass1,5,8,_weights}}.{{pdf,png}} "
          "and sgs_calib_len.csv")


if __name__ == "__main__":
    main()
