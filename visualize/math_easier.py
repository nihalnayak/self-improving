"""Qwen3-4B pass rate on Qwen3.6-27B-written easier variants of pass@128=0 MATH problems, per prompting style.

Reads <dir>/{gen_raw,synthetic_solved,eval}.jsonl from misc.math_easier for one or more dirs. Writes to
--out-dir (default: the dir itself if one, else files/results/math_easier/compare):
    summary.csv     per style x level (pass-rate styles: level = target pass rate)
    variants.csv    per style: calls, parse %, labelled %, agree, pass rate, pass@128>0, Spearman rho
                    (requested difficulty vs pass rate; more negative = better control), MAE (pass-rate styles)
    relative.png    x = requested difficulty (level / original level, or 1 - target pass rate), all styles
    by_level.png    x = raw level, one subplot per scale (level styles)
    calibration.png target vs actual pass rate (pass-rate styles)

Usage:
    python -m visualize.math_easier --dir files/results/math_easier/qwen3.6-27b
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

ORDER = ["single", "all9", "all4", "pr_band", "pr_subtopic"]
LABELS = {"single": "one level per prompt (1–9)", "all9": "all levels in one prompt (1–9)",
          "all4": "all levels in one prompt (1–4)",
          "pr_band": "pass-rate examples, target band (any subject)",
          "pr_subtopic": "pass-rate examples, seed subject (all bands)"}


def load(dirs, name):
    df = pd.concat([pd.read_json(d / name, lines=True) for d in dirs], ignore_index=True)
    if "target_pass" not in df:
        df["target_pass"] = None
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, nargs="+", default=[Path("files/results/math_easier/qwen3.6-27b")])
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()
    out = args.out_dir or (args.dir[0] if len(args.dir) == 1 else Path("files/results/math_easier/compare"))
    out.mkdir(parents=True, exist_ok=True)

    raw, solved, df = (load(args.dir, n) for n in ("gen_raw.jsonl", "synthetic_solved.jsonl", "eval.jsonl"))
    pr = df.target_pass.notna()
    df["pass rate (%)"] = 100 * df.n_ok / df.n_samples
    df["pass@128 > 0 (%)"] = 100 * (df.n_ok > 0)
    df["relative difficulty"] = (df.level / df.orig_level).where(~pr, 1 - df.target_pass)
    df["level"] = df.level.where(~pr, df.target_pass)
    solved["level"] = solved.level.where(solved.target_pass.isna(), solved.target_pass)
    styles = [s for s in ORDER if s in set(raw["style"])]

    print("parse rate per style:\n", raw.groupby("style").parse_ok.mean().round(3).to_string())
    summary = (df.assign(style=df["style"].map(LABELS)).groupby(["style", "level"])
               .agg(n=("n_ok", "size"), agree=("agree", "mean"), pass_rate=("pass rate (%)", "mean"),
                    pass128=("pass@128 > 0 (%)", "mean"), trunc=("n_trunc", "mean"))
               .round(2))
    summary["n_generated"] = solved.assign(style=solved["style"].map(LABELS)).groupby(["style", "level"]).size()
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())

    variants = []
    for s in styles:
        r, so, e = raw[raw["style"] == s], solved[solved["style"] == s], df[df["style"] == s]
        ranks = e[["relative difficulty", "pass rate (%)"]].rank()
        row = {"style": s, "calls": len(r), "parse%": 100 * r.parse_ok.mean(), "problems": len(so),
               "labelled%": 100 * so.answer.notna().mean(), "agree": e.agree.mean(),
               "pass_rate": e["pass rate (%)"].mean(), "pass128>0%": e["pass@128 > 0 (%)"].mean(),
               "spearman": ranks.corr().iloc[0, 1] if len(e) > 2 else None}
        if s.startswith("pr_"):
            row["mae_pp"] = (e["pass rate (%)"] - 100 * e.target_pass).abs().mean()
        variants.append(row)
    variants = pd.DataFrame(variants).round(2)
    variants.to_csv(out / "variants.csv", index=False)
    print(variants.to_string(index=False))

    hue_order = [LABELS[s] for s in styles]
    plot = df.assign(style=df["style"].map(LABELS))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, y in zip(axes, ["pass rate (%)", "pass@128 > 0 (%)"]):
        sns.lineplot(plot, x="relative difficulty", y=y, hue="style", hue_order=hue_order,
                     marker="o", errorbar=("ci", 95), ax=ax)
        ax.set(ylim=(0, 100), xlabel="requested difficulty (original = 1.0, pass@128 = 0)")
    axes[1].get_legend().remove()
    fig.suptitle("Qwen3-4B on Qwen3.6-27B easier variants (128 samples, 95% CI)")
    fig.tight_layout()
    fig.savefig(out / "relative.png", dpi=150)

    scales = [(scale, [s for s in group if s in styles]) for scale, group in
              [("1–9", ["single", "all9"]), ("1–4", ["all4"])]]
    scales = [(scale, group) for scale, group in scales if group]
    if scales:
        fig, axes = plt.subplots(2, len(scales), figsize=(5.5 * len(scales), 7), sharey="row", squeeze=False)
        for col, (scale, group) in enumerate(scales):
            sub = plot[plot["style"].isin([LABELS[s] for s in group])]
            for row, y in enumerate(["pass rate (%)", "pass@128 > 0 (%)"]):
                sns.lineplot(sub, x="level", y=y, hue="style", hue_order=[LABELS[s] for s in group],
                             marker="o", errorbar=("ci", 95), ax=axes[row, col])
                axes[row, col].set(ylim=(0, 100), title=f"scale {scale} (original = {sub.orig_level.iloc[0]:g})"
                                   if row == 0 else "")
        fig.tight_layout()
        fig.savefig(out / "by_level.png", dpi=150)

    if pr.any():
        cal = plot[pr].assign(**{"target pass rate (%)": 100 * df.target_pass[pr]})
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        sns.lineplot(cal, x="target pass rate (%)", y="pass rate (%)", hue="style",
                     hue_order=[LABELS[s] for s in styles if s.startswith("pr_")],
                     marker="o", errorbar=("ci", 95), ax=ax)
        ax.plot([0, 100], [0, 100], ls="--", c="gray", lw=1, label="y = x")
        ax.set(xlim=(0, 100), ylim=(0, 100), ylabel="actual Qwen3-4B pass rate (%)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "calibration.png", dpi=150)
    print(f"[viz] wrote {out}/{{summary.csv,variants.csv,relative.png,by_level.png,calibration.png}}")


if __name__ == "__main__":
    main()
