"""Duplicate count and Vendi score of SGS synthetic sorting lists, per train-difficulty run and SGS iteration,
plus the original train and validation sets. Also plots histograms of the list values (run x iteration,
train set, val).

Usage:
    python -m analysis.synthetic_diversity
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

CONFIGS = {"L128": "128", "L8-128": "8, 128", "L8-16-128": "8, 16, 128",
           "L8-16-32-128": "8, 16, 32, 128", "all": "8, 16, 32, 64, 128"}
PREFIX = "sgs-onpolicy-grpo-prefilter"
ENCODER = "google/embeddinggemma-300m"


def run_dir(results_dir, config):
    """Output dir of the training run whose checkpoint was evaluated."""
    summary = results_dir / f"{PREFIX}-{config}" / "final" / "summary.jsonl"
    ckpt = Path(json.loads(summary.open().readline())["path"])  # <run>/ckpt/iter_X/solver/huggingface
    return ckpt.parents[3]


def format_list(values):
    return "[" + ", ".join(str(v).removesuffix(".0") for v in values) + "]"


def vendi(emb):
    """exp(entropy) of eigenvalues of K = X Xᵀ / n (cosine kernel), via the d x d dual."""
    lam = np.linalg.eigvalsh(emb.T @ emb / len(emb)).clip(min=0)
    lam = lam[lam > 0]
    return float(np.exp(-(lam * np.log(lam)).sum()))


def embed(lists, encoder):
    unique = list(dict.fromkeys(lists))
    return dict(zip(unique, encoder.encode([format_list(x) for x in unique], batch_size=64,
                                           normalize_embeddings=True)))


def summarize(config, rows, encoder):
    """One record per SGS iteration plus an "all" record."""
    lists = [tuple(r["synthetic"]) for r in rows]
    unique = list(dict.fromkeys(lists))
    emb = embed(lists, encoder)
    seen, records = set(), []
    for it in sorted({r["iter"] for r in rows}):
        batch = [x for x, r in zip(lists, rows) if r["iter"] == it]
        new = [x for x in batch if not (x in seen or seen.add(x))]
        records.append({"config": config, "iter": it, "n": len(batch), "new": len(new),
                        "duplicates": len(batch) - len(new),
                        "vendi": vendi(np.stack([emb[x] for x in batch]))})
    records.append({"config": config, "iter": "all", "n": len(lists), "new": len(unique),
                    "duplicates": len(lists) - len(unique),
                    "vendi": vendi(np.stack([emb[x] for x in lists]))})
    return records


def summarize_dataset(name, path, encoder):
    """One record (config="data") for an original train/val file."""
    lists = [tuple(json.loads(line)["list"]) for line in path.open()]  # json, not HF: big ints
    emb = embed(lists, encoder)
    return {"config": "data", "iter": name, "n": len(lists), "new": len(emb),
            "duplicates": len(lists) - len(emb), "vendi": vendi(np.stack([emb[x] for x in lists]))}


def plot(df, out_dir):
    data = df[df["config"] == "data"]
    df = df[df["iter"] != "all"]
    fig, axes = plt.subplots(1, len(CONFIGS) + 1, figsize=(3.2 * (len(CONFIGS) + 1), 3.6), sharey=True)
    twins = []
    for ax, (config, label) in zip(axes, CONFIGS.items()):
        d = df[df["config"] == config]
        x = d["iter"].astype(int)
        ax.bar(x, d["new"], color="C0", label="new")
        ax.bar(x, d["duplicates"], bottom=d["new"], color="tab:red", label="duplicate")
        ax.set_xticks(x)
        ax.set_xlabel("SGS iteration")
        ax.set_title(f"Train lengths\n{label}", fontsize=10)
        tw = ax.twinx()
        tw.plot(x, d["vendi"], color="black", marker="o", label="Vendi")
        tw.grid(False)
        twins.append(tw)
    ax = axes[-1]
    x = np.arange(len(data))
    ax.bar(x, data["new"], color="C0")
    ax.bar(x, data["duplicates"], bottom=data["new"], color="tab:red")
    ax.set_xticks(x, data["iter"], rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("Train lengths / val")
    ax.set_title("Original data", fontsize=10)
    tw = ax.twinx()
    tw.plot(x, data["vendi"], color="black", marker="o", linestyle="none")
    tw.grid(False)
    twins.append(tw)
    for tw in twins[1:]:
        tw.sharey(twins[0])
    for tw in twins[:-1]:
        tw.tick_params(labelright=False)
    twins[-1].set_ylabel("Vendi score")
    axes[0].set_ylabel("# lists")
    handles = [h for a in (axes[0], twins[0]) for h in a.get_legend_handles_labels()[0]]
    fig.legend(handles, [h.get_label() for h in handles], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.06), frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"synthetic_diversity.{ext}", dpi=300, bbox_inches="tight")


TITLES = {1: "Iter 1", 2: "Iter 2", 3: "Iter 3", 4: "Iter 4", "train": "Train set", "val": "Val"}


def plot_hist(values, out_dir, max_value=10000, width=100, cols=(1, 2, 3, 4, "train", "val"),
              name="number_hist"):
    """Grid of value histograms: rows = train configs, cols = SGS iters (and train set, val)."""
    lo = min(0, min(v.min() for v in values.values()) // width * width)
    bins = np.arange(lo, max_value + width, width)
    fig, axes = plt.subplots(len(CONFIGS), len(cols), figsize=(3 * len(cols), 2.2 * len(CONFIGS)),
                             sharex=True)
    for i, (config, label) in enumerate(CONFIGS.items()):
        for j, col in enumerate(cols):
            ax = axes[i, j]
            v = values.get("val" if col == "val" else (config, col))
            if v is None:
                ax.axis("off")
                continue
            keep = v[v <= max_value]
            ax.hist(keep, bins=bins, color="tab:red" if isinstance(col, int) else "C2", edgecolor="none")
            ax.grid(False)
            ax.tick_params(axis="y", labelsize=7)
            lines = [TITLES[col]] if i == 0 else []
            if len(keep) < len(v):
                lines.append(f"{len(v) - len(keep)} > {max_value:,} removed")
            ax.set_title("\n".join(lines), fontsize=9)
            if j == 0:
                ax.set_ylabel(f"Train lengths\n{label}", fontsize=9)
            if i == len(CONFIGS) - 1:
                ax.set_xlabel("value")
    fig.tight_layout(w_pad=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path,
                    default=Path("files/results/sgs/sorting_matched_qwen3-4b_150steps_seed0"))
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/analysis/synthetic_diversity"))
    ap.add_argument("--hist-only", action="store_true",
                    help="skip the embedding model / Vendi diversity plot; only draw value histograms")
    args = ap.parse_args()

    if not args.hist_only:
        from sentence_transformers import SentenceTransformer  # slow import; after arg parsing
        encoder = SentenceTransformer(ENCODER)

    def dataset_values(path):
        return np.array([x for line in Path(path).open() for x in json.loads(line)["list"]], dtype=float)

    records, data_records, values = [], [], {}
    for config, label in CONFIGS.items():
        run = run_dir(args.results_dir, config)
        rows = [json.loads(line) for line in (run / "synthetic.jsonl").open()]  # json, not HF: big ints
        if not args.hist_only:
            records += summarize(config, rows, encoder)
        for it in {r["iter"] for r in rows}:
            values[(config, it)] = np.array([x for r in rows if r["iter"] == it for x in r["synthetic"]], dtype=float)
        run_args = json.loads((run / "args.json").read_text())
        if not args.hist_only:
            data_records.append(summarize_dataset(label, Path(run_args["dataset"]), encoder))
        values[(config, "train")] = dataset_values(run_args["dataset"])
        print(f"{config}: {run.name}")
    values["val"] = dataset_values(run_args["val_dataset"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    if not args.hist_only:
        data_records.append(summarize_dataset("val", Path(run_args["val_dataset"]), encoder))
        records += data_records
        df = pd.DataFrame(records)
        print(df.to_string(index=False, float_format="%.3f"))
        df.to_csv(args.out_dir / "synthetic_diversity.csv", index=False)
        plot(df, args.out_dir)
    plot_hist(values, args.out_dir)
    plot_hist(values, args.out_dir, max_value=1000, width=10, cols=(1, 2, 3, 4), name="number_hist_zoom")


if __name__ == "__main__":
    main()
