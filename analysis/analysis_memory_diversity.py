"""Generate sorting conjectures with a memory buffer of recent lists, for several buffer sizes.

For each buffer size k, N_TARGETS distinct targets are conjectured in turn. The
prompt lists the k most recently accepted lists (k = 0 is the baseline: the
plain conjecture prompt). The first parseable list is accepted, even if it
repeats an earlier one; only parse failures are retried, up to MAX_ATTEMPTS
times. Every attempt is written to <out-dir>/buffer_<k>/synthetic.jsonl, and
existing buffer files are reused. The diversity of the accepted lists per buffer
size is then written to summary.csv and plotted.

Usage:
    python -m analysis.analysis_memory_diversity --synthetic-jsonl /path/to/synthetic.jsonl \
        --buffer-sizes 0 10 25 50
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from sgs.tasks import Sorting  # noqa: E402

N_TARGETS = 100
MAX_ATTEMPTS = 5
MEMORY_PROMPT = (
    "\n\nThese are the lists that have been generated already:\n"
    "{history}\n"
    "Generate one new sorting problem whose input list is different from every list above."
)
MEMORY_PAIR_PROMPT = (
    "\n\nThese are the problems that have been generated already, "
    "each with the original problem it was derived from:\n"
    "{history}\n"
    "Generate one new sorting problem whose input list is different from every generated list above."
)


def load_targets(path, n):
    """First `n` distinct iteration-1 `unsolved` lists in `path`."""
    targets = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["iter"] != 1:
                continue
            targets.setdefault(tuple(row["unsolved"]), row["unsolved"])
            if len(targets) == n:
                break
    return list(targets.values())


def build_prompt(tokenizer, target, examples, run_args, with_original):
    """`examples` are synthetic lists, or (target, synthetic) pairs if `with_original`."""
    (message,) = Sorting.conj_messages(target, run_args["lo"], run_args["hi"])
    if examples:
        if with_original:
            history = "\n".join(f"Original: {t}\nGenerated: {p}" for t, p in examples)
            message["content"] += MEMORY_PAIR_PROMPT.format(history=history)
        else:
            history = "\n".join(str(problem) for problem in examples)
            message["content"] += MEMORY_PROMPT.format(history=history)
    return tokenizer.apply_chat_template(
        [message], tokenize=False, add_generation_prompt=True,
        enable_thinking=run_args["thinking"],
    )


def generate(llm, sampling, tokenizer, targets, k, run_args, out_path, with_original):
    """One accepted list per target; the prompt shows the k most recent accepted lists
    (each paired with its original target if `with_original`)."""
    accepted, accepted_targets = [], []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x") as output:
        for target_index, target in enumerate(targets, 1):
            examples = accepted[-k:] if k else []  # accepted[-0:] would be the whole list
            if with_original:
                examples = list(zip(accepted_targets[-k:], examples)) if k else []
            prompt = build_prompt(tokenizer, target, examples, run_args, with_original)
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            for attempt in range(1, MAX_ATTEMPTS + 1):
                (result,) = llm.generate([{"prompt_token_ids": prompt_ids}], sampling, use_tqdm=False)
                (completion,) = result.outputs
                _, problem = Sorting.conjecture(completion.text)
                row = {
                    "iter": 1,
                    "buffer": k,
                    "with_original": with_original,
                    "unsolved": target,
                    "synthetic": problem,
                    "target_index": target_index,
                    "attempt": attempt,
                    "context_count": len(examples),
                    "prompt": prompt,
                    "response": completion.text,
                    "finish_reason": completion.finish_reason,
                    "status": "parse_failed" if problem is None else "accepted",
                    "duplicate": problem is not None and problem in accepted,
                }
                output.write(json.dumps(row) + "\n")
                output.flush()
                if problem is not None:
                    accepted.append(problem)
                    accepted_targets.append(target)
                    break
            else:
                print(f"Warning: buffer {k}, target {target_index}: no parse after {MAX_ATTEMPTS} attempts",
                      file=sys.stderr)
    print(f"buffer {k}: saved {len(accepted)} accepted samples and all attempts to {out_path}")


def summarize(out_dir, buffer_sizes):
    """summary.csv + plot: diversity of the accepted lists per buffer size."""
    records, lengths = [], []
    for k in buffer_sizes:
        rows = [json.loads(line) for line in (out_dir / f"buffer_{k}" / "synthetic.jsonl").open()]
        ok = [r for r in rows if r["status"] == "accepted"]
        lists = [r["synthetic"] for r in ok]
        lens = np.array([len(x) for x in lists])
        nums = [v for x in lists for v in x]
        records.append({
            "buffer": k,
            "lists": len(lists),
            "parse_failed": sum(r["status"] == "parse_failed" for r in rows),
            "unique_lists/lists": len({tuple(x) for x in lists}) / len(lists),
            "unique_lengths/lists": len(set(lens.tolist())) / len(lists),
            "mean(length/target_length)": np.mean([len(r["synthetic"]) / len(r["unsolved"]) for r in ok]),
            "length_mean": lens.mean(),
            "length_median": np.median(lens),
            "length_min": lens.min(),
            "length_max": lens.max(),
            "unique_numbers/numbers": len(set(nums)) / len(nums),
        })
        lengths += [{"buffer": k, "length": n} for n in lens]
    df = pd.DataFrame(records)
    print(df.to_string(index=False, float_format="%.3f"))
    df.to_csv(out_dir / "summary.csv", index=False)

    ratios = ["unique_lists/lists", "unique_lengths/lists", "mean(length/target_length)", "unique_numbers/numbers"]
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, len(ratios) + 1, figsize=(3.2 * (len(ratios) + 1), 3.2))
    for ax, col in zip(axes, ratios):
        sns.barplot(df, x="buffer", y=col, ax=ax, color="C0")
        ax.set_title(col, fontsize=10)
        ax.set_ylabel("")
        ax.set_xlabel("buffer size")
    sns.boxplot(pd.DataFrame(lengths), x="buffer", y="length", ax=axes[-1], color="C2")
    axes[-1].set_yscale("log")
    axes[-1].set_title("list length", fontsize=10)
    axes[-1].set_xlabel("buffer size")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"memory_diversity.{ext}", dpi=300, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--synthetic-jsonl", type=Path, required=True)
    parser.add_argument("--buffer-sizes", type=int, nargs="+", default=[0, 10, 25, 50])
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--with-original", action="store_true",
                        help="Show each buffered list with the original target it was generated from")
    args = parser.parse_args()

    source = args.synthetic_jsonl.resolve()
    targets = load_targets(source, N_TARGETS)
    if len(targets) < N_TARGETS:
        parser.error(f"Need {N_TARGETS} distinct iteration 1 targets in {source}; found {len(targets)}")
    run_args = json.loads(source.with_name("args.json").read_text())
    suffix = "-with-original" if args.with_original else ""
    out_dir = args.out_dir or (Path("files/results/analysis/memory_diversity")
                               / f"{source.parent.name}-{N_TARGETS}-targets{suffix}")
    todo = [k for k in args.buffer_sizes if not (out_dir / f"buffer_{k}" / "synthetic.jsonl").exists()]

    if todo:  # existing buffer files are reused, so a rerun only redoes the summary
        # Imported here so argument errors surface without loading vLLM.
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        model = run_args["model"]
        tokenizer = AutoTokenizer.from_pretrained(model)
        llm = LLM(model=model, dtype="bfloat16", seed=run_args["seed"])
        sampling = SamplingParams(n=1, temperature=1.0, top_p=1.0, top_k=-1,
                                  max_tokens=run_args["conj_response_length"])
        for k in todo:
            generate(llm, sampling, tokenizer, targets, k, run_args, out_dir / f"buffer_{k}" / "synthetic.jsonl",
                     args.with_original)
    summarize(out_dir, args.buffer_sizes)


if __name__ == "__main__":
    main()
