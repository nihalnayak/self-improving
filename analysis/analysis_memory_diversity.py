"""Generate sorting conjectures for 20 distinct targets with up to 10 examples.

Each target's conjecture prompt lists the problems accepted so far (the first
MAX_CONTEXT of them) and asks for a new list. A response is retried up to
MAX_ATTEMPTS times if it fails to parse or repeats an accepted list. Every
attempt is written to the output file.

Usage:
    python -m analysis.analysis_memory_diversity --synthetic-jsonl /path/to/synthetic.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

from sgs.tasks import Sorting

N_SAMPLES = 20
MAX_CONTEXT = 10
MAX_ATTEMPTS = 5
MEMORY_PROMPT = (
    "\n\nThese are the lists that have been generated already:\n"
    "{history}\n"
    "Generate one new sorting problem whose input list is different from every list above."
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


def format_list(values):
    """`[3, 1, 2]`, printing whole floats without the trailing `.0`."""
    return "[" + ", ".join(str(v).removesuffix(".0") for v in values) + "]"


def build_prompt(tokenizer, target, examples, run_args):
    (message,) = Sorting.conj_messages(target, run_args["lo"], run_args["hi"])
    if examples:
        history = "\n".join(format_list(problem) for problem in examples)
        message["content"] += MEMORY_PROMPT.format(history=history)
    return tokenizer.apply_chat_template(
        [message], tokenize=False, add_generation_prompt=True,
        enable_thinking=run_args["thinking"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--synthetic-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()

    source = args.synthetic_jsonl.resolve()
    targets = load_targets(source, N_SAMPLES)
    if len(targets) < N_SAMPLES:
        parser.error(f"Need {N_SAMPLES} distinct iteration 1 targets in {source}; found {len(targets)}")
    run_args = json.loads(source.with_name("args.json").read_text())
    out_dir = args.out_dir or Path("files/results/analysis/memory_diversity") / f"{source.parent.name}-20-targets"
    out_path = out_dir / "synthetic.jsonl"
    if out_path.exists():
        parser.error(f"Output already exists: {out_path}")

    # Imported here so argument errors surface without loading vLLM.
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model = run_args["model"]
    tokenizer = AutoTokenizer.from_pretrained(model)
    llm = LLM(model=model, dtype="bfloat16", seed=run_args["seed"])
    sampling = SamplingParams(n=1, temperature=1.0, top_p=1.0, top_k=-1,
                              max_tokens=run_args["conj_response_length"])

    accepted = []
    out_dir.mkdir(parents=True, exist_ok=True)
    with out_path.open("x") as output:
        for target_index, target in enumerate(targets, 1):
            examples = accepted[:MAX_CONTEXT]
            prompt = build_prompt(tokenizer, target, examples, run_args)
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

            for attempt in range(1, MAX_ATTEMPTS + 1):
                (result,) = llm.generate([{"prompt_token_ids": prompt_ids}], sampling, use_tqdm=False)
                (completion,) = result.outputs
                _, problem = Sorting.conjecture(completion.text)
                if problem is None:
                    status = "parse_failed"
                elif problem in accepted:
                    status = "duplicate"
                else:
                    status = "accepted"

                row = {
                    "iter": 1,
                    "unsolved": target,
                    "synthetic": problem,
                    "target_index": target_index,
                    "attempt": attempt,
                    "context_count": len(examples),
                    "prompt": prompt,
                    "response": completion.text,
                    "finish_reason": completion.finish_reason,
                    "status": status,
                }
                output.write(json.dumps(row) + "\n")
                output.flush()

                if status == "accepted":
                    accepted.append(problem)
                    break
                print(f"Warning: target {target_index}, attempt {attempt}: {status}", file=sys.stderr)
            else:
                sys.exit(f"Target {target_index} failed after {MAX_ATTEMPTS} attempts. See {out_path}")

    print(f"Saved {len(accepted)} accepted samples and all attempts to {out_path}")


if __name__ == "__main__":
    main()
