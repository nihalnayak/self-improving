"""Generate 20 sorting conjectures with previously accepted lists in the prompt.

Usage:
    python -m analysis.analysis_memory_diversity --synthetic-jsonl /path/to/synthetic.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

from sgs.tasks import Sorting

N_SAMPLES = 20


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--synthetic-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()

    source = args.synthetic_jsonl.resolve()
    with source.open() as stream:
        first = next((row for row in map(json.loads, stream) if row["iter"] == 1), None)
    if first is None:
        parser.error(f"No iteration 1 samples in {source}")
    run_args = json.loads(source.with_name("args.json").read_text())
    target = first["unsolved"]
    base_message, = Sorting.conj_messages(target, run_args["lo"], run_args["hi"])
    out_dir = args.out_dir or Path("files/results/analysis/memory_diversity") / source.parent.name
    out_path = out_dir / "synthetic.jsonl"
    if out_path.exists():
        parser.error(f"Output already exists: {out_path}")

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
        for sample in range(1, N_SAMPLES + 1):
            message = base_message.copy()
            if accepted:
                history = "\n".join(
                    "[" + ", ".join(str(value).removesuffix(".0") for value in problem) + "]"
                    for problem in accepted
                )
                message["content"] += (
                    "\n\nThese are the lists that have been generated already:\n"
                    f"{history}\n"
                    "Generate one new sorting problem whose input list is different from every list above."
                )
            prompt = tokenizer.apply_chat_template(
                [message], tokenize=True, return_dict=False, add_generation_prompt=True,
                enable_thinking=run_args["thinking"],
            )
            result, = llm.generate([{"prompt_token_ids": prompt}], sampling, use_tqdm=False)
            _, problem = Sorting.conjecture(result.outputs[0].text)
            if problem is None:
                print(f"Warning: sample {sample} could not be parsed", file=sys.stderr)
                continue
            if problem in accepted:
                print(f"Warning: sample {sample} repeated an accepted list", file=sys.stderr)
                continue

            accepted.append(problem)
            output.write(json.dumps({"iter": first["iter"], "unsolved": target, "synthetic": problem}) + "\n")

    print(f"Saved {len(accepted)} of {N_SAMPLES} samples to {out_path}")


if __name__ == "__main__":
    main()
