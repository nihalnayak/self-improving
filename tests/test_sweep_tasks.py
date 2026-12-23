"""CPU checks for new-task selection, README submissions, evaluation and plotting.

    source env.sh && "$PYTHON" tests/test_sweep_tasks.py

No Slurm jobs or model inference are launched. Evaluation uses the actual function
with fake generation; plot fixtures contain real countdown/Sokoban problem dictionaries.
"""

import argparse
import ast
import json
import re
import shlex
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from _trace import REPO, run
from sgs import tasks
from visualize import sort_steps_match_150 as plots

SCRIPTS = ("grpo_steps.sbatch", "sgs_onpolicy_grpo_prefilter_steps.sbatch")
NEW_TASKS = ("countdown", "sokoban")
ALL_TASKS = ("preorder", "lcm_wo_coprime", *NEW_TASKS)


def selection(script, task):
    text = (REPO / "slurm_scripts/train" / script).read_text()
    start = text.index('case "${TASK_NAME}" in')
    case = text[start:text.index("esac", start) + len("esac")]
    result = subprocess.run(["bash", "-c", 'set -euo pipefail\nTASK_NAME=$1\n' + case +
                             '\nprintf "%s\\n" "${CONFIGS[@]}" "${FILES[@]}" "$VAL"',
                             "selector", task], capture_output=True, text=True)
    return result


def test_training_selectors():
    for task in ALL_TASKS:
        results = [selection(script, task) for script in SCRIPTS]
        assert all(result.returncode == 0 for result in results)
        assert results[0].stdout == results[1].stdout
        rows = results[0].stdout.splitlines()
        configs, files, val = rows[:5], rows[5:10], rows[10]
        assert len(rows) == 11 and tuple(configs) == plots.CONFIGS[task]
        assert (REPO / "data" / task / f"{val}.jsonl").is_file()
        for config, stem in zip(configs, files):
            path = REPO / "data" / task / f"{stem}.jsonl"
            assert path.is_file(), path
            if task in NEW_TASKS:
                problems = tasks.TASKS[task].load(path)
                assert len(problems) == 1000
                assert set(p["level"] for p in problems) == set(map(int, config[1:].split("-")))
        print(task, "training mappings PASS")
    for script in SCRIPTS:
        result = selection(script, "not_a_task")
        assert result.returncode != 0 and "unknown TASK_NAME" in result.stderr


def test_readme_submission_commands():
    readme = (REPO / "slurm_scripts/README.md").read_text()
    blocks = re.findall(r"```bash\n(.*?)```", readme, re.DOTALL)
    block, = [s for s in blocks if "G=$(sbatch" in s and 'EV="ALL,TASK_NAME=' in s]
    block = re.sub(r"^T=preorder[^\n]*", 'T="$2"', block, count=1, flags=re.MULTILINE)
    stub = ('set -euo pipefail\nCAPTURE="$1"\n'
            'sbatch() { printf "%s\\n" "$*" >> "$CAPTURE"; printf "12345\\n"; }\n')
    with tempfile.TemporaryDirectory() as directory:
        for task in ALL_TASKS:
            capture = Path(directory) / f"{task}.txt"
            result = subprocess.run(["bash", "-c", stub + block, "readme", str(capture), task],
                                    capture_output=True, text=True)
            assert result.returncode == 0, result.stderr
            calls = [shlex.split(line) for line in capture.read_text().splitlines()]
            assert len(calls) == 14  # two training arrays, eleven evals, one plot
            assert all(f"TASK_NAME={task}" in " ".join(call) for call in calls)
            evals = [call for call in calls if call[-1] == "slurm_scripts/eval/eval_steps.sbatch"]
            assert len(evals) == 11
            labels = {next(arg for arg in call if arg.startswith("--export=")).split("LABEL=")[1].split(",")[0]
                      for call in evals}
            assert labels == {"base"} | {f"{method}-{config}" for config in plots.CONFIGS[task]
                                       for method in ("grpo", "sgs-onpolicy-grpo-prefilter")}
            val = selection(SCRIPTS[0], task).stdout.splitlines()[-1]
            assert all(f"VAL_DATASET=data/{task}/{val}.jsonl" in " ".join(call) for call in evals)
        capture = Path(directory) / "unknown.txt"
        result = subprocess.run(["bash", "-c", stub + block, "readme", str(capture), "not_a_task"],
                                capture_output=True, text=True)
        assert result.returncode != 0 and not capture.exists()


def evaluation_definitions():
    # Avoid importing vLLM/GPU workers while exercising the actual eval function.
    path = REPO / "sgs/eval_sort.py"
    tree = ast.parse(path.read_text())
    names = {"DATASETS", "PARSE", "parse_args", "evaluate"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
             or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets)]
    scope = {**vars(tasks), "np": np, "argparse": argparse, "SamplingParams": SimpleNamespace,
             "__doc__": ast.get_docstring(tree)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for name in names})


def test_evaluation_and_plots():
    evaluation = evaluation_definitions()
    for task_name in NEW_TASKS:
        adapter = tasks.TASKS[task_name]
        args = evaluation.parse_args(["--task", task_name, "--checkpoints", "fake", "--n", "8"])
        train_path, val_path = [REPO / spec.split("=", 1)[1] for spec in args.datasets]
        assert train_path.is_file() and val_path.is_file()
        val = adapter.load(val_path)[:2]
        train = adapter.load(train_path)[:2]
        raw = json.loads(val_path.read_text().splitlines()[0])
        correct = "\\boxed{" + raw["solution"] + "}"
        wrong = "\\boxed{bad}"
        outputs = [[correct] + [wrong] * 7, [wrong] * 8]
        flags = [[True] + [False] * 7, [False] * 8]
        tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: messages[0]["content"])
        llm = SimpleNamespace(generate=lambda prompts, params:
                              [SimpleNamespace(outputs=[SimpleNamespace(text=text) for text in texts])
                               for texts in outputs])
        metrics, samples = evaluation.evaluate(llm, tokenizer, val, args)
        assert metrics["pass@8/all"] == 0.5
        assert [row["correct"] for row in samples] == flags
        assert [row["list"] for row in samples] == val
        assert samples[0]["parsed"][0] == raw["solution"]
        targets = {plots.key(p): (p, adapter.level(p)) for p in val}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            final = root / "final"
            final.mkdir()
            (final / "val_samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in samples))
            final_scores = plots.final_scores(final, targets)
            overall = {row["k"]: row["pass"] for row in final_scores if row["length"] == "all"}
            assert overall == {1: 1 / 16, 5: 5 / 16, 8: 0.5}
            periodic = {}
            for method in ("grpo", "sgs-onpolicy-grpo-prefilter"):
                run_dir = root / method
                data = run_dir / "eval_samples"
                data.mkdir(parents=True)
                for step in (0, 150):
                    sgs_rows = []
                    for split, problems in (("train", train), ("val", val)):
                        rows = []
                        for index, p in enumerate(problems):
                            outcomes = [True] if split == "train" else flags[index]
                            prompt = adapter.solver_messages(p)[0]["content"]
                            for outcome in outcomes:
                                rows.append({"input": "user\n" + prompt + "\nassistant\n", "acc": float(outcome)})
                                sgs_rows.append({"split": "eval" if split == "train" else "val",
                                                 "list": p, "correct": outcome})
                        if method == "grpo":
                            (data / split).mkdir(exist_ok=True)
                            (data / split / f"{step}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
                    if method != "grpo":
                        (data / f"step_{step:04d}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in sgs_rows))
                periodic[method] = list(plots.periodic_scores(run_dir, method, adapter, train, adapter, targets, steps=(0, 150)))
            assert periodic["grpo"] == periodic["sgs-onpolicy-grpo-prefilter"]
            configs = plots.CONFIGS[task_name]
            progress = pd.DataFrame([{"config": config, "method": method, **row}
                                     for config in configs for method, rows in periodic.items() for row in rows
                                     if row["split"] == "val" and row["length"] == "all"])
            final_frame = pd.DataFrame([{"config": config, "method": method, **row}
                                        for config in configs for method in periodic for row in final_scores] +
                                       [{"config": "all", "method": "base", **row} for row in final_scores])
            plots.plot(root, progress, final_frame, configs, None, task=task_name, k=1, progress=True)
            for k in (1, 5, 8):
                plots.plot(root, final_frame, final_frame, configs, None, task=task_name, k=k, progress=False)
            assert len(list(root.glob("validation_*.png"))) == 4
            assert len(list(root.glob("validation_*.pdf"))) == 4
        print(task_name, "evaluation, periodic scoring and plot rendering PASS")


if __name__ == "__main__":
    run(globals())
