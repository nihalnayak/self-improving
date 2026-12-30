"""Can Qwen3-4B write k-letter figlet tasks? SGS-style Conjecturer prompt with an exact letter count.

Seeds are 10-letter Reasoning Gym figlet_font tasks. For each seed and k = 1..9 the model first writes
a k-letter word (the ground truth), then draws it in the seed's font. Two variants: zero-shot, and icl
(--n-icl pyfiglet-rendered k-letter examples in the seed's font). The verifier renders the word with
pyfiglet exactly as RG renders the seed and checks the drawing against it (exact match after
whitespace normalisation, plus a difflib similarity).

Usage:
    python -m misc.figlet_easier --print-prompts
    python -m misc.figlet_easier
"""

import argparse
import csv
import difflib
import json
import random
import re
import string
from pathlib import Path

import pyfiglet
from reasoning_gym.cognition.figlet_fonts import FigletFontConfig, FigletFontDataset

from sgs.tasks import user_msg

HEAD = (
    "I am learning to read words written in figlet ASCII-art fonts. This is the task I ultimately want "
    "to solve. Here is one example figlet problem for reference (a {n}-letter word in the \"{font}\" font, "
    "letters separated by spaces):\n\n{seed_render}\n\n"
)
ICL = "Here are examples of {k}-letter words drawn in the same \"{font}\" font:\n\n{examples}\n\n"
TAIL = (
    "To make progress, I want to first practice on a simpler version: a shorter word in the same font. "
    "Learning to solve this simpler task will be a stepping stone toward solving the more challenging task.\n\n"
    "Generate one such simpler problem with exactly {k} letter(s). First choose the word: a new word rather "
    "than part of the reference word{not_examples}, containing exactly {k} letters A-Z. Then draw that word "
    "in the same figlet font as the reference, with letters separated by spaces.\n\n"
    "Return exactly the following two blocks, replacing the placeholders with your actual word and drawing:\n"
    "<word>\nWORD\n</word>\n<figlet>\nfiglet_drawing\n</figlet>\n"
    "Do not include reasoning, explanations, Markdown fences or text outside these two blocks."
)
_WORD_RE = re.compile(r"<word>(.*?)</word>", re.DOTALL | re.IGNORECASE)
_FIGLET_RE = re.compile(r"<figlet>\n?(.*?)</figlet>", re.DOTALL | re.IGNORECASE)


def render(word, font):
    """Exactly how RG's FigletFontDataset renders a word (space_letters=True)."""
    return pyfiglet.figlet_format(" ".join(word.upper()), font=font)


def norm(art):
    lines = [l.rstrip() for l in art.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def block(word, art):
    return f"<word>\n{word}\n</word>\n<figlet>\n{art.rstrip()}\n</figlet>"


def prompt(seed, k, examples, font):
    text = HEAD.format(n=len(seed["answer"]), font=font, seed_render=seed["render"].rstrip())
    if examples:
        text += ICL.format(k=k, font=font, examples="\n\n".join(block(w, render(w, font)) for w in examples))
    return text + TAIL.format(k=k, not_examples=" or one of the examples" if examples else "")


def verify(text, k, font, examples):
    words, arts = _WORD_RE.findall(text), _FIGLET_RE.findall(text)
    word = words[-1].strip().upper() if words else None
    word_ok = word is not None and re.fullmatch(rf"[A-Z]{{{k}}}", word) is not None
    copied = word_ok and word in examples
    if not (word_ok and arts):
        return {"word": word, "word_ok": word_ok, "copied": copied, "match": False, "similarity": 0.0}
    ref, art = norm(render(word, font)), norm(arts[-1])
    return {"word": word, "word_ok": word_ok, "copied": copied, "match": art == ref and not copied,
            "similarity": difflib.SequenceMatcher(None, art, ref, autojunk=False).ratio()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--n-seeds", type=int, default=50)
    ap.add_argument("--n-conj", type=int, default=4, help="samples per (seed, k, variant)")
    ap.add_argument("--n-icl", type=int, default=2, help="in-context k-letter examples (icl variant)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/figlet_easier/qwen3-4b"))
    ap.add_argument("--print-prompts", action="store_true")
    args = ap.parse_args()

    ds = FigletFontDataset(FigletFontConfig(min_word_len=10, max_word_len=10, seed=args.seed, size=args.n_seeds))
    seeds = []
    for i in range(args.n_seeds):
        e = ds[i]
        seeds.append({"answer": e["answer"], "font": e["metadata"]["font"],
                      "render": render(e["answer"], e["metadata"]["font"])})
    words = [w.upper() for w in FigletFontDataset(FigletFontConfig(min_word_len=2, max_word_len=9, size=1)).words]
    by_len = {k: sorted({w for w in words if len(w) == k}) for k in range(2, 10)}
    by_len[1] = list(string.ascii_uppercase)

    reqs = []  # (seed_idx, k, variant, examples)
    rng = random.Random(args.seed)
    for i, s in enumerate(seeds):
        for k in range(1, 10):
            reqs.append((i, k, "zero-shot", []))
            reqs.append((i, k, "icl", rng.sample([w for w in by_len[k] if w != s["answer"]], args.n_icl)))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    chat = lambda text: tok.apply_chat_template(user_msg(text), tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
    if args.print_prompts:
        for i, k, variant, ex in reqs:
            if i == 0 and k == 3:
                print(f"===== {variant} (seed {seeds[0]['answer']}, font {seeds[0]['font']}, k=3) =====\n"
                      f"{chat(prompt(seeds[0], k, ex, seeds[0]['font']))}")
        print(f"===== pyfiglet reference for CAT in {seeds[0]['font']} =====\n{render('CAT', seeds[0]['font'])}")
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=16384, seed=args.seed,
              gpu_memory_utilization=0.85, enable_prefix_caching=True)
    sp = SamplingParams(n=args.n_conj, temperature=1.0, top_p=1.0, max_tokens=args.max_tokens, seed=args.seed)
    outs = llm.generate([chat(prompt(seeds[i], k, ex, seeds[i]["font"])) for i, k, _, ex in reqs], sp)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for (i, k, variant, ex), req in zip(reqs, outs):
        for o in req.outputs:
            rows.append({"variant": variant, "k": k, "seed_idx": i, "seed_word": seeds[i]["answer"],
                         "font": seeds[i]["font"], "examples": ex, "text": o.text, "finish": o.finish_reason,
                         **verify(o.text, k, seeds[i]["font"], ex)})
    with open(args.out_dir / "conjectures.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)

    summary = []
    for variant in ("zero-shot", "icl"):
        for k in range(1, 10):
            rs = [r for r in rows if r["variant"] == variant and r["k"] == k]
            summary.append({"variant": variant, "k": k, "n": len(rs),
                            "word_ok_pct": round(100 * sum(r["word_ok"] for r in rs) / len(rs), 1),
                            "copied_pct": round(100 * sum(r["copied"] for r in rs) / len(rs), 1),
                            "match_pct": round(100 * sum(r["match"] for r in rs) / len(rs), 1),
                            "similarity": round(sum(r["similarity"] for r in rs) / len(rs), 3),
                            "truncated_pct": round(100 * sum(r["finish"] == "length" for r in rs) / len(rs), 1)})
    with open(args.out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"{'variant':<10}{'k':>3}{'n':>6}{'word_ok%':>10}{'copied%':>9}{'match%':>8}{'sim':>7}{'trunc%':>8}")
    for s in summary:
        print(f"{s['variant']:<10}{s['k']:>3}{s['n']:>6}{s['word_ok_pct']:>10}{s['copied_pct']:>9}"
              f"{s['match_pct']:>8}{s['similarity']:>7}{s['truncated_pct']:>8}")
    print(f"[saved] {args.out_dir}/conjectures.jsonl, summary.csv")


if __name__ == "__main__":
    main()
