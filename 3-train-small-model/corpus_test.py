"""Pick a short sentence from fineweb_corpus.txt and complete its beginning 100 times.

Run from this folder:   python corpus_test.py
Saves:                  outputs/corpus_completions.txt

Selection rules (deterministic, so every run picks the same sentence):
  1. Split the corpus into sentences and keep short, clean ones
     (4-15 words, starts with a capital letter, no table characters like "|").
  2. Prefer sentences with a common opening word ("The", "It", "This", ...),
     then shorter sentences, then the earliest in the corpus.
  3. Use the first few words as the beginning and check that ALL of its tokens
     exist in the trained model's saved vocabulary; otherwise try the next sentence.
"""

import argparse
import re
import sys
from pathlib import Path

import tiktoken
import torch

from model import TinyGPT, generate

HERE = Path(__file__).resolve().parent
DEFAULT_CORPUS = HERE.parent / "1-training-data" / "fineweb_corpus.txt"
COMMON_OPENINGS = ["The", "It", "This", "A", "In", "We", "I", "If", "People", "There"]
sys.stdout.reconfigure(errors="replace")


def candidate_sentences(corpus):
    sentences = re.split(r"(?<=[.!?])\s+", corpus)
    out = []
    for pos, s in enumerate(sentences):
        s = s.strip()
        words = s.split()
        if not (4 <= len(words) <= 15):
            continue
        if not s[0].isupper() or "|" in s:
            continue
        if sum(w.strip(".,!?;:'\"()").isalpha() for w in words) < 0.8 * len(words):
            continue  # skip sentences that are mostly numbers/codes
        first = words[0].strip(".,!?;:'\"()")
        rank = COMMON_OPENINGS.index(first) if first in COMMON_OPENINGS else len(COMMON_OPENINGS)
        out.append((rank, len(words), pos, s))
    out.sort()
    return [s for _, _, _, s in out]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    p.add_argument("--checkpoint", type=Path, default=HERE / "outputs" / "model_checkpoint.pt")
    p.add_argument("--words", type=int, default=3, help="words of the sentence used as the beginning")
    p.add_argument("--n", type=int, default=100, help="number of completions")
    p.add_argument("--tokens", type=int, default=20, help="new tokens per completion")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=HERE / "outputs" / "corpus_completions.txt")
    args = p.parse_args()

    corpus = args.corpus.read_text(encoding="utf-8-sig")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    vocab = ckpt["vocab"]                               # internal ID -> original ID
    to_internal = {orig: i for i, orig in enumerate(vocab)}
    enc = tiktoken.get_encoding(ckpt["tokenizer"])

    model = TinyGPT(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    chosen = beginning = prompt_ids = None
    skipped = []
    for sentence in candidate_sentences(corpus):
        assert sentence in corpus  # the sentence appears exactly in the corpus
        begin = " ".join(sentence.split()[: args.words])
        ids = enc.encode_ordinary(begin)
        missing = [enc.decode([t]) for t in ids if t not in to_internal]
        if missing:
            skipped.append((sentence, begin, missing))
            continue
        chosen, beginning, prompt_ids = sentence, begin, ids
        break

    for sentence, begin, missing in skipped:
        print(f"Skipped {begin!r} (from {sentence!r}): tokens not in vocabulary {missing}")
    if chosen is None:
        sys.exit("No suitable sentence found whose beginning uses only known tokens.")

    print(f"Chosen sentence:    {chosen!r}")
    print(f"Sentence beginning: {beginning!r}")
    print("Tokens of the beginning (all in vocabulary):")
    for t in prompt_ids:
        print(f"  {enc.decode([t])!r:>12}  id {t:>6}  internal {to_internal[t]:>5}")
    print()

    start = torch.tensor([[to_internal[t] for t in prompt_ids]], dtype=torch.long)
    lines = []
    for i in range(args.n):
        gen = torch.Generator().manual_seed(args.seed + i)  # different seed per completion
        out = generate(model, start, args.tokens, args.temperature, gen)
        text = enc.decode([vocab[j] for j in out[0].tolist()])
        lines.append(f"{i + 1:3d}: {text}")
        print(lines[-1], flush=True)

    header = (
        f"Chosen sentence: {chosen}\n"
        f"Sentence beginning: {beginning}\n"
        f"Completions: {args.n} | new tokens each: {args.tokens} | temperature: {args.temperature} | "
        f"seeds: {args.seed}..{args.seed + args.n - 1}\n\n"
    )
    args.out.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {args.n} completions to {args.out}")


if __name__ == "__main__":
    main()
