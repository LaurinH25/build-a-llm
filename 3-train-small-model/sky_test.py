"""Load the trained tiny model and complete "The sky is" 100 times.

Run from this folder:   python sky_test.py
Saves:                  outputs/sky_completions.txt

If the sentence beginning contains tokens the model never saw in training,
the script stops, names the missing tokens and records that in the file.
"""

import argparse
import sys
from pathlib import Path

import tiktoken
import torch

from model import TinyGPT, generate

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(errors="replace")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=HERE / "outputs" / "model_checkpoint.pt")
    p.add_argument("--prompt", default="The sky is")
    p.add_argument("--n", type=int, default=100, help="number of completions")
    p.add_argument("--tokens", type=int, default=20, help="new tokens per completion")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=HERE / "outputs" / "sky_completions.txt")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    vocab = ckpt["vocab"]                               # internal ID -> original ID
    to_internal = {orig: i for i, orig in enumerate(vocab)}
    enc = tiktoken.get_encoding(ckpt["tokenizer"])

    model = TinyGPT(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    prompt_ids = enc.encode_ordinary(args.prompt)
    print(f"Sentence beginning: {args.prompt!r}")
    print(f"Model vocabulary: {len(vocab):,} tokens")
    print("Tokens of the beginning:")
    missing = []
    for t in prompt_ids:
        known = t in to_internal
        print(f"  {enc.decode([t])!r:>10}  id {t:>6}  {'in vocabulary' if known else 'MISSING'}")
        if not known:
            missing.append(enc.decode([t]))

    if missing:
        msg = (f"Cannot complete {args.prompt!r}: the token(s) {missing} never appeared in the "
               f"training corpus, so the model has no internal ID (no input/output slot) for them.")
        print("\n" + msg)
        args.out.write_text(f"Sentence beginning: {args.prompt!r}\nResult: FAILED\n{msg}\n", encoding="utf-8")
        print(f"Recorded this in {args.out}")
        sys.exit(1)

    start = torch.tensor([[to_internal[t] for t in prompt_ids]], dtype=torch.long)
    lines = []
    for i in range(args.n):
        gen = torch.Generator().manual_seed(args.seed + i)  # different seed per completion
        out = generate(model, start, args.tokens, args.temperature, gen)
        text = enc.decode([vocab[j] for j in out[0].tolist()])
        lines.append(f"{i + 1:3d}: {text}")
        print(lines[-1], flush=True)

    header = (f"Sentence beginning: {args.prompt!r} | completions: {args.n} | new tokens each: "
              f"{args.tokens} | temperature: {args.temperature} | seeds: {args.seed}..{args.seed + args.n - 1}\n\n")
    args.out.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {args.n} completions to {args.out}")


if __name__ == "__main__":
    main()
