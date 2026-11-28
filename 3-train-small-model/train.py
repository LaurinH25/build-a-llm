"""Train a tiny next-token predictor on fineweb_corpus.txt (CPU, ~60 seconds).

Run from this folder:   python train.py
Options:                python train.py --help
"""

import argparse
import codecs
import csv
import json
import math
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to file, no window needed
import matplotlib.pyplot as plt
import tiktoken
import torch

from model import TinyGPT, generate

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_CORPUS = REPO / "1-training-data" / "fineweb_corpus.txt"
TOKEN_CANDIDATES = [
    REPO / "2-text-representation" / "fineweb_tokens.txt",
    REPO / "1-training-data" / "fineweb_tokens.txt",
    HERE / "fineweb_tokens.txt",
]

# Print non-ASCII characters (€, —, ...) safely on any Windows console.
sys.stdout.reconfigure(errors="replace")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    p.add_argument("--tokens", type=Path, default=None, help="token ID file from Tiktokenizer")
    p.add_argument("--seconds", type=float, default=60.0, help="training time budget")
    p.add_argument("--prompt", default="The company is", help="sentence beginning used for every sample")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-every", type=int, default=20, help="generate a sample every N updates")
    p.add_argument("--sample-tokens", type=int, default=30, help="tokens to generate per sample")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--out", type=Path, default=HERE / "outputs")
    return p.parse_args()


# --------------------------------------------------------------------------- data

def find_token_file(explicit):
    if explicit is not None:
        return explicit if explicit.exists() else None
    for path in TOKEN_CANDIDATES:
        if path.exists():
            return path
    return None


def load_and_validate_tokens(enc, corpus, token_path, out_dir):
    """Return the corpus token IDs, checking them against the token file."""
    expected = enc.encode_ordinary(corpus)
    print(f"Corpus: {len(corpus):,} characters -> {len(expected):,} tokens (o200k_base)")

    if token_path is None:
        print("Token file: not found -> regenerating token IDs from the corpus.")
        return save_regenerated(expected, out_dir)

    from_file = [int(x) for x in re.findall(r"\d+", token_path.read_text(encoding="utf-8-sig"))]
    print(f"Token file: {token_path} ({len(from_file):,} IDs)")

    if from_file == expected:
        print("Validation: OK - token IDs match the corpus exactly.")
        return expected

    # Tiktokenizer may wrap the text in chat-format special tokens. Accept the
    # file if the corpus tokens appear inside it as one unbroken block.
    n = len(expected)
    for start in range(0, max(0, len(from_file) - n) + 1):
        if from_file[start:start + n] == expected:
            extra = len(from_file) - n
            print(f"Validation: OK - corpus tokens found inside the file "
                  f"({extra} extra token(s) around them, e.g. chat-format markers, ignored).")
            return expected

    if not from_file:
        print("Validation: the token file is empty -> regenerating from the corpus.")
    else:
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(from_file, expected)) if a != b),
            min(len(from_file), len(expected)),
        )
        print(f"Validation: MISMATCH at token position {first_diff} "
              f"(file has {len(from_file):,} IDs, corpus needs {len(expected):,}) "
              f"-> regenerating from the corpus.")
    return save_regenerated(expected, out_dir)


def save_regenerated(tokens, out_dir):
    path = out_dir / "fineweb_tokens_regenerated.txt"
    path.write_text(", ".join(map(str, tokens)), encoding="utf-8")
    print(f"Saved regenerated token IDs to {path} (your original file was not changed).")
    return tokens


# --------------------------------------------------------------------------- main

def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    enc = tiktoken.get_encoding("o200k_base")  # GPT-4o's tokenizer
    corpus = args.corpus.read_text(encoding="utf-8-sig")
    tokens = load_and_validate_tokens(enc, corpus, find_token_file(args.tokens), args.out)

    # Compact vocabulary: o200k_base has ~200,000 tokens, but our corpus only
    # uses a few thousand. Map each used ID to 0..V-1 so the model stays tiny.
    vocab = sorted(set(tokens))                       # internal ID -> original ID
    to_internal = {orig: i for i, orig in enumerate(vocab)}
    data = torch.tensor([to_internal[t] for t in tokens], dtype=torch.long)
    V = len(vocab)
    print(f"Compact vocabulary: {V:,} distinct tokens (of {enc.n_vocab:,} in o200k_base)")

    # Sentence beginning: try as typed, then with a leading space (" The" and
    # "The" are different tokens; mid-sentence words usually carry the space).
    prompt_text, prompt_ids = None, None
    for candidate in (args.prompt, " " + args.prompt):
        ids = enc.encode_ordinary(candidate)
        if all(t in to_internal for t in ids):
            prompt_text, prompt_ids = candidate, ids
            break
    if prompt_ids is None:
        missing = [enc.decode([t]) for t in enc.encode_ordinary(args.prompt) if t not in to_internal]
        sys.exit(f"Prompt {args.prompt!r} uses tokens not in the training vocabulary: {missing}. "
                 f"Choose words that appear in the corpus, e.g. --prompt \"The company is\".")
    prompt_internal = torch.tensor([[to_internal[t] for t in prompt_ids]], dtype=torch.long)

    model = TinyGPT(vocab_size=V)
    ctx = model.context_len
    if len(data) <= ctx + 1:
        sys.exit("Corpus is too short for the context length.")
    print(f"Model: {model.num_parameters():,} parameters, config {model.config}")
    print(f"Loss if the model guessed uniformly at random: ln({V}) = {math.log(V):.3f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    batch_size = 16
    batch_gen = torch.Generator().manual_seed(args.seed)

    def get_batch():
        starts = torch.randint(0, len(data) - ctx - 1, (batch_size,), generator=batch_gen)
        x = torch.stack([data[s:s + ctx] for s in starts])
        y = torch.stack([data[s + 1:s + ctx + 1] for s in starts])  # shifted by one
        return x, y

    samples = []

    def sample(step, label):
        """Generate from the same beginning with the same seed, streaming tokens."""
        gen = torch.Generator().manual_seed(args.seed)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pieces = []

        def on_token(internal_id):
            piece = decoder.decode(enc.decode_single_token_bytes(vocab[internal_id]))
            pieces.append(piece)
            print(piece, end="", flush=True)

        print(f"\n--- sample @ step {step} ({label}) ---")
        print(prompt_text, end="", flush=True)
        generate(model, prompt_internal, args.sample_tokens, args.temperature, gen, on_token)
        tail = decoder.decode(b"", final=True)
        pieces.append(tail)
        print(tail + "\n", flush=True)
        samples.append((step, label, prompt_text + "".join(pieces)))

    # ---- before training
    sample(0, "before training - random weights")

    # ---- training loop
    print("\n  step |   loss | elapsed (training) | tokens/second")
    log_rows = []
    step, tokens_seen, train_time = 0, 0, 0.0
    model.train()
    while train_time < args.seconds:
        t0 = time.perf_counter()
        x, y = get_batch()
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        train_time += time.perf_counter() - t0  # sampling time is not counted

        step += 1
        tokens_seen += x.numel()
        tps = tokens_seen / train_time
        log_rows.append((step, loss.item(), train_time, tps))
        print(f"{step:6d} | {loss.item():6.3f} | {train_time:17.1f}s | {tps:13,.0f}", flush=True)

        if step % args.sample_every == 0:
            sample(step, "during training")

    # ---- after training
    sample(step, "end of training")

    # ---- save everything
    with open(args.out / "training_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "loss", "elapsed_training_seconds", "tokens_per_second"])
        w.writerows((s, f"{l:.5f}", f"{t:.3f}", f"{r:.1f}") for s, l, t, r in log_rows)

    plt.figure(figsize=(8, 4.5))
    plt.plot([r[0] for r in log_rows], [r[1] for r in log_rows], linewidth=1)
    plt.axhline(math.log(V), linestyle="--", color="grey", label=f"random guessing (ln {V})")
    plt.xlabel("training step")
    plt.ylabel("loss (cross-entropy)")
    plt.title("Tiny transformer on fineweb_corpus.txt")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out / "loss_plot.png", dpi=150)

    with open(args.out / "generated_samples.txt", "w", encoding="utf-8") as f:
        f.write(f"Sentence beginning: {prompt_text!r} | seed: {args.seed} | "
                f"temperature: {args.temperature} | tokens per sample: {args.sample_tokens}\n\n")
        for s, label, text in samples:
            f.write(f"=== step {s} ({label}) ===\n{text}\n\n")

    torch.save(
        {
            "model_state": model.state_dict(),
            "config": model.config,
            "vocab": vocab,  # internal ID i -> original o200k_base ID vocab[i]
            "tokenizer": "o200k_base",
            "prompt": prompt_text,
            "seed": args.seed,
            "steps": step,
        },
        args.out / "model_checkpoint.pt",
    )
    (args.out / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")

    first, last = log_rows[0][1], log_rows[-1][1]
    print(f"Done: {step} updates in {train_time:.1f}s of training. Loss {first:.3f} -> {last:.3f}")
    print(f"Saved to {args.out}: training_log.csv, loss_plot.png, generated_samples.txt, "
          f"model_checkpoint.pt, vocab.json")


if __name__ == "__main__":
    main()
