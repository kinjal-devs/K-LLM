"""CPU-friendly pretraining entry point with early input validation."""

import argparse

import torch

from .config import ModelConfig
from .tokenizer import BPETokenizer
from .model import TransformerLM
from .data import read_text, split_text, batches
from .checkpoint import save_checkpoint


def train(args):
    if args.steps < 1 or args.batch_size < 1 or args.seq_len < 2:
        raise ValueError("--steps and --batch-size must be positive; --seq-len must be at least 2.")
    if args.dim < 2 or args.layers < 1 or args.heads < 1 or args.dim % args.heads:
        raise ValueError("--dim and --layers must be positive, and --dim must be divisible by --heads.")
    if args.lr <= 0 or args.log_every < 1:
        raise ValueError("--lr and --log-every must be positive.")

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"

    text = read_text(args.text)
    train_text, val_text = split_text(text)
    tokenizer = BPETokenizer.train(
        train_text,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)

    required = args.seq_len + 1
    if len(train_ids) < required:
        raise ValueError(
            f"Training split has {len(train_ids)} tokens; need at least {required}. "
            "Add more text or reduce --seq-len."
        )
    if len(val_ids) < required:
        raise ValueError(
            f"Validation split has {len(val_ids)} tokens; need at least {required}. "
            "Add more text or reduce --seq-len."
        )

    config = ModelConfig(
        tokenizer.vocab_size, args.dim, args.layers, args.heads, args.seq_len
    )
    model = TransformerLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for step in range(1, args.steps + 1):
        model.train()
        x, y = batches(train_ids, args.batch_size, args.seq_len, device)
        _, loss, _ = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vx, vy = batches(val_ids, 1, args.seq_len, device)
                _, val_loss, _ = model(vx, vy)
            print(
                f"step {step:4d} | train loss {loss.item():.3f} "
                f"| val loss {val_loss.item():.3f}"
            )

    save_checkpoint(model, tokenizer, args.out, args.steps)
    print(f"Saved random-init trained model to {args.out}")


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True)
    p.add_argument("--out", default="checkpoints/base")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
