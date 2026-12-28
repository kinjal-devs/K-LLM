import argparse
import torch
from .config import ModelConfig
from .tokenizer import BPETokenizer
from .model import TransformerLM
from .data import read_text, split_text, batches, evaluation_batches, effective_seq_len
from .checkpoint import save_checkpoint


def encode_splits(tokenizer, train_text, val_text):
    """Include the same boundary tokens used by inference in both splits."""
    return (
        tokenizer.encode(train_text, add_bos=True, add_eos=True),
        tokenizer.encode(val_text, add_bos=True, add_eos=True),
    )


def validate_args(args):
    """Fail early on configurations that cannot train a valid model."""
    positive = {
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "dim": args.dim,
        "layers": args.layers,
        "heads": args.heads,
        "log_every": args.log_every,
    }
    invalid = [name for name, value in positive.items() if value < 1]
    if invalid:
        raise ValueError("These settings must be at least 1: " + ", ".join(invalid))
    if args.vocab_size < 259:
        raise ValueError("vocab_size must be at least 259 (3 special tokens + 256 byte tokens).")
    if args.dim % args.heads != 0:
        raise ValueError("dim must be divisible by heads.")
    if args.lr <= 0:
        raise ValueError("lr must be greater than 0.")


@torch.no_grad()
def evaluate(model, tokens, seq_len, device, batch_size=16):
    """Compute a deterministic token-weighted loss over validation windows."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y in evaluation_batches(tokens, batch_size, seq_len, device):
        _, loss, _ = model(x, y)
        count = y.numel()
        total_loss += loss.item() * count
        total_tokens += count
    if total_tokens == 0:
        raise ValueError("Validation split has no next-token targets.")
    return total_loss / total_tokens


def train(args):
    validate_args(args)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and not args.cpu:
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    text = read_text(args.text)
    if not text.strip():
        raise ValueError("Training text file is empty.")
    train_text, val_text = split_text(text)
    tokenizer = BPETokenizer.train(train_text, args.vocab_size)
    train_ids, val_ids = encode_splits(tokenizer, train_text, val_text)
    seq_len = effective_seq_len(train_ids, val_ids, args.seq_len)
    if seq_len != args.seq_len:
        print(f"Reducing context length from {args.seq_len} to {seq_len}: validation split is small.")
    config = ModelConfig(tokenizer.vocab_size, args.dim, args.layers, args.heads, seq_len)
    model = TransformerLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        model.train()
        x, y = batches(train_ids, args.batch_size, seq_len, device)
        _, loss, _ = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            val_loss = evaluate(model, val_ids, seq_len, device)
            print(f"step {step:4d} | train loss {loss.item():.3f} | val loss {val_loss:.3f}")
    save_checkpoint(model, tokenizer, args.out, args.steps)
    print(f"Saved random-init trained model to {args.out}")

def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True); p.add_argument("--out", default="checkpoints/base")
    p.add_argument("--steps", type=int, default=1000); p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=128); p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--dim", type=int, default=128); p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4); p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--log-every", type=int, default=50); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p

if __name__ == "__main__":
    train(parser().parse_args())
