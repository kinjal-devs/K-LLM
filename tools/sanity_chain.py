"""Run tokenizer, memorization, and training-telemetry diagnostics on a K-LLM checkpoint.

This utility never writes to the checkpoint. The overfit and telemetry runs use
in-memory model copies; only the requested CSV log is written.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import time
from pathlib import Path

import torch

from kllm.checkpoint import load_checkpoint
from kllm.data import batches, evaluation_batches, split_text


def encode_corpus(tokenizer, text: str) -> list[int]:
    """Match the training/inference boundary-token convention."""
    return tokenizer.encode(text, add_bos=True, add_eos=True)


def fixed_batch(token_ids: list[int], seq_len: int, batch_size: int = 1):
    """Build a deterministic next-token batch with safe divisibility."""
    if seq_len < 1 or batch_size < 1:
        raise ValueError("seq_len and batch_size must be positive")
    window = seq_len + 1
    usable = (len(token_ids) // (batch_size * window)) * batch_size * window
    if usable < batch_size * window:
        raise ValueError("Not enough tokens for one complete diagnostic batch")
    data = torch.tensor(token_ids[:usable], dtype=torch.long)
    grouped = data.view(-1, batch_size, window)[0]
    return grouped[:, :-1], grouped[:, 1:]


@torch.no_grad()
def mean_loss(model, token_ids: list[int], seq_len: int, device) -> float:
    model.eval()
    weighted_loss = 0.0
    token_count = 0
    for x, y in evaluation_batches(token_ids, 1, seq_len, device):
        _, loss, _ = model(x, y)
        count = int((y != -100).sum().item())
        weighted_loss += float(loss.item()) * count
        token_count += count
    if token_count == 0:
        raise ValueError("Validation split has no next-token targets")
    return weighted_loss / token_count


def tokenizer_check(tokenizer, prompt: str) -> dict:
    ids = tokenizer.encode(prompt)
    decoded = tokenizer.decode(ids)
    return {
        "passed": decoded == prompt,
        "token_count": len(ids),
        "round_trip": decoded == prompt,
        "trailing_space_preserved": not prompt.endswith(" ") or decoded.endswith(" "),
    }


def overfit_check(model, tokenizer, train_ids: list[int], steps: int, lr: float) -> dict:
    """Try to memorize one fixed next-token batch without changing the checkpoint."""
    device = next(model.parameters()).device
    seq_len = model.config.seq_len
    x, y = fixed_batch(train_ids, seq_len, 1)
    x, y = x.to(device), y.to(device)
    probe = copy.deepcopy(model).to(device)
    probe.train()
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=0.0)
    with torch.no_grad():
        _, initial_loss, _ = probe(x, y)
    initial = float(initial_loss.item())
    final = initial
    exact = False
    used_steps = 0
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = probe(x, y)
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        optimizer.step()
        final = float(loss.item())
        used_steps = step
        probe.eval()
        with torch.no_grad():
            logits, _, _ = probe(x)
            exact = bool(torch.equal(logits.argmax(dim=-1), y))
        if exact:
            break
        probe.train()
    return {
        "passed": exact and math.isfinite(final) and final < initial,
        "initial_loss": initial,
        "final_loss": final,
        "steps": used_steps,
        "exact_next_token_match": exact,
    }


def telemetry(model, train_ids: list[int], val_ids: list[int], steps: int,
              log_every: int, lr: float, csv_path: Path) -> dict:
    device = next(model.parameters()).device
    probe = copy.deepcopy(model).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr)
    rows = []
    start = time.perf_counter()
    first_loss = None
    last_loss = None
    finite_gradients = True

    for step in range(1, steps + 1):
        probe.train()
        x, y = batches(train_ids, 1, probe.config.seq_len, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = probe(x, y)
        value = float(loss.detach().item())
        if not math.isfinite(value):
            finite_gradients = False
            break
        if first_loss is None:
            first_loss = value
        last_loss = value
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        grad_value = float(grad_norm.detach().item())
        if not math.isfinite(grad_value):
            finite_gradients = False
            break
        optimizer.step()

        if step == 1 or step % log_every == 0 or step == steps:
            val_loss = mean_loss(probe, val_ids, probe.config.seq_len, device)
            rows.append({
                "step": step,
                "elapsed_seconds": round(time.perf_counter() - start, 4),
                "learning_rate": lr,
                "train_loss": value,
                "validation_loss": val_loss,
                "gradient_norm_pre_clip": grad_value,
            })

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["step", "elapsed_seconds", "learning_rate", "train_loss",
              "validation_loss", "gradient_norm_pre_clip"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    validation_finite = bool(rows) and all(
        math.isfinite(row["validation_loss"]) for row in rows
    )
    passed = (
        first_loss is not None and last_loss is not None
        and math.isfinite(last_loss) and finite_gradients and validation_finite
        and last_loss < first_loss
    )
    return {
        "passed": passed,
        "steps_completed": rows[-1]["step"] if rows else 0,
        "first_train_loss": first_loss,
        "last_train_loss": last_loss,
        "validation_finite": validation_finite,
        "gradients_finite": finite_gradients,
        "csv": str(csv_path),
    }


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--text", default="data/learning_corpus.txt")
    p.add_argument("--prompt", default="A language model learns")
    p.add_argument("--overfit-steps", type=int, default=300)
    p.add_argument("--telemetry-steps", type=int, default=300)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--log-csv", default="logs/sanity-chain.csv")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.overfit_steps < 1 or args.telemetry_steps < 1 or args.log_every < 1:
        raise ValueError("step counts and log interval must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("learning rate must be finite and positive")

    text = Path(args.text).read_text(encoding="utf-8")
    train_text, val_text = split_text(text)
    model, tokenizer, checkpoint_step = load_checkpoint(args.checkpoint)
    train_ids = encode_corpus(tokenizer, train_text)
    val_ids = encode_corpus(tokenizer, val_text)
    if min(len(train_ids), len(val_ids)) < model.config.seq_len + 2:
        raise ValueError(
            "Both corpus splits must contain at least seq_len + 2 tokens "
            f"({model.config.seq_len + 2} required)."
        )

    link1 = tokenizer_check(tokenizer, args.prompt)
    link2 = overfit_check(model, tokenizer, train_ids, args.overfit_steps, args.lr)
    link3 = telemetry(
        model, train_ids, val_ids, args.telemetry_steps, args.log_every,
        args.lr, Path(args.log_csv),
    )
    print(f"Checkpoint step: {checkpoint_step}")
    for name, result in (("LINK 1 — TOKENIZER", link1),
                         ("LINK 2 — ONE-BATCH OVERFIT", link2),
                         ("LINK 3 — TELEMETRY", link3)):
        print(f"\n{name}: {'PASS' if result['passed'] else 'FAIL'}")
        for key, value in result.items():
            if key != "passed":
                print(f"  {key}: {value}")
    print("\nCheckpoint files were not modified.")
    return 0 if all(r["passed"] for r in (link1, link2, link3)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
