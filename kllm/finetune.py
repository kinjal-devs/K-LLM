"""Validated supervised fine-tuning with assistant-only targets."""

import argparse
import json
import random

import torch

from .checkpoint import load_checkpoint, save_checkpoint

VALID_ROLES = {"system", "user", "assistant"}


def conversation_tokens(messages, tokenizer):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Each conversation must contain a non-empty messages list.")

    ids = [tokenizer.BOS]
    assistant_mask = [False]

    for index, message in enumerate(messages, 1):
        if not isinstance(message, dict):
            raise ValueError(f"Message {index} must be an object.")

        role = message.get("role")
        content = message.get("content")

        if role not in VALID_ROLES:
            raise ValueError(f"Invalid message role: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Every message must have non-empty string content.")

        prefix = tokenizer.encode(f"\n<{role}>\n")
        body = tokenizer.encode(content + "\n")
        ids.extend(prefix + body)
        assistant_mask.extend([False] * len(prefix) + [role == "assistant"] * len(body))

    if not any(message["role"] == "assistant" for message in messages):
        raise ValueError("Conversation has no assistant response.")

    # EOS is an assistant target only when the conversation ends with an assistant.
    if messages[-1]["role"] == "assistant":
        ids.append(tokenizer.EOS)
        assistant_mask.append(True)

    return ids, assistant_mask


def sft_loss(model, ids, mask):
    if len(ids) != len(mask) or len(ids) < 2:
        raise ValueError("Token IDs and target mask must have equal length >= 2.")

    device = next(model.parameters()).device
    x = torch.tensor(ids[:-1], dtype=torch.long, device=device)[None]
    targets = [
        token if keep else -100
        for token, keep in zip(ids[1:], mask[1:])
    ]
    y = torch.tensor(targets, dtype=torch.long, device=device)[None]

    if not (y != -100).any():
        raise ValueError("Conversation contains no assistant targets.")

    _, loss, _ = model(x, y)
    return loss


def load_dataset(path):
    rows = []
    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error
            if not isinstance(row, dict) or "messages" not in row:
                raise ValueError(f"Line {line_number} must be an object with a 'messages' field.")
            rows.append(row)

    if not rows:
        raise ValueError("Training file contains no conversations.")
    return rows


def run(args):
    if args.steps < 1 or args.lr <= 0:
        raise ValueError("--steps and --lr must be positive.")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    model, tokenizer, _ = load_checkpoint(args.model, device)
    rows = load_dataset(args.data)

    encoded_rows = []
    max_tokens = model.config.seq_len + 1
    for index, row in enumerate(rows, 1):
        ids, mask = conversation_tokens(row["messages"], tokenizer)
        if len(ids) > max_tokens:
            raise ValueError(
                f"Conversation {index} has {len(ids)} tokens; maximum is {max_tokens}. "
                "Shorten it or use a checkpoint with a larger context."
            )
        encoded_rows.append((ids, mask))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    for step in range(args.steps):
        ids, mask = random.choice(encoded_rows)
        loss = sft_loss(model, ids, mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == args.steps:
            print(f"step {step + 1} | loss {loss.item():.3f}")

    save_checkpoint(model, tokenizer, args.out, args.steps)
    print(f"Saved fine-tuned model to {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="checkpoints/chat")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--cpu", action="store_true")
    run(parser.parse_args())
