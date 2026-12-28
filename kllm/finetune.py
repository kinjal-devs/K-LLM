"""Supervised fine-tuning with loss only on assistant reply tokens."""
import argparse, json
import torch
from .checkpoint import load_checkpoint, save_checkpoint

def conversation_tokens(messages, tokenizer):
    ids, assistant_mask = [tokenizer.BOS], [False]
    for message in messages:
        role, content = message["role"], message["content"]
        prefix = tokenizer.encode(f"\n<{role}>\n")
        body = tokenizer.encode(content + "\n")
        ids.extend(prefix + body)
        assistant_mask.extend([False] * len(prefix) + [role == "assistant"] * len(body))
    ids.append(tokenizer.EOS); assistant_mask.append(True)
    return ids, assistant_mask

def sft_loss(model, ids, mask):
    x = torch.tensor(ids[:-1], dtype=torch.long, device=next(model.parameters()).device)[None]
    y = torch.tensor([token if keep else -100 for token, keep in zip(ids[1:], mask[1:])],
                     dtype=torch.long, device=x.device)[None]
    if not (y != -100).any():
        raise ValueError("This conversation contains no assistant targets.")
    _, loss, _ = model(x, y)
    return loss

def run(args):
    model, tokenizer, _ = load_checkpoint(args.model, "cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if not rows:
        raise ValueError("Training file has no conversation rows.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    for step in range(args.steps):
        row = rows[step % len(rows)]
        ids, mask = conversation_tokens(row["messages"], tokenizer)
        ids, mask = ids[-model.config.seq_len-1:], mask[-model.config.seq_len-1:]
        loss = sft_loss(model, ids, mask)
        optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step == 0 or (step + 1) % 10 == 0:
            print(f"step {step+1} loss {loss.item():.3f}")
    save_checkpoint(model, tokenizer, args.out, args.steps)

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--model",required=True); p.add_argument("--data",required=True)
    p.add_argument("--out",default="checkpoints/chat"); p.add_argument("--steps",type=int,default=100)
    p.add_argument("--lr",type=float,default=1e-4); p.add_argument("--cpu",action="store_true")
    run(p.parse_args())
