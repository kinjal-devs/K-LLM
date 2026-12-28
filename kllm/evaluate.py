import argparse, math
import torch
from .checkpoint import load_checkpoint
from .data import read_text

@torch.no_grad()
def evaluate(model, tokenizer, text, seq_len=None):
    seq_len = seq_len or model.config.seq_len
    ids = tokenizer.encode(text)
    if len(ids) < 2:
        raise ValueError("Evaluation text must contain at least two tokens.")
    device = next(model.parameters()).device
    losses = []
    for start in range(0, len(ids)-1, seq_len):
        part = ids[start:start+seq_len+1]
        if len(part) < 2: continue
        x=torch.tensor(part[:-1],device=device)[None]; y=torch.tensor(part[1:],device=device)[None]
        _, loss, _=model(x,y); losses.append((loss.item(), x.numel()))
    mean=sum(v*n for v,n in losses)/sum(n for _,n in losses)
    return {"loss":mean,"perplexity":math.exp(min(mean, 20))}

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--model",required=True); p.add_argument("--text",required=True)
    a=p.parse_args(); model,tok,_=load_checkpoint(a.model)
    print(evaluate(model,tok,read_text(a.text)))
