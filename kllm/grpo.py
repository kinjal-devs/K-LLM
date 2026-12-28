"""Tiny group-relative policy update with a transparent numeric-answer verifier."""
import argparse, json, re
import torch
from .checkpoint import load_checkpoint, save_checkpoint
from .inference import generate
from .dpo import completion_logprob

def numeric_answer(text):
    matches=re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)",text)
    return matches[-1] if matches else None

def verify_numeric(text, expected):
    got=numeric_answer(text)
    try: return float(got)==float(expected)
    except (TypeError,ValueError): return False

def group_advantages(rewards):
    values=torch.tensor(rewards,dtype=torch.float32)
    return (values-values.mean())/(values.std(unbiased=False)+1e-6)

def run(args):
    device="cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    model,tok,_=load_checkpoint(args.model,device)
    rows=[json.loads(x) for x in open(args.data,encoding="utf-8") if x.strip()]
    if not rows: raise ValueError("Reward dataset has no rows.")
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    for step in range(args.steps):
        row=rows[step%len(rows)]
        prompt=row["question"]
        samples=[generate(model,tok,prompt,args.max_new_tokens,temperature=1.0,top_k=20,top_p=.95) for _ in range(args.group_size)]
        answers=[sample[len(prompt):] if sample.startswith(prompt) else sample for sample in samples]
        rewards=[1.0 if verify_numeric(a,row["answer"]) else 0.0 for a in answers]
        advantages=group_advantages(rewards).to(device)
        losses=[]
        for answer,adv in zip(answers,advantages):
            logp=completion_logprob(model,tok,prompt,answer)
            losses.append(-adv.detach()*logp)
        loss=torch.stack(losses).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        print(f"step {step+1} rewards={rewards} loss={loss.item():.3f}")
    save_checkpoint(model,tok,args.out,args.steps)

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--model",required=True); p.add_argument("--data",required=True)
    p.add_argument("--out",default="checkpoints/grpo"); p.add_argument("--steps",type=int,default=10)
    p.add_argument("--group-size",type=int,default=4); p.add_argument("--max-new-tokens",type=int,default=16)
    p.add_argument("--lr",type=float,default=1e-6); p.add_argument("--cpu",action="store_true"); run(p.parse_args())
