"""A deliberately small Direct Preference Optimization (DPO) demonstration."""
import argparse, copy, json
import torch
from torch.nn import functional as F
from .checkpoint import load_checkpoint, save_checkpoint

def completion_logprob(model, tokenizer, prompt, answer):
    prompt_ids = tokenizer.encode(prompt, add_bos=True)
    answer_ids = tokenizer.encode(answer, add_eos=True)
    ids = (prompt_ids + answer_ids)[-model.config.seq_len-1:]
    prompt_count = min(len(prompt_ids), len(ids))
    if len(ids) <= prompt_count:
        return torch.tensor(0.0, device=next(model.parameters()).device)
    device = next(model.parameters()).device
    x = torch.tensor(ids[:-1], device=device)[None]
    targets = torch.tensor(ids[1:], device=device)[None]
    logits, _, _ = model(x)
    token_logprobs = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return token_logprobs[:, max(0, prompt_count - 1):].sum()

def dpo_loss(policy, reference, tokenizer, row, beta=0.1):
    chosen=completion_logprob(policy,tokenizer,row["prompt"],row["chosen"])
    rejected=completion_logprob(policy,tokenizer,row["prompt"],row["rejected"])
    with torch.no_grad():
        ref_chosen=completion_logprob(reference,tokenizer,row["prompt"],row["chosen"])
        ref_rejected=completion_logprob(reference,tokenizer,row["prompt"],row["rejected"])
    return -F.logsigmoid(beta*((chosen-rejected)-(ref_chosen-ref_rejected)))

def run(args):
    device="cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    model,tok,_=load_checkpoint(args.model,device); reference=copy.deepcopy(model).eval()
    rows=[json.loads(x) for x in open(args.data,encoding="utf-8") if x.strip()]
    if not rows: raise ValueError("Preference file has no rows.")
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr); model.train()
    for step in range(args.steps):
        loss=dpo_loss(model,reference,tok,rows[step%len(rows)],args.beta)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if step==0 or (step+1)%10==0: print(f"step {step+1} DPO loss {loss.item():.3f}")
    save_checkpoint(model,tok,args.out,args.steps)

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--model",required=True); p.add_argument("--data",required=True)
    p.add_argument("--out",default="checkpoints/dpo"); p.add_argument("--steps",type=int,default=20)
    p.add_argument("--lr",type=float,default=5e-6); p.add_argument("--beta",type=float,default=.1)
    p.add_argument("--cpu",action="store_true"); run(p.parse_args())
