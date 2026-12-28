"""Export a self-describing PyTorch checkpoint; safetensors is optional."""
import argparse, json
from pathlib import Path
import torch
from .checkpoint import load_checkpoint

def export_model(source, destination, use_safetensors=False):
    model, tokenizer, step = load_checkpoint(source)
    dest=Path(destination); dest.mkdir(parents=True,exist_ok=True)
    model.config.save(dest/"config.json"); tokenizer.save(dest/"tokenizer.json")
    if use_safetensors:
        from safetensors.torch import save_file
        save_file({k:v.cpu().contiguous() for k,v in model.state_dict().items()},str(dest/"model.safetensors"))
    else:
        torch.save(model.state_dict(),dest/"model.pt")
    (dest/"metadata.json").write_text(json.dumps({"format":"kllm-state-dict","trained_step":step,"pretrained_weights":False},indent=2))
    return dest

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--model",required=True); p.add_argument("--out",default="exported")
    p.add_argument("--safetensors",action="store_true"); a=p.parse_args()
    print(export_model(a.model,a.out,a.safetensors))
