import argparse
from .checkpoint import load_checkpoint
from .inference import generate

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--prompt", default="Hello")
    p.add_argument("--tokens", type=int, default=80); p.add_argument("--temperature", type=float, default=0.8)
    a = p.parse_args()
    model, tokenizer, _ = load_checkpoint(a.model)
    print(generate(model, tokenizer, a.prompt, a.tokens, a.temperature))
