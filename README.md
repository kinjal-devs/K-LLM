# K-LLM

An independent, tiny educational language model built from random initialization.

K-LLM implements its own byte-level BPE tokenizer, decoder-only Transformer, pretraining loop, sampling, KV-cache inference, supervised conversation fine-tuning, evaluation, and small demonstrations of preference and verifier-based optimization. PyTorch provides tensors and automatic differentiation; the language-model pipeline is implemented in this repository.

**No pretrained model or pretrained weights are used by the default training path.** The included starter corpus is only for smoke tests and learning; it does not produce a capable general-purpose assistant.

## Quick start (Windows PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[test]"
.venv\Scripts\python.exe -m kllm.train --text data/starter.txt --out checkpoints/my-first-brain --steps 30 --batch-size 2 --seq-len 32 --vocab-size 265 --dim 32 --layers 1 --heads 4 --log-every 5 --cpu
.venv\Scripts\python.exe -m kllm.sample --model checkpoints/my-first-brain --prompt "A language model" --tokens 40
```

To open the local browser chat after training:

```powershell
.venv\Scripts\python.exe -m kllm.demo --model checkpoints/my-first-brain
```

Then visit http://127.0.0.1:8000 on the same computer.

## Train on the included educational corpus

For a longer, CPU-only experiment on the included language-model learning corpus, use this smaller configuration:

```powershell
.venv\Scripts\python.exe -m kllm.train --text data/learning_corpus.txt --out checkpoints/learning-corpus-run --steps 1000 --batch-size 4 --seq-len 64 --vocab-size 384 --dim 32 --layers 1 --heads 4 --lr 3e-4 --log-every 50 --cpu
.venv\Scripts\python.exe -m kllm.sample --model checkpoints/learning-corpus-run --prompt "A language model is" --tokens 60
```

This is a reproducible learning experiment, not a recipe for a capable assistant. The included corpus is small and focused on explaining language models; expect limited, repetitive or incoherent generation.

## Isolated v2 corpus training (Termux / CPU)

Keep the original `checkpoints/phone-1000-v1` directory unchanged. Train the v2 tokenizer first; the tokenizer is saved in the same isolated directory that will later hold the matching model checkpoint.

```bash
mkdir -p checkpoints/v2-163k
python -m kllm.train_tokenizer --input data/learning_corpus_v2.txt --out checkpoints/v2-163k/ --vocab-size 512
python -m kllm.train --data data/learning_corpus_v2.txt --tokenizer checkpoints/v2-163k/ --out checkpoints/v2-163k/ --steps 1000 --batch-size 4 --seq-len 64 --dim 64 --layers 2 --heads 4 --log-every 50 --cpu
python -m kllm.sample --model checkpoints/v2-163k --prompt "A language model learns" --tokens 100 --temperature 0.0
python -m kllm.sample --model checkpoints/v2-163k --prompt "A language model learns" --tokens 100 --temperature 0.3
python -m kllm.sample --model checkpoints/v2-163k --prompt "A language model learns" --tokens 100 --temperature 0.8
```

The tokenizer command writes `tokenizer.json` and `tokenizer_metadata.json`. The training command loads that exact tokenizer, initializes a new model from random weights, and writes `config.json` and `model.pt` alongside it. It prints the final train/validation losses and completed step count. The lower-memory training settings above are a practical starting point for a phone CPU; training may take a long time. This is still a small educational model, not a capable general-purpose assistant.

## Pipeline

1. `kllm/tokenizer.py` — byte-level BPE tokenizer.
2. `kllm/model.py` — RMSNorm, RoPE, causal attention, SwiGLU and decoder blocks.
3. `kllm/train.py` — next-token pretraining from random weights.
4. `kllm/inference.py` — sampling and KV-cache generation.
5. `kllm/finetune.py` — assistant-response supervised fine-tuning.
6. `kllm/evaluate.py` — held-out loss and perplexity.
7. `kllm/dpo.py` — educational Direct Preference Optimization.
8. `kllm/grpo.py` — small group-relative, program-verifiable reward example.
9. `kllm/export.py` — checkpoint export.
10. `kllm/demo.py` and `web/` — local browser demo.

## Other training stages

See `QUICKSTART.md` for the smallest experiment. See module help (`python -m kllm.train --help`, etc.) for options. Chat fine-tuning expects JSONL rows with a `messages` array. DPO expects `prompt`, `chosen`, and `rejected`. The verifier example expects `question` and `answer`.

## Tests

```powershell
.venv\Scripts\python.exe -m pip install -e ".[test]"
.venv\Scripts\python.exe -m pytest -q
```

The initial build's test suite passed 7 tests in the development environment. Tests use tiny synthetic inputs; they are not a benchmark of model quality.

## Limitations and honest claims

This is an educational prototype, not a production-ready assistant. A tiny randomly initialized model trained on a tiny corpus produces primitive text. Useful language ability requires a much larger, clean corpus, substantially more training, careful evaluation, and compute. CPU training is supported but can be slow. No free, always-on GPU hosting is promised.

Describe it as an **independent from-scratch educational implementation**: foundational ideas such as Transformers, BPE, AdamW, DPO and GRPO come from published research, not from this project. The project does not claim to invent those ideas or reuse pretrained weights.

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- [Group Relative Policy Optimization background](https://arxiv.org/abs/2402.03300)
- [PyTorch documentation](https://pytorch.org/docs/stable/index.html)
- [minLLM](https://github.com/changkun/minllm) — an educational reference consulted for project structure; this repository has its own implementation.
