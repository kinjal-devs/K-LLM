# K-LLM — fastest first run

This starter uses free, local software. The model starts with random weights; it does not download a pretrained brain.

## Install

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -e ".[test]"
```

## Train a tiny model

```powershell
.venv\Scripts\python.exe -m kllm.train --text data/starter.txt --out checkpoints/my-first-brain --steps 30 --batch-size 2 --seq-len 32 --vocab-size 265 --dim 32 --layers 1 --heads 4 --log-every 5 --cpu
```

## Generate text

```powershell
.venv\Scripts\python.exe -m kllm.sample --model checkpoints/my-first-brain --prompt "A language model" --tokens 40
```

## Browser demo

```powershell
.venv\Scripts\python.exe -m kllm.demo --model checkpoints/my-first-brain
```

Open http://127.0.0.1:8000 on the same computer.

Thirty steps on the tiny starter corpus only demonstrate that the pipeline works. Expect rough or repetitive output, not a capable chatbot.
