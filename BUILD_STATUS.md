# Build status — first public source drop

- [x] Byte-level BPE tokenizer
- [x] Decoder-only Transformer with causal attention, RoPE and RMSNorm
- [x] Random-initialization next-token training
- [x] Checkpoint save/load
- [x] Sampling and KV-cache inference
- [x] Conversation fine-tuning and evaluation
- [x] Educational DPO and verifier-based group-relative update examples
- [x] Local browser chat demo
- [x] 7 unit tests passed in the build environment

This is a working educational foundation, not a trained general-purpose assistant. The smoke-test weights are not committed; run the quickstart to create a local checkpoint from random initialization. Training quality depends on corpus, model size, training time and compute.