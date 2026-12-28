# Build status — development branch

## Implemented

- [x] Byte-level BPE tokenizer
- [x] Decoder-only Transformer with causal attention, RoPE, RMSNorm and SwiGLU
- [x] Random-initialization next-token training
- [x] Checkpoint save/load
- [x] Sampling and KV-cache inference
- [x] Conversation fine-tuning with assistant-only targets
- [x] Held-out evaluation and perplexity reporting
- [x] Educational DPO and verifier-based group-relative update examples
- [x] Local browser chat demo
- [x] Small embedding initialization for stable early optimization
- [x] Paragraph-boundary train/validation splitting when the corpus has multiple paragraphs
- [x] Deterministic validation windows that cover every next-token target exactly once
- [x] Input validation for batch size, context length, and training configuration
- [x] Early rejection of non-finite training loss
- [x] Checkpoint save/load round-trip regression test
- [x] Regression tests for data-pipeline behavior
- [x] Validation of sampling parameters and generation inputs
- [x] Regression tests for inference input validation

## Verification status

Focused local reproductions have checked selected model, data-pipeline, and inference behaviors. These checks are not the same as running the repository's complete pytest suite.

- [ ] Full pytest suite on the current branch
- [ ] Complete CLI training run on `data/learning_corpus.txt`
- [ ] Checkpoint save/load and generation from that exact run
- [ ] Independent language-quality evaluation on held-out prompts

## Model and data limitations

The included `data/starter.txt` is a tiny smoke-test corpus. `data/learning_corpus.txt` is a small educational corpus about language models. Neither is sufficient to train a capable general-purpose assistant. No trained checkpoint is committed.

A falling loss demonstrates optimization on the measured data; it does not establish useful language ability. K-LLM is an independent educational implementation trained from random initialization, not a production-ready assistant and not a new invention of the underlying Transformer research.
