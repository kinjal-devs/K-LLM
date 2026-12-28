# Learning corpus

- File: `learning_corpus.txt`
- Purpose: educational smoke-training and experimentation for K-LLM.
- Origin: original explanatory text authored for this repository; it is not a scraped or downloaded dataset.
- Scope: tokenization, embeddings, Transformers, causal attention, training, inference, evaluation, and project limitations.
- Limitations: this is a small teaching corpus, not a general-purpose pretraining dataset. A model trained on it should not be described as a capable assistant.
- Split: the training script currently makes a simple character-based train/validation split. Keep in mind that this can divide paragraphs and that the validation portion is small.
