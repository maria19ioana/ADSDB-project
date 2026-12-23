# CLIP tokenizer compatibility

Model: openai/clip-vit-base-patch16
Revision: 57c216476eefef5ab752ec549e440a49ae4ae5f3
Maximum sequence length: 77 tokens (including special tokens)
Transformers version: 5.27.1
Tokenizers version: 0.23.3

| Metric | Value |
|---|---:|
| caption_pairs_checked | 19793 |
| compatible | 19792 |
| over_limit | 1 |
| empty_after_tokenization | 0 |
| compatibility_percentage | 99.99 |
| min_tokens | 3 |
| max_tokens | 79 |
| mean_tokens | 19.41 |
| median_tokens | 18 |
| p95_tokens | 31 |

## Interpretation

1 captions exceed the model's context limit and require a decision before training to avoid losing visual information.

Token length compatibility does not guarantee semantic correctness.
No original captions were truncated, edited or removed.
