# Dataset split summary

Seed: 42

| Split | Images | Captions |
|---|---:|---:|
| train | 1400 | 13840 |
| validation | 300 | 2972 |
| test | 300 | 2969 |

## Verification

- All eligible images and caption IDs assigned exactly once.
- No recognized duplicate group crosses subsets.
- Species image targets achieved exactly.
- Exact caption strings appearing in multiple splits: 317.
- Pairwise shared strings: {'train_validation': 198, 'train_test': 199, 'validation_test': 114}.
- Repeated wording can describe different images; this is a measured ambiguity, not proof of image leakage.
- The split cannot rule out undetected near duplicates or pretraining overlap.
- Validation and test assets must not be augmented or used to fit model weights.
