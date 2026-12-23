# Augmentation visual review results

Reviewed images: 28
Reviewed species: 21
Captions displayed: 279
Review coverage: 1.75%

| Sample | Preserved | Changed | Uncertain | Total |
|---|---:|---:|---:|---:|
| random_brightness | 12 | 0 | 0 | 12 |
| random_flip | 12 | 0 | 0 | 12 |
| targeted_clipping | 4 | 0 | 0 | 4 |

## Final eligibility

- **eligible_augmented_images**: 1600
- **eligible_augmented_caption_pairs**: 15807
- **excluded_augmented_images**: 0
- **excluded_augmented_caption_pairs**: 0
- **final_training_images**: 3000
- **final_training_caption_pairs**: 29647

## Limitations

- The audit examines newly introduced changes, not independent correctness of every caption.
- Random per-transform samples and targeted clipping cases are not a simple random sample of all derivatives.
- The review is a single-reviewer judgment and covers only a subset of generated images.
- Unreviewed generated images remain eligible under automatic safeguards, not manually verified.
- No original images, split assignments or generated objects are modified.
