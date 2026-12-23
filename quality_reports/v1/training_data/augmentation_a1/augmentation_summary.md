# Training augmentation summary

- **original_training_images**: 1400
- **original_training_caption_pairs**: 13840
- **attempted_transformations**: 2800
- **generated_images**: 1600
- **generated_caption_pairs**: 15807
- **training_images_after_augmentation**: 3000
- **training_caption_pairs_after_augmentation**: 29647
- **parents_with_augmentation**: 1393
- **parents_without_augmentation**: 7
- **images_by_transform**: {'horizontal_flip': 1393, 'brightness_adjustment': 207}
- **skipped_reasons**: {'caption_safeguard': 1123, 'excessive_clipping': 77}
- **skipped_by_transform**: {'brightness_adjustment': 1193, 'horizontal_flip': 7}
- **min_augmented_per_species**: 25
- **max_augmented_per_species**: 43
- **new_storage_bytes**: 443515645

## Interpretation

- Original images and captions remain unchanged.
- Both image transformations are restricted to training images.
- Direction and brightness keywords block potentially inconsistent transformations.
- Exact pixel collisions with any original or generated image are rejected.
- All published augmented images retain parent lineage and unchanged captions.
- Keyword safeguards are heuristic. Visual review is required to assess their limitations.
- Augmented versions are correlated with their parent images, not new independent observations.
- Check species coverage: conditional exclusions may create unequal augmentation rates.
- Keep validation and test unchanged. Avoid parent and derivative as independent negatives in a contrastive batch.
