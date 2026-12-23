# Final pair quality summary

- **candidate_image_groups**: 2000
- **eligible_image_groups**: 2000
- **excluded_image_groups**: 0
- **candidate_caption_pairs**: 19793
- **eligible_caption_pairs**: 19781
- **excluded_caption_pairs**: 12
- **retention_percentage**: 99.94
- **exclusion_reasons**: {'unusable': 6, 'over_limit': 1, 'mismatch': 6}
- **retained_review_status**: {'not_reviewed': 19577, 'match': 183, 'uncertain': 21}
- **duplicate_constraints**: 1

## Interpretation

- Exclusion reasons can overlap; each excluded caption is counted once.
- Known mismatches, unusable and tokenizer-incompatible captions are excluded.
- Uncertain and unreviewed captions remain eligible, not semantically verified.
- Repeated wording is retained because it may correctly describe several images.
- Duplicate constraints must be respected when creating dataset splits.
- No original Trusted Zone files are modified.
