# Trusted Zone quality report — v1

## Overall assessment

| Modality | Inspected | Accepted | Unchanged | Cleaned | Excluded | Accepted with warnings |
| --- | --- | --- | --- | --- | --- | --- |
| Images | 2000 | 2000 | 2000 | 0 | 0 | 0 |
| Text files | 2000 | 2000 | 1811 | 189 | 0 | 6 |

A = all formatted assets with available measurements. B = retained assets before cleaning. C = those same retained assets after cleaning. Missing metrics are not replaced with zeros. C minus B is the mean paired change; the distribution plots show percentages of measured assets.

## Image quality

| Decision | Count |
| --- | --- |
| Inspected | 2000 |
| Accepted | 2000 |
| Unchanged | 2000 |
| Cleaned | 0 |
| Excluded | 0 |
| Accepted with warnings | 0 |

### Descriptive comparison

| Metric | A mean | B mean | C mean | Paired N | C - B |
| --- | --- | --- | --- | --- | --- |
| Width (pixels) | 456.08 | 456.08 | 456.08 | 2000 | 0.00 |
| Height (pixels) | 392.04 | 392.04 | 392.04 | 2000 | 0.00 |
| Aspect ratio | 1.21 | 1.21 | 1.21 | 2000 | 0.00 |
| File size (bytes) | 92861.39 | 92861.39 | 92861.39 | 2000 | 0.00 |
| Mean brightness (0–255) | 124.93 | 124.93 | 124.93 | 2000 | 0.00 |
| Contrast standard deviation | 47.35 | 47.35 | 47.35 | 2000 | 0.00 |

![Image distributions](plots/image_distributions.png)

### Exclusions

No assets were excluded.

### Interpretation and implications

- All retained image checksums match the Formatted Zone. Differences between A and B therefore reflect filtering; the intended B-to-C result is no change in the original visual data.
- 0 exact duplicate images and 0 images with conflicting species labels were excluded. Exact pixel hashing reduces redundancy and one possible leakage risk, but it does not detect near-duplicates.
- 0 retained images triggered the low-resolution warning and 0 triggered the low-contrast warning. These are screening heuristics, not proof of unusable images. Inspect flagged images before deciding whether stronger filtering is justified.
- Image size and aspect-ratio variability motivate consistent preprocessing at model input. Resizing is not a Trusted Zone correction.
- The brightness and contrast profiles inform augmentation choices. Do not blindly apply aggressive color transformations because color and plumage are important to bird descriptions. Verify that augmentation preserves caption meaning and apply it only to training data.

## Text quality

| Decision | Count |
| --- | --- |
| Inspected | 2000 |
| Accepted | 2000 |
| Unchanged | 1811 |
| Cleaned | 189 |
| Excluded | 0 |
| Accepted with warnings | 6 |

### Descriptive comparison

| Metric | A mean | B mean | C mean | Paired N | C - B |
| --- | --- | --- | --- | --- | --- |
| File size (bytes) | 769.63 | 769.63 | 763.77 | 2000 | -5.87 |
| Characters per file | 769.49 | 769.49 | 763.63 | 2000 | -5.87 |
| Words per file | 150.29 | 150.29 | 149.05 | 2000 | -1.24 |
| Lines per file | 10.00 | 10.00 | 9.90 | 2000 | -0.10 |
| Nonempty lines per file | 10.00 | 10.00 | 9.90 | 2000 | -0.10 |
| Blank lines per file | 0.00 | 0.00 | 0.00 | 2000 | 0.00 |
| Mean words per nonempty line (per file) | 15.03 | 15.03 | 15.06 | 2000 | 0.03 |

![Text distributions](plots/text_distributions.png)

### Cleaning operations (retained files)

| Operation | Count |
| --- | --- |
| Blank lines removed | 0 |
| Duplicate captions removed | 207 |
| Nontext lines removed | 0 |
| Retained lines with normalized whitespace | 0 |

### Exclusions

No assets were excluded.

### Interpretation and implications

- Retained files contain 20000 nonempty lines before cleaning and 19793 usable caption lines afterwards. The reduction of 207 (1.03%) describes the effect of cleaning, separately from file exclusions.
- 189 retained text files changed; 1811 did not. A small change is acceptable if the source captions were already clean. Do not remove useful descriptions just to obtain a larger numerical improvement.
- 6 retained files contain at least one short caption; 0 retained files belong to identical-description groups. Similar descriptions may be legitimate for visually similar birds, so these files were not automatically removed.
- Individual caption boundaries were preserved. All captions associated with the same image must later remain in the same split. Identical captions can also introduce ambiguous negatives in contrastive learning.
- Word counts are descriptive, not CLIP token counts. Verify token lengths with the actual training tokenizer in the analytical zone.
- Text cleaning cannot verify whether a caption accurately describes its image. Pair-level semantic verification is a later requirement.

## Image-text availability and species coverage

- Original image-text identifiers: 2000
- Complete accepted pairs: 2000 (100.00%)
- Accepted image only: 0
- Accepted text only: 0
- Neither accepted: 0
- Available caption lines for complete pairs: 19793
- Species with losses: 0; species with no complete pairs: 0
- Complete pairs per species: minimum 40, maximum 40.

![Species coverage](plots/species_coverage.png)

**Interpretation:** The retained pair count remains balanced across species. This is an identifier-level availability check, not proof of semantic image-caption alignment. It does not create, split or augment the training dataset.

All complete pairs should undergo the analytical-zone preparation and pair-quality checks before training. Split at image level, and keep every caption and any later augmented variants of an image in its assigned split.

## Limitations and next steps

These checks measure file integrity, structural quality, exact duplicates and coverage, not model accuracy or semantic correctness. Inspect flagged assets and samples of image-caption pairs. Detecting near-duplicates, verifying alignment and controlling data leakage belong to the subsequent analytical preparation. Use these profiles to justify the training preprocessing and augmentation decisions, and evaluate their impact experimentally.
