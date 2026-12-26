from model_training_zone.batch_sampler import GroupAwareBatchSampler, normalize_caption


def test_no_group_or_caption_collisions_and_deterministic_order():
    rows = [
        {"split_group_id": "g1", "caption": "Red bird on branch"},
        {"split_group_id": "g1", "caption": "red   bird on branch"},
        {"split_group_id": "g2", "caption": "RED BIRD ON BRANCH"},
        {"split_group_id": "g3", "caption": "Blue seabird flying"},
        {"split_group_id": "g4", "caption": "Yellow finch perched"},
        {"split_group_id": "g5", "caption": "Dark crow on fence"},
    ]

    sampler_a = GroupAwareBatchSampler(rows, batch_size=2, seed=42, drop_last=True)
    sampler_b = GroupAwareBatchSampler(rows, batch_size=2, seed=42, drop_last=True)

    batches_a = list(sampler_a)
    batches_b = list(sampler_b)

    assert [[r["split_group_id"] for r in b] for b in batches_a] == [
        [r["split_group_id"] for r in b] for b in batches_b
    ]
    for batch in batches_a:
        assert len(batch) == 2
        gids = [r["split_group_id"] for r in batch]
        caps = [normalize_caption(r["caption"]) for r in batch]
        assert len(set(gids)) == len(gids)
        assert len(set(caps)) == len(caps)