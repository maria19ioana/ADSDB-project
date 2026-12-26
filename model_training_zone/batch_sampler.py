import random


def normalize_caption(text: str) -> str:
    return " ".join(text.lower().split())


class GroupAwareBatchSampler:
    def __init__(self, rows: list[dict], batch_size: int, seed: int = 42, drop_last: bool = True):
        if batch_size < 2:
            raise ValueError("CLIP contrastive batches require batch_size >= 2")
        self.rows = rows
        self.batch_size = batch_size
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0
        self.last_stats = {}

    def __iter__(self):
        rng = random.Random(f"{self.seed}:{self.epoch}")
        self.epoch += 1

        pool = list(self.rows)
        rng.shuffle(pool)
        deferred = []
        deferred_count = 0
        batches_emitted = 0

        while pool or deferred:
            batch = []
            used_groups = set()
            used_captions = set()
            next_deferred = []

            candidates = pool + deferred
            pool = []

            for row in candidates:
                if len(batch) == self.batch_size:
                    next_deferred.append(row)
                    continue
                gid = row["split_group_id"]
                norm_cap = normalize_caption(row["caption"])
                if gid in used_groups or norm_cap in used_captions:
                    next_deferred.append(row)
                    deferred_count += 1
                    continue
                used_groups.add(gid)
                used_captions.add(norm_cap)
                batch.append(row)

            if len(batch) == self.batch_size:
                batches_emitted += 1
                yield batch
                deferred = next_deferred
            else:
                if not self.drop_last and batch:
                    batches_emitted += 1
                    yield batch
                break

        self.last_stats = {
            "epoch": self.epoch - 1,
            "batches_emitted": batches_emitted,
            "deferred_conflicts": deferred_count,
        }