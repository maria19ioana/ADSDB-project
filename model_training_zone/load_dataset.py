from io import BytesIO
from pathlib import Path
import zipfile
from PIL import Image


def load_verified_dataset(zip_path: Path, expected_sha256: str | None = None):
    from training_data_zone.export_training_dataset import file_digest, verify_archive

    zip_path = Path(zip_path)
    if expected_sha256 is not None:
        actual = file_digest(zip_path)
        if actual != expected_sha256:
            raise ValueError(f"Archive SHA-256 mismatch: {actual} != {expected_sha256}")
    return verify_archive(zip_path)


def build_split_rows(dataset: dict, subset_names: list[str]) -> list[dict]:
    rows = []
    for subset in subset_names:
        for group in dataset["splits"][subset]:
            for cap in group["captions"]:
                rows.append({
                    "subset": subset,
                    "split": group["split"],
                    "pair_id": group["pair_id"],
                    "source_pair_id": group["source_pair_id"],
                    "split_group_id": group["split_group_id"],
                    "image_path": group["image_path"],
                    "image_sha256": group["image_sha256"],
                    "species": group["species"],
                    "is_augmented": group["is_augmented"],
                    "caption_id": cap["caption_id"],
                    "caption": cap["caption"],
                    "token_count": cap["token_count"],
                })
    return rows


class ZipImageReader:
    def __init__(self, zip_path: Path):
        self.zip_path = Path(zip_path)
        self._archive = None

    def _get_archive(self) -> zipfile.ZipFile:
        if self._archive is None:
            self._archive = zipfile.ZipFile(self.zip_path, "r")
        return self._archive

    def read_rgb(self, member_path: str) -> Image.Image:
        raw = self._get_archive().read(member_path)
        with Image.open(BytesIO(raw)) as img:
            return img.convert("RGB")

    def close(self):
        if self._archive is not None:
            self._archive.close()
            self._archive = None