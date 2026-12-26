import json
from pathlib import Path


def test_training_zone_files_and_config():
    root = Path(__file__).resolve().parent.parent
    cfg = json.loads((root / "training_config.json").read_text(encoding="utf-8"))
    for section in ("experiment_defaults", "lora", "paths"):
        assert section in cfg, f"Missing config section: {section}"

    nb = json.loads((root / "run_training.ipynb").read_text(encoding="utf-8"))
    assert len(nb.get("cells", [])) >= 5

    reqs = (root / "requirements_colab.txt").read_text(encoding="utf-8")
    assert "transformers==5.27.1" in reqs
    assert "tokenizers==0.23.3" in reqs
    assert "peft" in reqs