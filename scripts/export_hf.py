"""Export a trained model for Hugging Face: everything the demo needs, and nothing only training needs.

    uv run python scripts/export_hf.py NAME OUT_DIR

  OUT_DIR/NAME/model.safetensors   the main model, without the momentum model
  OUT_DIR/NAME/image, text         the encoders' configs and the tokenizer
  OUT_DIR/NAME/config.json         training settings and test results
"""
import json, sys
from pathlib import Path

from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from albef import paper_names
from data import COCO

name, out = sys.argv[1], Path(sys.argv[2]) / sys.argv[1]
run = COCO / "runs" / name
results = json.loads((run / "evaluation.json").read_text())
s = results["settings"]
out.mkdir(parents=True, exist_ok=True)
AutoConfig.from_pretrained(s["image_model"]).save_pretrained(out / "image")
AutoConfig.from_pretrained(s["text_model"]).save_pretrained(out / "text")
AutoTokenizer.from_pretrained(s["text_model"]).save_pretrained(out / "text")
weights = {k: v for k, v in paper_names(load_file(run / "model.safetensors")).items() if not k.startswith("momentum_model.")}
save_file(weights, out / "model.safetensors")
(out / "config.json").write_text(json.dumps(dict(
    training=s, kept_epoch=results["best_epoch"], coco_test_1k_recall=results["retrieval"],
    word_order={k: v for k, v in results["word_order"].items() if k != "sample"}), indent=2) + "\n")
print({f.relative_to(out).as_posix(): f.stat().st_size for f in out.rglob("*") if f.is_file()})
