"""Download COCO's photos, shrunk to 256 x 256, and their captions (Karpathy split).

Needs data/coco/dataset_coco.json from https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip
The full-size photos never touch the disk. The shrunk ones take about 2 GB. Photos already there are skipped.

    uv run python scripts/prepare_coco.py [N_TRAIN]     # default: all 113,287 training photos
"""
import io, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data import COCO


def split():
    out = {"train": [], "val": [], "test": []}
    for im in json.loads((COCO / "dataset_coco.json").read_text())["images"]:
        name = {"restval": "train"}.get(im["split"], im["split"])
        out[name].append((f'{im["filepath"]}/{im["filename"]}', [s["raw"].strip() for s in im["sentences"]][:5]))
    return {k: sorted(v) for k, v in out.items()}


def fetch(name, tries=6):
    path = COCO / "photos" / name
    if path.exists():
        return
    for k in range(tries):
        try:
            with urllib.request.urlopen(f"http://images.cocodataset.org/{name}", timeout=60) as r:
                im = Image.open(io.BytesIO(r.read())).convert("RGB")
            break
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)
    part = path.with_suffix(".part")
    im.resize((256, 256), Image.BICUBIC).save(part, "JPEG", quality=90)
    part.rename(path)                                       # so an interrupted run leaves no half-written photo


if __name__ == "__main__":
    rows = split()
    if len(sys.argv) > 1:                                   # spread over the split, so both COCO folders are in it
        n = int(sys.argv[1])
        rows["train"] = [rows["train"][k * len(rows["train"]) // n] for k in range(n)]
    for folder in ("train2014", "val2014"):
        (COCO / "photos" / folder).mkdir(parents=True, exist_ok=True)
    names = [name for part in ("val", "test", "train") for name, _ in rows[part]]
    start = time.time()
    with ThreadPoolExecutor(48) as pool:
        for done, _ in enumerate(pool.map(fetch, names), 1):
            if done % 5000 == 0 or done == len(names):
                print(f"{done}/{len(names)}  {done / (time.time() - start):.0f}/s", flush=True)
    (COCO / "captions.json").write_text(json.dumps(rows))
    print({k: len(v) for k, v in rows.items()})
