"""COCO's photos and captions, as prepared by scripts/prepare_coco.py."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

COCO = Path(__file__).resolve().parent / "data" / "coco"
SIZE = 224
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)   # DeiT's own


def to_tensor(im):
    return torch.from_numpy(((np.asarray(im, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))


def whole_photo(im):
    """Squashed to a square, so the model sees all of it."""
    return to_tensor(im.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))


def random_crop(im):
    """At least half of the photo, and mirrored half of the time."""
    w, h = im.size
    area, ratio = random.uniform(0.5, 1), random.uniform(0.8, 1.25)
    cw, ch = min(w, w * (area * ratio) ** 0.5), min(h, h * (area / ratio) ** 0.5)
    x, y = random.uniform(0, w - cw), random.uniform(0, h - ch)
    im = im.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC, box=(x, y, x + cw, y + ch))
    return to_tensor(im.transpose(Image.FLIP_LEFT_RIGHT) if random.random() < 0.5 else im)


def load_split(name, limit=None):
    """[(photo name, its five captions), ...]"""
    return json.loads((COCO / "captions.json").read_text())[name][:limit]


def open_photo(name):
    return Image.open(COCO / "photos" / name)


class Pairs(torch.utils.data.Dataset):
    """Training pairs: every photo once per epoch, with one of its captions at random."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        name, captions = self.rows[k]
        return random_crop(open_photo(name)), random.choice(captions)
