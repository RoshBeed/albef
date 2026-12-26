import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from evaluate import swapped_captions
from retrieval import recall


def test_recall_counts_any_of_a_photos_five_captions():
    photo_to_caption = torch.tensor([[7, 3, 0], [1, 2, 9]])          # photo 0 owns captions 0-4, photo 1 owns 5-9
    caption_to_photo = torch.tensor([[0, 1]] * 6 + [[1, 0]] * 4)     # caption 5 is the only one with the wrong photo
    r = recall(photo_to_caption, caption_to_photo, 2)
    assert r["photo_to_caption@1"] == 0 and r["photo_to_caption@5"] == 1
    assert abs(r["caption_to_photo@1"] - 0.9) < 1e-6 and r["caption_to_photo@5"] == 1


def test_swapped_captions():
    rows = [("a.jpg", ["Something else.", "A man riding a brown horse in a field."]), ("b.jpg", ["A dog next to a dog"]),
            ("c.jpg", ["A bowl of soup."])]
    assert swapped_captions(rows) == [("a.jpg", "a man riding a brown horse in a field", "a brown horse riding a man in a field")]
