import torch
from test_albef import batch, model  # noqa: F401

from reader import Reader


class Words:                                                               # stands in for a tokenizer
    def convert_ids_to_tokens(self, ids):
        return [str(int(k)) for k in ids]


def test_maps_add_up_and_the_momentum_reader_uses_the_momentum_model(model, batch, monkeypatch):
    photos, tokens, mask = batch
    monkeypatch.setattr("reader.GRID", 4)
    with torch.no_grad():
        for p in model.slow.parameters():
            p.add_(0.05 * torch.randn_like(p))
    read, slow = Reader(model, Words()), Reader(model, Words(), momentum=True)
    for r in (read, slow):
        monkeypatch.setattr(r, "captions", lambda texts: (tokens[:1], mask[:1]))
    photo = read.photos(photos[:1])
    words, maps = read.attention(photo, "")
    assert maps.shape == (2, len(words), 4, 4) and ((maps.sum((2, 3)) > 0) & (maps.sum((2, 3)) <= 1.0001)).all()
    assert 0 < read.photo_attention(photos[:1]).sum() <= 1.0001
    assert torch.allclose(photo[0], read.photos(photos[:1])[0])             # asking for the weights changed nothing
    assert not torch.allclose(photo[0], slow.photos(photos[:1])[0], atol=1e-3)
    assert read.guess(photo, "", 2) != slow.guess(slow.photos(photos[:1]), "", 2)
