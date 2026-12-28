import pytest
import torch
from test_albef import batch, model  # noqa: F401
from transformers import BertConfig
from transformers.models.bert.modeling_bert import BertLayer

from albef import MultimodalLayer
from reader import Reader


class Words:                                                               # stands in for a tokenizer
    def convert_ids_to_tokens(self, ids):
        return [str(int(k)) for k in ids]


def test_maps_add_up_and_the_momentum_reader_uses_the_momentum_model(model, batch, monkeypatch):
    photos, tokens, mask = batch
    monkeypatch.setattr("reader.GRID", 4)
    with torch.no_grad():
        for p in model.momentum_model.parameters():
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


def test_evidence_uses_the_models_own_attention(model, batch, monkeypatch):
    photos, tokens, mask = batch
    monkeypatch.setattr("reader.GRID", 4)
    read = Reader(model, Words())
    monkeypatch.setattr(read, "captions", lambda texts: (tokens[:1], mask[:1]))
    photo = read.photos(photos[:1])
    layer, w = model.base_model.multimodal_encoder[-1], read.encoders.encode_text(tokens[:1], mask[:1])[0]
    for a, b in zip(layer.with_weights(w, photo[0], mask[:1, None, None]),
                    layer(w, photo[0], mask[:1, None, None], need_weights=True)):
        assert torch.allclose(a, b, atol=1e-5)
    words, maps = read.evidence(photo, "")
    assert maps.shape == (len(words), 4, 4) and (maps >= 0).all() and maps.sum() > 0
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("d_img", [32, 48])                                # as wide as the words (DeiT-base), or not
def test_with_weights_matches_the_layer_whatever_the_photos_width(d_img):
    config = BertConfig(hidden_size=32, num_attention_heads=4, intermediate_size=64, attn_implementation="eager")
    layer = MultimodalLayer(BertLayer(config), d_img, config).eval()
    w, v, mask = torch.randn(2, 5, 32), torch.randn(2, 17, d_img), torch.ones(2, 1, 1, 5, dtype=torch.bool)
    for a, b in zip(layer.with_weights(w, v, mask), layer(w, v, mask, need_weights=True)):
        assert torch.allclose(a, b, atol=1e-5)
