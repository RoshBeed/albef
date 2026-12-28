import copy

import pytest
import torch
from transformers import BertConfig, BertForMaskedLM, ViTConfig, ViTModel

from albef import ALBEF, paper_names

B, L, VOCAB = 6, 9, 200


@pytest.fixture
def model():
    torch.manual_seed(0)
    vit = ViTModel(ViTConfig(hidden_size=24, num_hidden_layers=2, num_attention_heads=2, intermediate_size=48,
                             image_size=32, patch_size=8), add_pooling_layer=False)
    bert = BertForMaskedLM(BertConfig(vocab_size=VOCAB, hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                                      intermediate_size=64, max_position_embeddings=L))
    return ALBEF(vit, bert, d_e=16, queue=15)


@pytest.fixture
def batch():
    torch.manual_seed(1)
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[1, 5:] = False
    return torch.randn(B, 3, 32, 32), torch.randint(110, VOCAB, (B, L)) * mask, mask


def test_words_see_the_photo_only_in_the_fusion_encoder(model, batch):
    photos, tokens, mask = batch
    m = model.eval().base_model
    w, t = m.encode_text(tokens, mask)
    v, _ = m.encode_images(photos)
    assert t.shape == (B, 16) and not torch.allclose(m.fuse(w, v, mask), m.fuse(w, v.flip(0), mask), atol=1e-4)


def test_padding_changes_nothing(model, batch):
    photos, tokens, mask = batch
    m = model.eval()
    v, _ = m.base_model.encode_images(photos)
    out = [m.match(m.base_model.encode_text(x, mask)[0], v, mask) for x in (tokens, tokens + 5 * ~mask)]
    assert torch.allclose(*out, atol=1e-5)


def test_momentum_model_follows_slowly_and_gets_no_gradient(model, batch):
    before = copy.deepcopy(model.momentum_model.g_v.weight)
    with torch.no_grad():
        model.base_model.g_v.weight += 1
    sum(model(*batch)).backward()
    assert torch.allclose(model.momentum_model.g_v.weight, before + 0.005, atol=1e-6)
    assert all(p.grad is None for p in model.momentum_model.parameters())
    assert all(p.grad is not None for p in [*model.base_model.parameters(), *model.itm.parameters(), model.tau])


def test_queue_keeps_the_newest_first(model, batch):
    for _ in range(3):
        old = model.queue_t.clone()
        model(*batch)
        assert torch.equal(model.queue_t[B:], old[:-B]) and len(model.queue_t) == 15


def test_hard_negatives_are_wrong_and_prefer_high_scores(model):
    sim = torch.zeros(5, 5)
    sim.fill_diagonal_(50)
    sim[:, 2] = 8
    drawn = torch.stack([model.hard_negatives(sim) for _ in range(200)])
    assert (drawn != torch.arange(5)).all() and (drawn[:, [0, 1, 3, 4]] == 2).float().mean() > 0.95


def test_masking(model):
    tokens, mask = torch.full((400, 50), 120), torch.ones(400, 50, dtype=torch.bool)
    mask[:, 40:] = False
    masked, picked = model.mask_words(tokens, mask)
    assert not picked[:, 0].any() and not picked[:, 40:].any() and torch.equal(masked[~picked], tokens[~picked])
    assert abs(picked[:, 1:40].float().mean() - 0.15) < 0.02
    assert abs((masked[picked] == model.mask_id).float().mean() - 0.8) < 0.04


def test_masked_word_head_shares_the_embeddings(model):
    for m in (model.base_model, model.momentum_model):
        assert m.mlm.predictions.decoder.weight is m.embeddings.word_embeddings.weight
    assert model.base_model.embeddings.word_embeddings.weight is not model.momentum_model.embeddings.word_embeddings.weight


def test_it_can_learn_a_batch(model, batch):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    losses = []
    for _ in range(150):
        parts = model(*batch, alpha=0)
        opt.zero_grad(); sum(parts).backward(); opt.step()
        losses.append([p.item() for p in parts])
    first, last = torch.tensor(losses[:10]).mean(0), torch.tensor(losses[-10:]).mean(0)
    assert (last < 0.6 * first).all(), (first, last)


def test_weights_saved_under_the_old_names_still_load(model):
    now = model.state_dict()
    model_names = {"base_model": "main", "momentum_model": "slow"}
    part_names = {"image_encoder": "image", "text_encoder": "text", "multimodal_encoder": "fusion", "g_v": "W_i", "g_w": "W_t"}
    old = {}
    for k, v in now.items():
        top, _, rest = k.partition(".")
        if top in model_names:
            part, _, rest = rest.partition(".")
            k = f"{model_names[top]}.{part_names.get(part, part)}.{rest}"
        old[k] = v
    assert old.keys() != now.keys() and paper_names(old).keys() == now.keys() and paper_names(now).keys() == now.keys()
