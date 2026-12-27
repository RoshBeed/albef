import sys
from pathlib import Path

import torch
from test_albef import batch, model  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from train import batches, is_new, load_checkpoint, save_checkpoint


def optimiser(model):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 / (s + 1))


def test_an_epoch_carries_on_where_it_stopped():
    whole = batches(103, 10, seed=1)
    assert len({k for b in whole for k in b}) == 100
    assert whole[4:] == batches(103, 10, seed=1, done=4) and whole != batches(103, 10, seed=2)


def test_a_checkpoint_brings_everything_back(model, batch, tmp_path):
    import copy
    fresh = copy.deepcopy(model)
    opt, schedule = optimiser(model)
    for _ in range(3):
        opt.zero_grad(); sum(model(*batch)).backward(); opt.step(); schedule.step()
    save_checkpoint(tmp_path / "c.pt", model, opt, schedule, step=3, history=[dict(step=0, loss=1.5)])
    opt2, schedule2 = optimiser(fresh)
    assert load_checkpoint(tmp_path / "c.pt", fresh, opt2, schedule2) == dict(step=3, history=[dict(step=0, loss=1.5)])
    for (k, a), b in zip(model.state_dict().items(), fresh.state_dict().values()):
        assert torch.allclose(a, b, rtol=1e-3, atol=1e-6), k
    for a, b in zip(opt.state_dict()["state"].values(), opt2.state_dict()["state"].values()):
        assert a["step"] == b["step"] and torch.allclose(a["exp_avg_sq"], b["exp_avg_sq"], rtol=1e-2)
    assert schedule.get_last_lr() == schedule2.get_last_lr() and fresh.main.mlm.predictions.decoder.weight is fresh.main.embeddings.word_embeddings.weight


def test_the_new_parts_are_the_ones_without_pretrained_weights(model):
    new = {n for n, p in model.named_parameters() if p.requires_grad and is_new(n)}
    assert {n.split(".")[1] for n in new if n.startswith("main.")} == {"fusion", "W_i", "W_t"}
    assert {"tau", "itm.weight", "itm.bias"} < new and not any(".layer." in n for n in new)
