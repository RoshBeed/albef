"""Train ALBEF on COCO.

    uv run python scripts/train.py                                  # the small model
    uv run python scripts/train.py --image-model facebook/deit-small-patch16-224 --text-model google/bert_uncased_L-8_H-512_A-8

Keeps the epoch with the best validation recall. Writes data/coco/runs/NAME/: model.safetensors, run.json (settings,
every step's losses, every epoch's validation recall).
"""
import argparse, json, math, sys, time
from pathlib import Path

import torch
import wandb
from safetensors.torch import save_file
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from albef import IMAGE_MODEL, TEXT_MODEL, load
from data import COCO, Pairs, load_split
from retrieval import retrieval

DEV = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
# keep the email address, host name, file paths and git remote of whoever trains this out of the run
PRIVATE = wandb.Settings(x_disable_meta=True, x_disable_machine_info=True, disable_git=True, disable_code=True,
                         save_code=False, console="off", x_save_requirements=False)


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="tiny")
    p.add_argument("--image-model", default=IMAGE_MODEL)
    p.add_argument("--text-model", default=TEXT_MODEL)
    p.add_argument("--photos", type=int, help="use only this many training photos")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--warmup", type=int, default=500, help="steps")
    p.add_argument("--alpha", type=float, default=0.4, help="how much the momentum model's answers count")
    p.add_argument("--queue", type=int, default=4096)
    p.add_argument("--momentum", type=float, default=0.995)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main(a):
    torch.manual_seed(a.seed)
    out = COCO / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(a.text_model)
    model = load(a.image_model, a.text_model, queue=a.queue, momentum=a.momentum).to(DEV).train()

    train, val = load_split("train", a.photos), load_split("val", 1000)
    loader = torch.utils.data.DataLoader(Pairs(train), a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                                         persistent_workers=True)
    steps = a.epochs * len(loader)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / a.warmup, 0.1 + 0.9 * (1 + math.cos(math.pi * s / steps)) / 2))
    settings = {**vars(a), "photos": len(train), "steps": steps,
                "parameters": sum(p.numel() for p in [*model.base_model.parameters(), *model.itm.parameters()])}
    print(settings, flush=True)
    log = wandb.init(project="albef", name=a.name, config=settings, settings=PRIVATE)

    history, epochs, best, step, start = [], [], -1, 0, time.time()
    for epoch in range(a.epochs):
        for photos, captions in loader:
            x = tokenizer(captions, padding="max_length", truncation=True, max_length=30, return_tensors="pt").to(DEV)
            alpha = a.alpha * min(1, step / len(loader))              # raised from 0 over the first epoch
            itc, itm, mlm = model(photos.to(DEV), x.input_ids, x.attention_mask.bool(), alpha)
            loss = itc + itm + mlm
            opt.zero_grad(); loss.backward(); opt.step(); schedule.step()
            if step % 10 == 0:
                row = dict(itc=itc.item(), itm=itm.item(), mlm=mlm.item(), loss=loss.item(), tau=model.tau.item())
                if not math.isfinite(row["loss"]):
                    raise RuntimeError(f"the loss is {row} at step {step}")
                history.append(dict(step=step, **row))
                log.log({f"train/{k}": v for k, v in row.items()}, step=step)
            if step % 100 == 0:
                took = time.time() - start
                print(f"step {step}/{steps}  " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()) +
                      f"  {(step + 1) * a.batch / took:.0f} pairs/s", flush=True)
            step += 1
        r = retrieval(model, tokenizer, val, DEV)
        epochs.append(dict(epoch=epoch + 1, step=step, minutes=(time.time() - start) / 60, **r))
        log.log({"epoch": epoch + 1, **{f"val/{kind}/{k}": v for kind in r for k, v in r[kind].items()}}, step=step)
        print(f"epoch {epoch + 1}  {epochs[-1]}", flush=True)
        score = sum(r["itm"].values())
        if score > best:
            best = score
            keep = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()
                    if k.startswith(("base_model.", "momentum_model.", "itm.")) or k == "tau"}
            keep = {k: v for k, v in keep.items() if "predictions.decoder.weight" not in k}      # same as the embeddings
            save_file(keep, out / "model.safetensors")
            best_epoch = epoch + 1
        (out / "run.json").write_text(json.dumps(dict(settings=settings, best_epoch=best_epoch, steps=history,
                                                      epochs=epochs, minutes=(time.time() - start) / 60)))
    log.summary["best_epoch"] = best_epoch
    log.finish()


if __name__ == "__main__":
    main(options())
