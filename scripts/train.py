"""Train ALBEF on COCO.

    uv run python scripts/train.py                                  # the small model
    uv run python scripts/train.py --image-model facebook/deit-small-patch16-224 --text-model google/bert_uncased_L-8_H-512_A-8

Keeps the epoch with the best validation recall. Writes data/coco/runs/NAME/: model.safetensors, run.json (settings,
every step's losses, every epoch's validation recall). If it stops early, the same command carries on from its last
checkpoint, which it deletes when it's done.
"""
import argparse, json, math, os, sys, time, uuid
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
    p.add_argument("--new-lr", type=float, help="for the parts that start untrained, instead of --lr")
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--warmup", type=int, default=500, help="steps")
    p.add_argument("--alpha", type=float, default=0.4, help="how much the momentum model's answers count")
    p.add_argument("--queue", type=int, default=4096)
    p.add_argument("--momentum", type=float, default=0.995)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=500, help="steps between checkpoints")
    return p.parse_args()


def batches(n, size, seed, done=0):
    """One epoch's shuffled batches, without the first ones if they're already done."""
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return order[:n // size * size].view(-1, size)[done:].tolist()


def is_new(name):
    """Starts untrained: cross-attention, the two projections and the matching layer."""
    return ".cross." in name or ".norm." in name and ".fusion." in name or ".W_" in name or name.startswith("itm.") or name == "tau"


def weights(model):
    """Without the word guesses' copy of the embeddings."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "predictions.decoder.weight" not in k}


def save_checkpoint(path, model, opt, schedule, **progress):
    """In half precision, to fit on a nearly full disk. If it still doesn't fit, training goes on with the old one."""
    state = opt.state_dict()
    state["state"] = {k: {n: v.detach().cpu().bfloat16() if v.dim() else v for n, v in s.items()} for k, s in state["state"].items()}
    kept = {k: v.half() if v.dim() else v for k, v in weights(model).items()}
    part = path.with_suffix(".part")
    try:
        torch.save(dict(model=kept, opt=state, schedule=schedule.state_dict(), **progress), part)
        os.replace(part, path)                                        # so a crash while saving keeps the old one
    except (OSError, RuntimeError) as e:                              # torch raises either when the disk is full
        part.unlink(missing_ok=True)
        print(f"WARNING: no checkpoint at step {progress['step']}: {e}", flush=True)


def load_checkpoint(path, model, opt, schedule):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(saved.pop("model"), strict=False)
    assert not unexpected and all("predictions.decoder.weight" in k for k in missing), (missing, unexpected)
    state = saved.pop("opt")
    state["state"] = {k: {n: v.float() for n, v in s.items()} for k, s in state["state"].items()}
    opt.load_state_dict(state)
    schedule.load_state_dict(saved.pop("schedule"))
    return saved


def main(a):
    torch.manual_seed(a.seed)
    out = COCO / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(a.text_model)
    model = load(a.image_model, a.text_model, queue=a.queue, momentum=a.momentum).to(DEV).train()

    train, val = load_split("train", a.photos), load_split("val", 1000)
    data, per_epoch = Pairs(train), len(train) // a.batch
    steps = a.epochs * per_epoch
    groups = [dict(params=[p for n, p in model.named_parameters() if p.requires_grad and is_new(n) == new], lr=lr)
              for new, lr in ((False, a.lr), (True, a.new_lr or a.lr))]
    opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / a.warmup, 0.1 + 0.9 * (1 + math.cos(math.pi * s / steps)) / 2))
    settings = {**vars(a), "photos": len(train), "steps": steps,
                "parameters": sum(p.numel() for p in [*model.main.parameters(), *model.itm.parameters()])}
    print(settings, flush=True)
    checkpoint = out / "checkpoint.pt"
    at = dict(step=0, minutes=0.0, history=[], epochs=[], best=-1, best_epoch=0, wandb_id=uuid.uuid4().hex[:8])
    if checkpoint.exists():
        at = load_checkpoint(checkpoint, model, opt, schedule)
        torch.manual_seed(a.seed + at["step"])
        print(f"carrying on from step {at['step']}", flush=True)
    log = wandb.init(project="albef", name=a.name, config=settings, settings=PRIVATE, id=at["wandb_id"], resume="allow")

    history, epochs, best, best_epoch, step = at["history"], at["epochs"], at["best"], at["best_epoch"], at["step"]
    first, start = step, time.time()
    minutes = lambda: at["minutes"] + (time.time() - start) / 60
    save = lambda: save_checkpoint(checkpoint, model, opt, schedule, step=step, minutes=minutes(), history=history,
                                   epochs=epochs, best=best, best_epoch=best_epoch, wandb_id=at["wandb_id"])
    for epoch in range(step // per_epoch, a.epochs):
        order = batches(len(train), a.batch, a.seed + epoch, step - epoch * per_epoch)
        for photos, captions in torch.utils.data.DataLoader(data, batch_sampler=order, num_workers=a.workers):
            x = tokenizer(captions, padding="max_length", truncation=True, max_length=30, return_tensors="pt").to(DEV)
            alpha = a.alpha * min(1, step / per_epoch)                # raised from 0 over the first epoch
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
                      f"  {(step + 1 - first) * a.batch / took:.1f} pairs/s", flush=True)
            step += 1
            if step % a.save_every == 0 and step % per_epoch and loss.isfinite():
                save()
        r = retrieval(model, tokenizer, val, DEV)
        epochs.append(dict(epoch=epoch + 1, step=step, minutes=minutes(), **r))
        log.log({"epoch": epoch + 1, **{f"val/{kind}/{k}": v for kind in r for k, v in r[kind].items()}}, step=step)
        print(f"epoch {epoch + 1}  {epochs[-1]}", flush=True)
        score = sum(r["itm"].values())
        if score > best:
            best, best_epoch = score, epoch + 1
            keep = {k: v.half().contiguous() for k, v in weights(model).items() if not k.startswith("queue")}
            save_file(keep, out / "model.part")
            os.replace(out / "model.part", out / "model.safetensors")
        (out / "run.json").write_text(json.dumps(dict(settings=settings, best_epoch=best_epoch, steps=history,
                                                      epochs=epochs, minutes=minutes())))
        save()
    log.summary["best_epoch"] = best_epoch
    log.finish()
    checkpoint.unlink()


if __name__ == "__main__":
    main(options())
