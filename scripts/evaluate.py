"""Test a trained model on COCO photos it has never seen, and save the numbers behind every figure.

    uv run python scripts/evaluate.py [NAME]     # reads data/coco/runs/NAME/, writes evaluation.json there

  retrieval   Recall@K on 1,000 test photos: ITC alone, and with ITM re-ranking the top 32
  word_order  "a man riding a horse" against "a horse riding a man": how often each score prefers the right order
  examples    the same few photos all the way through: ITC and ITM grids, hard-negative odds, attention, hidden words,
              and one row of soft targets
"""
import json, math, random, re, sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from albef import load, paper_names
from data import COCO, load_split, open_photo, whole_photo
from reader import Reader
from retrieval import retrieval

DEV = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
# photo, right caption, the same words in the wrong order (or None)
EXAMPLES = [
    ("val2014/COCO_val2014_000000290269.jpg", "a black and white dog chasing sheep", "sheep chasing a black and white dog"),
    ("val2014/COCO_val2014_000000105918.jpg", "a dog chasing birds", "birds chasing a dog"),
    ("val2014/COCO_val2014_000000079229.jpg", "a dog following a man on a horse", "a man on a horse following a dog"),
    ("val2014/COCO_val2014_000000021900.jpg", "a man riding a white horse", "a white horse riding a man"),
    ("val2014/COCO_val2014_000000532780.jpg", "a bowl of soup next to a sandwich", None),
]
THINGS = ("man woman person boy girl child people dog cat horse cow sheep elephant bird bear giraffe zebra "
          "truck car bus train boat motorcycle bike bicycle").split()
SWAP = re.compile(rf"^((?:a|an|the|two|three) (?:\w+ )?(?:{'|'.join(THINGS)})s?) ((?:is |are )?\w+ing(?: \w+)?) "
                  rf"((?:a|an|the|two|three) (?:\w+ )?(?:{'|'.join(THINGS)})s?)\b(.*)$", re.I)


def restore(name):
    run = json.loads((COCO / "runs" / name / "run.json").read_text())
    s = run["settings"]
    model = load(s["image_model"], s["text_model"], pretrained=False, queue=1)
    missing, unexpected = model.load_state_dict(paper_names(load_file(COCO / "runs" / name / "model.safetensors")), strict=False)
    assert not unexpected and all(k.startswith("queue") or "decoder.weight" in k for k in missing), (missing, unexpected)
    return model.to(DEV).eval(), AutoTokenizer.from_pretrained(s["text_model"]), run


def swapped_captions(rows):
    """(photo, caption, the same caption with its two things swapped)"""
    out = []
    for name, captions in rows:
        for c in captions:
            m = SWAP.match(c.strip(" ."))
            if m and m[1].split()[-1].lower().rstrip("s") != m[3].split()[-1].lower().rstrip("s"):
                a, verb, b, rest = m.groups()
                out.append((name, f"{a} {verb} {b}{rest}".lower(), f"{b} {verb} {a}{rest}".lower()))
                break                                                   # one per photo
    return out


def pixels(names):
    return torch.stack([whole_photo(open_photo(n)) for n in names])


def word_order(read, rows):
    trials = swapped_captions(rows)
    wins = dict(itc=[], itm=[], itm_blank_photo=[])
    for b in range(0, len(trials), 128):
        names, right, wrong = map(list, zip(*trials[b:b + 128]))
        photo, blank = read.photos(pixels(names)), read.blank(len(names))
        good, bad = read.scores(photo, right), read.scores(photo, wrong)
        wins["itc"] += (good[0] > bad[0]).tolist()
        wins["itm"] += (good[1] > bad[1]).tolist()
        # with no photo to look at, any preference comes from the words alone: men ride horses
        wins["itm_blank_photo"] += (read.scores(blank, right)[1] > read.scores(blank, wrong)[1]).tolist()
    n = len(trials)
    return dict(n=n, standard_error_at_chance=0.5 / n ** 0.5, right_order_preferred={k: sum(v) / n for k, v in wins.items()},
                sample=[dict(photo=p, right=r, wrong=w, **{k: v[j] for k, v in wins.items()})
                        for j, (p, r, w) in enumerate(trials)])


def grids(read, examples):
    """Every example photo against every example caption, then against the swapped ones."""
    names, right, swapped = zip(*examples)
    texts = list(right) + [c for c in swapped if c]
    v, i = read.photos(pixels(names))
    n = len(names)
    itc, itm = (torch.stack(x, 1).cpu() for x in zip(*[read.scores((v, i), [t] * n) for t in texts]))
    odds = (itc[:, :n] / read.model.tau.item()).masked_fill(torch.eye(n, dtype=torch.bool), -torch.inf).softmax(-1)
    return dict(photos=names, captions=texts, itc=itc.tolist(), itm=itm.tolist(), hard_negative_odds=odds.tolist(),
                tau=read.model.tau.item())


def inside(read, slow, name, caption, words):
    """For each word: the patches it looks at, and what the main and the momentum model guess when it is hidden."""
    photo, photo_m = read.photos(pixels([name])), slow.photos(pixels([name]))
    tokens, maps = read.attention(photo, caption)
    out = dict(photo=name, caption=caption, tokens=tokens, attention=maps.tolist(),
               photo_attention=read.photo_attention(pixels([name])).tolist(), hidden={})
    for word in words:
        k = tokens.index(word)
        out["hidden"][word] = dict(with_photo=read.guess(photo, caption, k), blank_photo=read.guess(read.blank(), caption, k),
                                   momentum_with_photo=slow.guess(photo_m, caption, k))
    return out


def soft_target(model, tokenizer, rows, seed=0, batch=128):
    """The batch row where the momentum model is most torn between the photo's own caption and another one."""
    pick = random.Random(seed).sample(rows, batch)
    names, captions = [n for n, _ in pick], [c[0] for _, c in pick]
    x = tokenizer(captions, padding=True, truncation=True, max_length=30, return_tensors="pt").to(DEV)
    i = model.momentum_model.encode_images(pixels(names).to(DEV))[1]
    t = model.momentum_model.encode_text(x.input_ids, x.attention_mask.bool())[1]
    p = (i @ t.T / model.tau).softmax(-1).cpu()
    label = torch.eye(batch)
    k = torch.minimum(p.diagonal(), p.masked_fill(label.bool(), 0).max(1).values).argmax().item()
    order = p[k].argsort(descending=True)[:5].tolist()
    if k not in order:
        order.append(k)
    return dict(photo=names[k], batch=batch, alpha=0.4, row=[
        dict(caption=captions[j], own=j == k, label=float(j == k), momentum=p[k, j].item(),
             target=0.6 * float(j == k) + 0.4 * p[k, j].item()) for j in order])


@torch.no_grad()
def main(name="tiny"):
    model, tokenizer, run = restore(name)
    read, slow = Reader(model, tokenizer), Reader(model, tokenizer, momentum=True)
    test, val = load_split("test"), load_split("val")
    n = 1000
    chance = {}
    for k in (1, 5, 10):
        chance[f"photo_to_caption@{k}"] = 1 - math.comb(5 * n - 5, k) / math.comb(5 * n, k)
        chance[f"caption_to_photo@{k}"] = k / n
    out = dict(settings=run["settings"], best_epoch=run["best_epoch"], minutes=run["minutes"],
               retrieval=dict(photos=n, chance=chance, **retrieval(model, tokenizer, test[:n], DEV)),
               word_order=word_order(read, test + val[1000:]),
               grids=grids(read, EXAMPLES),
               inside=[inside(read, slow, *EXAMPLES[0][:2], ["dog", "chasing", "sheep"]),
                       inside(read, slow, *EXAMPLES[3][:2], ["man", "riding", "white", "horse"])],
               soft_target=soft_target(model, tokenizer, test))
    print(json.dumps(out["retrieval"], indent=1), {k: v for k, v in out["word_order"].items() if k != "sample"})
    for photo, itc, itm in zip(EXAMPLES, out["grids"]["itc"], out["grids"]["itm"]):
        print(photo[1], "| itc", [round(v, 2) for v in itc], "| itm", [round(v, 2) for v in itm])
    print(out["grids"]["captions"], json.dumps([x["hidden"] for x in out["inside"]]), json.dumps(out["soft_target"], indent=1))
    (COCO / "runs" / name / "evaluation.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
