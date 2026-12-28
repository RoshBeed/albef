"""Recall@K on held-out photos: ranked by the contrastive score alone, then with the matching score re-ranking the top."""
import torch

from data import open_photo, whole_photo


@torch.no_grad()
def encode(model, tokenizer, rows, device, batch=128):
    """Every photo and caption, read once: the vectors for ITC, and all the hidden states for the multimodal encoder."""
    v, i, w, t, masks = [], [], [], [], []
    for b in range(0, len(rows), batch):
        photos = torch.stack([whole_photo(open_photo(name)) for name, _ in rows[b:b + batch]]).to(device)
        out = model.base_model.encode_images(photos)
        v.append(out[0]); i.append(out[1])
    x = tokenizer([c for _, caps in rows for c in caps], padding="max_length", truncation=True, max_length=30,
                  return_tensors="pt").to(device)
    mask = x.attention_mask.bool()
    for b in range(0, len(mask), batch):
        out = model.base_model.encode_text(x.input_ids[b:b + batch], mask[b:b + batch])
        w.append(out[0]); t.append(out[1])
    return dict(v=torch.cat(v), i=torch.cat(i), w=torch.cat(w), t=torch.cat(t), mask=mask)


@torch.no_grad()
def rerank(model, e, sims, photos_first, k, batch=512):
    """The row's k best by ITC, in order of their ITM score."""
    top = sims.topk(k, dim=1).indices
    rows = torch.arange(len(top), device=top.device).repeat_interleave(k)
    photo, caption = (rows, top.flatten()) if photos_first else (top.flatten(), rows)
    scores = torch.cat([model.match(e["w"][c], e["v"][p], e["mask"][c]).softmax(-1)[:, 1]
                        for p, c in zip(photo.split(batch), caption.split(batch))])
    return top.gather(1, scores.view(-1, k).argsort(dim=1, descending=True))


def recall(photo_to_caption, caption_to_photo, n):
    """Each argument ranks the best answers per row. Every photo owns five captions in a row."""
    owner = torch.arange(n, device=photo_to_caption.device).repeat_interleave(5)
    mine = torch.arange(n, device=owner.device)[:, None]
    out = {}
    for k in (1, 5, 10):
        out[f"photo_to_caption@{k}"] = (owner[photo_to_caption[:, :k]] == mine).any(1).float().mean().item()
        out[f"caption_to_photo@{k}"] = (caption_to_photo[:, :k] == owner[:, None]).any(1).float().mean().item()
    return out


def retrieval(model, tokenizer, rows, device, k=32):
    was_training = model.training
    model.eval()
    e = encode(model, tokenizer, rows, device)
    sims = e["i"] @ e["t"].T
    itc = recall(sims.topk(10, 1).indices, sims.T.topk(10, 1).indices, len(rows))
    itm = recall(rerank(model, e, sims, True, k), rerank(model, e, sims.T, False, k), len(rows))
    model.train(was_training)
    return dict(itc=itc, itm=itm)
