# ALBEF: letting the words look at the photo

[![Docker image](https://github.com/RoshBeed/albef/actions/workflows/docker.yml/badge.svg?branch=main)](https://github.com/RoshBeed/albef/actions/workflows/docker.yml)

An [ALBEF](https://arxiv.org/abs/2107.07651) in two sizes, trained on one Mac to see the architecture working and not to set records. It's the next step after [my CLIP](https://github.com/RoshBeed/clip).

[Weights on Hugging Face](https://huggingface.co/roshbeed/albef) · [Training charts on Weights & Biases](https://forge.coreweave.com/wandb/roshbeed/albef/reports/ALBEF-on-COCO:-small-and-full-size--VmlldzoxODQ4NjI0NA==?accessToken=i45mbwneo5ah5dxp0h7l5wt02v344rioh7x7ynq3w3sx5m006fboxi0pnww56dm4) · [Docker image](https://hub.docker.com/r/roshb/albef)

CLIP turns a photo and a caption into one vector each before they meet. ALBEF lines those vectors up in the same way, and then lets every word look at every patch of the photo. It has all the parts of the [official model](https://github.com/salesforce/ALBEF): the three losses, the hard negatives, the momentum model with its soft targets, and the queue.

## The model

The names follow the paper. `base_model` holds the image encoder, the text encoder and the multimodal encoder, and `momentum_model` is its slowly updated copy. BERT is split in two: the first half is the text encoder, and the second half gets cross-attention and becomes the multimodal encoder. `v` is the photo's embeddings and `w` is the caption's.

```python
class ALBEF(nn.Module):
    def __init__(self, vit, bert, d_e=256, tau=0.07, queue=4096, momentum=0.995, p_mask=0.15, mask_id=103):
        super().__init__()
        self.base_model = Encoders(vit, bert, d_e)
        self.itm = nn.Linear(bert.config.hidden_size, 2)
        self.tau = nn.Parameter(torch.tensor(tau))
        self.momentum_model = copy.deepcopy(self.base_model).requires_grad_(False)
        self.momentum, self.p_mask, self.mask_id = momentum, p_mask, mask_id
        self.register_buffer("queue_i", F.normalize(torch.randn(queue, d_e), dim=-1))
        self.register_buffer("queue_t", F.normalize(torch.randn(queue, d_e), dim=-1))

    def forward(self, images, tokens, mask, alpha=0.4):
        """One training step's three losses. mask is True for real tokens and False for padding."""
        with torch.no_grad():
            self.tau.clamp_(0.001, 0.5)
            self.update_momentum()
            v_m, i_m = self.momentum_model.encode_images(images)
            _, t_m = self.momentum_model.encode_text(tokens, mask)
        v, i = self.base_model.encode_images(images)
        w, t = self.base_model.encode_text(tokens, mask)

        itc, sim_i2t, sim_t2i = self.itc_loss(i, t, i_m, t_m, alpha)
        itm = self.itm_loss(w, v, mask, sim_i2t, sim_t2i)
        mlm = self.mlm_loss(tokens, mask, v, v_m, alpha)
        self.update_queue(i_m, t_m)
        return itc, itm, mlm

    def itc_loss(self, i, t, i_m, t_m, alpha):
        """Align: each photo picks its caption, and each caption its photo, from this batch and the queue."""
        all_i, all_t = torch.cat([i_m, self.queue_i]), torch.cat([t_m, self.queue_t])
        sim_i2t, sim_t2i = i @ all_t.T / self.tau, t @ all_i.T / self.tau
        with torch.no_grad():
            y = torch.eye(*sim_i2t.shape, device=i.device)                                # the ground truth
            q_i2t, q_t2i = (i_m @ all_t.T / self.tau).softmax(-1), (t_m @ all_i.T / self.tau).softmax(-1)      # pseudo-targets
        loss = (soft_cross_entropy(sim_i2t, alpha * q_i2t + (1 - alpha) * y) +
                soft_cross_entropy(sim_t2i, alpha * q_t2i + (1 - alpha) * y)) / 2
        return loss, sim_i2t[:, :len(i)], sim_t2i[:, :len(i)]

    def itm_loss(self, w, v, mask, sim_i2t, sim_t2i):
        """Fuse: does this caption go with this photo? One right pair and two hard wrong ones for each."""
        wrong_t, wrong_i = self.hard_negatives(sim_i2t), self.hard_negatives(sim_t2i)
        logits = self.match(torch.cat([w, w, w[wrong_t]]), torch.cat([v, v[wrong_i], v]),
                            torch.cat([mask, mask, mask[wrong_t]]))
        labels = torch.zeros(len(logits), dtype=torch.long, device=w.device)
        labels[:len(w)] = 1
        return F.cross_entropy(logits, labels)

    def mlm_loss(self, tokens, mask, v, v_m, alpha):
        """Predict the masked words by looking at the photo."""
        masked, picked = self.mask_words(tokens, mask)
        with torch.no_grad():
            y = F.one_hot(tokens[picked], self.base_model.embeddings.word_embeddings.num_embeddings)
            q = self.predict_words(self.momentum_model, masked, mask, v_m, picked).softmax(-1)                 # pseudo-targets
        return soft_cross_entropy(self.predict_words(self.base_model, masked, mask, v, picked), alpha * q + (1 - alpha) * y)

    def match(self, w, v, mask):
        return self.itm(self.base_model.fuse(w, v, mask)[:, 0])
```

The rest is in [`albef.py`](albef.py), and the training loop is in [`scripts/train.py`](scripts/train.py).

## Try the demo

```bash
docker run --rm -p 8000:8000 roshb/albef
```

Then open http://localhost:8000. It scores your captions both ways, guesses a word when it's hidden, and shows which patches helped it guess that word. The first run downloads the full-size model's weights (420 MB). Add `-e ALBEF_MODEL=tiny` for the small one.

![The demo on a photo of a dog herding sheep. The patches that helped it guess the hidden word dog are on the dog.](figs/demo-dog.png)

It gets things wrong too. Here the dog is chasing the sheep, but the matching score prefers the swapped caption, and "sheep" lights up the dog:

![The demo on a photo of a dog chasing sheep. The patches that helped it guess the hidden word sheep are on the dog.](figs/demo-miss.png)

## How well does it work?

| | Photo encoder | Text and fusion | Weights | Training on an M1 Max |
|---|---|---|---|---|
| `tiny` | DeiT-tiny | 4-layer BERT | 17 million | 8 passes, 87 minutes |
| `base` | DeiT-base | BERT-base | 210 million | 7 passes, 12.6 hours |

Both trained on COCO's 113,287 training photos. These are the results on 1,000 test photos and their 5,000 captions:

| | Right caption first | Right photo first |
|---|---|---|
| Guessing | 0.1% | 0.1% |
| `tiny`, contrastive score | 50.5% | 31.6% |
| `tiny`, matching score | 38.8% | 32.0% |
| `base`, contrastive score | 66.0% | 53.2% |
| `base`, matching score | 65.9% | 55.4% |

The matching score re-ranks the contrastive score's top 32. In the paper that improves the ranking. In `base` it helps a little with picking photos and makes no difference to picking captions, and in `tiny` it's worse at captions.

Neither size can tell who is doing what. I took 349 captions like "a man riding a horse" and swapped the two things round. The matching score preferred the right order 55% of the time in `tiny` and 51% in `base`, where guessing gives 50%. The contrastive score managed 66% and 59%.

To train `base` yourself:

```bash
uv run python scripts/train.py --name base --image-model facebook/deit-base-patch16-224 --text-model google-bert/bert-base-uncased --epochs 7 --batch 48 --lr 1e-4 --warmup 1000
```

## Licence

[MIT](LICENSE) for the code. COCO and the pre-trained encoders have their own licences. The photos are by [Arbutus](https://www.flickr.com/photos/arbutusridge/8673576150/) and [Les Chatfield](https://www.flickr.com/photos/elsie/6090229207/), both [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), shown here with the model's highlights drawn over them.
