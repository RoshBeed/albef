# ALBEF: letting the words look at the photo

[![Docker image](https://github.com/RoshBeed/albef/actions/workflows/docker.yml/badge.svg?branch=main)](https://github.com/RoshBeed/albef/actions/workflows/docker.yml)

A small [ALBEF](https://arxiv.org/abs/2107.07651), trained to see the architecture working and not to set records. It's the next step after [my CLIP](https://github.com/RoshBeed/clip).

CLIP turns a photo and a caption into one vector each before they meet. ALBEF lines those vectors up in the same way, and then lets every word look at every patch of the photo. It has all the parts of the [official model](https://github.com/salesforce/ALBEF): the three losses, the hard negatives, the momentum model with its soft targets, and the queue.

## The model

`main` holds the image encoder, the text encoder and the fusion encoder. `slow` is its momentum copy. BERT is split in two, and the second half gets cross-attention and does the fusion.

```python
class ALBEF(nn.Module):
    def __init__(self, vit, bert, d_e=256, tau=0.07, queue=4096, momentum=0.995, p_mask=0.15, mask_id=103):
        super().__init__()
        self.main = Encoders(vit, bert, d_e)
        self.itm = nn.Linear(bert.config.hidden_size, 2)
        self.tau = nn.Parameter(torch.tensor(tau))
        self.slow = copy.deepcopy(self.main).requires_grad_(False)                        # the momentum model
        self.momentum, self.p_mask, self.mask_id = momentum, p_mask, mask_id
        self.register_buffer("queue_i", F.normalize(torch.randn(queue, d_e), dim=-1))
        self.register_buffer("queue_t", F.normalize(torch.randn(queue, d_e), dim=-1))

    def forward(self, photos, tokens, mask, alpha=0.4):
        """One training step's three losses. mask is True for real tokens and False for padding."""
        with torch.no_grad():
            self.tau.clamp_(0.001, 0.5)
            self.update_momentum()
            z_m, i_m = self.slow.read_photos(photos)
            _, t_m = self.slow.read_captions(tokens, mask)
        z, i = self.main.read_photos(photos)
        y, t = self.main.read_captions(tokens, mask)

        itc, sim_i, sim_t = self.contrastive_loss(i, t, i_m, t_m, alpha)
        itm = self.matching_loss(y, z, mask, sim_i, sim_t)
        mlm = self.masked_word_loss(tokens, mask, z, z_m, alpha)
        self.update_queue(i_m, t_m)
        return itc, itm, mlm

    def contrastive_loss(self, i, t, i_m, t_m, alpha):
        """Align: each photo picks its caption, and each caption its photo, from this batch and the queue."""
        all_i, all_t = torch.cat([i_m, self.queue_i]), torch.cat([t_m, self.queue_t])
        sim_i, sim_t = i @ all_t.T / self.tau, t @ all_i.T / self.tau
        with torch.no_grad():
            label = torch.eye(*sim_i.shape, device=i.device)
            target_i = alpha * (i_m @ all_t.T / self.tau).softmax(-1) + (1 - alpha) * label
            target_t = alpha * (t_m @ all_i.T / self.tau).softmax(-1) + (1 - alpha) * label
        loss = (soft_cross_entropy(sim_i, target_i) + soft_cross_entropy(sim_t, target_t)) / 2
        return loss, sim_i[:, :len(i)], sim_t[:, :len(i)]

    def matching_loss(self, y, z, mask, sim_i, sim_t):
        """Fuse: does this caption go with this photo? One right pair and two hard wrong ones for each."""
        wrong_t, wrong_i = self.hard_negatives(sim_i), self.hard_negatives(sim_t)
        logits = self.match(torch.cat([y, y, y[wrong_t]]), torch.cat([z, z[wrong_i], z]),
                            torch.cat([mask, mask, mask[wrong_t]]))
        labels = torch.zeros(len(logits), dtype=torch.long, device=y.device)
        labels[:len(y)] = 1
        return F.cross_entropy(logits, labels)

    def masked_word_loss(self, tokens, mask, z, z_m, alpha):
        """Fill in the hidden words by looking at the photo."""
        hidden, picked = self.hide_words(tokens, mask)
        with torch.no_grad():
            target = (1 - alpha) * F.one_hot(tokens[picked], self.main.embeddings.word_embeddings.num_embeddings)
            target = target + alpha * self.guess_words(self.slow, hidden, mask, z_m, picked).softmax(-1)
        return soft_cross_entropy(self.guess_words(self.main, hidden, mask, z, picked), target)

    def match(self, y, z, mask):
        return self.itm(self.main.fuse(y, z, mask)[:, 0])
```

The rest is in [`albef.py`](albef.py), and the training loop is in [`scripts/train.py`](scripts/train.py).

## Try the demo

```bash
docker run --rm -p 8000:8000 roshb/albef
```

Then open http://localhost:8000. It scores your captions both ways, guesses a word when it's hidden, and shows which patches helped it guess that word.

![The demo on a photo of a dog chasing sheep. The patches that helped it guess the hidden word dog are on the dog.](figs/demo-dog.png)

## How well does it work?

DeiT-tiny reads the photo and a 4-layer BERT reads the caption, which is 17 million weights. It trained for 8 passes over COCO's 113,287 training photos, in 87 minutes on an M1 Max. These are the results on 1,000 test photos and their 5,000 captions:

| | Right caption first | Right photo first |
|---|---|---|
| Guessing | 0.1% | 0.1% |
| Contrastive score | 50.5% | 31.6% |
| Matching score, re-ranking the top 32 | 38.8% | 32.0% |

In the paper the matching score improves the ranking. Here it doesn't yet: it's worse at picking captions and about level at picking photos.

It also can't tell who is doing what. I took 349 captions like "a man riding a horse" and swapped the two things round. The matching score preferred the right order 55% of the time, where guessing gives 50% (the contrastive score managed 66%). In the demo above, the wrong way round scores higher.

Bigger encoders are the next thing to try. They only need two names changed:

```bash
uv run python scripts/train.py --name base --image-model facebook/deit-base-patch16-224 --text-model google-bert/bert-base-uncased
```

## Licence

[MIT](LICENSE) for the code. COCO and the pre-trained encoders have their own licences. The photo of the dog and the sheep is by [Elsie esq.](https://www.flickr.com/photos/elsie/6090229207/), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), shown here with the model's highlights drawn over it.
