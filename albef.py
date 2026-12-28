"""ALBEF (Li et al., 2021): align a photo and a caption, then fuse them.

Follows https://github.com/salesforce/ALBEF/blob/main/models/model_pretrain.py, at any size. The official model is
load("facebook/deit-base-patch16-224", "google-bert/bert-base-uncased", queue=65536).
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_MODEL, TEXT_MODEL = "facebook/deit-tiny-patch16-224", "google/bert_uncased_L-4_H-256_A-4"
# Saved in PyTorch's old format, which can hold code, so only this exact version is loaded. It holds nothing but tensors.
OLD_FORMAT = {TEXT_MODEL: "387825ce42dbb39b87911cdf8e383ee3b25184f8"}


class FusionLayer(nn.Module):
    """A BERT layer with cross-attention added: each word queries the photo's patches."""

    def __init__(self, layer, d_img, config):
        super().__init__()
        self.layer = layer
        self.cross = nn.MultiheadAttention(config.hidden_size, config.num_attention_heads, kdim=d_img, vdim=d_img,
                                           dropout=config.attention_probs_dropout_prob, batch_first=True)
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.drop = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, y, z, mask, need_weights=False):
        y = self.layer.attention(y, mask)[0]                                              # words look at words
        looked, weights = self.cross(y, z, z, need_weights=need_weights, average_attn_weights=False)
        y = self.norm(y + self.drop(looked))                                              # words look at patches
        return self.layer.feed_forward_chunk(y), weights

    def with_weights(self, y, z, mask):
        """The same, but the output depends on the weights it returns, so they can have gradients. No dropout."""
        c = self.cross
        y = self.layer.attention(y, mask)[0]
        # PyTorch keeps the three in one matrix when words and patches are the same size
        three = c.q_proj_weight, c.k_proj_weight, c.v_proj_weight
        W_q, W_k, W_v = three if c.in_proj_weight is None else c.in_proj_weight.chunk(3)
        b_q, b_k, b_v = c.in_proj_bias.chunk(3)
        q, k, v = (F.linear(x, W, b).unflatten(-1, (c.num_heads, -1)).transpose(1, 2)
                   for x, W, b in ((y, W_q, b_q), (z, W_k, b_k), (z, W_v, b_v)))
        weights = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).softmax(-1)
        y = self.norm(y + c.out_proj((weights @ v).transpose(1, 2).flatten(2)))
        return self.layer.feed_forward_chunk(y), weights


class Encoders(nn.Module):
    """Everything the momentum model keeps a copy of. BERT is split: the first half reads, the second half fuses."""

    def __init__(self, vit, bert, d_e):
        super().__init__()
        d_img, d_txt, layers = vit.config.hidden_size, bert.config.hidden_size, bert.bert.encoder.layer
        half = len(layers) // 2
        self.image = vit
        self.embeddings = bert.bert.embeddings
        self.text = layers[:half]
        self.fusion = nn.ModuleList(FusionLayer(layer, d_img, bert.config) for layer in layers[half:])
        self.mlm = bert.cls
        self.W_i, self.W_t = nn.Linear(d_img, d_e), nn.Linear(d_txt, d_e)

    def read_photos(self, photos):
        z = self.image(pixel_values=photos).last_hidden_state                             # [CLS] and the patches
        return z, F.normalize(self.W_i(z[:, 0]), dim=-1)

    def read_captions(self, tokens, mask):
        y = self.embeddings(tokens)
        for layer in self.text:
            y = layer(y, mask[:, None, None])
        return y, F.normalize(self.W_t(y[:, 0]), dim=-1)

    def fuse(self, y, z, mask):
        for layer in self.fusion:
            y, _ = layer(y, z, mask[:, None, None])
        return y


def soft_cross_entropy(logits, targets):
    return -(targets * F.log_softmax(logits, dim=-1)).sum(-1).mean()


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

    @staticmethod
    def guess_words(encoders, tokens, mask, z, where):
        y, _ = encoders.read_captions(tokens, mask)
        return encoders.mlm(encoders.fuse(y, z, mask)[where])

    @staticmethod
    @torch.no_grad()
    def hard_negatives(sim):
        """One wrong answer per row. The higher it scores, the likelier it is to be drawn."""
        right = torch.eye(len(sim), dtype=torch.bool, device=sim.device)
        return torch.multinomial(sim.masked_fill(right, -torch.inf).softmax(-1), 1)[:, 0]

    def hide_words(self, tokens, mask):
        """BERT's masking: of the 15% picked, 80% become [MASK], 10% a random token and 10% stay the same."""
        picked = (torch.rand(tokens.shape, device=tokens.device) < self.p_mask) & mask
        picked[:, 0] = False                                                              # never [CLS]
        action = torch.rand(tokens.shape, device=tokens.device)
        words = torch.randint_like(tokens, self.main.embeddings.word_embeddings.num_embeddings)
        hidden = torch.where(picked & (action < 0.8), self.mask_id, tokens)
        return torch.where(picked & (action >= 0.9), words, hidden), picked

    @torch.no_grad()
    def update_momentum(self):
        for slow, main in zip(self.slow.parameters(), self.main.parameters()):
            slow.lerp_(main, 1 - self.momentum)

    @torch.no_grad()
    def update_queue(self, i_m, t_m):
        self.queue_i = torch.cat([i_m, self.queue_i])[:len(self.queue_i)]
        self.queue_t = torch.cat([t_m, self.queue_t])[:len(self.queue_t)]


def load(image_model=IMAGE_MODEL, text_model=TEXT_MODEL, pretrained=True, **settings):
    """ALBEF on top of a Hugging Face ViT and BERT. pretrained=False only takes their sizes, to load weights into."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModel, BertForMaskedLM
    if pretrained:
        vit = AutoModel.from_pretrained(image_model, add_pooling_layer=False, dtype=torch.float32)
        if text_model in OLD_FORMAT:
            file = hf_hub_download(text_model, "pytorch_model.bin", revision=OLD_FORMAT[text_model])
            bert = BertForMaskedLM.from_pretrained(None, config=AutoConfig.from_pretrained(text_model),
                                                   state_dict=torch.load(file, weights_only=False), dtype=torch.float32)
        else:
            bert = BertForMaskedLM.from_pretrained(text_model, dtype=torch.float32)
    else:
        vit = AutoModel.from_config(AutoConfig.from_pretrained(image_model), add_pooling_layer=False)
        bert = BertForMaskedLM(AutoConfig.from_pretrained(text_model))
    return ALBEF(vit, bert, **settings)
