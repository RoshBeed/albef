"""ALBEF (Li et al., 2021): align a photo and a caption, then fuse them. Names follow the paper.

Follows https://github.com/salesforce/ALBEF/blob/main/models/model_pretrain.py, at any size. The official model is
load("facebook/deit-base-patch16-224", "google-bert/bert-base-uncased", queue=65536).
"""
import copy
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_MODEL, TEXT_MODEL = "facebook/deit-tiny-patch16-224", "google/bert_uncased_L-4_H-256_A-4"
# Saved in PyTorch's old format, which can hold code, so only this exact version is loaded. It holds nothing but tensors.
OLD_FORMAT = {TEXT_MODEL: "387825ce42dbb39b87911cdf8e383ee3b25184f8"}


class MultimodalLayer(nn.Module):
    """A BERT layer with cross-attention added: each word queries the photo's patches."""

    def __init__(self, layer, d_img, config):
        super().__init__()
        self.layer = layer
        self.cross = nn.MultiheadAttention(config.hidden_size, config.num_attention_heads, kdim=d_img, vdim=d_img,
                                           dropout=config.attention_probs_dropout_prob, batch_first=True)
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.drop = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, w, v, mask, need_weights=False):
        w = self.layer.attention(w, mask)[0]                                              # words look at words
        looked, weights = self.cross(w, v, v, need_weights=need_weights, average_attn_weights=False)
        w = self.norm(w + self.drop(looked))                                              # words look at patches
        return self.layer.feed_forward_chunk(w), weights

    def with_weights(self, w, v, mask):
        """The same, but the output depends on the weights it returns, so they can have gradients. No dropout."""
        c = self.cross
        w = self.layer.attention(w, mask)[0]
        # PyTorch keeps the three in one matrix when words and patches are the same size
        three = c.q_proj_weight, c.k_proj_weight, c.v_proj_weight
        W_q, W_k, W_v = three if c.in_proj_weight is None else c.in_proj_weight.chunk(3)
        b_q, b_k, b_v = c.in_proj_bias.chunk(3)
        queries, keys, values = (F.linear(x, W, b).unflatten(-1, (c.num_heads, -1)).transpose(1, 2)
                                 for x, W, b in ((w, W_q, b_q), (v, W_k, b_k), (v, W_v, b_v)))
        weights = (queries @ keys.transpose(-1, -2) / keys.shape[-1] ** 0.5).softmax(-1)
        w = self.norm(w + c.out_proj((weights @ values).transpose(1, 2).flatten(2)))
        return self.layer.feed_forward_chunk(w), weights


class Encoders(nn.Module):
    """Everything the momentum model keeps a copy of. BERT is split: the first half reads, the second half fuses."""

    def __init__(self, vit, bert, d_e):
        super().__init__()
        d_img, d_txt, layers = vit.config.hidden_size, bert.config.hidden_size, bert.bert.encoder.layer
        half = len(layers) // 2
        self.image_encoder = vit
        self.embeddings = bert.bert.embeddings
        self.text_encoder = layers[:half]
        self.multimodal_encoder = nn.ModuleList(MultimodalLayer(layer, d_img, bert.config) for layer in layers[half:])
        self.mlm = bert.cls
        self.g_v, self.g_w = nn.Linear(d_img, d_e), nn.Linear(d_txt, d_e)

    def encode_images(self, images):
        v = self.image_encoder(pixel_values=images).last_hidden_state                     # [CLS] and the patches
        return v, F.normalize(self.g_v(v[:, 0]), dim=-1)

    def encode_text(self, tokens, mask):
        w = self.embeddings(tokens)
        for layer in self.text_encoder:
            w = layer(w, mask[:, None, None])
        return w, F.normalize(self.g_w(w[:, 0]), dim=-1)

    def fuse(self, w, v, mask):
        for layer in self.multimodal_encoder:
            w, _ = layer(w, v, mask[:, None, None])
        return w


def soft_cross_entropy(logits, targets):
    return -(targets * F.log_softmax(logits, dim=-1)).sum(-1).mean()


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

    @staticmethod
    def predict_words(encoders, tokens, mask, v, where):
        w, _ = encoders.encode_text(tokens, mask)
        return encoders.mlm(encoders.fuse(w, v, mask)[where])

    @staticmethod
    @torch.no_grad()
    def hard_negatives(sim):
        """One wrong answer per row. The higher it scores, the likelier it is to be drawn."""
        right = torch.eye(len(sim), dtype=torch.bool, device=sim.device)
        return torch.multinomial(sim.masked_fill(right, -torch.inf).softmax(-1), 1)[:, 0]

    def mask_words(self, tokens, mask):
        """BERT's masking: of the 15% picked, 80% become [MASK], 10% a random token and 10% stay the same."""
        picked = (torch.rand(tokens.shape, device=tokens.device) < self.p_mask) & mask
        picked[:, 0] = False                                                              # never [CLS]
        action = torch.rand(tokens.shape, device=tokens.device)
        words = torch.randint_like(tokens, self.base_model.embeddings.word_embeddings.num_embeddings)
        masked = torch.where(picked & (action < 0.8), self.mask_id, tokens)
        return torch.where(picked & (action >= 0.9), words, masked), picked

    @torch.no_grad()
    def update_momentum(self):
        for p_m, p in zip(self.momentum_model.parameters(), self.base_model.parameters()):
            p_m.lerp_(p, 1 - self.momentum)

    @torch.no_grad()
    def update_queue(self, i_m, t_m):
        self.queue_i = torch.cat([i_m, self.queue_i])[:len(self.queue_i)]
        self.queue_t = torch.cat([t_m, self.queue_t])[:len(self.queue_t)]


def paper_names(weights):
    """Weights saved before the code took the paper's names, under the names it has now. Newer ones pass unchanged."""
    model = {"main": "base_model", "slow": "momentum_model"}
    part = {"image": "image_encoder", "text": "text_encoder", "fusion": "multimodal_encoder", "W_i": "g_v", "W_t": "g_w"}
    return {re.sub(r"^(main|slow)\.(\w+)", lambda m: f"{model[m[1]]}.{part.get(m[2], m[2])}", k): v for k, v in weights.items()}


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
