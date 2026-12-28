"""Ask a trained ALBEF about a photo and some captions."""
import torch

SIZE, GRID = 224, 14


class Reader:
    def __init__(self, model, tokenizer, momentum=False):
        self.model, self.tokenizer = model.eval(), tokenizer
        self.encoders = model.momentum_model if momentum else model.base_model
        self.device = model.tau.device

    @torch.no_grad()
    def photos(self, pixels):
        """The multimodal encoder's view of each photo ([CLS] and every patch), and the one vector ITC uses."""
        return self.encoders.encode_images(pixels.to(self.device))

    def blank(self, n=1):
        return self.photos(torch.zeros(n, 3, SIZE, SIZE))

    def captions(self, texts):
        x = self.tokenizer(texts, padding=True, truncation=True, max_length=30, return_tensors="pt").to(self.device)
        return x.input_ids, x.attention_mask.bool()

    @torch.no_grad()
    def scores(self, photo, texts):
        """Photo k with caption k: the ITC cosine, and the ITM probability that they match."""
        v, i = photo
        tokens, mask = self.captions(texts)
        w, t = self.encoders.encode_text(tokens, mask)
        return (i * t).sum(-1), self.model.itm(self.encoders.fuse(w, v, mask)[:, 0]).softmax(-1)[:, 1]

    @torch.no_grad()
    def attention(self, photo, text):
        """The caption's tokens, and how much each takes from each patch: (layer, token, 14, 14), averaged over heads."""
        tokens, mask = self.captions([text])
        w, _ = self.encoders.encode_text(tokens, mask)
        maps = []
        for layer in self.encoders.multimodal_encoder:
            w, weights = layer(w, photo[0], mask[:, None, None], need_weights=True)
            maps.append(weights[0].mean(0)[:, 1:].reshape(-1, GRID, GRID))         # without the photo's own [CLS]
        return self.tokenizer.convert_ids_to_tokens(tokens[0]), torch.stack(maps)

    def evidence(self, photo, text):
        """The caption's tokens, and the patches that help guess each one when it's hidden: (token, 14, 14).

        Grad-CAM, as in the ALBEF paper: the last layer's attention, times how much more likely the word gets when the
        attention goes up. Attention alone also shows patches the word looks at without using them.
        """
        tokens, mask = self.captions([text])
        n, every = tokens.shape[1], torch.arange(tokens.shape[1], device=self.device)
        masked, mask, v = tokens.repeat(n, 1), mask.expand(n, -1), photo[0].expand(n, -1, -1)
        masked[every, every] = self.model.mask_id                           # row k hides token k
        *early, last = self.encoders.multimodal_encoder
        with torch.no_grad():
            w, _ = self.encoders.encode_text(masked, mask)
            for layer in early:
                w, _ = layer(w, v, mask[:, None, None])
        with torch.enable_grad():
            w, weights = last.with_weights(w, v, mask[:, None, None])
            right = self.encoders.mlm(w[every, every]).log_softmax(-1)[every, tokens[0]].sum()
            slope, = torch.autograd.grad(right, weights)
        maps = (weights * slope.clamp(min=0)).detach()[every, :, every, 1:].mean(1)
        return self.tokenizer.convert_ids_to_tokens(tokens[0]), maps.reshape(n, GRID, GRID)

    @torch.no_grad()
    def photo_attention(self, pixels):
        """How much the photo's own [CLS] takes from each patch, in the image encoder's last layer. No caption involved."""
        vit = self.encoders.image_encoder
        vit.set_attn_implementation("eager")                                # the fast version doesn't return its weights
        w = vit(pixel_values=pixels.to(self.device), output_attentions=True).attentions[-1]
        vit.set_attn_implementation("sdpa")
        return w[0].mean(0)[0, 1:].reshape(GRID, GRID)

    @torch.no_grad()
    def guess(self, photo, text, position, k=5):
        """Hide one token of the caption: the k likeliest words for the gap, with their probabilities."""
        tokens, mask = self.captions([text])
        where = torch.zeros_like(mask)
        where[0, position] = True
        masked = tokens.masked_fill(where, self.model.mask_id)
        p, ids = self.model.predict_words(self.encoders, masked, mask, photo[0], where)[0].softmax(-1).topk(k)
        return list(zip(self.tokenizer.convert_ids_to_tokens(ids), p.tolist()))
