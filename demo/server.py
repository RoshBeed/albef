"""The demo page, as a container: the contrastive and matching scores of a photo and a few captions, side by side.

The first run downloads the trained model from Hugging Face into /models. Photos are read in memory and never stored.

Settings (environment variables):
  ALBEF_REPO   Hugging Face repo with the trained weights
  ALBEF_MODEL  folder in that repo: base (full size) or tiny
  ALBEF_DIR    a local folder made by scripts/export_hf.py, instead of Hugging Face
"""
import base64, functools, io, json, os, threading, time, traceback, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener
from safetensors.torch import load_file
from transformers import AutoTokenizer

from albef import load, paper_names
from data import whole_photo
from reader import SIZE, Reader

register_heif_opener()                            # iPhone photos

REPO = os.environ.get("ALBEF_REPO", "roshbeed/albef")
MODEL = os.environ.get("ALBEF_MODEL", "tiny")
PORT = int(os.environ.get("PORT", 8000))
MAX_BYTES = 60_000_000
MAX_CAPTIONS, MAX_CHARS = 10, 200
HERE = Path(__file__).parent
SAMPLES = json.loads((HERE / "samples.json").read_text())

ALBEF = None
FAILED = None                                     # why loading failed, shown on the page


class BadInput(Exception):
    pass


def start():
    global ALBEF, FAILED
    t0 = time.time()
    try:
        folder = os.environ.get("ALBEF_DIR") or f"{snapshot_download(REPO, allow_patterns=f'{MODEL}/*')}/{MODEL}"
        model = load(f"{folder}/image", f"{folder}/text", pretrained=False, queue=1)
        missing, unexpected = model.load_state_dict(paper_names(load_file(f"{folder}/model.safetensors")), strict=False)
        # only training needs the momentum model and the queue, and the word guesses share the embeddings' weights
        lost = [k for k in missing if not k.startswith(("momentum_model.", "queue_")) and "decoder.weight" not in k]
        if lost or unexpected:
            raise RuntimeError(f"the weights don't fit the model: {lost + unexpected}")
        ALBEF = Reader(model, AutoTokenizer.from_pretrained(f"{folder}/text"))
    except Exception as e:
        traceback.print_exc()
        FAILED = f"The model didn't load: {e}"
        return
    print(f"ready after {time.time() - t0:.0f}s: open http://localhost:{PORT}", flush=True)
    for k in range(len(SAMPLES)):                 # so they open at once
        try:
            sample(k)
        except OSError as e:
            print(f"couldn't fetch the sample photo {SAMPLES[k]['name']}, will try again when it's asked for: {e}", flush=True)


def data_url(im, kind):
    buf = io.BytesIO()
    im.save(buf, kind, quality=85)                # PNG ignores the quality
    return f"data:image/{kind.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def photo(data):
    """A preview, and what the model sees: the whole photo, squashed to a square. The page sends that with every question."""
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")   # phones store photos sideways
    except (UnidentifiedImageError, OSError):
        raise BadInput("That file doesn't look like a photo I can read.")
    seen = im.resize((256, 256), Image.BICUBIC).resize((SIZE, SIZE), Image.BICUBIC)      # in two steps, like COCO's
    im.thumbnail((1200, 1200))
    return dict(photo=data_url(seen, "PNG"), preview=data_url(im, "JPEG"), w=im.width, h=im.height)


@functools.cache                                  # COCO's server can take seconds, so each is fetched once
def sample(k):
    with urllib.request.urlopen(SAMPLES[k]["url"], timeout=30) as r:
        return photo(r.read())


def read_photo(body):
    try:
        im = Image.open(io.BytesIO(base64.b64decode(body["photo"].split(",", 1)[1])))
    except (KeyError, IndexError, ValueError, OSError):
        raise BadInput("Add the photo again.")
    return ALBEF.photos(whole_photo(im)[None])


def read_captions(captions):
    captions = [c for c in (str(c).strip() for c in captions) if c]
    if not captions or len(captions) > MAX_CAPTIONS or max(map(len, captions)) > MAX_CHARS:
        raise BadInput(f"Use 1 to {MAX_CAPTIONS} captions of up to {MAX_CHARS} characters each.")
    return captions


def compare(body):
    captions = read_captions(body["captions"])
    v, i = read_photo(body)
    n = len(captions)
    itc, itm = ALBEF.scores((v.expand(n, -1, -1), i.expand(n, -1)), captions)
    return [dict(text=c, itc=a, itm=b) for c, a, b in zip(captions, itc.tolist(), itm.tolist())]


def look(body):
    [caption] = read_captions([body["caption"]])
    words, maps = ALBEF.evidence(read_photo(body), caption)
    maps = maps / maps.amax((1, 2), keepdim=True).clamp(min=1e-12)           # the page only compares patches of one word
    return dict(words=words, maps=[[round(v, 4) for v in m.flatten().tolist()] for m in maps])


def guess(body):
    [caption] = read_captions([body["caption"]])
    k, n = int(body["position"]), ALBEF.captions([caption])[0].shape[1]
    if not 0 < k < n - 1:
        raise BadInput("Pick a word from the caption.")
    rows = lambda p: [dict(word=w, p=q) for w, q in ALBEF.guess(p, caption, k)]
    return dict(photo=rows(read_photo(body)), blank=rows(ALBEF.blank()))


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):                 # the page asks for the status while the model loads
        pass

    def do_GET(self):
        if self.path == "/":
            self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/status":
            self.reply(200, dict(ready=ALBEF is not None, error=FAILED, samples=SAMPLES))
        else:
            self.reply(404, dict(error="Not found"))

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > MAX_BYTES:
            self.close_connection = True
            return self.reply(413, dict(error="That photo is over 60 MB."))
        data = self.rfile.read(n)
        if ALBEF is None:
            return self.reply(503, dict(error=FAILED or "The model is still loading."))
        try:
            if self.path == "/api/photo":
                self.reply(200, photo(data))
            elif self.path in {f"/api/sample/{k}" for k in range(len(SAMPLES))}:
                self.reply(200, sample(int(self.path.rsplit("/", 1)[1])))
            elif self.path in ("/api/compare", "/api/look", "/api/guess"):
                self.reply(200, dict(compare=compare, look=look, guess=guess)[self.path[5:]](json.loads(data)))
            else:
                self.reply(404, dict(error="Not found"))
        except BadInput as e:
            self.reply(400, dict(error=str(e)))
        except Exception:
            traceback.print_exc()
            self.reply(500, dict(error="Something broke while running the model. The container's log has the details."))


if __name__ == "__main__":
    threading.Thread(target=start, daemon=True).start()
    print("starting. The first run downloads the model.", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
