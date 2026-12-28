"""Does a running container give sensible answers about the sample photos?

    uv run --no-project --with pillow,pillow-heif demo/check.py http://localhost:8000
"""
import io, json, sys, urllib.error, urllib.request

from PIL import Image
from pillow_heif import register_heif_opener

register_heif_opener()
URL = sys.argv[1]


def post(path, body=b""):
    body = body if isinstance(body, bytes) else json.dumps(body).encode()
    return json.load(urllib.request.urlopen(urllib.request.Request(URL + path, body), timeout=120))


samples = json.load(urllib.request.urlopen(f"{URL}/api/status"))["samples"]
for k, s in enumerate(samples):
    photo = post(f"/api/sample/{k}")["photo"]
    out = post("/api/compare", dict(photo=photo, captions=s["captions"] + ["a bowl of soup"]))
    print(s["name"], [(r["text"], round(r["itc"], 3), round(r["itm"], 3)) for r in out])
    right, soup = out[0], out[-1]
    assert right["itc"] > soup["itc"] and right["itm"] > soup["itm"]      # captions with one detail changed aren't checked: small models miss some

caption = samples[0]["captions"][0]
photo = post("/api/sample/0")["photo"]
out = post("/api/look", dict(photo=photo, caption=caption))
assert "".join(out["words"][1:-1]).replace("##", "") == caption.replace(" ", "") and all(len(m) == 14 * 14 and min(m) >= 0 and max(m) == 1 for m in out["maps"][1:-1])
out = post("/api/guess", dict(photo=photo, caption=caption, position=5))
print("hidden word:", caption.split()[4], out)
assert len(out["photo"]) == len(out["blank"]) == 5 and out["photo"] != out["blank"]

# a sideways JPEG with a rotation flag and a HEIC, as phones make them, must score like the original photo
raw = urllib.request.urlopen(samples[0]["url"], timeout=60).read()
im = Image.open(io.BytesIO(raw)).convert("RGB")
ex = Image.Exif(); ex[0x0112] = 6
jpg, heic = io.BytesIO(), io.BytesIO()
im.transpose(Image.ROTATE_90).save(jpg, "JPEG", quality=95, exif=ex)
im.save(heic, "HEIF", quality=95)
want = post("/api/compare", dict(photo=post("/api/photo", raw)["photo"], captions=[caption]))[0]["itc"]
for f in (jpg, heic):
    out = post("/api/photo", f.getvalue())
    assert (out["w"], out["h"]) == im.size
    assert abs(post("/api/compare", dict(photo=out["photo"], captions=[caption]))[0]["itc"] - want) < 0.03
for path, bad in [("/api/photo", b"not a photo"), ("/api/compare", dict(photo=photo, captions=[])),
                  ("/api/guess", dict(photo=photo, caption=caption, position=0))]:
    try:
        post(path, bad)
    except urllib.error.HTTPError as e:
        assert e.code == 400
    else:
        raise AssertionError(f"accepted a bad {path}")
print("all checks passed")
