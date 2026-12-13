"""Gradio demo: Arabic handwritten letter classifier, improved CNN (28 letters AHCD, or 18 letters AHAWP).

Run from the project root:
    python app.py
Then open http://127.0.0.1:7860
"""
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).parent
ALL_28 = "All 28 letters (AHCD)"
BASE_18 = "18 base letters (AHAWP)"
# Class order is the training label order. AHCD labels 1..28 follow the Arabic alphabet.
# AHAWP collects one shape for letters that differ only by dots, so it has 18 classes.
NAMES = {
    ALL_28: ["alif", "beh", "teh", "theh", "jeem", "hah", "khah", "dal", "thal", "raa", "zay", "seen",
             "sheen", "sad", "dad", "tah", "zah", "ain", "ghain", "feh", "qaf", "kaf", "lam", "meem",
             "noon", "heh", "waw", "yaa"],
    BASE_18: ["ain", "alif", "beh", "dal", "feh", "heh", "jeem", "kaf", "lam",
              "meem", "noon", "qaf", "raa", "sad", "seen", "tah", "waw", "yaa"],
}
GLYPHS = dict(zip(NAMES[ALL_28], "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"))
# AHCD letters are small inside the 32x32 frame and their size varies by letter. An upload does not
# say which size applies, so the 28-letter models score several and the results are averaged.
AHCD_SIZES = (17, 12, 14, 20)  # long side in pixels; the first one is shown in the preview
WORK = 512  # long side used for cleanup, so kernel sizes mean the same for every upload

# Each experiment trained seeds 1, 2 and 3; averaging all three is more accurate than any one choice.
MODELS = {name: [tf.keras.models.load_model(ROOT / folder / f"improved_seed{seed}" / "model.keras", compile=False)
                 for seed in (1, 2, 3)]
          for name, folder in {ALL_28: "04_paper_architecture_improvement_on_paper_dataset",
                               BASE_18: "03_paper_architecture_improvement_on_our_dataset"}.items()}


# ---------------------------------------------------------------- preprocessing

def _to_gray(image):
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[-1] == 4:  # transparency -> white paper
        alpha = image[..., 3:4] / 255.0
        image = (image[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    if image.ndim == 3:
        image = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)
    scale = WORK / max(image.shape)
    size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def _ink_is_light(gray):
    """Ink is the thing that differs from its local background; the sign gives the polarity."""
    diff = gray.astype(np.int16) - cv2.medianBlur(gray, 127)
    h, w = gray.shape
    diff = diff[h // 10:h - h // 10, w // 10:w - w // 10]  # ignore outer borders/margins
    return diff[diff > 40].sum() > -diff[diff < -40].sum()


def _drop_frames_and_specks(mask):
    h, w = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = list(range(1, count))
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    frames = []
    for i in keep:
        x, y, bw, bh = stats[i, :4]
        surround = np.mean(edge == i) > 0.5
        line = (bw > 0.9 * w and bh < 0.05 * h) or (bh > 0.9 * h and bw < 0.05 * w)
        box = False
        if bw > 0.7 * w and bh > 0.7 * h:  # outline rectangle: pixels hug its own bounding box
            ys, xs = np.nonzero(labels[y:y + bh, x:x + bw] == i)
            box = np.mean(np.minimum(np.minimum(xs, bw - 1 - xs) / bw,
                                     np.minimum(ys, bh - 1 - ys) / bh) < 0.08) > 0.9
        if surround or line or box:
            frames.append(i)
    if len(frames) < len(keep):  # never delete the only thing on the page
        keep = [i for i in keep if i not in frames]
    if keep:
        largest = max(stats[i, cv2.CC_STAT_AREA] for i in keep)
        keep = [i for i in keep if stats[i, cv2.CC_STAT_AREA] >= max(12, 0.02 * largest)]
        # Drop small scraps cut off by the image edge and far from the letter (part of a neighbouring picture).
        main = max(keep, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        mx, my, mw, mh = stats[main, :4]
        def scrap(i):
            x, y, bw, bh, area = stats[i]
            gap = max(mx - x - bw, x - mx - mw, my - y - bh, y - my - mh)
            on_border = x == 0 or y == 0 or x + bw == w or y + bh == h
            return on_border and area < 0.1 * largest and gap > 0.25 * max(mw, mh)
        keep = [i for i in keep if not scrap(i)]
    return np.isin(labels, keep).astype(np.uint8)


def _fill_outlines(mask, size):
    """Fill holes of outlined/hollow letters (long narrow bands, outlined dots); letter loops stay open."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - mask, connectivity=4)
    dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    h, w = mask.shape
    _, parts, part_stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if x == 0 or y == 0 or x + bw == w or y + bh == h:
            continue
        width = 2 * dist[labels == i].max()
        # A hole inside a dot-sized mark: look up the stroke pixel left of the hole's first pixel.
        row = y + int(np.argmax(labels[y:y + bh, x] == i))
        dot = max(part_stats[parts[row, x - 1], 2:4]) <= 0.2 * size
        if dot or (width <= 0.2 * size and area / width ** 2 > 3.5):
            mask[labels == i] = 1
    return mask


def clean_image(image, stroke_ratio=3.5 / 52):
    """Turn any upload into what the dataset looks like: dark gray ink on plain white."""
    gray = _to_gray(image)
    if _ink_is_light(gray):
        gray = 255 - gray
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # Black-hat removes paper colour, shadows and large coloured areas, leaving stroke darkness.
    darkness = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((85, 85), np.uint8))
    if darkness.max() < 40:
        raise ValueError("No ink found. Draw or upload one letter.")
    otsu, _ = cv2.threshold(darkness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    strokes = _drop_frames_and_specks((darkness > max(otsu, 30)).astype(np.uint8))
    if not strokes.any():
        raise ValueError("No ink found. Draw or upload one letter.")

    _, _, bw, bh = cv2.boundingRect(strokes)
    size = max(bw, bh)
    ellipse = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    mask = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, ellipse(5))
    mask = _fill_outlines(mask, size)

    # Bring the stroke width to the dataset's (stroke_ratio = stroke width / letter size): thick
    # brushes and bold print otherwise change the prediction (a heavy beh reads as yaa).
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    ridge = dist[(dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3))))]
    stroke, target = 2 * np.median(ridge), stroke_ratio * size
    if stroke < 0.8 * target:
        mask = cv2.dilate(mask, ellipse(int(target - stroke) | 1))
    elif stroke > 1.25 * target:
        thin = cv2.erode(mask, ellipse(int(stroke - target) | 1))
        count, labels = cv2.connectedComponents(mask)
        lost = np.setdiff1d(np.arange(1, count), labels[thin > 0])  # never erase a small dot
        mask = thin | np.isin(labels, lost).astype(np.uint8)

    peak = np.percentile(darkness[strokes > 0], 90)
    ink = np.where(strokes > 0, np.clip(darkness / peak, 0, 1), 1.0) * mask
    return 1.0 - 0.85 * ink.astype("float32")


def _ahcd_frame(gray, size):
    """AHCD layout: white ink on black, values 0..1, letter centred in 32x32 with its long side = size."""
    ink = np.clip((1 - gray) / 0.85, 0, 1)
    x, y, w, h = cv2.boundingRect((ink > 0.1).astype(np.uint8))
    scale = size / max(w, h)
    w2, h2 = max(1, round(w * scale)), max(1, round(h * scale))
    frame = np.zeros((32, 32), np.float32)
    left, top = (32 - w2) // 2, (32 - h2) // 2
    frame[top:top + h2, left:left + w2] = cv2.resize(ink[y:y + h, x:x + w], (w2, h2), interpolation=cv2.INTER_AREA)
    return frame[..., None]


def preprocess(image, letters=ALL_28):
    """Cleanup, then the training layout of the chosen dataset. Returns a batch of model inputs."""
    if letters == ALL_28:  # AHCD strokes are about 2 px wide on a 17 px letter
        gray = clean_image(image, stroke_ratio=2 / 17)
        return np.stack([_ahcd_frame(gray, size) for size in AHCD_SIZES])
    # AHAWP: the exact training steps of folder 03: crop ink -> resize_with_pad 52 -> 64x64 canvas.
    gray = clean_image(image)
    ys, xs = np.where(gray < 0.95)
    top, bottom = max(0, ys.min() - 1), min(gray.shape[0], ys.max() + 2)
    left, right = max(0, xs.min() - 1), min(gray.shape[1], xs.max() + 2)
    ink = 1.0 - gray[top:bottom, left:right]
    ink = tf.image.resize_with_pad(ink[..., None], 52, 52, method="bilinear", antialias=True).numpy()
    ink = np.pad(ink, ((6, 6), (6, 6), (0, 0)), constant_values=0)
    return np.clip(1.0 - ink, 0, 1).astype("float32")[None]  # dark on white; the model inverts inside


# ---------------------------------------------------------------- inference + rendering

def _placeholder(message):
    return f'<div class="result empty"><div class="glyph" lang="ar" aria-hidden="true">ع</div><p>{message}</p></div>'


EMPTY = _placeholder("Draw a letter or upload a photo of one.")


def render(probs, names):
    top = np.argsort(probs)[::-1][:5]
    rows = "".join(
        f'<li><span class="g" lang="ar">{GLYPHS[names[i]]}</span><span class="n">{names[i]}</span>'
        f'<span class="track"><span style="width:{probs[i]:.1%}"></span></span>'
        f'<span class="p">{probs[i]:.1%}</span></li>' for i in top)
    best = names[top[0]]
    return (f'<div class="result" aria-live="polite"><div class="glyph" lang="ar" dir="rtl">{GLYPHS[best]}</div>'
            f'<h2>{best}</h2><p>{probs[top[0]]:.1%} score</p><ol aria-label="Top 5">{rows}</ol></div>')


def classify(value, letters=ALL_28):
    if isinstance(value, dict):  # sketchpad
        value = value.get("composite")
    if value is None:
        return EMPTY, None
    try:
        batch = preprocess(value, letters)
    except ValueError as error:
        return _placeholder(str(error)), None
    probs = np.mean([model(batch, training=False).numpy() for model in MODELS[letters]], axis=(0, 1))
    shown = (batch[0, ..., 0] * 255).astype(np.uint8)
    zoom = 192 // shown.shape[0]
    return render(probs, NAMES[letters]), shown.repeat(zoom, 0).repeat(zoom, 1)


# ---------------------------------------------------------------- UI

HEAD = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
        'family=Noto+Naskh+Arabic:wght@700&family=Readex+Pro:wght@300;400;600&display=swap">'
        # The sketchpad opens with no tool selected; pick the brush so drawing works immediately.
        '<script>new MutationObserver(() => document.querySelectorAll('
        '\'button[aria-label="Brush"]:not([data-picked])\').forEach(b => { b.dataset.picked = 1; '
        'setTimeout(() => b.click(), 300); })).observe(document, {childList: true, subtree: true});</script>')

CSS = """
:root, .dark {
  color-scheme: dark;
  --body-background-fill: #0d091a; --background-fill-primary: #17112b; --background-fill-secondary: #120d22;
  --block-background-fill: #17112b; --block-border-color: #35275f; --border-color-primary: #35275f;
  --body-text-color: #ece8f8; --body-text-color-subdued: #a79fc4;
  --block-label-background-fill: #221943; --block-label-text-color: #d9d0f5; --block-title-text-color: #d9d0f5;
  --color-accent: #8b5cf6; --color-accent-soft: #2a1d52;
  --button-primary-background-fill: linear-gradient(135deg, #8b5cf6, #a855f7);
  --button-primary-background-fill-hover: linear-gradient(135deg, #9d74f8, #b66ef9);
  --button-primary-text-color: #fff;
  --button-secondary-background-fill: #221943; --button-secondary-background-fill-hover: #2d2158;
  --button-secondary-text-color: #ece8f8; --input-background-fill: #120d22;
}
body, .gradio-container { background: #0d091a !important; font-family: 'Readex Pro', system-ui, sans-serif !important; }
.gradio-container { max-width: 1120px !important; margin: 0 auto !important; }
#title h1 { font-size: 2rem; font-weight: 600; margin: 0; }
#title p { color: #a79fc4; margin: .25rem 0 0; }
.glass { background: #17112b !important; border: 1px solid #4c338f !important; border-radius: 18px; padding: 14px;
         box-shadow: 0 0 28px rgba(139, 92, 246, .28); }
button.primary { box-shadow: 0 0 22px rgba(168, 85, 247, .45); }
button:focus-visible { outline: 2px solid #c4a6ff !important; outline-offset: 2px; }
.result { text-align: center; }
.result .glyph { font: 700 9rem/1.35 'Noto Naskh Arabic', serif; color: #fff; text-shadow: 0 0 38px #a855f7; }
.result.empty .glyph { color: #4c338f; text-shadow: none; }
.result h2 { margin: 0; font-size: 1.6rem; }
.result p { color: #a79fc4; margin: .2rem 0 1rem; }
.result ol { list-style: none; padding: 0; margin: 0; text-align: left; }
.result li { display: grid; grid-template-columns: 2rem 3.5rem 1fr 3.8rem; gap: .6rem; align-items: center; margin: .35rem 0 !important; }
.result .g { font: 700 1.3rem 'Noto Naskh Arabic', serif; text-align: center; }
.result .track { height: 8px; border-radius: 8px; background: #2a1d52; overflow: hidden; }
.result .track span { display: block; height: 100%; background: linear-gradient(90deg, #8b5cf6, #a855f7); }
.result .p { text-align: right; font-variant-numeric: tabular-nums; color: #c9c1e6; }
#letters h3 { font-size: 1rem; font-weight: 400; color: #a79fc4; }
#letters ul { display: flex; flex-wrap: wrap; gap: 8px; direction: rtl; list-style: none; padding: 0; }
#letters li { display: flex; align-items: center; gap: 8px; margin: 0 !important; padding: 4px 14px;
              border: 1px solid #4c338f; border-radius: 999px; background: #17112b; }
#letters b { font: 700 1.4rem 'Noto Naskh Arabic', serif; }
#letters span { font-size: .8rem; color: #a79fc4; }
#letters p { font-size: .85rem; color: #a79fc4; }
"""

ALPHABET = "".join(GLYPHS[name] for name in NAMES[ALL_28])


def title(letters):
    return ('<div id="title"><h1>Arabic handwritten letter classifier</h1>'
            f'<p>Write one isolated letter, one of the {len(NAMES[letters])} below. '
            'The prediction updates as you draw.</p></div>')


def pills(letters):
    names = sorted(NAMES[letters], key=lambda n: ALPHABET.index(GLYPHS[n]))
    note = ""
    if letters == BASE_18:
        note = ('<p>The AHAWP dataset groups letters that differ only by their dots under one base shape, so '
                '<bdi lang="ar">ت ث ح خ ذ ز ش ض ظ غ</bdi> are not separate classes. '
                'Switch to the 28-letter model to tell them apart.</p>')
    return (f'<div id="letters"><h3>The {len(names)} letters this model knows</h3><ul>'
            + "".join(f'<li><b lang="ar">{GLYPHS[n]}</b><span>{n}</span></li>' for n in names)
            + f"</ul>{note}</div>")


with gr.Blocks(title="Arabic letter classifier") as demo:
    header = gr.HTML(title(ALL_28))
    choice = gr.Radio([ALL_28, BASE_18], value=ALL_28, label="Model")
    with gr.Row(equal_height=False):
        with gr.Column(scale=6, elem_classes="glass"):
            with gr.Tabs():
                with gr.Tab("Draw") as draw_tab:
                    pad = gr.Sketchpad(
                        type="numpy", image_mode="RGBA", show_label=False, sources=(), transforms=(),
                        layers=False, canvas_size=(500, 500), height=560,
                        brush=gr.Brush(default_size=16, colors=["#1a1a1a"], color_mode="fixed"))
                with gr.Tab("Upload") as upload_tab:
                    upload = gr.Image(type="numpy", image_mode="RGBA", sources=["upload", "clipboard"],
                                      label="Photo or scan of one letter", height=560)
            with gr.Row():
                clear = gr.Button("Clear")
                button = gr.Button("Classify", variant="primary")
        with gr.Column(scale=4, elem_classes="glass"):
            result = gr.HTML(EMPTY)
            preview = gr.Image(label="Model input preview (what the CNN sees)", height=240,
                               interactive=False, buttons=[])
    guide = gr.HTML(pills(ALL_28))

    outputs = [result, preview]
    active = gr.State("draw")
    def classify_active(tab, drawn, image, letters):
        return classify(drawn if tab == "draw" else image, letters)

    def switch_model(tab, drawn, image, letters):
        return (title(letters), pills(letters), *classify_active(tab, drawn, image, letters))

    inputs = [active, pad, upload, choice]
    pad.change(classify, [pad, choice], outputs, trigger_mode="always_last", show_progress="hidden")
    upload.change(classify, [upload, choice], outputs, show_progress="minimal")
    draw_tab.select(lambda: "draw", None, active)
    upload_tab.select(lambda: "upload", None, active)
    button.click(classify_active, inputs, outputs)
    choice.change(switch_model, inputs, [header, guide, *outputs])
    # Returning None to the sketchpad leaves Gradio's editor stuck on "processing", so press its
    # own "Clear canvas" button instead, then pick the brush again.
    reset_pad = """() => {
        document.querySelector('button[aria-label="Clear canvas"]')?.click();
        setTimeout(() => document.querySelector('button[aria-label="Brush"]')?.click(), 400);
    }"""
    clear.click(lambda: (None, EMPTY, None), None, [upload, result, preview]).then(None, js=reset_pad)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Base(), css=CSS, head=HEAD)
