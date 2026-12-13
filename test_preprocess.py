"""Self-check: messy versions of one drawing must reach the model looking like the clean one.

Run: python test_preprocess.py
"""
import cv2
import numpy as np

from app import EMPTY, GLYPHS, MODELS, NAMES, classify, preprocess


def letter(ink=20, paper=(255, 255, 255), width=14):
    """A 'beh'-like bowl with a dot below."""
    image = np.full((400, 400, 3), paper, np.uint8)
    points = np.array([[90, 160], [110, 220], [290, 220], [310, 150]])
    cv2.polylines(image, [points], False, (ink,) * 3, width, cv2.LINE_AA)
    cv2.circle(image, (200, 270), 12, (ink,) * 3, -1, cv2.LINE_AA)
    return image



framed = letter()
cv2.rectangle(framed, (10, 10), (390, 390), (0, 0, 0), 5)
canvas = np.dstack([letter(), 255 - letter()[..., 0]])  # sketchpad: transparent background
shifted = np.full((1200, 1600, 3), 255, np.uint8)
shifted[20:420, 1150:1550] = letter()
scrap = letter()
cv2.circle(scrap, (399, 399), 18, (20,) * 3, -1)  # part of a neighbouring picture
cases = {
    "coloured paper": letter(paper=(120, 180, 230)),
    "white on black": 255 - letter(),
    "outer frame": framed,
    "transparent canvas": canvas,
    "off-centre": shifted,
    "cut-off scrap": scrap,
}
outlined = letter()
points = np.array([[90, 160], [110, 220], [290, 220], [310, 150]])
cv2.polylines(outlined, [points], False, (255, 255, 255), 7, cv2.LINE_AA)  # hollow bowl

# AHCD layout: 32x32, white ink on black, 28 classes
clean = preprocess(letter())
assert clean.shape[1:] == (32, 32, 1) and clean.dtype == np.float32
for model in MODELS:
    assert model.input_shape[1:] == clean.shape[1:] and model.output_shape[-1] == 28
assert len(NAMES) == len(set(GLYPHS.values())) == 28
assert clean[0, 0, 0, 0] == 0 and clean[0].max() - clean[0].min() > 0.7
for name, image in {**cases, "thick brush": letter(width=40)}.items():
    difference = np.abs(preprocess(image) - clean).mean()
    assert difference < 0.05, f"{name}: model input differs from clean by {difference:.3f}"
for image in (letter(), outlined):
    html, preview = classify(image)
    assert "<h2>beh</h2>" in html and preview.shape == (192, 192)

for blank in (None, np.full((300, 300, 3), 255, np.uint8)):
    html, preview = classify({"composite": blank})
    assert preview is None and "result empty" in html
assert classify(None) == (EMPTY, None)
print("OK")
