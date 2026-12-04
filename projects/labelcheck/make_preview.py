"""Render the portfolio preview from the first held-out test design."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from labelcheck import prediction, sample

root = Path(__file__).resolve().parent
(root / "examples").mkdir(exist_ok=True)
metrics = json.loads((root / "artifacts/metrics.json").read_text())
model = json.loads((root / "artifacts/model.json").read_text())
canvas = Image.new("RGB", (1080, 630), "#eef3fa")
draw = ImageDraw.Draw(canvas)
dark, secondary, green = "#15243b", "#455975", "#08634f"


def txt(x, y, s, size, fill=dark):
    draw.text((x, y), s, fill=fill, font=ImageFont.load_default(size=size))


txt(46, 28, "LabelCheck", 50)
txt(49, 96, "Computer vision / Blur detection for product-label photos", 22, secondary)
idx = metrics["test_designs"][0]
for i, (label, name) in enumerate([(0, "sharp"), (1, "blurred")]):
    im = sample(idx, 0, label)
    im.save(root / "examples" / f"{name}.png")
    score = prediction(im, model)
    x = 46 + i * 501
    draw.rounded_rectangle((x, 156, x + 484, 498), 20, fill="white")
    canvas.paste(im.resize((440, 264), Image.Resampling.BICUBIC), (x + 22, 175))
    txt(x + 22, 452, f"Model prediction: {score['prediction'].upper()}", 22,
        green if score["prediction"] == "sharp" else "#9a3d21")
txt(49, 528, "192 synthetic test images  |  24 held-out label designs", 22)
lr = metrics["logistic_regression"]["balanced_accuracy"]
base = metrics["laplacian_threshold"]["balanced_accuracy"]
txt(49, 567, f"Balanced accuracy: {lr:.1%} model  vs.  {base:.1%} baseline   /   Synthetic data only",
    20, secondary)
canvas.save(root / "examples" / "preview.jpg", quality=80, optimize=True)
