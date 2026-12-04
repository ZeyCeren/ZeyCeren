"""Classify obvious blur in cropped product-label photos on a CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

SIZE = (240, 144)
FEATURES = ("laplacian_mse", "gradient_mean", "gradient_p90", "strong_edge_fraction",
            "fine_to_coarse_gradient", "directional_balance", "contrast")


def features(image):
    gray = ImageOps.exif_transpose(image).convert("L").resize(SIZE, Image.Resampling.BILINEAR)
    x = np.asarray(gray, dtype=np.float32) / 255
    c = x[1:-1, 1:-1]
    dx, dy = abs(x[1:-1, 2:] - c), abs(x[2:, 1:-1] - c)
    g = np.hypot(dx, dy)
    lap = x[:-2, 1:-1] + x[2:, 1:-1] + x[1:-1, :-2] + x[1:-1, 2:] - 4 * c
    coarse = abs(x[3:, :] - x[:-3, :]).mean() + abs(x[:, 3:] - x[:, :-3]).mean()
    return np.asarray([(lap**2).mean(), g.mean(), np.quantile(g, .9),
                       (g > .08).mean(), (dx.mean() + dy.mean()) / max(coarse, 1e-6),
                       min(dx.mean(), dy.mean()) / max(dx.mean(), dy.mean(), 1e-6),
                       x.std()], dtype=float)


def sample(label_id, variant, blurry):
    """Independently generate a nuisance-matched pair for a synthetic design."""
    import io
    rng = np.random.default_rng(104729 * label_id + 101 * variant)
    bg = tuple(int(v) for v in rng.integers(30, 195, 3))
    im = Image.new("RGB", SIZE, bg)
    d = ImageDraw.Draw(im)
    x, y = (int(v) for v in rng.integers([13, 13], [38, 31]))
    palette = [(249, 248, 242), (220, 240, 244), (250, 228, 197), (222, 235, 217)]
    paper = palette[label_id % len(palette)]
    ink = (23, 30, 38)
    d.rounded_rectangle((x, y, x + 183, y + 98), radius=5, fill=paper)
    d.text((x + 10, y + 4), ("STOCK", "SORT", "PACK", "CHECK")[label_id % 4] + f" / {label_id:03}",
           font=ImageFont.load_default(size=21), fill=ink)
    d.text((x + 10, y + 34), f"BATCH {rng.integers(10000, 99999)}   QTY {rng.integers(2, 90)}",
           font=ImageFont.load_default(size=12), fill=ink)
    if label_id % 3:
        a = x + 10
        for w in rng.integers(1, 4, 39):
            w = int(w)
            d.rectangle((a, y + 55, a + w, y + 77), fill=ink)
            a += w + 2
    else:
        for row in range(3):
            d.text((x + 10, y + 52 + row * 13), f"LINE {row + 1}   REF {rng.integers(1000, 9999)}",
                   font=ImageFont.load_default(size=10), fill=ink)
    im = im.rotate(float(rng.uniform(-7, 7)), resample=Image.Resampling.BICUBIC, fillcolor=bg)
    im = ImageEnhance.Contrast(im).enhance(float(rng.uniform(.48, 1.23)))
    im = ImageEnhance.Brightness(im).enhance(float(rng.uniform(.65, 1.25)))
    strength, noise, quality = map(float, rng.random(3))
    if not blurry:
        im = im.filter(ImageFilter.GaussianBlur(.08 + strength * .68))
    elif variant % 2 == 0:
        im = im.filter(ImageFilter.GaussianBlur(1.25 + strength * 2.4))
    else:
        im = im.filter(ImageFilter.GaussianBlur(.25))
        a = np.asarray(im, dtype=np.float32)
        span = 2 + int(strength * 5)
        pad = np.pad(a, ((0, 0), (span, span), (0, 0)), mode="edge")
        im = Image.fromarray(np.rint(np.mean([pad[:, i:i + SIZE[0]] for i in range(2 * span + 1)],
                                             axis=0)).astype(np.uint8))
    pixels = np.asarray(im, dtype=np.float32) + rng.normal(0, noise * 11, (SIZE[1], SIZE[0], 1))
    im = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    with io.BytesIO() as tmp:
        im.save(tmp, format="JPEG", quality=44 + int(quality * 54))
        tmp.seek(0)
        return Image.open(tmp).copy()


def prediction(image, model):
    x = features(image)
    z = float(np.dot((x - model["mean"]) / model["scale"], model["weights"]) + model["bias"])
    return {
        "prediction": "blurred" if z >= 0 else "sharp",
        "model_score_blur": round(float(1 / (1 + np.exp(-np.clip(z, -60, 60)))), 4),
        "baseline_prediction": "blurred" if x[0] <= model["threshold"] else "sharp",
        "note": "Synthetic-data prototype; the score is not calibrated for real photos.",
    }


def train(out):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    from sklearn.preprocessing import StandardScaler

    ids = np.random.default_rng(2026).permutation(96)
    training_ids, test_ids = sorted(map(int, ids[:72])), sorted(map(int, ids[72:]))
    assert not set(training_ids).intersection(test_ids)

    def dataset(group):
        rows, y = [], []
        for i in group:
            for v in range(4):
                for label in (0, 1):
                    rows.append(features(sample(i, v, label)))
                    y.append(label)
        return np.array(rows), np.array(y)

    x, y = dataset(training_ids)
    xt, yt = dataset(test_ids)
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(max_iter=1000, random_state=2026).fit(scaler.transform(x), y)
    ordered = np.unique(x[:, 0])
    cutoffs = np.r_[ordered[0] - 1e-9, (ordered[:-1] + ordered[1:]) / 2, ordered[-1]]
    threshold = float(max(cutoffs, key=lambda t: balanced_accuracy_score(y, x[:, 0] <= t)))
    pred_base, pred_model = xt[:, 0] <= threshold, clf.predict(scaler.transform(xt))

    def metrics(pred):
        return {"balanced_accuracy": float(balanced_accuracy_score(yt, pred)),
                "confusion_matrix_rows_true_columns_pred": confusion_matrix(yt, pred, labels=[0, 1]).tolist()}

    model = {"features": FEATURES, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
             "weights": clf.coef_[0].tolist(), "bias": float(clf.intercept_[0]), "threshold": threshold}
    report = {"labels": ["sharp", "blurred"], "split_unit": "label design",
              "training_designs": training_ids, "test_designs": test_ids,
              "train_images": len(y), "test_images": len(yt),
              "laplacian_threshold": metrics(pred_base), "logistic_regression": metrics(pred_model)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("designs")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train", help="Generate data, train classifiers, and evaluate the test split")
    fit.add_argument("--out", type=Path, default=Path("artifacts"))
    test = sub.add_parser("predict", help="Score one image using a fitted model")
    test.add_argument("image", type=Path)
    test.add_argument("--model", type=Path, default=Path("artifacts/model.json"))
    args = parser.parse_args()
    if args.command == "train":
        train(args.out)
    else:
        try:
            model = json.loads(args.model.read_text())
            with Image.open(args.image) as im:
                print(json.dumps(prediction(im, model), indent=2))
        except (OSError, ValueError, KeyError) as exc:
            parser.exit(2, f"Prediction failed: {exc}\n")


if __name__ == "__main__":
    main()
