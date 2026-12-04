# LabelCheck

A small computer vision project that flags blur in cropped product-label photos before they are saved or sent to an OCR step. It compares a simple sharpness threshold with a supervised classifier. No cloud service, GPU, or external dataset is required.

## Run it

Python 3.10 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python make_preview.py
python labelcheck.py predict examples/sharp.png
python labelcheck.py predict examples/blurred.png
python -m unittest -v
```

The fitted model is stored as plain JSON. To reproduce the training and evaluation, run `python labelcheck.py train`. The preview script generates a side-by-side illustration and the two synthetic sample images locally. You can also pass your own cropped product-label image to `predict`.

## Experiment

- **Data:** 96 synthetic label designs. Each design has matched sharp and blurred variants with motion or defocus blur, plus lighting, noise, rotation, and JPEG variation. The labels describe the simulator settings, not readings of actual OCR success.
- **Split:** 72 designs (576 images) for training and 24 different designs (192 images) for testing. No variants of a held-out design are in training. Both splits use the same generator and share broad layout families.
- **Baseline:** A threshold on the mean squared Laplacian response, fitted using training data only.
- **Model:** Logistic regression on seven grayscale image features, including edge strength, contrast, and the balance of horizontal and vertical gradients. Feature scaling is fitted on the training split only.
- **Result:** 98.96% balanced accuracy for the model vs. 78.65% for the baseline on the synthetic holdout. The model missed one blurred example and incorrectly flagged one sharp example. See [metrics.json](artifacts/metrics.json) for both confusion matrices.

## Check on phone photos

The original fitted model was run on a pair of phone photos of the same retail label. The first looked sharp; the second had visible blur on small text. The model flagged both full photos as blurred. With the label manually cropped in each photo (the intended input), it correctly labeled the first sharp but also labeled the blurrier second crop sharp. A separate set of four photos of a reflective wrapper also produced only blurred predictions. These small checks highlight sensitivity to framing and the gap between simulated and real blur; they are not an estimate of real-world accuracy. None of the private photos are included.

The code and synthetic-data prototype were prepared with AI assistance. The portfolio owner took the phone photos for the real-world check.

## Limits

This run measures generalization to new designs from the same synthetic generator, not photos from real stores or cameras. The model score is not calibrated for real photos. The project does not detect labels in full scenes, recognize text, or measure OCR accuracy. The smallest next experiment is to photograph the same physical label in sharp and blurry conditions and report those predictions separately.

No employer material, company benchmarks, or user-supplied photos are included.
