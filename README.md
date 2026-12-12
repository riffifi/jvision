# JVision 0.1.0

## Install from GitHub

From a Ject 1.0 application directory:

```sh
ject add jvision --git https://github.com/riffifi/jvision --branch main
ject native trust jvision
ject install --locked
```

Review the native Rust source before trusting it. A Rust toolchain is also required.

![JVision predicts 0 on the bundled image; the official UCI held-out accuracy was 96.16%.](docs/digit-demo.png)

A CPU-only grayscale image classifier for [Ject 1.0](https://github.com/riffifi/ject), with a Ject API and a private Rust numerical backend. It trains a dense ReLU network with a softmax output using mini-batch Adam. No Python, GPU, external ML runtime, or system image library is needed.

## Install

You need Ject 1.0, stable Rust/Cargo, and your platform's native linker. From a Ject app:

```sh
ject add jvision --path /path/to/jvision
ject native list
# After reviewing the source, trust this native dependency if needed:
ject native trust jvision
ject install
```

```ject
import "jvision" as vision

# One flat, row-major array per 2×2 grayscale image. Bright pixels are 1.
let data = vision.dataset([[1, 0, 0, 0], [0, 0, 0, 1]], [0, 1], 2, 2, 2, 1)
let model = vision.classifier(2, 2, 2, hidden=8, pixel_max=1)
vision.fit(model, data, epochs=90, batch_size=2, rate=0.01)
let prediction = vision.predict(model, [0.9, 0, 0, 0])
print prediction["label"]
vision.save(model, "my-new-model.json")
```

## Verified example: handwritten digits

**1,728 / 1,797 correct (96.16%)** on the official held-out split. The model was trained from random initialization on the 3,823 official training images only, with the held-out split loaded after training. The splits use different contributing writers. The input is UCI's 8×8 representation of handwritten digits: each pixel is an integer count from 0 to 16. The saved model reproduces the held-out confusion matrix after loading. Rerunning the example using Ject 1.0.0 on Linux x86-64 produced byte-identical checkpoint and report; other architectures/builds may differ slightly.

- `models/optdigits-mlp.json`: usable 64-input, 64-hidden, 10-class checkpoint (weights, image shape, scale, class count, epoch count).
- `models/optdigits-report.json`: exact metrics, per-epoch training loss, confusion matrix, and one example prediction. Confusion rows are true classes, columns are predictions. The reported accuracy is benchmark-specific, not a promise for arbitrary handwriting images.
- Checkpoint SHA-256: `4b6f87d989189808fb0c4927ec649e0ea5781bd633548970476ed5c878c21c30`.

From the `jvision` directory:

```sh
ject check
ject test
# Run inference on a bundled plain PGM image (no dataset download needed).
ject examples/predict_pgm.ject models/optdigits-mlp.json examples/sample-zero.pgm
# Fetch and verify the official dataset: requires curl, unzip, sha256sum.
sh scripts/fetch-optdigits.sh
# Run inference now using the bundled weights; row index is zero-based.
ject examples/predict_digit.ject models/optdigits-mlp.json data/optdigits.tes 0
# Train another model (the two output filenames must be unused).
ject examples/train_digits.ject data/optdigits.tra data/optdigits.tes my-digits.json my-report.json
```

**Dataset credit:** Ethem Alpaydin and Cagatay Kaynak (1998), [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), UCI Machine Learning Repository, [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49). UCI lists the original dataset as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data files are not included here; the checkpoint is a model trained on the normalized inputs, not a redistribution of the raw images.

For another image, supply an 8×8 or 32×32 grayscale plain-text PGM (P2) with the digit light on a dark background. Use the example's `--invert` flag if your input is dark on light. The 8×8 path rescales the supplied grayscale values; the 32×32 path thresholds the pixels and counts lit pixels in each 4×4 block. Center your digit in the image first.

## API

| Function | What it does |
| --- | --- |
| `dataset(images, labels, width, height, classes, pixel_max=255)` | Creates a reusable dataset from arrays. Each image is a flat row-major grayscale vector; class indices are zero-based. |
| `load_csv(path, width, height, classes, pixel_max=255)` | Reads headerless CSV. Each row has `width*height` numeric pixels then an integer label. Blank lines are ignored; quoted fields aren't supported. |
| `classifier(width, height, classes, hidden=64, pixel_max=255, seed=42)` | Creates a randomly initialized one-hidden-layer ReLU classifier. `pixel_max` defines the expected input range and normalization. |
| `fit(model, data, epochs=20, batch_size=32, rate=0.003, seed=17)` | Trains in place using mini-batch Adam, returns per-epoch mean training loss and cumulative epoch count. Each call initializes fresh optimizer moments and shuffle RNG. |
| `evaluate(model, data)` | Returns samples, correct count, accuracy fraction, mean cross entropy, and confusion matrix. Model and dataset shape, pixel scale and class count must match. |
| `predict(model, pixels)` | Returns `{"label": ..., "probabilities": [...]}` in class order. Pass exactly the trained number of pixels with the trained scale. |
| `sample(data, index)` | Returns one zero-based example as `{"pixels": [...], "label": ...}` in the original scale (within float precision). |
| `info(model_or_data)` | Returns image spec plus model or dataset metadata. |
| `save(model, path)` / `load(path)` | Writes/loads a versioned weight-only JSON checkpoint. Saving refuses to overwrite an existing file. Continue from loaded weights with a fresh optimizer. |

This version does not decode PNG/JPEG, resize images, or provide convolution layers, augmentation, pretrained large vision models, or distributed execution. It accepts grayscale vectors with up to 4,096 pixels, 128 classes and 512 hidden units; dataset and per-call training work are bounded for practical CPU use. Softmax probabilities are not calibrated.
