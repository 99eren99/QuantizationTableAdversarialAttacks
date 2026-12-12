# Quantization Table Adversarial Attacks

Two small [Albumentations](https://albumentations.ai/)-compatible transforms that generate compression-based perturbations by manipulating **JPEG quantization tables (Q-tables)**.

In standard JPEG compression, the tables are fixed by the quality factor (QF). This repo instead re-encodes an image with **randomly generated tables** or **standard tables with added noise**. The result is an image carrying unusual JPEG traces that models (image classifiers, deepfake/forgery detectors, forensic tools) normally don't see.

## Table of Contents

- [Repository Structure](#repository-structure)
- [Methods](#methods)
- [Installation](#installation)
- [Running the Code](#running-the-code)
- [Using It in Your Own Pipeline](#using-it-in-your-own-pipeline)
- [Parameters](#parameters)
- [Example Outputs](#example-outputs)
- [Potential Use Cases](#potential-use-cases)
- [Notes and Known Limitations](#notes-and-known-limitations)

## Repository Structure

| File | Description |
|---|---|
| `randqt.py` | `RandQt`: JPEG encoding with fully random 64-element quantization tables |
| `noisedqt.py` | `NoisedQt`: JPEG encoding with standard QF-based tables perturbed by proportional noise |
| `test.jpeg` | Sample input image for the demo |
| `resultRandQtAttack.png`, `resultNoisedQtAttack.png` | Example outputs after the transforms |
| `diffRandQtAttack.png`, `diffNoisedQtAttack.png` | Absolute difference between input and output, amplified 10x |

## Methods

### 1. `RandQt` (random Q-tables)

1. Two tables (luminance and chrominance) are generated, each with 64 values drawn uniformly from `[low, high]`.
2. The image is encoded in memory as JPEG with these tables and the chosen chroma subsampling (default `4:2:0`).
3. The encoded image is decoded again and returned as a `numpy` array.

Small table values (e.g. `high=30`) preserve visual quality while still deviating clearly from standard tables. Large values cause heavy quality loss.

### 2. `NoisedQt` (noised Q-tables)

1. A random quality factor is picked from `qf_range`.
2. The standard tables Pillow produces for that QF are looked up (they are cached once at initialization).
3. Each table entry becomes `ceil(table * (1 + U(-noise_ratio, +noise_ratio)))`, clipped to `[1, 255]`.
4. The image is JPEG-encoded with the noised tables and decoded back.

This yields tables that are close to, but not identical with, real-world JPEG tables, so the perturbation is subtler and more realistic than `RandQt`.

## Installation

Python 3.8+ is recommended.

```bash
git clone https://github.com/99eren99/QuantizationTableAdversarialAttacks.git
cd QuantizationTableAdversarialAttacks

# (optional) virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install pillow numpy albumentations
```

> Tested with `albumentations 2.0.8`.

## Running the Code

Both files can be run directly. They apply the transform to `test.jpeg`, save the result and a difference map, and print the mean absolute pixel difference.

```bash
# Noised Q-table attack
python noisedqt.py
# Output: Mean Absolute Pixel Diff: ~6.7
# Files:  resultNoisedQtAttack.png, diffNoisedQtAttack.png

# Random Q-table attack (high=30, low=1)
python randqt.py
# Output: Mean Absolute Pixel Diff: ~3.9
# Files:  resultRandQtAttack.png, diffRandQtAttack.png
```

The transforms are random, so the difference values vary between runs.

## Using It in Your Own Pipeline

```python
import numpy as np
from PIL import Image
import albumentations as A

from noisedqt import NoisedQt
from randqt import RandQt

image = np.array(Image.open("test.jpeg").convert("RGB"))

# Standalone
out = NoisedQt(qf_range=(60, 100), noise_ratio=0.20)(image=image)["image"]

# Inside an Albumentations pipeline
pipeline = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.OneOf([
        NoisedQt(qf_range=(50, 95), noise_ratio=0.25),
        RandQt(low=1, high=30),
    ], p=0.5),
])
augmented = pipeline(image=image)["image"]
```

## Parameters

### `NoisedQt`

| Parameter | Default | Description |
|---|---|---|
| `subsampling` | `"4:2:0"` | JPEG chroma subsampling setting |
| `qf_range` | `(60, 100)` | Range (min, max) from which the quality factor is randomly drawn |
| `noise_ratio` | `0.20` | Amplitude of the proportional noise applied to table entries (±20%) |
| `p` | `1.0` | Probability of applying the transform |

### `RandQt`

| Parameter | Default | Description |
|---|---|---|
| `subsampling` | `"4:2:0"` | JPEG chroma subsampling setting |
| `low` | `1` | Lower bound for table entries |
| `high` | `255` | Upper bound for table entries |
| `p` | `1.0` | Probability of applying the transform |

## Example Outputs

| Noised Q-table (`NoisedQt`) | Random Q-table (`RandQt`) |
|---|---|
| ![noised](resultNoisedQtAttack.png) | ![rand](resultRandQtAttack.png) |
| ![noised diff](diffNoisedQtAttack.png) | ![rand diff](diffRandQtAttack.png) |

The bottom row shows the difference between input and output, amplified 10x.

## Potential Use Cases

- **Model robustness testing:** Measure how stable classifiers, object detectors, or OCR systems are against unusual JPEG compression traces.
- **Data augmentation:** Add non-standard compression artifacts during training so models generalize to real-world compression diversity (social media, messaging apps, different cameras and software).
- **Image forensics and deepfake detection:** Many detectors rely on JPEG tables, double-compression traces, or compression artifacts. These transforms can help find and harden weaknesses in such detectors (red-teaming / defensive evaluation).
- **Double JPEG compression research:** Synthesize datasets recompressed with a wide variety of tables.
- **Source camera / software attribution:** Analyze how sensitive Q-table-signature-based methods are.
- **Benchmarks and dataset creation:** Build "hard" test sets containing non-standard Q-tables.
- **Education:** Demonstrate experimentally how quantization tables affect visual quality and compression.

> This tool is intended for research and model hardening. Using the generated images to deceive others is discouraged.

## Notes and Known Limitations

- The input image must be `uint8` RGB.
- Outputs are random; set `random.seed(...)` and `np.random.seed(...)` for reproducibility.
