# Image Similarity Detection

Image Processing course project (2026) — **Ahmet Mert Mete** (220218023) & **Adnan Efe Koç** (220218037)
 
Compares two images and returns a **similarity score from 0 to 100** that stays meaningful when one of them is rotated, resized, cropped, recompressed or lightly edited. The tool also explains *why* two images match by drawing the matched keypoints and the aligned overlay.

**[Report (PDF)](docs/report.pdf)** · **[Presentation (PDF, 5 slides)](docs/presentation.pdf)** · [PowerPoint](docs/presentation.pptx)

![Interface](docs/app.png)

![Matched keypoints](docs/matches.jpg)

## Pipeline

```
Preprocessing → ORB keypoints → Matching + RANSAC alignment → SSIM + histogram → Weighted score
```

1. **Preprocessing** – both images are resized to a max side of 800 px (aspect ratio kept); grayscale copies are used for keypoints.
2. **ORB keypoints** – up to 2000 ORB features per image (OpenCV). If fewer than 500 are found (low-texture image), detection is repeated with a more sensitive FAST threshold.
3. **Matching** – brute-force Hamming matching with **Lowe's ratio test** (0.75).
4. **RANSAC alignment** – homography estimated with RANSAC; image B is warped onto image A. Degenerate homographies (flips, extreme scale, strong perspective) are rejected.
5. **SSIM** – computed **only inside the overlapping region** of the aligned images.
6. **HSV histogram** – correlation of H‑S and V histograms, also only inside the overlapping region.
7. **Score**

```
score = 100 × (0.5 × inlier_ratio + 0.3 × SSIM + 0.2 × histogram_correlation)
```

`inlier_ratio` = RANSAC inliers ÷ half of the smaller keypoint count, limited to 1. A score of **40 or more** is reported as the same image.

**Fallback:** if fewer than 10 good matches / inliers are found or no valid homography exists, alignment is skipped and the score is **capped at 20**, so colour similarity alone cannot make unrelated images look alike. (Pixel-identical images always score 100.)

![Aligned overlay](docs/overlay.jpg)

## Project structure

```
similarity/
  preprocessing.py   resize, grayscale, load/decode
  alignment.py       ORB, ratio test, RANSAC homography, warping
  metrics.py         masked SSIM, HSV histogram correlation
  baselines.py       pixel-wise MSE and pHash baselines
  pipeline.py        compare_images(), weighted score, visualisations
evaluation/
  make_dataset.py    builds the transformed test set + pairs.csv
  evaluate.py        precision / recall / F1, per-transformation results, weight tuning
tests/               pytest tests for the pipeline and the interface
samples/             example images used by the app
app.py               Streamlit interface
docs/                report, presentation, figures
results/             latest evaluation output (CSV)
```

## Setup

Needs Python 3.11 or newer.

```bash
git clone https://github.com/Ahmerte/Image_Similarity_Detection_Project.git
cd Image_Similarity_Detection_Project/image-similarity-detection
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

**Web interface**

```bash
streamlit run app.py
```

The browser opens at http://localhost:8501. Three modes:

- **Try an example** – six ready pairs, including two different lighthouses that should *not* match
- **Edit one image** – rotate, resize, crop, brighten, compress or write on an image and watch the score
- **Upload two images** – compare your own files (try the ones in `samples/`)

Below the score, the tabs show the matched points, the aligned overlay, the contribution of each measurement and the two baselines. Weights and the threshold can be changed in the sidebar.

**Python**

```python
from similarity import compare_images
from similarity.preprocessing import load_image

res = compare_images(load_image("a.jpg"), load_image("b.jpg"))
print(res.as_dict())   # score, inlier_ratio, ssim, hist_corr, aligned, ...
```

## Evaluation

```bash
# 24 Kodak photos (optional; any folder with your own images also works)
git clone --depth 1 https://github.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite.git data/kodak

# Build the test set: 18 scikit-image samples + the photos
python -m evaluation.make_dataset --use-samples --originals data/kodak/PhotoCD_PCD0992 --out data/eval

python -m evaluation.evaluate                     # results of the current settings
python -m evaluation.evaluate --tune --out data/tune   # optional: grid-search the weights
```

Each original is altered automatically in nine ways. Each original is also paired with three randomly chosen other images as negatives.

### Results (42 images, 504 pairs)

| Method | Threshold | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Pixel-wise MSE | 8 | 0.866 | 0.820 | 0.842 | 0.818 |
| pHash | 47 | 0.815 | 0.910 | 0.860 | 0.836 |
| **Ours** | 40 (fixed) | **1.000** | **0.976** | **0.988** | **1.000** |

The baselines use the threshold with the best F1 on this same set, which favours them.

Mean score per transformation:

| Transformation | MSE | pHash | Ours |
|---|---|---|---|
| Rotate 25° | 6.3 | 53.3 | 88.1 |
| Rotate 90° | 35.0 | 51.6 | 97.1 |
| Scale 50 % | 99.3 | 99.4 | 95.4 |
| Scale 150 % | 99.9 | 99.4 | 98.0 |
| Crop 70 % | 42.2 | 52.7 | 82.6 |
| JPEG q20 | 99.4 | 99.1 | 89.8 |
| Brightness +50 | 52.9 | 96.9 | 81.7 |
| Text overlay | 95.5 | 89.7 | 96.6 |
| Rotate + scale + crop | 26.0 | 56.3 | 84.4 |
| **Unrelated** | 15.1 | 50.3 | **4.6** |

### Known limits

- Images without texture cannot be aligned. All nine missed copies are of one smooth colour wheel.
- Mirrored copies are not recognised.
- Unrelated pairs were chosen at random. Harder negatives (the same place from two angles) were not measured.

## Tests

```bash
pytest -q
```

## Work split

- **Ahmet Mert Mete** – preprocessing, baselines, evaluation set
- **Adnan Efe Koç** – ORB/RANSAC alignment, scoring, Streamlit interface
- **Both** – testing and the report

## Tools

Python · OpenCV · NumPy · scikit-image · imagehash · Streamlit · Visual Studio Code · Git
