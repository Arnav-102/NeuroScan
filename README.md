# NeuroScan AI — Brain Tumor MRI Classification (PyTorch + ONNX Runtime Web)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Launch%20App-success?style=for-the-badge&logo=github)](https://Arnav-102.github.io/NeuroScan/web/)

> **Investigational Research Demo Only:** Not a certified medical device and not intended for clinical diagnosis.

Client-side 4-class brain MRI classifier built by fine-tuning **PyTorch ResNet18** on **7,023 MRI images** (`glioma`, `meningioma`, `notumor`, `pituitary`), exported to a standalone **42.7 MB ONNX** graph (`web/model.onnx`) running directly in the browser via **ONNX Runtime Web (WebAssembly)** with zero image uploads to a backend server.

---

## Measured Evaluation Results (`model/evaluate.py`)

Evaluated locally with `onnxruntime` (`CPUExecutionProvider`) over all **1,311** test scans in `data/Testing/`:

- **Overall Accuracy:** `99.31%` (`1,302 / 1,311`)
- **Macro Average:** Precision `0.9932` | Recall `0.9930` | F1 `0.9931`
- **Single-Image CPU ONNX Latency (50 samples after warmup):** `p50 = 18.7 ms` | `p95 = 26.83 ms` | `mean = 20.13 ms`

| Class | Support | Precision | Recall | F1-Score | False-Negative Rate |
|---|---:|---:|---:|---:|---:|
| `glioma` | 300 | `1.0000` | `0.9967` | `0.9983` | `0.33%` |
| `meningioma` | 306 | `0.9869` | `0.9869` | `0.9869` | `1.31%` |
| `notumor` | 405 | `0.9926` | `0.9951` | `0.9938` | `0.49%` |
| `pituitary` | 300 | `0.9933` | `0.9933` | `0.9933` | `0.67%` |

**Confusion Matrix** (`rows = actual`, `cols = predicted` — `[glioma, meningioma, notumor, pituitary]`):
```text
[[299,   1,   0,   0],
 [  0, 302,   2,   2],
 [  0,   2, 403,   0],
 [  0,   1,   1, 298]]
```

> **Methodology Transparency Note:** The currently exported `web/model.onnx` checkpoint was trained across 10 epochs (`Adam lr=1e-3`, `StepLR(step_size=7, gamma=0.1)`) before `model/train.py` was refactored to split a 15% stratified validation set from `Training/` (`StratifiedShuffleSplit(random_state=42)`). Future retraining runs using the updated `model/train.py` keep `data/Testing/` strictly held out until post-training evaluation.

---

## Architecture & Tech Stack

- **Training & Export (`PyTorch` + `torchvision` + `scikit-learn` + `ONNX`):**
  - Fine-tunes `ResNet18` (`models.resnet18(weights=models.ResNet18_Weights.DEFAULT)`) on the [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (`5,712` Training + `1,311` Testing = `7,023` raw images; online horizontal flip, `±15°` rotation, and color jitter augmentations during training).
  - Exports weights into a single embedded ONNX file (`web/model.onnx`, failing loudly if weights are missing).
- **Web Frontend (`Vanilla HTML5 / CSS3 / JavaScript` + `ONNX Runtime Web` + `jsPDF`):**
  - Preprocesses images via HTML5 Canvas (`224x224` RGB normalization matching PyTorch validation transforms).
  - Runs client-side ONNX WASM inference immediately on image decode, measures real browser inference latency, enforces a `65%` softmax confidence threshold (`INCONCLUSIVE` warning for low-confidence/out-of-distribution inputs), and generates downloadable PDF reports. *(Loads ONNX Runtime Web, Lucide Icons, jsPDF, and Google Fonts from CDNs.)*
- **Local Static Server (`server.py`):** Binds `127.0.0.1:8008` via `SimpleHTTPRequestHandler` restricted cleanly to `web/` with `.wasm` and `.onnx` MIME mappings.

---

## Running Locally & Verification

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place Kaggle 'Training' and 'Testing' folders under data/
# 3. Optional: retrain cleanly with 85/15 train/val split & held-out test check
python model/train.py
python model/export.py

# 4. Evaluate exported ONNX model across all 1,311 test scans
python model/evaluate.py

# 5. Run unit tests & JS syntax check
python -m unittest discover -s tests -v
node --check web/script.js

# 6. Serve web interface locally at http://127.0.0.1:8008
python server.py
```
