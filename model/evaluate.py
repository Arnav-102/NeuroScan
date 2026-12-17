"""Reproducible evaluation of NeuroScan web/model.onnx across data/Testing/."""

from __future__ import annotations

import json
import os
import statistics
import tempfile
import time

import numpy as np
import onnxruntime as ort
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def preprocess_image(path: str) -> np.ndarray:
    """Resize RGB image to 224x224 and apply ImageNet normalization matching web/script.js."""
    with Image.open(path) as img:
        rgb = img.convert("RGB").resize((224, 224), Image.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))[None, :, :, :]
    return (chw - IMAGENET_MEAN) / IMAGENET_STD


def collect_samples(test_dir: str) -> list[tuple[str, int]]:
    samples: list[tuple[str, int]] = []
    for class_idx, cls_name in enumerate(CLASSES):
        cls_dir = os.path.join(test_dir, cls_name)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"Missing class folder: {cls_dir}")
        for fname in sorted(os.listdir(cls_dir)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                samples.append((os.path.join(cls_dir, fname), class_idx))
    return samples


def evaluate_onnx(
    onnx_path: str = os.path.join("web", "model.onnx"),
    test_dir: str = os.path.join("data", "Testing"),
    batch_size: int = 32,
) -> dict:
    samples = collect_samples(test_dir)
    if not samples:
        raise RuntimeError(f"No images found under {test_dir}")

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    # Benchmark single-image ONNX inference latency over 50 samples after 3 warmup calls
    for path, _ in samples[:3]:
        session.run(None, {input_name: preprocess_image(path)})

    single_ms: list[float] = []
    for path, _ in samples[:50]:
        tensor = preprocess_image(path)
        t0 = time.perf_counter()
        session.run(None, {input_name: tensor})
        single_ms.append((time.perf_counter() - t0) * 1000.0)

    y_true: list[int] = []
    y_pred: list[int] = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        batch_arr = np.concatenate([preprocess_image(p) for p, _ in batch], axis=0)
        logits = session.run(None, {input_name: batch_arr})[0]
        preds = np.argmax(logits, axis=1).tolist()
        y_pred.extend(preds)
        y_true.extend([lbl for _, lbl in batch])

    acc = round(float(accuracy_score(y_true, y_pred)), 4)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    cls_rep = classification_report(
        y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0
    )

    per_class = {}
    for idx, cls_name in enumerate(CLASSES):
        total_actual = int(cm[idx].sum())
        tp = int(cm[idx, idx])
        fn = total_actual - tp
        fnr = round(fn / total_actual, 4) if total_actual > 0 else 0.0
        per_class[cls_name] = {
            "support": total_actual,
            "precision": round(cls_rep[cls_name]["precision"], 4),
            "recall": round(cls_rep[cls_name]["recall"], 4),
            "f1": round(cls_rep[cls_name]["f1-score"], 4),
            "false_negative_rate": fnr,
        }

    lat_sorted = sorted(single_ms)
    report = {
        "onnx_model": onnx_path,
        "test_dir": test_dir,
        "total_images": len(samples),
        "accuracy": acc,
        "macro_precision": round(cls_rep["macro avg"]["precision"], 4),
        "macro_recall": round(cls_rep["macro avg"]["recall"], 4),
        "macro_f1": round(cls_rep["macro avg"]["f1-score"], 4),
        "per_class": per_class,
        "confusion_matrix_labels": CLASSES,
        "confusion_matrix": cm.tolist(),
        "single_image_cpu_latency_ms": {
            "samples": len(single_ms),
            "p50": round(statistics.median(lat_sorted), 2),
            "p95": round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 2),
            "mean": round(statistics.mean(lat_sorted), 2),
        },
    }
    return report


if __name__ == "__main__":
    res = evaluate_onnx()
    out_path = os.path.join(os.environ.get("TEMP", tempfile.gettempdir()), "neuroscan_eval_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
