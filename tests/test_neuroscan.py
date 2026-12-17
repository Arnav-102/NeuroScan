import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model import evaluate, export  # noqa: E402
import server  # noqa: E402


class TestNeuroScan(unittest.TestCase):
    def test_dataset_directory_layout(self):
        expected = ["glioma", "meningioma", "notumor", "pituitary"]
        self.assertEqual(evaluate.CLASSES, expected)
        train_root = os.path.join(ROOT, "data", "Training")
        test_root = os.path.join(ROOT, "data", "Testing")
        if os.path.isdir(train_root) and os.path.isdir(test_root):
            self.assertEqual(set(os.listdir(train_root)), set(expected))
            self.assertEqual(set(os.listdir(test_root)), set(expected))

    def test_export_fails_loudly_when_weights_missing(self):
        missing = os.path.join(ROOT, "nonexistent_weights.pth")
        with self.assertRaises(FileNotFoundError):
            export.export_model(model_path=missing, onnx_path=os.path.join(ROOT, "web", "tmp.onnx"))

    def test_onnx_single_image_inference(self):
        onnx_path = os.path.join(ROOT, "web", "model.onnx")
        self.assertTrue(os.path.exists(onnx_path))
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as tmpdir:
            sample = os.path.join(tmpdir, "synthetic_mri.png")
            rng = np.random.default_rng(42)
            pixels = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
            Image.fromarray(pixels, mode="RGB").save(sample)

            sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            tensor = evaluate.preprocess_image(sample)
            self.assertEqual(tensor.shape, (1, 3, 224, 224))
            logits = sess.run(None, {sess.get_inputs()[0].name: tensor})[0]
            self.assertEqual(logits.shape, (1, 4))
            shifted = logits[0] - np.max(logits[0])
            probs = np.exp(shifted) / np.sum(np.exp(shifted))
            self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=5)

    def test_server_uses_safe_static_handler_mime_types(self):
        self.assertNotIn("do_GET", server.Handler.__dict__)
        self.assertEqual(server.Handler.extensions_map[".wasm"], "application/wasm")
        self.assertEqual(server.Handler.extensions_map[".onnx"], "application/octet-stream")


if __name__ == "__main__":
    unittest.main()
