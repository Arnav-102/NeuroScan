import os
import sys

import torch
import torch.nn as nn
from torchvision import models

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

MODEL_PATH = "brain_tumor_resnet18.pth"
ONNX_PATH = os.path.join("web", "model.onnx")
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def export_model(model_path: str = MODEL_PATH, onnx_path: str = ONNX_PATH) -> None:
    """Export trained ResNet18 checkpoint weights to a self-contained ONNX graph."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained weights '{model_path}' not found. Run model/train.py before exporting."
        )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)
    os.makedirs(os.path.dirname(onnx_path) or ".", exist_ok=True)
    print(f"Exporting model to {onnx_path}...")

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )

    if os.path.exists(onnx_path + ".data"):
        import onnx

        onnx_model = onnx.load(onnx_path)
        onnx.save_model(onnx_model, onnx_path)
        if os.path.exists(onnx_path + ".data"):
            os.remove(onnx_path + ".data")
        if os.path.exists(onnx_path + ".data"):
            raise RuntimeError("External ONNX .data sidecar could not be eliminated for browser use.")

    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"Exported single-file ONNX graph cleanly ({size_mb:.2f} MB).")


if __name__ == "__main__":
    export_model()
