"""
Utility script to export PyTorch models to ONNX format (including CAM spatial maps for browser & CPU inference).
"""
import torch
import torch.nn as nn
import os
from model import load_model

class DualOutputCamWrapper(nn.Module):
    """
    Wraps SkinLesionModel to output both:
    - output: [B, 7] raw classification logits
    - cam_maps: [B, 7, H, W] class activation maps computed from the final convolutional layer and classifier weights
    """
    def __init__(self, base_model):
        super().__init__()
        self.features = base_model.model.features
        self.avgpool = base_model.model.avgpool
        self.classifier = base_model.model.classifier

    def forward(self, x):
        feat = self.features(x)                  # [B, 1280, 7, 7]
        pooled = self.avgpool(feat)              # [B, 1280, 1, 1]
        flat = torch.flatten(pooled, 1)          # [B, 1280]
        logits = self.classifier(flat)           # [B, 7]
        # Linear classifier weight has shape [7, 1280]
        weight = self.classifier[1].weight       # [7, 1280]
        cam_maps = torch.einsum("bchw,kc->bkhw", feat, weight)  # [B, 7, 7, 7]
        return logits, cam_maps

def export_to_onnx(pytorch_model_path="model.pth", onnx_model_path="model.onnx"):
    print(f"Loading PyTorch model from {pytorch_model_path}...")
    try:
        model = load_model(pytorch_model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    model.eval()
    wrapped_model = DualOutputCamWrapper(model)
    wrapped_model.eval()

    # Create dummy input with the correct shape (Batch Size, Channels, Height, Width)
    # EfficientNetV2-S uses 224x224 input
    dummy_input = torch.randn(1, 3, 224, 224)

    print(f"Exporting to {onnx_model_path}...")
    torch.onnx.export(
        wrapped_model,
        dummy_input,
        onnx_model_path,
        export_params=True,
        opset_version=14,          # Opset version supported by most runtimes including onnxruntime-web
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output', 'cam_maps'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}, 'cam_maps': {0: 'batch_size'}}
    )
    print("Export successful!")

if __name__ == "__main__":
    current_dir = os.path.dirname(__file__)
    pytorch_path = os.path.join(current_dir, "model.pth")
    onnx_path = os.path.join(current_dir, "model.onnx")
    export_to_onnx(pytorch_path, onnx_path)
