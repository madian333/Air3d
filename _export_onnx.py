"""One-shot script: export the gesture MLP to ONNX with the scaler baked in."""
import os
import numpy as np
import torch
import torch.nn as nn
import joblib
import onnxruntime as ort
from pathlib import Path

model_dir = Path(__file__).resolve().parent / "training" / "models"
model_path = model_dir / "gesture_mlp_best.pt"
scaler_path = model_dir / "scaler.pkl"
encoder_path = model_dir / "label_encoder.pkl"
onnx_path = model_dir / "gesture_mlp_best.onnx"

# Load artefacts
scaler = joblib.load(str(scaler_path))
le = joblib.load(str(encoder_path))
print(f"Classes: {list(le.classes_)}")

# MLP definition (must match training)
class GestureMLP(nn.Module):
    def __init__(self, in_features=63, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )
    def forward(self, x):
        return self.net(x)

num_classes = len(le.classes_)
model = GestureMLP(in_features=63, num_classes=num_classes)
model.load_state_dict(torch.load(str(model_path), map_location="cpu", weights_only=True))
model.eval()

# Wrapper that bakes scaler (StandardScaler) into the ONNX graph
class ScaledModel(nn.Module):
    def __init__(self, scaler, mlp):
        super().__init__()
        self.register_buffer("mean", torch.tensor(scaler.mean_, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scaler.scale_, dtype=torch.float32))
        self.mlp = mlp

    def forward(self, x):
        x = (x - self.mean) / self.scale
        return self.mlp(x)

scaled_model = ScaledModel(scaler, model)
scaled_model.eval()

# Export
dummy = torch.randn(1, 63, dtype=torch.float32)
torch.onnx.export(
    scaled_model,
    dummy,
    str(onnx_path),
    input_names=["features"],
    output_names=["logits"],
    dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
)
print(f"Exported to: {onnx_path}")
print(f"File size: {os.path.getsize(onnx_path)} bytes")

# Verify: compare PyTorch vs ONNX Runtime outputs
sess = ort.InferenceSession(str(onnx_path))
test_input = np.random.randn(1, 63).astype(np.float32)

with torch.no_grad():
    pt_out = scaled_model(torch.from_numpy(test_input)).numpy()
ort_out = sess.run(None, {"features": test_input})[0]

diff = float(np.abs(pt_out - ort_out).max())
print(f"Max output difference: {diff:.2e}")
print("ONNX export verified OK!" if diff < 1e-4 else "WARNING: large difference!")
