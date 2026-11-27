#!/usr/bin/env python3
"""Export LightGBM model to ONNX for MT5 deployment."""
import pandas as pd
import numpy as np
import lightgbm as lgb
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType
import json
import os

# Load model
model_dir = "C:/Users/MYCkey98/Downloads/fonding and edge/ml_project/models"
model = lgb.Booster(model_file=os.path.join(model_dir, "best_model.txt"))

# Load feature list
with open(os.path.join(model_dir, "feature_list.json"), "r") as f:
    feature_list = json.load(f)

# Load threshold
with open(os.path.join(model_dir, "threshold.json"), "r") as f:
    threshold = json.load(f)["threshold"]

n_features = len(feature_list)
print(f"Model features: {n_features}")
print(f"Threshold: {threshold:.2f}")

# Define input type for ONNX (use onnxmltools FloatTensorType)
initial_types = [("float_input", FloatTensorType([None, n_features]))]

# Convert LightGBM to ONNX using onnxmltools
print("Converting to ONNX...")
onnx_model = onnxmltools.convert_lightgbm(model, initial_types=initial_types, target_opset=14)

# Save ONNX model
deploy_dir = "C:/Users/MYCkey98/Downloads/fonding and edge/ml_project/deployment"
os.makedirs(deploy_dir, exist_ok=True)

onnx_path = os.path.join(deploy_dir, "exit_model.onnx")
with open(onnx_path, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"ONNX model saved to: {onnx_path}")

# Validate ONNX model
import onnxruntime as ort

session = ort.InferenceSession(onnx_path)
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print(f"ONNX input: {input_name} {session.get_inputs()[0].shape}")
print(f"ONNX output: {output_name} {session.get_outputs()[0].shape}")

# Test with sample data
feat_dir = "C:/Users/MYCkey98/Downloads/fonding and edge/ml_project/features"
X_test = pd.read_parquet(os.path.join(feat_dir, "X_test.parquet"))

# Convert to numeric
for col in X_test.columns:
    if X_test[col].dtype == 'object' or X_test[col].dtype == 'bool':
        X_test[col] = pd.to_numeric(X_test[col], errors='coerce').fillna(0).astype(float)

# Test first sample
sample = X_test.iloc[0:1][feature_list].values.astype(np.float32)
onnx_pred = session.run([output_name], {input_name: sample})[0][0]
native_pred = model.predict(X_test.iloc[0:1][feature_list])[0]

print(f"\nValidation:")
print(f"  ONNX prediction: {onnx_pred:.6f}")
print(f"  Native prediction: {native_pred:.6f}")
print(f"  Difference: {abs(onnx_pred - native_pred):.6f}")
assert abs(onnx_pred - native_pred) < 1e-4, "ONNX mismatch!"

# Test batch
batch = X_test.iloc[0:10][feature_list].values.astype(np.float32)
onnx_batch = session.run([output_name], {input_name: batch})[0]
native_batch = model.predict(X_test.iloc[0:10][feature_list])
print(f"  Batch max diff: {np.max(np.abs(onnx_batch - native_batch)):.6f}")

# Save deployment config
deploy_config = {
    "model_file": "exit_model.onnx",
    "threshold": float(threshold),
    "features": feature_list,
    "n_features": n_features,
    "input_name": input_name,
    "output_name": output_name,
    "onnx_opset": 14,
    "framework": "LightGBM",
    "version": "1.0",
    "description": "Goldmine EA Exit/Hold Model - predicts P(target hit) at 30m post-entry"
}

with open(os.path.join(deploy_dir, "deploy_config.json"), "w") as f:
    json.dump(deploy_config, f, indent=2)

print(f"\nDeployment config saved to {deploy_dir}/deploy_config.json")
print("✅ ONNX export complete and validated!")