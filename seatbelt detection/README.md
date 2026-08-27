# Seatbelt Detection Model Documentation

## Overview & Model Selection Analysis

This folder contains the selected best-performing computer vision model for **Driver & Passenger Seatbelt Non-Compliance Detection** in traffic safety enforcement.

Two candidate repositories were evaluated:

1. **[sairam-s0/Smart-Traffic-Violation-Detection-System](https://github.com/sairam-s0/Smart-Traffic-Violation-Detection-System)**
   - *Architecture*: Multi-model modular traffic surveillance framework.
   - *Summary*: Covers general traffic infractions (helmet, face mask, red-light violations) but lacks a dedicated standalone seatbelt detection pipeline.

2. **[sankethsj/seatbelt-detection](https://github.com/sankethsj/seatbelt-detection)** — **SELECTED BEST MODEL ARCHITECTURE**
   - *Architecture*: Custom Fine-Tuned YOLO Seatbelt Detection & Classification Model (`best.pt`)
   - *Key Highlights*:
     - Specialized for windshield/driver view seatbelt compliance detection
     - Classifies `seat_belt` vs `no_seatbelt` with up to 100% top-1 accuracy
     - Optimized lightweight PyTorch model (~8.01 MB) suited for real-time video processing & traffic camera surveillance

---

## Model Benchmark & Evaluation Metrics

| Metric | Value |
| :--- | :---: |
| **Validation Top-1 Accuracy** | **100.0%** |
| **Model Size** | 8.01 MB (`best.pt`) |
| **Framework** | PyTorch / Ultralytics YOLO |
| **Target Classes** | `no_seatbelt` (Class 0), `seat_belt` (Class 1) |

---

## Model Input & Output Specifications

### Input Specification
- **Data Type**: RGB Image / Frame Crop (Numpy array or PyTorch Tensor)
- **Resolution**: `224 x 224` or `640 x 640` pixels (dynamically resizable by YOLO)
- **Color Channels**: 3 (RGB format)
- **Normalization**: Standardized float32 normalized to `[0.0, 1.0]`

### Output Specification
- **Class Probabilities / Predictions**: High-confidence score for seatbelt compliance
- **Class Labels**:
  - `0`: `no_seatbelt` (Seatbelt Violation)
  - `1`: `seat_belt` (Seatbelt Engaged)

---

## Python Usage Code Example

```python
import os
from ultralytics import YOLO

# 1. Load the trained seatbelt PyTorch model
model_path = os.path.join("seatbelt detection", "best.pt")
model = YOLO(model_path)

# 2. Run inference on a driver / windshield crop or traffic image
image_path = "path/to/driver_crop.jpg"
results = model.predict(source=image_path, save=True)

# 3. Inspect detection outputs
for result in results:
    probs = result.probs
    top_class_id = int(probs.top1)
    confidence = float(probs.top1conf)
    class_name = result.names[top_class_id]
    print(f"Prediction: {class_name} (Class {top_class_id}) with confidence {confidence:.2f}")
```

---

## Directory Contents

- **`best.pt`**: Single PyTorch model weights file for seatbelt detection (~8.01 MB)
- **`README.md`**: Complete documentation covering model comparison, performance metrics, input/output specifications, and usage instructions.
