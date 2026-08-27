# Helmet Detection Model Documentation

## Overview & Model Selection Analysis

This folder contains the selected best-performing computer vision model for **Helmet Non-Compliance Detection** in traffic safety enforcement.

Three candidate repositories were evaluated:

1. **[waqarali5498/helmet-detection-using-yolo-v11](https://github.com/waqarali5498/helmet-detection-using-yolo-v11)**
   - *Architecture*: YOLOv8 custom object detector
   - *Classes*: `With Helmet`, `Without Helmet`
   - *Summary*: Basic two-class head detection without rider or vehicle context.

2. **[prathamshirol/Helmet-Detection-with-number-plate](https://github.com/prathamshirol/Helmet-Detection-with-number-plate)**
   - *Architecture*: YOLOv8 object detector
   - *Classes*: Helmet detection + basic number plate bounding boxes
   - *Summary*: Provides license plate detection alongside helmet status.

3. **[hasana157/smart-traffic-ai-helmet-detection](https://github.com/hasana157/smart-traffic-ai-helmet-detection)** — **SELECTED BEST MODEL**
   - *Architecture*: Custom Fine-Tuned YOLOv8 Object Detection Model
   - *Key Highlights*:
     - Scene-level context + precise helmet classification
     - Highest reported accuracy (Overall mAP50: **96.1%**)
     - Ultra-fast real-time inference speed (**2.8ms / image**, ~350 FPS)
     - Tested on a robust traffic dataset (1,376+ images)

---

## Model Benchmark & Evaluation Metrics

| Metric | With Helmet | Without Helmet | Overall Model Score |
| :--- | :---: | :---: | :---: |
| **mAP@50** | 95.5% | 96.7% | **96.1%** |
| **mAP@50-95** | 77.5% | 73.8% | **75.7%** |
| **Precision** | 95.5% | 90.7% | **93.1%** |
| **Recall** | 93.6% | 95.0% | **94.3%** |

- **Inference Speed**: ~2.8ms per image on GPU (~350 FPS)
- **Model File**: `best.pt` (PyTorch YOLOv8 format, ~6.14 MB)

---

## Model Input & Output Specifications

### Input Specification
- **Data Type**: RGB Image / Video Frame (Numpy array or PyTorch Tensor)
- **Resolution**: `640 x 640` pixels (standard YOLO input size; dynamically resizable)
- **Color Channels**: 3 (RGB format)
- **Pixel Value Range**: Normalized `[0.0, 1.0]`

### Output Specification
- **Bounding Boxes**: Coordinate array `[x1, y1, x2, y2]` (in pixel values)
- **Confidence Scores**: Value between `0.0` and `1.0` indicating prediction certainty
- **Class Labels**:
  - `0`: `With Helmet`
  - `1`: `Without Helmet`

---

## Python Usage Code Example

```python
import os
from ultralytics import YOLO

# 1. Load the trained PyTorch model checkpoint
model_path = os.path.join("helmet detection", "best.pt")
model = YOLO(model_path)

# 2. Run inference on a sample image
image_path = os.path.join("helmet detection", "verification_images", "verification_img_001.jpg")
results = model.predict(source=image_path, conf=0.5, save=True)

# 3. Inspect detection outputs
for result in results:
    boxes = result.boxes
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        coords = box.xyxy[0].tolist()
        label = model.names[cls_id]
        print(f"Detected {label} (Class {cls_id}) with confidence {conf:.2f} at {coords}")
```

---

## Directory Contents

- **`best.pt`**: Single PyTorch model weights file for helmet detection (~6.14 MB)
- **`README.md`**: Complete documentation covering model comparison, metrics, input/output specs, and usage instructions.
- **`verification_images/`**: Directory containing ~100 sample verification traffic images for testing and model evaluation.
