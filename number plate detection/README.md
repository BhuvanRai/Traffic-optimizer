# Number Plate Detection & OCR (ANPR) Documentation

## Overview & Sub-Pipeline Architecture

This folder contains the complete **Automatic Number Plate Recognition (ANPR / LPR)** system combining deep learning object detection with Optical Character Recognition (OCR).

To extract complete license plate text from vehicle images, the system uses a **Two-Stage Sub-Pipeline**:

```
Vehicle / Traffic Image
        │
        ▼
┌────────────────────────────────────────────────────────┐
│ Stage 1: Plate Localization (YOLOv11 Detector)        │ ──► Locates exact plate BBox [x1, y1, x2, y2]
└────────────────────────────────────────────────────────┘     (mAP50: ~98.5%)
        │
        ▼
  Cropped Plate Image
        │
        ▼
┌────────────────────────────────────────────────────────┐
│ Stage 2: Text Extraction & Recognition (PaddleOCR)    │ ──► Converts pixels to clean text string
└────────────────────────────────────────────────────────┘     (e.g., "KA01AB1234")
```

---

## Technical Specifications & Benchmarks

| Component | Technology | Performance Metric |
| :--- | :--- | :--- |
| **Plate Localization** | Fine-Tuned YOLOv11 (`best.pt`, 14.52 MB) | **mAP@50: ~98.5%** |
| **Text OCR Engine** | PaddleOCR (PP-OCRv4) / EasyOCR | **~10ms inference speed** per plate crop |
| **Input Format** | BGR/RGB image array (`640x640` dynamic) | Normalized float32 |
| **Output Data** | Bounding box `[x1, y1, x2, y2]`, text string, confidence | Alphanumeric cleaned string |

---

## Model Input & Output Specifications

### Input Specification
- **Data Type**: BGR / RGB Image or Cropped Vehicle Image (Numpy array or PyTorch Tensor)
- **Resolution**: Dynamic input size (standard `640 x 640` pixel resolution for YOLO detector)
- **Color Channels**: 3 (BGR / RGB)

### Output Specification
- **Plate Bounding Boxes**: Coordinates `[x1, y1, x2, y2]` in pixel values
- **Extracted Text**: Uppercase cleaned alphanumeric string (e.g., `MH12DE1432`)
- **Detection Confidence**: Float score `[0.0, 1.0]`

---

## Complete End-to-End ANPR Code Pipeline (YOLOv11 + PaddleOCR)

The single Python code snippet below demonstrates how to load the YOLOv11 plate detector (`best.pt`), crop the license plate region, and extract alphanumeric text using PaddleOCR / EasyOCR:

```python
import os
import cv2
from ultralytics import YOLO
from paddleocr import PaddleOCR

# 1. Initialize models
model_path = os.path.join("number plate detection", "best.pt")
plate_detector = YOLO(model_path)

# Initialize PaddleOCR engine (use_angle_cls handles tilted/skewed plates)
ocr_engine = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)

def extract_license_plate(image_input):
    """
    Takes a vehicle/traffic BGR image, detects license plate bounding box,
    crops the region, runs OCR, and returns extracted plate text and confidence.
    """
    # Stage 1: Run YOLOv11 Plate Detection
    results = plate_detector.predict(image_input, conf=0.4, verbose=False)
    
    detected_plates = []
    
    for r in results:
        for box in r.boxes:
            # Extract coordinates of license plate bbox
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bbox_conf = float(box.conf[0])
            
            # Crop license plate region
            plate_crop = image_input[y1:y2, x1:x2]
            if plate_crop.size == 0:
                continue

            # Preprocess plate crop (Grayscale for clean OCR reading)
            gray_plate = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
            
            # Stage 2: Run PaddleOCR on cropped plate
            ocr_result = ocr_engine.ocr(gray_plate, cls=True)
            
            plate_text = ""
            ocr_conf = 0.0
            
            if ocr_result and ocr_result[0]:
                for line in ocr_result[0]:
                    text = line[1][0]
                    confidence = line[1][1]
                    
                    # Clean noise & non-alphanumeric symbols
                    clean_text = ''.join(e for e in text if e.isalnum()).upper()
                    
                    if confidence > 0.5:
                        plate_text = clean_text
                        ocr_conf = confidence
                        break

            if plate_text:
                detected_plates.append({
                    "bbox": [x1, y1, x2, y2],
                    "text": plate_text,
                    "confidence": ocr_conf
                })
                
    return detected_plates

# --- Usage Example ---
if __name__ == "__main__":
    vehicle_img = cv2.imread("sample_car.jpg")
    if vehicle_img is not None:
        plates = extract_license_plate(vehicle_img)
        for p in plates:
            print(f"[ANPR DETECTED] Plate Number: {p['text']} | BBox: {p['bbox']} | Confidence: {p['confidence']:.2f}")
```

---

## Directory Contents

- **`best.pt`**: Single PyTorch model weights file for license plate localization (~14.52 MB)
- **`README.md`**: Complete documentation covering two-stage ANPR architecture, performance benchmarks, input/output specifications, and unified Python code implementation.
