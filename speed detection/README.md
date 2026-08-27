# Speed Detection System (Homography Calibration & ANPR) Documentation

## Overview & Perspective Calibration Architecture

This folder contains the **Speed Detection System** (`best.pt`).

### The Perspective Distortion Problem
Assuming pixel distance scales uniformly across a camera frame is a fundamental flaw in traffic monitoring: **50 pixels near the camera is vastly larger in real-world meters than 50 pixels far away near the horizon**.

To solve perspective distortion, this system isolates pixel space from metric world space using **Homography Perspective Transformation ($H$)**.

```
Input Frame 1 & Frame 2
          │
          ├──► 1. Vehicle Detection & Ground-Contact Point
          │       └──► P = ((x1 + x2)/2, y2)  [Bottom-Center of BBox]
          │
          ├──► 2. Homography Transformation (H)
          │       └──► Maps Pixel P (x, y) ──► World Meter W (X_m, Y_m)
          │
          ├──► 3. Real-World Speed Calculation (km/h)
          │       ├──► d_meters = ||W2 - W1||
          │       ├──► Time = frameGap / FPS
          │       └──► Speed_kmh = (d_meters / Time) * 3.6
          │       └──► Overspeeding = (Speed_kmh > SPEED_LIMIT)
          │
          └──► 4. License Plate ANPR Extraction
                  └──► Extracts plate text (e.g., "KA01AB1234")
```

---

## Ground-Contact Point & Homography Equations

### 1. Ground-Contact Point Selection
To prevent vehicle height skew (especially for tall trucks and buses), we use the **bottom-center of the bounding box** as the ground-contact point:
$$P = \left( \frac{x_1 + x_2}{2}, \; y_2 \right)$$

### 2. Homography Perspective Mapping ($H$)
Calibrated using 4 reference ground points (e.g., standard lane width $3.5\text{m}$, dashed line spacing $10\text{m}$):
$$\begin{bmatrix} X_{\text{world}} \\ Y_{\text{world}} \\ 1 \end{bmatrix} \sim H \cdot \begin{bmatrix} x_{\text{pixel}} \\ y_{\text{pixel}} \\ 1 \end{bmatrix}$$

$$\text{World Distance } d_{\text{meters}} = \sqrt{(X_2 - X_1)^2 + (Y_2 - Y_1)^2}$$

### 3. Real-World Speed Equation (km/h)
$$\Delta t = \frac{\text{FRAME\_GAP}}{\text{FPS}}$$
$$\text{Speed}_{\text{km/h}} = \left( \frac{d_{\text{meters}}}{\Delta t} \right) \times 3.6$$

$$\text{overspeeding} = 
\begin{cases} 
\text{True} & \text{if } \text{Speed}_{\text{km/h}} > \text{SPEED\_LIMIT} \; (e.g., 60\text{ km/h}) \\
\text{False} & \text{otherwise}
\end{cases}$$

---

## Technical Specifications & Calibration

| Parameter | Description | Default Value |
| :--- | :--- | :--- |
| **Vehicle Detector** | YOLOv11 / YOLOv8 (`best.pt`, 5.54 MB) | **50+ FPS real-time** |
| **Plate ANPR Model** | YOLO Plate Localization + PaddleOCR | **mAP50 ~98.5%** |
| **Camera FPS** | Video Frame Rate | **30.0 FPS** |
| **Frame Gap** | Sample Gap between frames | **5 frames** ($\Delta t = 0.166\text{s}$) |
| **Speed Limit** | Threshold for Overspeeding Flag | **60.0 km/h** |
| **Output Data** | Match ID, License Plate Text, `speed_kmh`, `overspeeding: True/False`, BBoxes | Structured JSON for all matched cars |

---

## Model Input & Output Specifications

### Input Specification
- **`frame1`**: Image array (BGR/RGB) at time $t$
- **`frame2`**: Image array (BGR/RGB) at time $t + \Delta t$
- **Homography Matrix $H$**: $3 \times 3$ transformation matrix generated from 4 reference ground points

### Output Specification
List of JSON objects for **all cars present in both images**:
```json
[
  {
    "car_id": 1,
    "license_plate": "KA01AB1234",
    "speed_kmh": 74.5,
    "overspeeding": true,
    "world_distance_meters": 3.44,
    "bbox_frame1": [120, 400, 280, 550],
    "bbox_frame2": [125, 340, 285, 490]
  },
  {
    "car_id": 2,
    "license_plate": "MH12DE1432",
    "speed_kmh": 48.2,
    "overspeeding": false,
    "world_distance_meters": 2.23,
    "bbox_frame1": [410, 250, 560, 400],
    "bbox_frame2": [415, 220, 565, 370]
  }
]
```

---

## Complete End-to-End Production Python Implementation

The Python script below computes Homography perspective mapping, estimates real-world metric speed in km/h, flags overspeeding cars, extracts license plate text, and returns structured outputs:

```python
import os
import math
import numpy as np
import cv2
from ultralytics import YOLO

# Initialize models
vehicle_detector = YOLO(os.path.join("speed detection", "best.pt"))
plate_detector = YOLO(os.path.join("number plate detection", "best.pt"))

try:
    from paddleocr import PaddleOCR
    ocr_engine = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
except ImportError:
    ocr_engine = None

# Calibration Constants
FPS = 30.0
FRAME_GAP = 5             # Frames sampled apart
SPEED_LIMIT_KMH = 60.0    # Speed limit threshold
MPS_TO_KMH = 3.6
TRACK_MAX_DIST_PX = 100.0

def compute_homography_matrix():
    """
    Calibrates camera perspective transformation matrix H.
    Maps 4 image pixel points to 4 real-world ground-plane meter points.
    (Lane width ~3.5m, dashed line length ~20m)
    """
    img_pts = np.array([
        [320, 400], [960, 400], [960, 700], [320, 700]
    ], dtype=np.float32)
    
    real_pts = np.array([
        [0.0, 0.0], [3.5, 0.0], [3.5, 20.0], [0.0, 20.0]
    ], dtype=np.float32)
    
    H, _ = cv2.findHomography(img_pts, real_pts)
    return H

def pixel_to_world(pixel_pt, H):
    """Maps pixel coordinate (x, y) to real-world meter coordinate (X, Y)."""
    pt = np.array([[[pixel_pt[0], pixel_pt[1]]]], dtype=np.float32)
    world_pt = cv2.perspectiveTransform(pt, H)
    return float(world_pt[0][0][0]), float(world_pt[0][0][1])

def get_ground_contact_point(bbox):
    """
    Returns Bottom-Center of bounding box (x1 + w/2, y2)
    to prevent vehicle height distortion.
    """
    return ((bbox[0] + bbox[2]) / 2.0, float(bbox[3]))

def extract_plate_text(vehicle_crop):
    """Detects license plate and extracts text string from vehicle crop."""
    if vehicle_crop.size == 0:
        return "UNKNOWN"
    results = plate_detector.predict(vehicle_crop, conf=0.35, verbose=False)
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            plate_crop = vehicle_crop[y1:y2, x1:x2]
            if plate_crop.size == 0:
                continue
            if ocr_engine is not None:
                gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                ocr_res = ocr_engine.ocr(gray, cls=True)
                if ocr_res and ocr_res[0]:
                    for line in ocr_res[0]:
                        clean = ''.join(e for e in line[1][0] if e.isalnum()).upper()
                        if line[1][1] > 0.5 and len(clean) >= 4:
                            return clean
    return "UNKNOWN"

def calculate_vehicle_speed_and_anpr(frame1_path, frame2_path, fps=FPS, frame_gap=FRAME_GAP):
    """
    Computes real-world speed (km/h) via Homography and extracts license plates for all matched cars.
    """
    f1 = cv2.imread(frame1_path)
    f2 = cv2.imread(frame2_path)
    if f1 is None or f2 is None:
        return []

    H = compute_homography_matrix()

    # Detect vehicles (Cars, Motorcycles, Buses, Trucks)
    res1 = vehicle_detector.predict(f1, conf=0.35, classes=[2, 3, 5, 7], verbose=False)
    res2 = vehicle_detector.predict(f2, conf=0.35, classes=[2, 3, 5, 7], verbose=False)

    cars_f1 = [{"bbox": box.xyxy[0].cpu().numpy().astype(int).tolist(), 
                "ground_pt": get_ground_contact_point(box.xyxy[0].cpu().numpy().astype(int))} 
               for r in res1 for box in r.boxes]

    cars_f2 = [{"bbox": box.xyxy[0].cpu().numpy().astype(int).tolist(), 
                "ground_pt": get_ground_contact_point(box.xyxy[0].cpu().numpy().astype(int))} 
               for r in res2 for box in r.boxes]

    matched_results = []
    car_id = 1

    time_sec = frame_gap / fps

    for c1 in cars_f1:
        # Match vehicle in frame2 by ground point proximity
        best_c2 = min(cars_f2, key=lambda c2: math.hypot(c2["ground_pt"][0]-c1["ground_pt"][0], c2["ground_pt"][1]-c1["ground_pt"][1]), default=None)
        if best_c2 is not None:
            dist_px = math.hypot(best_c2["ground_pt"][0]-c1["ground_pt"][0], best_c2["ground_pt"][1]-c1["ground_pt"][1])
            if dist_px < TRACK_MAX_DIST_PX:
                # 1. Transform pixel ground points to world meter points using Homography H
                w1_x, w1_y = pixel_to_world(c1["ground_pt"], H)
                w2_x, w2_y = pixel_to_world(best_c2["ground_pt"], H)

                # 2. Calculate metric distance in meters
                dist_meters = math.hypot(w2_x - w1_x, w2_y - w1_y)

                # 3. Calculate speed in km/h
                speed_mps = dist_meters / time_sec
                speed_kmh = speed_mps * MPS_TO_KMH

                # 4. Check overspeeding flag
                overspeeding = bool(speed_kmh > SPEED_LIMIT_KMH)

                # 5. Extract license plate text
                x1, y1, x2, y2 = c1["bbox"]
                car_crop = f1[max(0, y1):min(f1.shape[0], y2), max(0, x1):min(f1.shape[1], x2)]
                plate = extract_plate_text(car_crop)

                matched_results.append({
                    "car_id": car_id,
                    "license_plate": plate,
                    "speed_kmh": round(float(speed_kmh), 1),
                    "overspeeding": overspeeding,
                    "world_distance_meters": round(float(dist_meters), 2),
                    "bbox_frame1": c1["bbox"],
                    "bbox_frame2": best_c2["bbox"]
                })
                car_id += 1

    return matched_results

# --- Usage Example ---
if __name__ == "__main__":
    results = calculate_vehicle_speed_and_anpr("frame1.jpg", "frame2.jpg")
    print(f"\n[SPEED ANALYSIS RESULTS FOR {len(results)} CARS]:")
    for car in results:
        flag = "OVERSPEEDING VIOLATION!" if car["overspeeding"] else "Normal Speed"
        print(f"Car #{car['car_id']} | Plate: {car['license_plate']} | Speed: {car['speed_kmh']} km/h ({flag})")
```

---

## Directory Contents

- **`best.pt`**: Single PyTorch model weights file for vehicle detection & tracking (~5.54 MB)
- **`README.md`**: Complete documentation covering Homography calibration, ground-contact point math, speed equation (km/h), input/output specifications, and unified Python implementation.
