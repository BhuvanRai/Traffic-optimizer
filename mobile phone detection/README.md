# Mobile Phone Detection while Driving Documentation

## Overview & End-to-End Multi-Model Pipeline

This folder contains the **Mobile Phone & Driver Distraction Detection System** (`best.pt`).

### System Workflow
To reliably identify drivers using mobile phones while operating vehicles across busy traffic scenes, the system connects three specialized models into a unified pipeline:

```
Input Traffic / CCTV Image
            │
            ├──► 1. Vehicle Localization (via `vehicle detection/best.pt`)
            │       └──► Detects all vehicles (cars, trucks, buses, motorcycles)
            │
            ├──► 2. Mobile Phone Detection (via `mobile phone detection/best.pt`)
            │       └──► Detects all active mobile phones / phone usage boxes
            │
            ├──► 3. Spatial Mapping & Association
            │       └──► Maps each detected phone to its nearest/containing vehicle BBox
            │
            └──► 4. License Plate ANPR (via `number plate detection/best.pt` + OCR)
                    └──► Reads license plate text for EVERY vehicle in the image
            │
   Structured Result for EVERY Vehicle:
   [Vehicle ID, License Plate, Mobile Use: "MOBILE_USE" / "NO_MOBILE_USE", Confidence]
```

---

## Technical Specifications & Mapping Logic

### Spatial Mapping & Centroid Distance Formula
For each detected phone centroid $P_{\text{phone}} = (x_{\text{p}}, y_{\text{p}})$ and vehicle bounding box $B_{\text{veh}} = [x_1, y_1, x_2, y_2]$ with centroid $C_{\text{veh}} = (x_{\text{v}}, y_{\text{v}})$:

1. **Inside BBox Check**: First check if $x_1 \le x_{\text{p}} \le x_2$ and $y_1 \le y_{\text{p}} \le y_2$.
2. **Nearest Centroid Distance**: If phone is slightly outside due to window angle, assign to vehicle with minimum Euclidean distance:
$$d = \sqrt{(x_{\text{p}} - x_{\text{v}})^2 + (y_{\text{p}} - y_{\text{v}})^2}$$

| Metric | Specification |
| :--- | :--- |
| **Vehicle Detector** | `vehicle detection/best.pt` (YOLOv11 / YOLOv8, ~5.54 MB) |
| **Phone Detector** | `mobile phone detection/best.pt` (YOLOv11 / YOLOv8, ~5.54 MB) |
| **Plate ANPR Model** | `number plate detection/best.pt` + PaddleOCR (~14.52 MB) |
| **Output Data** | Vehicle ID, License Plate Text, Mobile Status (`"MOBILE_USE"` / `"NO_MOBILE_USE"`), BBoxes |

---

## Model Input & Output Specifications

### Input Specification
- **`image_input`**: RGB / BGR Image (Numpy array or image filepath)
- **Resolution**: `640 x 640` dynamic input resolution

### Output Specification
Returns a list of JSON objects for **EVERY vehicle present in the image**:
```json
[
  {
    "vehicle_id": 1,
    "license_plate": "KA01AB1234",
    "mobile_use_status": "MOBILE_USE",
    "has_mobile_use": true,
    "confidence": 0.88,
    "vehicle_bbox": [120, 340, 380, 520],
    "phone_bbox": [210, 380, 245, 415]
  },
  {
    "vehicle_id": 2,
    "license_plate": "MH12DE1432",
    "mobile_use_status": "NO_MOBILE_USE",
    "has_mobile_use": false,
    "confidence": 0.0,
    "vehicle_bbox": [450, 200, 680, 380],
    "phone_bbox": null
  }
]
```

---

## Complete Production Python Implementation (Multi-Model Vehicle-Phone ANPR Mapping)

The single production script below loads the vehicle detector from `vehicle detection/best.pt`, detects mobile phones, maps each phone to its respective vehicle, extracts each vehicle's license plate, and outputs `"MOBILE_USE"` or `"NO_MOBILE_USE"` for **all vehicles**:

```python
import os
import math
import cv2
from ultralytics import YOLO

# 1. Load models from their respective directories
vehicle_model_path = os.path.join("vehicle detection", "best.pt")
phone_model_path = os.path.join("mobile phone detection", "best.pt")
plate_model_path = os.path.join("number plate detection", "best.pt")

vehicle_detector = YOLO(vehicle_model_path)
phone_detector = YOLO(phone_model_path)
plate_detector = YOLO(plate_model_path)

try:
    from paddleocr import PaddleOCR
    ocr_engine = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
except ImportError:
    ocr_engine = None

def get_centroid(bbox):
    """Calculates centroid (x, y) of bbox [x1, y1, x2, y2]"""
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)

def is_point_inside_bbox(pt, bbox):
    """Checks if point (x, y) lies inside bbox [x1, y1, x2, y2]"""
    return (bbox[0] <= pt[0] <= bbox[2]) and (bbox[1] <= pt[1] <= bbox[3])

def extract_plate_text(vehicle_crop):
    """Detects license plate and extracts text string from vehicle crop"""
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

def process_traffic_mobile_phone_detection(image_path):
    """
    1. Detects all vehicles using `vehicle detection/best.pt`
    2. Detects all mobile phones using `mobile phone detection/best.pt`
    3. Maps each phone to its nearest/containing vehicle
    4. Extracts license plate text for every vehicle
    5. Returns MOBILE_USE or NO_MOBILE_USE for ALL vehicles
    """
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error reading image: {image_path}")
        return []

    # 1. Detect Vehicles (Class 2: car, 3: motorcycle, 5: bus, 7: truck)
    veh_results = vehicle_detector.predict(frame, conf=0.35, classes=[2, 3, 5, 7], verbose=False)
    vehicles = []
    for r in veh_results:
        for box in r.boxes:
            coords = box.xyxy[0].cpu().numpy().astype(int).tolist()
            c = get_centroid(coords)
            vehicles.append({"bbox": coords, "centroid": c, "phone": None, "phone_conf": 0.0, "phone_bbox": None})

    if not vehicles:
        print("No vehicles detected in image.")
        return []

    # 2. Detect Mobile Phones (Class 67: cell phone, or custom phone classes)
    phone_results = phone_detector.predict(frame, conf=0.30, verbose=False)
    phones = []
    for r in phone_results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = phone_detector.names[cls_id]
            if cls_id == 67 or "phone" in label.lower() or "texting" in label.lower():
                coords = box.xyxy[0].cpu().numpy().astype(int).tolist()
                c = get_centroid(coords)
                conf = float(box.conf[0])
                phones.append({"bbox": coords, "centroid": c, "conf": conf})

    # 3. Map each detected phone to its corresponding vehicle
    for phone in phones:
        assigned_veh = None
        # Check inside BBox first
        for veh in vehicles:
            if is_point_inside_bbox(phone["centroid"], veh["bbox"]):
                assigned_veh = veh
                break
        
        # If not strictly inside, pick nearest vehicle centroid
        if assigned_veh is None:
            assigned_veh = min(
                vehicles,
                key=lambda v: math.hypot(phone["centroid"][0] - v["centroid"][0], phone["centroid"][1] - v["centroid"][1])
            )
        
        if assigned_veh is not None:
            if phone["conf"] > assigned_veh["phone_conf"]:
                assigned_veh["phone_conf"] = phone["conf"]
                assigned_veh["phone_bbox"] = phone["bbox"]

    # 4. Extract license plate and build output for EVERY vehicle
    final_output = []
    veh_id = 1

    for veh in vehicles:
        x1, y1, x2, y2 = veh["bbox"]
        car_crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
        plate_text = extract_plate_text(car_crop)

        has_mobile = bool(veh["phone_bbox"] is not None)
        mobile_status = "MOBILE_USE" if has_mobile else "NO_MOBILE_USE"

        final_output.append({
            "vehicle_id": veh_id,
            "license_plate": plate_text,
            "mobile_use_status": mobile_status,
            "has_mobile_use": has_mobile,
            "confidence": round(float(veh["phone_conf"]), 2),
            "vehicle_bbox": veh["bbox"],
            "phone_bbox": veh["phone_bbox"]
        })
        veh_id += 1

    return final_output

# --- Usage Example ---
if __name__ == "__main__":
    results = process_traffic_mobile_phone_detection("traffic_scene.jpg")
    print(f"\n[MOBILE PHONE ANALYSIS FOR {len(results)} VEHICLES]:")
    for v in results:
        print(f"Vehicle #{v['vehicle_id']} | Plate: {v['license_plate']} | Mobile Status: {v['mobile_use_status']} (Conf: {v['confidence']})")
```

---

## Directory Contents

- **`best.pt`**: PyTorch model weights file for mobile phone detection (~5.54 MB)
- **`README.md`**: Complete documentation covering multi-model pipeline architecture, vehicle-phone spatial mapping math, input/output specifications, and unified Python code returning `"MOBILE_USE"` or `"NO_MOBILE_USE"` for all vehicles.
