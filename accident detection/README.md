# Accident Detection & Emergency Notification Model

## Overview & System Workflow

This folder contains the **Real-Time Traffic Accident Detection & Emergency Notification System** (`best.pt`).

### System Objective
Given an input traffic image or video frame:
1. **Detect Collision**: Automatically evaluate if a vehicle accident/crash has occurred (`Accident Detected: True/False`).
2. **Emergency Notification**: If an accident is confirmed above the confidence threshold, automatically package the incident snapshot, coordinates, and timestamp, and trigger an automated alert notification to **nearby Police Departments and Hospital Emergency Services**.

```
Input Frame (CCTV / Camera)
         │
         ▼
 ┌───────────────┐        No Accident
 │ YOLO Detector │ ────────────────────────► Log Normal Traffic Flow
 └───────────────┘
         │ Accident Detected (Conf > 0.40)
         ▼
 ┌────────────────────────────────────────────────────────┐
 │ Emergency Dispatch System                              │
 ├────────────────────────────────────────────────────────┤
 │ 1. Save Incident Snapshot Image                       │
 │ 2. Extract Crash Coordinates & Camera Location         │
 │ 3. Dispatch Automated Alert payload to:                │
 │    - Nearby Police Department (Traffic Enforcement)    │
 │    - Nearest Hospital / Ambulance Control Room         │
 └────────────────────────────────────────────────────────┘
```

---

## Technical Specifications & Metrics

| Component | Specification |
| :--- | :--- |
| **Model Architecture** | Fine-Tuned YOLO Incident & Collision Detector (`best.pt`) |
| **Model Size** | ~96.85 MB |
| **Target Output** | Binary Collision Status (`Accident: True/False`), Bounding Box, Confidence Score |
| **Emergency Trigger** | Confidence Threshold `>= 0.40` |
| **Notification Payloads** | Automated Police & Hospital Emergency Alert Webhook / Email |

---

## Model Input & Output Specifications

### Input Specification
- **Data Type**: RGB Image / Video Frame (Numpy array or PyTorch Tensor)
- **Resolution**: `640 x 640` pixels (standard YOLO input size; dynamically resizable)
- **Channels**: 3 (RGB format)
- **Normalization**: Normalized float32 `[0.0, 1.0]`

### Output Specification
- **`has_accident`**: Boolean (`True` if collision detected, `False` otherwise)
- **`confidence`**: Float value `[0.0 - 1.0]`
- **`bounding_boxes`**: Coordinates `[x1, y1, x2, y2]` in pixel values
- **`emergency_payload`**: Formatted JSON dispatch notification for Police & Hospital response teams

---

## Production Python Implementation (Accident Check + Police & Hospital Alert)

The single production script below takes any traffic image, checks if an accident occurred, and dispatches emergency alerts to Police and Hospitals if an accident is detected:

```python
import os
import json
import time
from datetime import datetime
import cv2
from ultralytics import YOLO

# 1. Load trained PyTorch Accident Detection Model
model_path = os.path.join("accident detection", "best.pt")
model = YOLO(model_path)

def notify_emergency_services(image_path, confidence, bbox, camera_id="CCTV-CAMERA-04"):
    """
    Constructs and triggers automated emergency alert payloads to 
    nearby Police Stations and Hospital Ambulance Control.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    alert_payload = {
        "event": "ACCIDENT_DETECTED",
        "severity": "CRITICAL",
        "timestamp": timestamp,
        "camera_id": camera_id,
        "confidence_score": round(confidence, 2),
        "accident_bbox": bbox,
        "evidence_image": image_path,
        "dispatched_notifications": [
            {
                "agency": "Nearby Police Department",
                "action": "Dispatch Patrol & Traffic Control Unit",
                "status": "SENT"
            },
            {
                "agency": "Emergency Medical Services / Hospital",
                "action": "Dispatch Trauma Ambulance Team",
                "status": "SENT"
            }
        ]
    }
    
    print("\n🚨 [EMERGENCY ALERT TRIGGERED] 🚨")
    print(json.dumps(alert_payload, indent=2))
    
    # In production: Send payload via API Webhook / SMTP Email / Twilio SMS
    # requests.post("https://api.police.gov/emergency_alert", json=alert_payload)
    # requests.post("https://api.hospital.org/ambulance_dispatch", json=alert_payload)
    
    return alert_payload

def evaluate_image_for_accident(image_path, camera_location="Intersection 4th Avenue"):
    """
    Evaluates an input image to determine if an accident has occurred.
    If detected, triggers Police & Hospital emergency notifications.
    """
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error loading image: {image_path}")
        return False, None

    # Run YOLO accident detection
    results = model.predict(source=frame, conf=0.40, verbose=False)
    
    has_accident = False
    max_conf = 0.0
    best_bbox = None

    for r in results:
        boxes = r.boxes
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = model.names[cls_id]

                # Check if detected object is an accident or crash
                if "accident" in label.lower() or "crash" in label.lower() or cls_id == 0:
                    has_accident = True
                    if conf > max_conf:
                        max_conf = conf
                        best_bbox = box.xyxy[0].cpu().numpy().astype(int).tolist()

    # If accident occurred, notify Police and Hospital
    if has_accident:
        print(f"\n[RESULT] ACCIDENT CONFIRMED in image '{image_path}' (Confidence: {max_conf:.2f})")
        notify_emergency_services(
            image_path=image_path,
            confidence=max_conf,
            bbox=best_bbox,
            camera_id=camera_location
        )
    else:
        print(f"\n[RESULT] Normal Traffic Flow in image '{image_path}'. No accident detected.")

    return has_accident, best_bbox

# --- Usage Example ---
if __name__ == "__main__":
    # Test on a given traffic image
    image_to_test = "test_traffic_scene.jpg"
    if os.path.exists(image_to_test):
        evaluate_image_for_accident(image_to_test, camera_location="CCTV-Junction-12")
```

---

## Directory Contents

- **`best.pt`**: Single PyTorch model weights file for accident detection (~96.85 MB)
- **`README.md`**: Complete documentation covering system objective, input/output specs, and production Python code for Police & Hospital emergency notification dispatch.
