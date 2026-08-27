# Red Light Violation Detection (RLVD) & Database E-Challan System Documentation

## Overview & Architecture

This folder is designated for the **Automated Red Light Violation Detection (RLVD) & E-Challan System**. 

The RLVD system detects vehicles that cross the intersection stop-line after the traffic signal has switched to **RED**. Upon confirming a violation, the system captures a 3-frame evidence package, performs Automated Number Plate Recognition (ANPR), and records the violation in the central traffic enforcement database to trigger an automated E-Challan.

```
Traffic CCTV Stream / Intersection Camera
                 │
                 ├──► 1. Traffic Signal State Detector (HSV / YOLO Phase Classifier)
                 │       └──► Phase: RED / YELLOW / GREEN (tracks red duration in ms)
                 │
                 ├──► 2. Vehicle Detection & Multi-Object Tracking (MOT)
                 │       └──► Bounding Boxes, Centroids (p_t), Trajectories
                 │
                 ├──► 3. Virtual Stop-Line & Intersection ROI Crossing Math
                 │       ├──► Segment Intersection: Line(p_{t-1}, p_t) intersects StopLine
                 │       └──► Grace Period Check: t_red >= t_grace (e.g. 0.5s)
                 │
                 ├──► 4. 3-Frame Violation Evidence Capture
                 │       ├──► Frame 1: Vehicle before stop-line on RED
                 │       ├──► Frame 2: Vehicle crossing stop-line into junction on RED
                 │       └──► Frame 3: Vehicle fully inside junction + Plate Close-up
                 │
                 └──► 5. ANPR & Central Database Ingestion
                         ├──► License Plate OCR extraction (e.g. "KA01AB1234")
                         └──► PostgreSQL DB Record -> E-Challan Dispatch
```

---

## Database Schemas (PostgreSQL DDL)

The RLVD system operates closely with the central traffic management database to log infractions, maintain evidence links, and manage automated fines.

### 1. `red_light_violations` Table (Primary Violation Records)
```sql
CREATE TABLE IF NOT EXISTS red_light_violations (
    violation_id            BIGSERIAL PRIMARY KEY,
    camera_id               VARCHAR(50) NOT NULL,
    intersection_id         VARCHAR(50) NOT NULL,
    lane_id                 INT NOT NULL,
    timestamp               TIMESTAMP WITH TIME ZONE NOT NULL,
    vehicle_class           VARCHAR(30) NOT NULL,       -- car, motorcycle, bus, truck
    vehicle_confidence      DOUBLE PRECISION NOT NULL,
    speed_kmh               DOUBLE PRECISION,
    plate_number            VARCHAR(20) NOT NULL,
    plate_confidence        DOUBLE PRECISION NOT NULL,
    red_elapsed_time_sec    DOUBLE PRECISION NOT NULL,  -- How long signal was red when jumped
    evidence_frame_pre_url  TEXT NOT NULL,              -- S3/Blob URL before line
    evidence_frame_mid_url  TEXT NOT NULL,              -- S3/Blob URL crossing line
    evidence_frame_post_url TEXT NOT NULL,              -- S3/Blob URL inside junction
    evidence_plate_crop_url TEXT NOT NULL,              -- S3/Blob URL high-res plate crop
    challan_id              VARCHAR(64) UNIQUE,
    fine_amount             NUMERIC(10, 2) DEFAULT 1000.00,
    status                  VARCHAR(30) DEFAULT 'PENDING_REVIEW', -- PENDING_REVIEW, APPROVED, REJECTED, CHALLAN_ISSUED
    created_at              TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
```

### 2. `traffic_signal_phases` Table (Real-Time Signal State Sync)
```sql
CREATE TABLE IF NOT EXISTS traffic_signal_phases (
    intersection_id         VARCHAR(50) NOT NULL,
    signal_id               VARCHAR(50) NOT NULL,
    current_phase           VARCHAR(10) NOT NULL,       -- RED, YELLOW, GREEN
    phase_start_timestamp   TIMESTAMP WITH TIME ZONE NOT NULL,
    red_cycle_duration_sec  DOUBLE PRECISION NOT NULL,
    is_active               BOOLEAN DEFAULT TRUE,
    updated_at              TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (intersection_id, signal_id)
);
```

### 3. `intersection_enforcement_zones` Table (Camera Calibration & Geometry)
```sql
CREATE TABLE IF NOT EXISTS intersection_enforcement_zones (
    zone_id                 BIGSERIAL PRIMARY KEY,
    intersection_id         VARCHAR(50) NOT NULL,
    camera_id               VARCHAR(50) NOT NULL,
    stop_line_p1_x          INT NOT NULL,
    stop_line_p1_y          INT NOT NULL,
    stop_line_p2_x          INT NOT NULL,
    stop_line_p2_y          INT NOT NULL,
    junction_polygon_roi    JSONB NOT NULL,             -- Array of [x, y] polygon coordinates
    grace_period_sec        DOUBLE PRECISION DEFAULT 0.5,
    camera_homography_matrix JSONB,                     -- 3x3 matrix for pixel-to-meter speed conversion
    is_active               BOOLEAN DEFAULT TRUE
);
```

### 4. `e_challan_audit_log` Table (Municipal Integration & Payment Tracking)
```sql
CREATE TABLE IF NOT EXISTS e_challan_audit_log (
    challan_id              VARCHAR(64) PRIMARY KEY,
    violation_id            BIGINT REFERENCES red_light_violations(violation_id),
    vehicle_owner_name      VARCHAR(150),
    owner_phone_number      VARCHAR(20),
    vahan_api_sync_status   VARCHAR(30) DEFAULT 'QUEUED', -- QUEUED, SYNCED, FAILED
    sms_notification_status VARCHAR(30) DEFAULT 'PENDING',
    payment_status          VARCHAR(30) DEFAULT 'UNPAID',  -- UNPAID, PAID, DISPUTED
    payment_timestamp       TIMESTAMP WITH TIME ZONE,
    created_at              TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
```

---

## Algorithmic & Geometric Logic

### 1. Stop-Line Intersection Math (Segment-Segment Intersection)
Let the calibrated virtual stop-line segment be $L = (A, B)$ where $A = (x_{A}, y_{A})$ and $B = (x_{B}, y_{B})$.
Let the tracked vehicle centroid movement across consecutive frames be $M = (P_{t-1}, P_t)$.

Using the 2D Vector Cross Product orientation test:
$$\text{Orientation}(P, Q, R) = (Q_x - P_x)(R_y - P_y) - (Q_y - P_y)(R_x - P_x)$$

The vehicle crosses the stop-line if and only if:
1. $\text{Orientation}(A, B, P_{t-1})$ and $\text{Orientation}(A, B, P_t)$ have opposite signs, **AND**
2. $\text{Orientation}(P_{t-1}, P_t, A)$ and $\text{Orientation}(P_{t-1}, P_t, B)$ have opposite signs.

### 2. Temporal Signal State & Grace Period Buffer
To prevent unfair penalties on amber-to-red transitions:
$$\text{Violation Confirmed} = (\text{SignalState} == \text{RED}) \land (t_{\text{red\_elapsed}} \ge \tau_{\text{grace}}) \land \text{LineCrossed}(P_{t-1}, P_t, \text{StopLine})$$
where default $\tau_{\text{grace}} = 0.50\text{ seconds}$.

---

## Future Python Implementation Architecture Blueprint

When ready for full implementation, the module will be structured as follows:

```python
import os
import cv2
import json
import psycopg2
from ultralytics import YOLO

class RedLightEnforcementEngine:
    def __init__(self, db_conn_str, stop_line_coords, grace_period_sec=0.5):
        self.db_conn = psycopg2.connect(db_conn_str)
        self.stop_line = stop_line_coords  # ((x1, y1), (x2, y2))
        self.grace_period_sec = grace_period_sec
        self.vehicle_model = YOLO("vehicle_detection/best.pt")
        self.plate_model = YOLO("number plate detection/best.pt")

    def check_signal_state(self, frame):
        """Detects or queries whether traffic signal is RED, YELLOW, or GREEN."""
        # Query traffic_signal_phases or run YOLO light classifier
        return "RED", 2.35  # state, elapsed_time_seconds

    def check_line_crossing(self, p_prev, p_curr):
        """Evaluates 2D segment intersection with virtual stop line."""
        # Implement orientation cross product test
        return True

    def process_frame(self, frame, frame_idx, timestamp):
        """
        1. Tracks vehicles across stop line
        2. If signal is RED and vehicle crosses, captures 3-frame sequence
        3. Extracts license plate ANPR
        4. Inserts record into database: red_light_violations
        """
        pass
```

---

## Directory Contents

- **`README.md`**: Complete system architecture, relational database schemas (PostgreSQL DDL), vector geometry equations, and implementation blueprint.
- *(Model weights `best.pt` and production scripts `red_light_detector.py` to be added during scheduled module implementation)*.
