# 🚦 Traffic Optimizer - Unified Intelligent Multi-Modal Traffic Management Platform

[![FastAPI](https://img.shields.io/badge/FastAPI-0.110.0-009688.svg?style=flat&logo=FastAPI&logoColor=white)](https://fastapi.tiangolo.com)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8%20%2F%20v11-00FFFF.svg?style=flat)](https://ultralytics.com)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15%2B-336791.svg?style=flat&logo=postgresql&logoColor=white)](https://www.postgresql.org/)

---

## 📖 System Overview

**Traffic Optimizer** is an end-to-end AI and computer vision platform designed for smart city municipal authorities, traffic police departments, and urban transit planners. 

The platform integrates **12 specialized vision and behavioral intelligence modules** exposed through a unified high-performance **FastAPI** backend:

```
                                  TRAFFIC OPTIMIZER PLATFORM
                                               │
      ┌────────────────────────────────────────┼────────────────────────────────────────┐
      ▼                                        ▼                                        ▼
1. VISION & COMPLIANCE               2. DYNAMICS & HAZARDS                  3. RISK & MUNICIPAL
   ├── Vehicle Detection                ├── Speed Detection                    ├── Danger Assessment (Daily)
   ├── Helmet Compliance                ├── Wrong-Side Driving Vector          ├── Satellite CCTV Optimizer
   ├── Seatbelt Enforcement             ├── Accident Emergency Alert           └── Driver Safety Scoring
   ├── Mobile Phone Usage               ├── Pothole & Road Rupture                 (10 Violation Detectors,
   └── Number Plate OCR (ANPR)          └── Red Light Violation (RLVD)              2s Throttling, Exposure Norm)
```

---

## 📦 Feature Matrix (All 12 Modules)

| # | Feature / Module | Technology & Pipeline | Key Metric / Capability |
| :-: | :--- | :--- | :--- |
| **1** | **[Vehicle Detection](file:///f:/Coding/project/Traffic%20optimizer/vehicle%20detection)** | YOLO Object Detection | Multi-class classification (Cars, Buses, Trucks, Motorcycles) at **50+ FPS** |
| **2** | **[Helmet Detection](file:///f:/Coding/project/Traffic%20optimizer/helmet%20detection)** | Fine-Tuned YOLOv8 (`best.pt`) | Two-wheeler compliance detection with **96.1% mAP50** |
| **3** | **[Seatbelt Detection](file:///f:/Coding/project/Traffic%20optimizer/seatbelt%20detection)** | Windshield Vision Classifier | Identifies driver and front-passenger seatbelt compliance |
| **4** | **[Mobile Phone Detection](file:///f:/Coding/project/Traffic%20optimizer/mobile%20phone%20detection)** | Cabin Pose & Object Detection | Flags distracted driving events (holding / operating phone) |
| **5** | **[Number Plate ANPR](file:///f:/Coding/project/Traffic%20optimizer/number%20plate%20detection)** | YOLO Plate Localization + OCR | Extracts alphanumeric license plate text (e.g. `KA01AB1234`) |
| **6** | **[Speed Detection](file:///f:/Coding/project/Traffic%20optimizer/speed%20detection)** | Homography & 2-Frame Tracking | Converts pixel displacement to real km/h with over-speeding alerts |
| **7** | **[Wrong Side Detection](file:///f:/Coding/project/Traffic%20optimizer/wrong%20side%20detection)** | 2D Vector Cross Product + $\cos\theta$ | Analyzes road centerline & flags wrong-way travel ($\cos\theta < -0.3$) |
| **8** | **[Accident Detection](file:///f:/Coding/project/Traffic%20optimizer/accident%20detection)** | Crash & Rollover Detector | Instant emergency incident alerts with rescue dispatch flags |
| **9** | **[Pothole Detection](file:///f:/Coding/project/Traffic%20optimizer/pothole%20detection)** | Road Surface Rupture Vision | Classifies road degradation (Severe, Moderate, Low) for maintenance |
| **10** | **[Red Light Jumping (RLVD)](file:///f:/Coding/project/Traffic%20optimizer/red%20light%20jumping%20detection)** | Stop-Line Intersection Math | Confirms stop-line crossing on RED after $0.5\text{s}$ grace period |
| **11** | **[Dangerous Driving Scoring](file:///f:/Coding/project/Traffic%20optimizer/dangerous%20driving%20detection)** | 10 Decomposed Kinematic Detectors | Exposure-normalized safety scores with **$\ge 2.0\text{s}$ update throttling** |
| **12** | **[Satellite Danger & CCTV](file:///f:/Coding/project/Traffic%20optimizer/danger%20assessment)** | Kasa Circle Fit & Spatial NMS | Analyzes GeoTIFF curvature (GSD) & recommends CCTV sites ($\ge 200\text{m}$ apart) |

---

## 🚀 FastAPI Backend Endpoints Specification

Base URL: `http://localhost:8000` | Interactive Docs: `http://localhost:8000/docs`

### 1. System & Health Endpoints
- **`GET /`**: Platform overview, operational status, and module readiness index.
- **`GET /api/v1/health`**: Diagnostic check for OpenCV, PyTorch/YOLO, Rasterio, and storage adapters.

### 2. Traffic Vision & Detection Endpoints
| HTTP Method & Path | Input Specification | Output Specification |
| :--- | :--- | :--- |
| **`POST /api/v1/detect/vehicles`** | **Multipart Form**: `image` (JPEG/PNG) | `total_vehicles`, `class_breakdown`, `detections` (BBoxes, confidence) |
| **`POST /api/v1/detect/helmet`** | **Multipart Form**: `image` (Two-wheeler scene) | `total_riders`, `with_helmet_count`, `without_helmet_count`, BBoxes |
| **`POST /api/v1/detect/seatbelt`** | **Multipart Form**: `image` (Cabin view) | `occupants_scanned`, `seatbelt_fastened_count`, `violation_count`, BBoxes |
| **`POST /api/v1/detect/mobile-phone`** | **Multipart Form**: `image` (Cabin view) | `distracted_drivers_detected`, `violation_flag`, BBoxes |
| **`POST /api/v1/detect/number-plate`** | **Multipart Form**: `image` (Vehicle view) | `total_plates_found`, `plates` (`plate_text`, `confidence`, BBox) |
| **`POST /api/v1/detect/speed`** | **JSON**: `pixel_distance`, `time_delta_seconds`, `homography_scale`, `speed_limit_kmh` | `speed_kmh`, `speed_limit_kmh`, `is_overspeeding`, `excess_speed_kmh` |
| **`POST /api/v1/detect/wrong-side`** | **JSON**: `motion_vector` $[dx, dy]$, `expected_lane_vector` $[dx, dy]$, `cosine_threshold` | `cosine_similarity`, `is_wrong_side` (bool), `severity` (CRITICAL/SAFE) |
| **`POST /api/v1/detect/accident`** | **Multipart Form**: `image` (CCTV feed) | `accident_detected`, `severity_level`, `emergency_dispatch_recommended` |
| **`POST /api/v1/detect/pothole`** | **Multipart Form**: `image` (Road surface) | `potholes_detected`, `severity_rating`, `detections` (BBoxes) |
| **`POST /api/v1/detect/red-light`** | **JSON**: `signal_state`, `red_elapsed_seconds`, `vehicle_centroid_prev`, `vehicle_centroid_curr`, `stop_line_p1`, `stop_line_p2`, `grace_period_seconds` | `violation_confirmed`, `crossed_stop_line`, `signal_state`, `penalty_amount_inr` |
| **`POST /api/v1/analyze-frame`** | **Multipart Form**: `image` (Single CCTV frame) | **Unified Response**: Executes all vision detectors concurrently and returns aggregated infraction summary |

### 3. Driver Safety & Trajectory Scoring Endpoints
| HTTP Method & Path | Input Specification | Output Specification |
| :--- | :--- | :--- |
| **`POST /api/v1/driver/trajectory-update`** | **JSON**: `driver_or_plate_id`, `trajectory_points` ($[x, y]$, speed, heading, lane), `distance_driven_km`, optional relational context (tailgating headway, merging gap, overtaking speeds) | `session_score` (0-100), `running_lifetime_score`, `violations` list (throttled to $\ge 2\text{s}$), `safety_tier` |
| **`GET /api/v1/driver/{driver_or_plate_id}/score`** | **URL Path**: `driver_or_plate_id` | Lifetime exposure-normalized safety score, total sessions, and SQL-ready DB payload |

### 4. Danger Assessment & Satellite CCTV Optimizer Endpoints
| HTTP Method & Path | Input Specification | Output Specification |
| :--- | :--- | :--- |
| **`POST /api/v1/danger-assessment/daily-event`** | **JSON**: `camera_id`, `segment_id`, `day_str`, telemetry counts (`near_miss`, `hard_brake`, `wrong_side`, `accident`, `speed_variance`, `geometry_score`) | `behavior_score`, `geometry_score`, `final_location_danger_score`, `hazard_level` |
| **`POST /api/v1/danger-assessment/satellite-cctv`** | **Query Params**: `traffic_prior` ($0.0 - 1.0$), `top_k` (default: 5) | `total_sites_identified`, `minimum_separation_meters` ($200\text{m}$), `recommended_cctv_sites` (Rank, Lat, Lon, Maps URL, Score), `alert_summary` |

---

## 🗄️ PostgreSQL Database Schemas (Production DDL)

### 1. Daily Camera Telemetry & Danger Scores
```sql
CREATE TABLE IF NOT EXISTS camera_daily_stats (
    camera_id       BIGINT NOT NULL,
    segment_id      BIGINT NOT NULL,
    day             DATE NOT NULL,
    near_miss       INT DEFAULT 0,
    hard_brake      INT DEFAULT 0,
    wrong_side      INT DEFAULT 0,
    accident        INT DEFAULT 0,
    vehicle_count   INT DEFAULT 0,
    speed_mean      DOUBLE PRECISION DEFAULT 0.0,
    speed_m2        DOUBLE PRECISION DEFAULT 0.0,
    speed_n         INT DEFAULT 0,
    updated_at      TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (camera_id, day)
);

CREATE TABLE IF NOT EXISTS camera_risk_scores (
    camera_id       BIGINT NOT NULL,
    segment_id      BIGINT NOT NULL,
    day             DATE NOT NULL,
    danger_score    DOUBLE PRECISION NOT NULL,
    behavior_score  DOUBLE PRECISION NOT NULL,
    geometry_score  DOUBLE PRECISION NOT NULL,
    created_at      TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (camera_id, day)
);
```

### 2. Red Light Violations & E-Challan Tables
```sql
CREATE TABLE IF NOT EXISTS red_light_violations (
    violation_id            BIGSERIAL PRIMARY KEY,
    camera_id               VARCHAR(50) NOT NULL,
    intersection_id         VARCHAR(50) NOT NULL,
    timestamp               TIMESTAMP WITH TIME ZONE NOT NULL,
    vehicle_class           VARCHAR(30) NOT NULL,
    plate_number            VARCHAR(20) NOT NULL,
    red_elapsed_time_sec    DOUBLE PRECISION NOT NULL,
    evidence_frame_pre_url  TEXT NOT NULL,
    evidence_frame_mid_url  TEXT NOT NULL,
    evidence_frame_post_url TEXT NOT NULL,
    fine_amount             NUMERIC(10, 2) DEFAULT 1000.00,
    status                  VARCHAR(30) DEFAULT 'PENDING_REVIEW',
    created_at              TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
```

### 3. Driver Safety & Trajectory Sessions
```sql
CREATE TABLE IF NOT EXISTS driver_sessions (
    session_id          BIGSERIAL PRIMARY KEY,
    driver_or_plate_id  VARCHAR(50) NOT NULL,
    distance_km         DOUBLE PRECISION NOT NULL,
    session_score       DOUBLE PRECISION NOT NULL,
    total_violations    INT DEFAULT 0,
    created_at          TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS driver_violations (
    violation_id        BIGSERIAL PRIMARY KEY,
    session_id          BIGINT REFERENCES driver_sessions(session_id),
    driver_or_plate_id  VARCHAR(50) NOT NULL,
    violation_type      VARCHAR(50) NOT NULL,
    timestamp           TIMESTAMP WITH TIME ZONE NOT NULL,
    severity            DOUBLE PRECISION NOT NULL,
    metadata_json       JSONB,
    created_at          TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS driver_safety_scores (
    driver_or_plate_id      VARCHAR(50) PRIMARY KEY,
    total_distance_km       DOUBLE PRECISION DEFAULT 0.0,
    lifetime_safety_score   DOUBLE PRECISION NOT NULL,
    risk_tier               VARCHAR(20) DEFAULT 'SAFE',
    last_updated            TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
```

---

## ⚡ Quickstart & Installation Guide

### 1. Clone & Setup Python Environment
```bash
# Clone the repository
git clone https://github.com/your-username/traffic-optimizer.git
cd "Traffic optimizer"

# Create virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch FastAPI Server
```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Access Swagger API Documentation
Open your browser and navigate to:
```
http://localhost:8000/docs
```

---

## 📁 Repository Directory Structure

```
Traffic optimizer/
├── main.py                           # Unified FastAPI Application (All 12 Modules Integrated)
├── requirements.txt                  # Python Package Dependencies
├── README.md                         # Master Documentation
│
├── accident detection/               # Vehicle Collision & Rollover Emergency Vision
│   ├── best.pt
│   └── README.md
├── danger assessment/                # Location Daily Telemetry & Satellite CCTV Optimizer
│   ├── best.pt
│   ├── satellite_cctv_recommendation.py
│   └── README.md
├── dangerous driving detection/      # 10 Kinematic Detectors, 2s Throttling & Exposure Scoring
│   ├── driver_behavior_scorer.py
│   └── README.md
├── helmet detection/                 # Two-Wheeler Helmet Compliance Detector
│   ├── best.pt
│   ├── verification_images/
│   └── README.md
├── mobile phone detection/           # Driver Distracted Phone Usage Vision
│   ├── best.pt
│   └── README.md
├── number plate detection/           # License Plate Localization & ANPR OCR
│   ├── best.pt
│   └── README.md
├── pothole detection/                # Road Surface Degradation & Rupture Vision
│   ├── best.pt
│   └── README.md
├── red light jumping detection/      # Stop-Line Segment Math & 3-Frame RLVD Architecture
│   └── README.md
├── seatbelt detection/               # Windshield Cabin Seatbelt Enforcement Vision
│   ├── best.pt
│   └── README.md
├── speed detection/                  # Perspective Homography Over-Speeding Measurement
│   ├── best.pt
│   └── README.md
├── vehicle detection/                # Multi-Class Vehicle Detection (Cars, Buses, Trucks)
│   ├── best.pt
│   └── README.md
└── wrong side detection/             # 2D Cross Product & Vector Dot Product Lane Analysis
    ├── best.pt
    └── README.md
```
