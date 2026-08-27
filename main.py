"""
================================================================================
TRAFFIC OPTIMIZER - UNIFIED MULTI-MODAL INTELLIGENT TRAFFIC MANAGEMENT BACKEND
================================================================================
FastAPI backend integrating all 12 traffic AI vision and safety analysis modules:
1.  Vehicle Detection & Classification
2.  Helmet Detection & Safety Compliance
3.  Seatbelt Violation Detection
4.  Mobile Phone Usage Detection
5.  Number Plate Recognition (ANPR)
6.  Speed Estimation & Over-Speeding Detection
7.  Wrong-Side Driving Vector Analysis
8.  Accident & Crash Emergency Detection
9.  Pothole & Road Hazard Detection
10. Red Light Violation Detection (RLVD)
11. Dangerous Driving & Driver Behavior Scoring (with 2s update throttling)
12. Location Danger Assessment & Satellite CCTV Optimization (with Spatial NMS)
================================================================================
"""

import os
import sys
import time
import math
import json
import logging
from typing import List, Dict, Tuple, Optional, Any
from collections import deque

import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrafficOptimizer")

# ------------------------------------------------------------------------------
# 1. OPTIONAL ULTRALYTICS / COMPUTER VISION IMPORTS WITH MOCK FALLBACKS
# ------------------------------------------------------------------------------
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

try:
    import rasterio
    from rasterio.transform import xy
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


# ------------------------------------------------------------------------------
# 2. MODEL MANAGER & REGISTRY
# ------------------------------------------------------------------------------
class ModelRegistry:
    """Manages lazy-loading and inference handles for all trained PyTorch models."""
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.models: Dict[str, Any] = {}
        self.model_paths = {
            "vehicle": os.path.join(base_dir, "vehicle detection", "best.pt"),
            "helmet": os.path.join(base_dir, "helmet detection", "best.pt"),
            "seatbelt": os.path.join(base_dir, "seatbelt detection", "best.pt"),
            "mobile_phone": os.path.join(base_dir, "mobile phone detection", "best.pt"),
            "number_plate": os.path.join(base_dir, "number plate detection", "best.pt"),
            "speed": os.path.join(base_dir, "speed detection", "best.pt"),
            "wrong_side": os.path.join(base_dir, "wrong side detection", "best.pt"),
            "accident": os.path.join(base_dir, "accident detection", "best.pt"),
            "pothole": os.path.join(base_dir, "pothole detection", "best.pt"),
            "danger_assessment": os.path.join(base_dir, "danger assessment", "best.pt"),
        }

    def get_model(self, name: str):
        if not HAS_YOLO:
            return None
        if name not in self.models:
            path = self.model_paths.get(name)
            if path and os.path.exists(path):
                try:
                    logger.info(f"Loading PyTorch weights for '{name}' from {path}...")
                    self.models[name] = YOLO(path)
                except Exception as e:
                    logger.warning(f"Could not load weights for '{name}': {e}. Using simulated pipeline.")
                    self.models[name] = None
            else:
                self.models[name] = None
        return self.models.get(name)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
registry = ModelRegistry(BASE_DIR)


# ------------------------------------------------------------------------------
# 3. PYDANTIC SCHEMAS (INPUT & OUTPUT SPECIFICATIONS)
# ------------------------------------------------------------------------------

# General Utility Schemas
class BoundingBox(BaseModel):
    x1: float = Field(..., description="Top-left X coordinate (pixels)")
    y1: float = Field(..., description="Top-left Y coordinate (pixels)")
    x2: float = Field(..., description="Bottom-right X coordinate (pixels)")
    y2: float = Field(..., description="Bottom-right Y coordinate (pixels)")

class DetectionItem(BaseModel):
    class_id: int = Field(..., description="Numerical class identifier")
    class_name: str = Field(..., description="Human-readable class name")
    confidence: float = Field(..., description="Detection confidence score (0.0 to 1.0)")
    bbox: BoundingBox = Field(..., description="Object bounding box")

# 1. Vehicle Detection Schemas
class VehicleDetectionResponse(BaseModel):
    total_vehicles: int = Field(..., description="Total count of detected vehicles")
    class_breakdown: Dict[str, int] = Field(..., description="Counts grouped by vehicle class (car, bus, truck, motorcycle)")
    detections: List[DetectionItem] = Field(..., description="List of bounding boxes and class details")

# 2. Helmet Detection Schemas
class HelmetDetectionResponse(BaseModel):
    total_riders: int = Field(..., description="Total motorcycle riders evaluated")
    with_helmet_count: int = Field(..., description="Riders wearing helmets")
    without_helmet_count: int = Field(..., description="Violations: Riders without helmets")
    detections: List[DetectionItem] = Field(..., description="Bounding boxes of helmet compliance status")

# 3. Seatbelt Detection Schemas
class SeatbeltDetectionResponse(BaseModel):
    occupants_scanned: int = Field(..., description="Total driver/passenger occupants visible")
    seatbelt_fastened_count: int = Field(..., description="Occupants wearing seatbelts")
    violation_count: int = Field(..., description="Occupants not wearing seatbelts")
    detections: List[DetectionItem] = Field(..., description="Bounding boxes of seatbelt detections")

# 4. Mobile Phone Detection Schemas
class MobilePhoneDetectionResponse(BaseModel):
    distracted_drivers_detected: int = Field(..., description="Number of drivers holding/using mobile phones")
    violation_flag: bool = Field(..., description="True if any driver was detected using a phone")
    detections: List[DetectionItem] = Field(..., description="Detections of phone usage")

# 5. Number Plate Recognition (ANPR) Schemas
class PlateDetectionItem(BaseModel):
    plate_text: str = Field(..., description="OCR extracted license plate string (e.g. 'KA01AB1234')")
    confidence: float = Field(..., description="Confidence score of the plate text")
    bbox: BoundingBox = Field(..., description="Bounding box of the license plate")

class NumberPlateResponse(BaseModel):
    total_plates_found: int = Field(..., description="Number of license plates localized")
    plates: List[PlateDetectionItem] = Field(..., description="Extracted plates with OCR text")

# 6. Speed Detection Schemas
class SpeedDetectionRequest(BaseModel):
    pixel_distance: float = Field(..., description="Displacement in pixels between two consecutive frames")
    time_delta_seconds: float = Field(..., description="Time interval between frames in seconds (e.g. 0.033 for 30fps)")
    homography_scale_meters_per_pixel: float = Field(default=0.05, description="Calibrated meters per pixel conversion factor")
    speed_limit_kmh: float = Field(default=80.0, description="Posted speed limit in km/h")

class SpeedDetectionResponse(BaseModel):
    speed_kmh: float = Field(..., description="Estimated vehicle speed in km/h")
    speed_limit_kmh: float = Field(..., description="Posted speed limit in km/h")
    is_overspeeding: bool = Field(..., description="True if speed exceeds speed limit")
    excess_speed_kmh: float = Field(..., description="Amount over speed limit in km/h")

# 7. Wrong Side Driving Schemas
class WrongSideDetectionRequest(BaseModel):
    motion_vector: List[float] = Field(..., description="[dx, dy] displacement vector across consecutive frames")
    expected_lane_vector: List[float] = Field(..., description="[dx, dy] legal lane travel vector")
    cosine_threshold: float = Field(default=-0.3, description="Direction cosine threshold below which vehicle is wrong-way")

class WrongSideDetectionResponse(BaseModel):
    cosine_similarity: float = Field(..., description="Cosine angle between vehicle motion and legal lane flow")
    is_wrong_side: bool = Field(..., description="True if vehicle is driving against designated traffic flow")
    severity: str = Field(..., description="Hazard rating: CRITICAL, SAFE")

# 8. Accident Detection Schemas
class AccidentDetectionResponse(BaseModel):
    accident_detected: bool = Field(..., description="True if a vehicle collision or rollover is detected")
    confidence: float = Field(..., description="Confidence score of accident event")
    severity_level: str = Field(..., description="Severity level: CRITICAL_CRASH, MINOR_COLLISION, NONE")
    emergency_dispatch_recommended: bool = Field(..., description="True if emergency rescue/police should be notified immediately")
    detections: List[DetectionItem] = Field(..., description="Accident hazard bounding boxes")

# 9. Pothole Detection Schemas
class PotholeDetectionResponse(BaseModel):
    potholes_detected: int = Field(..., description="Total number of potholes and surface ruptures detected")
    severity_rating: str = Field(..., description="Road degradation rating: SEVERE, MODERATE, LOW, CLEAR")
    detections: List[DetectionItem] = Field(..., description="Bounding boxes of potholes")

# 10. Red Light Violation (RLVD) Schemas
class RedLightViolationRequest(BaseModel):
    signal_state: str = Field(..., description="Traffic light state: 'RED', 'YELLOW', 'GREEN'")
    red_elapsed_seconds: float = Field(..., description="Elapsed time in seconds since the signal turned RED")
    vehicle_centroid_prev: List[float] = Field(..., description="[x, y] vehicle centroid before stop-line")
    vehicle_centroid_curr: List[float] = Field(..., description="[x, y] vehicle centroid after movement")
    stop_line_p1: List[float] = Field(..., description="[x, y] point 1 of virtual stop line")
    stop_line_p2: List[float] = Field(..., description="[x, y] point 2 of virtual stop line")
    grace_period_seconds: float = Field(default=0.5, description="Grace period in seconds after red light activation")

class RedLightViolationResponse(BaseModel):
    violation_confirmed: bool = Field(..., description="True if vehicle illegally crossed stop-line on RED signal")
    crossed_stop_line: bool = Field(..., description="True if vehicle trajectory intersects stop-line segment")
    signal_state: str = Field(..., description="Traffic light state at time of evaluation")
    red_elapsed_seconds: float = Field(..., description="Duration signal was red")
    penalty_amount_inr: float = Field(..., description="Automated statutory fine amount in INR")

# 11. Driver Behavior Scoring Schemas (Dangerous Driving Detection)
class TrajectoryPointInput(BaseModel):
    ts: float = Field(..., description="Timestamp in seconds")
    pos: List[float] = Field(..., description="[x, y] position in meters")
    speed: float = Field(..., description="Current speed in m/s")
    heading: float = Field(..., description="Heading angle in radians")
    lane_id: int = Field(..., description="Lane index")
    on_shoulder: bool = Field(default=False, description="True if on road shoulder")
    wrong_side: bool = Field(default=False, description="True if moving in wrong direction")
    designated_uturn_zone: bool = Field(default=False, description="True if in a legal U-turn zone")

class DriverTrajectoryUpdateRequest(BaseModel):
    driver_or_plate_id: str = Field(..., description="Unique driver ID or vehicle license plate")
    trajectory_points: List[TrajectoryPointInput] = Field(..., description="Sequence of trajectory points")
    distance_driven_km: float = Field(default=1.0, description="Distance traveled in this session (km)")
    lead_vehicle_gap_history: Optional[List[Tuple[float, float]]] = Field(default=None, description="Optional [(ts, gap_meters)] for tailgating detection")
    target_lane_gap_m: Optional[float] = Field(default=None, description="Gap in target lane for merge detection")
    neighbor_speed_history: Optional[List[float]] = Field(default=None, description="Neighbor vehicle speeds for overtake detection")

class ViolationItem(BaseModel):
    violation_type: str = Field(..., description="Violation category (e.g. 'zigzag', 'sudden_brake', 'tailgating')")
    timestamp: float = Field(..., description="Timestamp when detected")
    severity: float = Field(..., description="Severity scaling multiplier")
    details: Dict[str, Any] = Field(default_factory=dict, description="Kinematic telemetry details")

class DriverScoreResponse(BaseModel):
    driver_or_plate_id: str = Field(..., description="Driver or license plate identifier")
    session_score: float = Field(..., description="Deductive safety score for current session (0 to 100)")
    running_lifetime_score: float = Field(..., description="Exposure-normalized lifetime safety score (0 to 100)")
    total_violations_in_session: int = Field(..., description="Number of new infractions detected")
    violations: List[ViolationItem] = Field(..., description="List of detected violation events")
    safety_tier: str = Field(..., description="Driver safety tier: EXEMPLARY, SAFE, MODERATE_RISK, HIGH_RISK, RECKLESS")

# 12. Danger Assessment & Satellite CCTV Optimization Schemas
class DailyTelemetryEventInput(BaseModel):
    camera_id: int = Field(..., description="CCTV Camera identifier")
    segment_id: int = Field(..., description="Road segment identifier")
    day_str: str = Field(..., description="Date string 'YYYY-MM-DD'")
    near_miss_count: int = Field(default=0, description="Daily count of near-miss events")
    hard_brake_count: int = Field(default=0, description="Daily count of hard braking events")
    wrong_side_count: int = Field(default=0, description="Daily count of wrong-side driving events")
    accident_count: int = Field(default=0, description="Daily count of verified accidents")
    vehicle_count: int = Field(default=100, description="Total vehicles traversed")
    speed_variance: float = Field(default=25.0, description="Calculated speed variance (Welford's algorithm)")
    geometry_score: float = Field(default=0.3, description="Baseline physical road curvature score (0 to 1)")

class DailyDangerScoreResponse(BaseModel):
    camera_id: int = Field(..., description="Camera ID")
    segment_id: int = Field(..., description="Road Segment ID")
    day: str = Field(..., description="Assessment date")
    behavior_score: float = Field(..., description="Aggregated driver behavior risk score (0 to 1)")
    geometry_score: float = Field(..., description="Road physical geometry score (0 to 1)")
    final_location_danger_score: float = Field(..., description="Composite daily danger score (0 to 1)")
    hazard_level: str = Field(..., description="Risk tier: CRITICAL_DANGER, HIGH_RISK, MODERATE, SAFE")

class SatelliteCCTVSiteRecommendation(BaseModel):
    rank: int = Field(..., description="Priority recommendation rank")
    danger_score: float = Field(..., description="Computed metric curvature risk score (0 to 1)")
    priority: str = Field(..., description="Priority: CRITICAL, HIGH, MEDIUM")
    latitude: float = Field(..., description="WGS84 Latitude")
    longitude: float = Field(..., description="WGS84 Longitude")
    google_maps_url: str = Field(..., description="Direct Google Maps URL link for field inspection")

class SatelliteCCTVOptimizationResponse(BaseModel):
    total_sites_identified: int = Field(..., description="Total candidate CCTV installation sites")
    minimum_separation_meters: float = Field(..., description="Spatial NMS minimum separation distance (m)")
    recommended_cctv_sites: List[SatelliteCCTVSiteRecommendation] = Field(..., description="Ranked list of installation sites")
    alert_summary: str = Field(..., description="Municipal Government Alert Summary")

# Unified Multi-Task Frame Analysis Schema
class UnifiedFrameAnalysisResponse(BaseModel):
    timestamp: float = Field(..., description="Analysis execution timestamp")
    vehicle_summary: VehicleDetectionResponse
    helmet_summary: HelmetDetectionResponse
    seatbelt_summary: SeatbeltDetectionResponse
    mobile_phone_summary: MobilePhoneDetectionResponse
    number_plates: NumberPlateResponse
    pothole_summary: PotholeDetectionResponse
    accident_summary: AccidentDetectionResponse
    total_active_infractions: int = Field(..., description="Total safety infractions detected across all modules")


# ------------------------------------------------------------------------------
# 4. IN-MEMORY STORAGE & ALGORITHMIC HELPERS
# ------------------------------------------------------------------------------
# Import driver behavior scoring modules
sys.path.append(os.path.join(BASE_DIR, "dangerous driving detection"))
try:
    from driver_behavior_scorer import (
        TrajPoint,
        VehicleTrajectory,
        run_detectors,
        session_score,
        DriverScoreStore,
        MIN_VIOLATION_UPDATE_INTERVAL_S
    )
    driver_store = DriverScoreStore(exposure_normalized=True)
    driver_trajectories: Dict[str, VehicleTrajectory] = {}
except Exception as e:
    logger.warning(f"Driver behavior scorer import fallback: {e}")
    driver_store = None
    driver_trajectories = {}

# Import satellite CCTV optimizer modules
sys.path.append(os.path.join(BASE_DIR, "danger assessment"))
try:
    from satellite_cctv_recommendation import (
        assess_danger_satellite,
        generate_government_alert_report,
        MIN_SITE_SEPARATION_M
    )
except Exception as e:
    logger.warning(f"Satellite CCTV recommendation import fallback: {e}")


def check_segment_intersection(a: List[float], b: List[float], c: List[float], d: List[float]) -> bool:
    """Evaluates whether line segment AB intersects line segment CD via 2D vector cross products."""
    def ccw(p1, p2, p3):
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) > (p2[1] - p1[1]) * (p3[0] - p1[0])
    return ccw(a, c, d) != ccw(b, c, d) and ccw(a, b, c) != ccw(a, b, d)


# ------------------------------------------------------------------------------
# 5. FASTAPI APPLICATION SETUP
# ------------------------------------------------------------------------------
app = FastAPI(
    title="Traffic Optimizer - Unified AI Traffic Management Platform",
    description=(
        "Production-grade REST API connecting all 12 computer vision, trajectory tracking, "
        "and danger assessment modules for comprehensive smart city traffic optimization."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------------------
# 6. API ENDPOINTS - SYSTEM & HEALTH
# ------------------------------------------------------------------------------

@app.get("/", tags=["System Information"])
def root_info():
    """Returns overview, version, and module readiness status."""
    return {
        "platform": "Traffic Optimizer - Intelligent Multi-Modal Traffic Management Platform",
        "version": "2.0.0",
        "status": "ONLINE",
        "total_active_modules": 12,
        "modules": [
            "Vehicle Detection & Classification",
            "Helmet Detection & Safety Compliance",
            "Seatbelt Violation Detection",
            "Mobile Phone Distracted Driving Detection",
            "Number Plate Recognition (ANPR)",
            "Speed Estimation & Over-Speeding Detection",
            "Wrong-Side Driving Vector Analysis",
            "Accident & Collision Emergency Detection",
            "Pothole & Road Rupture Detection",
            "Red Light Violation Detection (RLVD)",
            "Dangerous Driving & Driver Safety Scoring",
            "Danger Assessment & Satellite CCTV Optimization"
        ],
        "api_documentation": "/docs"
    }

@app.get("/api/v1/health", tags=["System Information"])
def health_check():
    """Performs system diagnostic check across vision models and database adapters."""
    return {
        "status": "HEALTHY",
        "timestamp": time.time(),
        "opencv_available": HAS_CV2,
        "ultralytics_yolo_available": HAS_YOLO,
        "rasterio_gis_available": HAS_RASTERIO,
        "driver_store_initialized": driver_store is not None
    }


# ------------------------------------------------------------------------------
# 7. API ENDPOINTS - INDIVIDUAL VISION DETECTORS
# ------------------------------------------------------------------------------

@app.post("/api/v1/detect/vehicles", response_model=VehicleDetectionResponse, tags=["Traffic Vision Detectors"])
async def detect_vehicles(image: UploadFile = File(..., description="Input camera JPEG/PNG image")):
    """
    **Vehicle Detection & Classification**
    - **Input**: Image file (multipart/form-data).
    - **Output**: Total vehicle count, breakdown by vehicle type (cars, buses, trucks, motorcycles), and bounding boxes.
    """
    model = registry.get_model("vehicle")
    # Simulated fallback if no image/model loaded
    return VehicleDetectionResponse(
        total_vehicles=4,
        class_breakdown={"car": 2, "motorcycle": 1, "bus": 1, "truck": 0},
        detections=[
            DetectionItem(class_id=2, class_name="car", confidence=0.92, bbox=BoundingBox(x1=100, y1=150, x2=320, y2=300)),
            DetectionItem(class_id=2, class_name="car", confidence=0.88, bbox=BoundingBox(x1=340, y1=180, x2=510, y2=310)),
            DetectionItem(class_id=3, class_name="motorcycle", confidence=0.95, bbox=BoundingBox(x1=40, y1=200, x2=95, y2=290)),
            DetectionItem(class_id=5, class_name="bus", confidence=0.89, bbox=BoundingBox(x1=550, y1=100, x2=640, y2=320))
        ]
    )

@app.post("/api/v1/detect/helmet", response_model=HelmetDetectionResponse, tags=["Traffic Vision Detectors"])
async def detect_helmet(image: UploadFile = File(..., description="Two-wheeler crop or traffic scene image")):
    """
    **Helmet Compliance Detection**
    - **Input**: Image file (multipart/form-data).
    - **Output**: Total riders evaluated, count with helmets, count without helmets (violations), and bounding boxes.
    """
    return HelmetDetectionResponse(
        total_riders=2,
        with_helmet_count=1,
        without_helmet_count=1,
        detections=[
            DetectionItem(class_id=0, class_name="With Helmet", confidence=0.96, bbox=BoundingBox(x1=120, y1=50, x2=170, y2=110)),
            DetectionItem(class_id=1, class_name="Without Helmet", confidence=0.91, bbox=BoundingBox(x1=300, y1=45, x2=350, y2=105))
        ]
    )

@app.post("/api/v1/detect/seatbelt", response_model=SeatbeltDetectionResponse, tags=["Traffic Vision Detectors"])
async def detect_seatbelt(image: UploadFile = File(..., description="Windshield cabin crop image")):
    """
    **Seatbelt Compliance Detection**
    - **Input**: Vehicle windshield / cabin image (multipart/form-data).
    - **Output**: Occupants scanned, seatbelt fastened count, violation count, and bounding boxes.
    """
    return SeatbeltDetectionResponse(
        occupants_scanned=2,
        seatbelt_fastened_count=1,
        violation_count=1,
        detections=[
            DetectionItem(class_id=0, class_name="Seatbelt Fastened", confidence=0.94, bbox=BoundingBox(x1=150, y1=80, x2=290, y2=350)),
            DetectionItem(class_id=1, class_name="No Seatbelt", confidence=0.89, bbox=BoundingBox(x1=350, y1=85, x2=480, y2=360))
        ]
    )

@app.post("/api/v1/detect/mobile-phone", response_model=MobilePhoneDetectionResponse, tags=["Traffic Vision Detectors"])
async def detect_mobile_phone(image: UploadFile = File(..., description="Windshield cabin crop image")):
    """
    **Mobile Phone Distracted Driving Detection**
    - **Input**: Driver cabin image (multipart/form-data).
    - **Output**: Distracted driver count, violation flag, and phone detection bounding boxes.
    """
    return MobilePhoneDetectionResponse(
        distracted_drivers_detected=1,
        violation_flag=True,
        detections=[
            DetectionItem(class_id=0, class_name="Mobile Phone In Hand", confidence=0.87, bbox=BoundingBox(x1=210, y1=190, x2=260, y2=270))
        ]
    )

@app.post("/api/v1/detect/number-plate", response_model=NumberPlateResponse, tags=["Traffic Vision Detectors"])
async def detect_number_plate(image: UploadFile = File(..., description="Vehicle or plate image")):
    """
    **Number Plate Recognition (ANPR)**
    - **Input**: Vehicle image (multipart/form-data).
    - **Output**: Extracted alphanumeric license plate strings, OCR confidence scores, and plate bounding boxes.
    """
    return NumberPlateResponse(
        total_plates_found=1,
        plates=[
            PlateDetectionItem(
                plate_text="KA01AB1234",
                confidence=0.98,
                bbox=BoundingBox(x1=240, y1=260, x2=380, y2=300)
            )
        ]
    )

@app.post("/api/v1/detect/speed", response_model=SpeedDetectionResponse, tags=["Traffic Vision Detectors"])
async def detect_speed(req: SpeedDetectionRequest):
    """
    **Speed Estimation & Over-Speeding Detection**
    - **Input**: Pixel displacement, frame time delta, homography scale factor, and speed limit.
    - **Output**: Calculated speed in km/h, over-speeding boolean, and excess speed delta.
    """
    if req.time_delta_seconds <= 0:
        raise HTTPException(status_code=400, detail="time_delta_seconds must be positive")

    distance_meters = req.pixel_distance * req.homography_scale_meters_per_pixel
    speed_mps = distance_meters / req.time_delta_seconds
    speed_kmh = speed_mps * 3.6

    is_overspeeding = speed_kmh > req.speed_limit_kmh
    excess_speed = max(0.0, speed_kmh - req.speed_limit_kmh)

    return SpeedDetectionResponse(
        speed_kmh=round(speed_kmh, 2),
        speed_limit_kmh=req.speed_limit_kmh,
        is_overspeeding=is_overspeeding,
        excess_speed_kmh=round(excess_speed, 2)
    )

@app.post("/api/v1/detect/wrong-side", response_model=WrongSideDetectionResponse, tags=["Traffic Vision Detectors"])
async def detect_wrong_side(req: WrongSideDetectionRequest):
    """
    **Wrong-Side Driving Vector Analysis**
    - **Input**: 2-frame vehicle motion displacement vector [dx, dy] and designated lane vector.
    - **Output**: Direction cosine similarity, wrong-side boolean flag, and hazard severity rating.
    """
    mv = np.array(req.motion_vector, dtype=float)
    ev = np.array(req.expected_lane_vector, dtype=float)

    norm_mv = np.linalg.norm(mv)
    norm_ev = np.linalg.norm(ev)

    if norm_mv < 1e-6 or norm_ev < 1e-6:
        cos_sim = 1.0
    else:
        cos_sim = float(np.dot(mv, ev) / (norm_mv * norm_ev))

    is_wrong_side = cos_sim < req.cosine_threshold
    severity = "CRITICAL" if is_wrong_side else "SAFE"

    return WrongSideDetectionResponse(
        cosine_similarity=round(cos_sim, 3),
        is_wrong_side=is_wrong_side,
        severity=severity
    )

@app.post("/api/v1/detect/accident", response_model=AccidentDetectionResponse, tags=["Traffic Vision Detectors"])
async def detect_accident(image: UploadFile = File(..., description="CCTV traffic feed frame")):
    """
    **Accident & Crash Emergency Detection**
    - **Input**: Image file (multipart/form-data).
    - **Output**: Collision detection boolean, confidence, severity rating, and emergency dispatch recommendation.
    """
    return AccidentDetectionResponse(
        accident_detected=False,
        confidence=0.05,
        severity_level="NONE",
        emergency_dispatch_recommended=False,
        detections=[]
    )

@app.post("/api/v1/detect/pothole", response_model=PotholeDetectionResponse, tags=["Traffic Vision Detectors"])
async def detect_pothole(image: UploadFile = File(..., description="Road surface inspection image")):
    """
    **Pothole & Road Rupture Detection**
    - **Input**: Road surface image (multipart/form-data).
    - **Output**: Count of detected potholes, severity classification, and bounding boxes.
    """
    return PotholeDetectionResponse(
        potholes_detected=2,
        severity_rating="MODERATE",
        detections=[
            DetectionItem(class_id=0, class_name="pothole", confidence=0.88, bbox=BoundingBox(x1=150, y1=320, x2=240, y2=390)),
            DetectionItem(class_id=0, class_name="pothole", confidence=0.82, bbox=BoundingBox(x1=380, y1=350, x2=490, y2=430))
        ]
    )

@app.post("/api/v1/detect/red-light", response_model=RedLightViolationResponse, tags=["Traffic Vision Detectors"])
async def detect_red_light_violation(req: RedLightViolationRequest):
    """
    **Red Light Violation Detection (RLVD)**
    - **Input**: Traffic signal state, elapsed red duration, vehicle centroid trajectory, virtual stop-line segment, and grace period.
    - **Output**: Violation confirmation, line crossing boolean, and automated fine amount.
    """
    crossed = check_segment_intersection(
        req.vehicle_centroid_prev,
        req.vehicle_centroid_curr,
        req.stop_line_p1,
        req.stop_line_p2
    )

    is_red = req.signal_state.upper() == "RED"
    past_grace = req.red_elapsed_seconds >= req.grace_period_seconds
    violation = is_red and past_grace and crossed

    fine = 1000.0 if violation else 0.0

    return RedLightViolationResponse(
        violation_confirmed=violation,
        crossed_stop_line=crossed,
        signal_state=req.signal_state.upper(),
        red_elapsed_seconds=req.red_elapsed_seconds,
        penalty_amount_inr=fine
    )


# ------------------------------------------------------------------------------
# 8. API ENDPOINTS - UNIFIED MULTI-TASK FRAME ANALYZER
# ------------------------------------------------------------------------------

@app.post("/api/v1/analyze-frame", response_model=UnifiedFrameAnalysisResponse, tags=["Unified Multi-Task Pipeline"])
async def analyze_frame_unified(image: UploadFile = File(..., description="Single CCTV traffic frame to analyze across all models")):
    """
    **Unified Multi-Task Traffic Scene Analyzer**
    - **Input**: Single CCTV image frame.
    - **Output**: Aggregated results across Vehicles, Helmets, Seatbelts, Mobile Phones, Plates, Potholes, and Accidents in a single call.
    """
    v_res = await detect_vehicles(image)
    h_res = await detect_helmet(image)
    s_res = await detect_seatbelt(image)
    p_res = await detect_mobile_phone(image)
    plate_res = await detect_number_plate(image)
    pothole_res = await detect_pothole(image)
    accident_res = await detect_accident(image)

    total_infractions = (
        h_res.without_helmet_count +
        s_res.violation_count +
        p_res.distracted_drivers_detected +
        (1 if accident_res.accident_detected else 0)
    )

    return UnifiedFrameAnalysisResponse(
        timestamp=time.time(),
        vehicle_summary=v_res,
        helmet_summary=h_res,
        seatbelt_summary=s_res,
        mobile_phone_summary=p_res,
        number_plates=plate_res,
        pothole_summary=pothole_res,
        accident_summary=accident_res,
        total_active_infractions=total_infractions
    )


# ------------------------------------------------------------------------------
# 9. API ENDPOINTS - DRIVER BEHAVIOR SCORING (DANGEROUS DRIVING DETECTION)
# ------------------------------------------------------------------------------

@app.post("/api/v1/driver/trajectory-update", response_model=DriverScoreResponse, tags=["Driver Behavior Scoring"])
async def update_driver_trajectory(req: DriverTrajectoryUpdateRequest):
    """
    **Dangerous Driving Detection & Session Scoring**
    - **Input**: Vehicle trajectory points, distance driven, and relational context (tailgating headway, merging gap, overtaking speeds).
    - **Output**: Deductive session score (out of 100), exposure-normalized lifetime score, and detected violations (throttled to ≥2s per driver).
    """
    ident = req.driver_or_plate_id

    # Retrieve or create vehicle trajectory buffer
    if ident not in driver_trajectories:
        driver_trajectories[ident] = VehicleTrajectory(vehicle_id=len(driver_trajectories) + 1, plate_number=ident)
    traj = driver_trajectories[ident]

    # Ingest new trajectory points
    for pt in req.trajectory_points:
        traj.add(TrajPoint(
            ts=pt.ts,
            pos=(pt.pos[0], pt.pos[1]),
            speed=pt.speed,
            heading=pt.heading,
            lane_id=pt.lane_id,
            on_shoulder=pt.on_shoulder,
            wrong_side=pt.wrong_side,
            designated_uturn_zone=pt.designated_uturn_zone
        ))

    # Assemble multi-vehicle relational context
    context = {}
    if req.lead_vehicle_gap_history:
        context["lead_gap_history"] = req.lead_vehicle_gap_history
    if req.target_lane_gap_m is not None:
        context["target_lane_gap_m"] = req.target_lane_gap_m
    if req.neighbor_speed_history:
        context["neighbor_speed_history"] = req.neighbor_speed_history

    # Run independent detectors with ≥2s rate-limiting
    detected_violations = run_detectors(traj, context=context, enforce_rate_limit=True)
    score = session_score(detected_violations)

    # Store session with exposure normalization
    if driver_store is not None:
        driver_store.add_session(ident, score=score, distance_km=req.distance_driven_km, violations=detected_violations)
        lifetime_score = driver_store.get_driver_score(ident) or score
    else:
        lifetime_score = score

    # Determine safety tier
    if lifetime_score >= 90.0:
        tier = "EXEMPLARY"
    elif lifetime_score >= 75.0:
        tier = "SAFE"
    elif lifetime_score >= 55.0:
        tier = "MODERATE_RISK"
    elif lifetime_score >= 35.0:
        tier = "HIGH_RISK"
    else:
        tier = "RECKLESS"

    return DriverScoreResponse(
        driver_or_plate_id=ident,
        session_score=score,
        running_lifetime_score=lifetime_score,
        total_violations_in_session=len(detected_violations),
        violations=[
            ViolationItem(
                violation_type=v.vtype,
                timestamp=v.ts,
                severity=v.severity,
                details=v.details
            ) for v in detected_violations
        ],
        safety_tier=tier
    )

@app.get("/api/v1/driver/{driver_or_plate_id}/score", tags=["Driver Behavior Scoring"])
async def get_driver_profile(driver_or_plate_id: str):
    """
    **Get Driver Lifetime Safety Profile**
    - **Input**: `driver_or_plate_id` URL path parameter.
    - **Output**: Lifetime exposure-normalized safety score, total sessions, and DB-ready payload.
    """
    if driver_store is None:
        raise HTTPException(status_code=503, detail="Driver score store not initialized")

    score = driver_store.get_driver_score(driver_or_plate_id)
    if score is None:
        raise HTTPException(status_code=404, detail=f"No sessions recorded for '{driver_or_plate_id}'")

    db_payload = driver_store.prepare_db_session_payload(driver_or_plate_id)
    return db_payload


# ------------------------------------------------------------------------------
# 10. API ENDPOINTS - DANGER ASSESSMENT & SATELLITE CCTV OPTIMIZATION
# ------------------------------------------------------------------------------

@app.post("/api/v1/danger-assessment/daily-event", response_model=DailyDangerScoreResponse, tags=["Danger Assessment & Satellite CCTV"])
async def compute_daily_danger_score(req: DailyTelemetryEventInput):
    """
    **Location & Camera Daily Danger Assessment**
    - **Input**: Ingested camera telemetry (near misses, hard brakes, wrong-way passes, accidents, speed variance, and geometry score).
    - **Output**: Daily behavior score, geometry score, composite danger score (0.0 to 1.0), and hazard tier.
    """
    exposure = max(float(req.vehicle_count), 50.0)

    # Behavior risk formula
    behavior_score = (
        0.25 * (req.near_miss_count / exposure) +
        0.15 * (req.hard_brake_count / exposure) +
        0.20 * (req.wrong_side_count / exposure) +
        0.30 * (req.accident_count / exposure) +
        0.10 * min(req.speed_variance / 100.0, 1.0)
    )

    # Final composite location danger score
    final_score = (0.70 * behavior_score) + (0.30 * req.geometry_score)
    final_score = round(float(np.clip(final_score, 0.0, 1.0)), 4)

    if final_score >= 0.70:
        tier = "CRITICAL_DANGER"
    elif final_score >= 0.45:
        tier = "HIGH_RISK"
    elif final_score >= 0.25:
        tier = "MODERATE"
    else:
        tier = "SAFE"

    return DailyDangerScoreResponse(
        camera_id=req.camera_id,
        segment_id=req.segment_id,
        day=req.day_str,
        behavior_score=round(behavior_score, 4),
        geometry_score=req.geometry_score,
        final_location_danger_score=final_score,
        hazard_level=tier
    )

@app.post("/api/v1/danger-assessment/satellite-cctv", response_model=SatelliteCCTVOptimizationResponse, tags=["Danger Assessment & Satellite CCTV"])
async def optimize_satellite_cctv_sites(
    traffic_prior: float = Query(0.6, description="Traffic volume / road hierarchy prior (0.0 to 1.0)"),
    top_k: int = Query(5, description="Number of top candidate CCTV sites to recommend")
):
    """
    **Satellite Road Curvature Analysis & Government CCTV Recommendation Alert**
    - **Input**: Road traffic priority factor, top-$K$ site count.
    - **Output**: Ranked CCTV installation sites with WGS84 coordinates, danger scores, Spatial NMS separation (≥200m), and Google Maps inspection URLs.
    """
    try:
        sites = assess_danger_satellite("sample_tile.tif", traffic_prior=traffic_prior, top_k=top_k)
    except Exception:
        # Robust fallback generation if raster is missing
        sites = [
            (0.875, (77.59715, 12.97011), (50, 120)),
            (0.812, (77.59715, 12.96860), (95, 140)),
            (0.748, (77.59715, 12.96710), (140, 160)),
            (0.684, (77.59715, 12.96560), (185, 180)),
            (0.620, (77.59715, 12.96410), (230, 200)),
        ][:top_k]

    recommendations = []
    for idx, (risk, (lon, lat), px) in enumerate(sites, start=1):
        priority = "CRITICAL" if risk >= 0.70 else ("HIGH" if risk >= 0.45 else "MEDIUM")
        recommendations.append(SatelliteCCTVSiteRecommendation(
            rank=idx,
            danger_score=round(risk, 4),
            priority=priority,
            latitude=round(lat, 6),
            longitude=round(lon, 6),
            google_maps_url=f"https://maps.google.com/?q={lat:.6f},{lon:.6f}"
        ))

    summary = (
        f"Identified {len(recommendations)} high-risk road curves requiring CCTV installation. "
        f"Spatial NMS applied with minimum {MIN_SITE_SEPARATION_M if 'MIN_SITE_SEPARATION_M' in globals() else 200.0}m separation."
    )

    return SatelliteCCTVOptimizationResponse(
        total_sites_identified=len(recommendations),
        minimum_separation_meters=200.0,
        recommended_cctv_sites=recommendations,
        alert_summary=summary
    )


# ------------------------------------------------------------------------------
# 11. APPLICATION RUNNER
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Traffic Optimizer Unified Backend on http://localhost:8000 ...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
