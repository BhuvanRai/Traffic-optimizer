import time
import math
import json
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Optional, Any

# ==============================================================================
# 1. TUNABLE THRESHOLDS & CONSTANTS
# ==============================================================================

TRAJ_WINDOW = 60                       # Maximum rolling history of trajectory points
LANE_CHANGE_MIN_LATERAL_MPS = 1.5      # Lateral speed threshold for sudden lane change (m/s)
ZIGZAG_WINDOW = 30                     # Time window in seconds to inspect for zig-zagging
ZIGZAG_MIN_REVERSALS = 4               # Minimum lateral direction changes to qualify as zig-zag
BRAKE_THRESH_MPS2 = -3.0               # Deceleration threshold for sudden braking (m/s^2)
ACCEL_THRESH_MPS2 = 3.0                # Acceleration threshold for sudden acceleration (m/s^2)
TAILGATE_TIME_HEADWAY_S = 0.8          # Maximum time headway in seconds to classify as tailgating
TAILGATE_MIN_DURATION_S = 2.0          # Sustained time required to trigger tailgating violation
SHOULDER_MIN_DURATION_S = 1.5          # Sustained time on shoulder to trigger violation
UTURN_MIN_HEADING_DELTA_DEG = 150.0    # Heading change required for U-turn (degrees)
UTURN_MAX_DURATION_S = 5.0             # Time window for U-turn execution (seconds)
MERGE_MIN_GAP_M = 5.0                  # Minimum safety gap during lane merge (meters)
OVERTAKE_SPEED_DELTA_MPS = 5.0         # Speed advantage over neighbor vehicle during overtake (m/s)
OVERTAKE_MAX_WINDOW_S = 8.0            # Max duration for double lane-change overtake maneuver

MIN_VIOLATION_UPDATE_INTERVAL_S = 2.0  # Minimum 2-second throttling interval between consecutive violation logs per driver

# Deductive Penalty Weights per Violation Type (Subtracted from 100)
VIOLATION_WEIGHTS = {
    "wrong_side": 10,
    "illegal_u_turn": 8,
    "aggressive_overtake": 7,
    "zigzag": 6,
    "dangerous_merge": 6,
    "tailgating": 5,
    "shoulder_driving": 5,
    "sudden_brake": 4,
    "sudden_lane_change": 3,
    "sudden_accel": 3,
}

USE_EXPOSURE_NORMALIZED_SCORE = True   # If True, weights sessions by distance driven (km)


# ==============================================================================
# 2. DATA STRUCTURES & PER-VEHICLE STATE
# ==============================================================================

@dataclass
class TrajPoint:
    """Represents a single spatio-temporal vehicle state from the tracking pipeline."""
    ts: float                          # Timestamp in seconds
    pos: Tuple[float, float]           # (x, y) coordinates in meters (or pixel coords converted)
    speed: float                       # Speed in m/s
    heading: float                     # Heading angle in radians (0 = East, pi/2 = North)
    lane_id: int                       # Segmented lane index
    on_shoulder: bool = False          # True if vehicle is driving on road shoulder
    wrong_side: bool = False           # True if vehicle is moving opposite to designated lane traffic
    designated_uturn_zone: bool = False# True if current position is a legal U-turn opening


@dataclass
class Violation:
    """Represents a detected dangerous driving incident."""
    vtype: str                         # Violation type key matching VIOLATION_WEIGHTS
    ts: float                          # Timestamp when violation occurred
    severity: float = 1.0              # Continuous scale multiplier (>= 1.0)
    details: Dict[str, Any] = field(default_factory=dict) # Metadata for DB/Alert logging

    def to_dict(self):
        return asdict(self)


@dataclass
class VehicleTrajectory:
    """Maintains a rolling temporal window of a vehicle's motion trajectory and throttles violation updates."""
    vehicle_id: int
    plate_number: str = "UNKNOWN"
    buffer: deque = field(default_factory=lambda: deque(maxlen=TRAJ_WINDOW))
    last_violation_ts: Dict[str, float] = field(default_factory=dict)

    def add(self, point: TrajPoint):
        self.buffer.append(point)

    def is_empty(self) -> bool:
        return len(self.buffer) == 0

    def should_log_violation(self, vtype: str, current_ts: float, min_interval: float = MIN_VIOLATION_UPDATE_INTERVAL_S) -> bool:
        """
        Enforces minimum interval (>= 2s) between consecutive updates for the same violation type.
        """
        last_t = self.last_violation_ts.get(vtype, -1e9)
        if current_ts - last_t >= min_interval:
            self.last_violation_ts[vtype] = current_ts
            return True
        return False


# ==============================================================================
# 3. KINEMATIC HELPER FUNCTIONS
# ==============================================================================

def lateral_speed(p1: TrajPoint, p2: TrajPoint) -> float:
    """
    Computes velocity perpendicular to vehicle heading (lateral velocity in m/s).
    Positive = Leftward shift, Negative = Rightward shift.
    """
    dx = p2.pos[0] - p1.pos[0]
    dy = p2.pos[1] - p1.pos[1]
    dt = p2.ts - p1.ts
    if dt <= 1e-6:
        return 0.0
    lateral = -dx * math.sin(p1.heading) + dy * math.cos(p1.heading)
    return lateral / dt


# ==============================================================================
# 4. DECOMPOSED INDEPENDENT VIOLATION DETECTORS
# ==============================================================================

def detect_sudden_lane_change(buf: deque) -> Optional[Violation]:
    """1. Detects rapid, aggressive lateral movement across lane boundaries."""
    if len(buf) < 2:
        return None
    p1, p2 = buf[-2], buf[-1]
    if p1.lane_id == p2.lane_id:
        return None
    
    lat = abs(lateral_speed(p1, p2))
    if lat >= LANE_CHANGE_MIN_LATERAL_MPS:
        severity = min(lat / LANE_CHANGE_MIN_LATERAL_MPS, 3.0)
        return Violation(
            vtype="sudden_lane_change",
            ts=p2.ts,
            severity=round(severity, 2),
            details={"lateral_speed_mps": round(lat, 2), "from_lane": p1.lane_id, "to_lane": p2.lane_id}
        )
    return None


def detect_zigzag(buf: deque) -> Optional[Violation]:
    """2. Detects rapid lateral oscillation/weaving (zig-zagging) within a time window."""
    if len(buf) < 5:
        return None
    current_ts = buf[-1].ts
    window = [p for p in buf if current_ts - p.ts <= ZIGZAG_WINDOW]
    if len(window) < 5:
        return None

    lat_speeds = [lateral_speed(window[i], window[i + 1]) for i in range(len(window) - 1)]
    reversals = sum(1 for i in range(1, len(lat_speeds)) if lat_speeds[i] * lat_speeds[i - 1] < -0.05)
    
    if reversals >= ZIGZAG_MIN_REVERSALS:
        severity = reversals / float(ZIGZAG_MIN_REVERSALS)
        return Violation(
            vtype="zigzag",
            ts=current_ts,
            severity=round(severity, 2),
            details={"reversal_count": reversals, "window_duration_s": round(current_ts - window[0].ts, 1)}
        )
    return None


def detect_sudden_brake_accel(buf: deque) -> Optional[Violation]:
    """3 & 4. Detects sudden harsh braking or aggressive jackrabbit acceleration."""
    if len(buf) < 2:
        return None
    p1, p2 = buf[-2], buf[-1]
    dt = p2.ts - p1.ts
    if dt <= 1e-6:
        return None

    accel = (p2.speed - p1.speed) / dt
    if accel <= BRAKE_THRESH_MPS2:
        severity = abs(accel / BRAKE_THRESH_MPS2)
        return Violation(
            vtype="sudden_brake",
            ts=p2.ts,
            severity=round(severity, 2),
            details={"accel_mps2": round(accel, 2), "initial_speed": round(p1.speed, 2), "final_speed": round(p2.speed, 2)}
        )
    if accel >= ACCEL_THRESH_MPS2:
        severity = accel / ACCEL_THRESH_MPS2
        return Violation(
            vtype="sudden_accel",
            ts=p2.ts,
            severity=round(severity, 2),
            details={"accel_mps2": round(accel, 2), "initial_speed": round(p1.speed, 2), "final_speed": round(p2.speed, 2)}
        )
    return None


def detect_wrong_side(buf: deque) -> Optional[Violation]:
    """5. Detects vehicle traveling in reverse/wrong-way against designated lane flow."""
    if not buf:
        return None
    p = buf[-1]
    if p.wrong_side:
        return Violation(
            vtype="wrong_side",
            ts=p.ts,
            severity=1.0,
            details={"speed_mps": round(p.speed, 2), "lane_id": p.lane_id}
        )
    return None


def detect_shoulder_driving(buf: deque) -> Optional[Violation]:
    """6. Detects sustained driving on the road shoulder/emergency lane."""
    if not buf:
        return None
    current_ts = buf[-1].ts
    window = [p for p in buf if current_ts - p.ts <= SHOULDER_MIN_DURATION_S]
    if window and len(window) >= 3 and all(p.on_shoulder for p in window):
        return Violation(
            vtype="shoulder_driving",
            ts=current_ts,
            severity=1.0,
            details={"duration_s": round(current_ts - window[0].ts, 1), "speed_mps": round(buf[-1].speed, 2)}
        )
    return None


def detect_illegal_uturn(buf: deque) -> Optional[Violation]:
    """7. Detects unauthorized 180-degree U-turns outside designated turning pockets."""
    if len(buf) < 2:
        return None
    current_ts = buf[-1].ts
    window = [p for p in buf if current_ts - p.ts <= UTURN_MAX_DURATION_S]
    if len(window) < 2:
        return None

    # Heading delta in degrees
    delta = abs(math.degrees(window[-1].heading - window[0].heading)) % 360.0
    delta = min(delta, 360.0 - delta)

    if delta >= UTURN_MIN_HEADING_DELTA_DEG and not window[-1].designated_uturn_zone:
        severity = delta / 180.0
        return Violation(
            vtype="illegal_u_turn",
            ts=current_ts,
            severity=round(severity, 2),
            details={"heading_delta_deg": round(delta, 1), "designated_zone": False}
        )
    return None


def detect_tailgating(buf: deque, lead_vehicle_gap_history: List[Tuple[float, float]]) -> Optional[Violation]:
    """
    8. Relational Detector: Detects dangerously close following distance (Time Headway < 0.8s).
    lead_vehicle_gap_history: List of (timestamp, distance_in_meters).
    """
    if not buf or not lead_vehicle_gap_history:
        return None
    current_ts = buf[-1].ts
    window = [(t, gap) for t, gap in lead_vehicle_gap_history if current_ts - t <= TAILGATE_MIN_DURATION_S]
    if not window or len(window) < 3:
        return None

    speed = buf[-1].speed
    if speed <= 1.0:  # Ignore bumper-to-bumper standstill traffic jams
        return None

    headways = [gap / speed for _, gap in window]
    if all(h <= TAILGATE_TIME_HEADWAY_S for h in headways):
        min_h = max(min(headways), 0.05)
        severity = TAILGATE_TIME_HEADWAY_S / min_h
        return Violation(
            vtype="tailgating",
            ts=current_ts,
            severity=round(min(severity, 3.0), 2),
            details={"min_time_headway_s": round(min_h, 2), "speed_mps": round(speed, 2)}
        )
    return None


def detect_dangerous_merge(buf: deque, target_lane_gap_m: float) -> Optional[Violation]:
    """
    9. Relational Detector: Detects cutting in / merging with insufficient front/rear safety gap.
    """
    lc = detect_sudden_lane_change(buf)
    if lc and target_lane_gap_m < MERGE_MIN_GAP_M:
        severity = MERGE_MIN_GAP_M / max(target_lane_gap_m, 0.5)
        return Violation(
            vtype="dangerous_merge",
            ts=buf[-1].ts,
            severity=round(min(severity, 3.0), 2),
            details={"actual_gap_m": round(target_lane_gap_m, 2), "required_gap_m": MERGE_MIN_GAP_M}
        )
    return None


def detect_aggressive_overtake(buf: deque, neighbor_speed_history: List[float]) -> Optional[Violation]:
    """
    10. Relational Detector: Detects double lane change (overtaking) at excessive speed delta.
    """
    if len(buf) < 4:
        return None
    lane_changes = [i for i in range(1, len(buf)) if buf[i].lane_id != buf[i - 1].lane_id]
    if len(lane_changes) < 2:
        return None

    t_out, t_in = buf[lane_changes[0]].ts, buf[lane_changes[-1]].ts
    if t_in - t_out > OVERTAKE_MAX_WINDOW_S:
        return None

    ego_speed = buf[-1].speed
    if neighbor_speed_history:
        max_neighbor_speed = max(neighbor_speed_history)
        if ego_speed - max_neighbor_speed >= OVERTAKE_SPEED_DELTA_MPS:
            speed_delta = ego_speed - max_neighbor_speed
            return Violation(
                vtype="aggressive_overtake",
                ts=buf[-1].ts,
                severity=round(speed_delta / OVERTAKE_SPEED_DELTA_MPS, 2),
                details={"speed_delta_mps": round(speed_delta, 2), "maneuver_time_s": round(t_in - t_out, 2)}
            )
    return None


# Single-vehicle independent detectors list
DETECTORS_SINGLE = [
    detect_sudden_lane_change,
    detect_zigzag,
    detect_sudden_brake_accel,
    detect_wrong_side,
    detect_shoulder_driving,
    detect_illegal_uturn,
]


# ==============================================================================
# 5. DISPATCH ENGINE & SCORE CALCULATION
# ==============================================================================

def run_detectors(traj: VehicleTrajectory, context: Optional[Dict[str, Any]] = None, enforce_rate_limit: bool = True) -> List[Violation]:
    """
    Dispatches all 10 violation detectors for a vehicle trajectory update.
    Applies minimum 2-second rate-limiting per violation type per driver when enforce_rate_limit=True.
    """
    context = context or {}
    raw_events = []

    # Run single-vehicle kinematic detectors
    for fn in DETECTORS_SINGLE:
        v = fn(traj.buffer)
        if v:
            raw_events.append(v)

    # Run relational multi-vehicle detectors if context is supplied
    if "lead_gap_history" in context:
        v = detect_tailgating(traj.buffer, context["lead_gap_history"])
        if v:
            raw_events.append(v)

    if "target_lane_gap_m" in context:
        v = detect_dangerous_merge(traj.buffer, context["target_lane_gap_m"])
        if v:
            raw_events.append(v)

    if "neighbor_speed_history" in context:
        v = detect_aggressive_overtake(traj.buffer, context["neighbor_speed_history"])
        if v:
            raw_events.append(v)

    # Apply 2-second throttling filter per driver
    if enforce_rate_limit:
        return [v for v in raw_events if traj.should_log_violation(v.vtype, v.ts)]
    return raw_events


def session_score(violations: List[Violation]) -> float:
    """
    Computes session driving score out of 100.
    Deducts penalty = weight * severity for each unique infraction.
    """
    penalty = sum(VIOLATION_WEIGHTS.get(v.vtype, 5) * v.severity for v in violations)
    return max(0.0, round(100.0 - penalty, 2))


# ==============================================================================
# 6. DRIVER SAFETY AGGREGATOR & DATABASE INTERFACE
# ==============================================================================

class DriverScoreStore:
    """
    In-memory aggregator for driver/vehicle lifetime scores.
    Supports exposure normalization (distance-weighted averaging) and clean DB export.
    """
    def __init__(self, exposure_normalized: bool = USE_EXPOSURE_NORMALIZED_SCORE):
        self.sessions: Dict[str, List[Tuple[float, float, List[Violation]]]] = {}
        self.exposure_normalized = exposure_normalized

    def add_session(self, identifier: str, score: float, distance_km: float, violations: List[Violation]):
        """Records a session for a driver_id or license_plate."""
        self.sessions.setdefault(identifier, []).append((score, max(distance_km, 0.1), violations))

    def get_driver_score(self, identifier: str) -> Optional[float]:
        """Calculates running score across all sessions."""
        records = self.sessions.get(identifier, [])
        if not records:
            return None

        if self.exposure_normalized:
            total_dist = sum(dist for _, dist, _ in records)
            if total_dist <= 1e-6:
                return round(sum(s for s, _, _ in records) / len(records), 2)
            # Distance-weighted exposure average
            weighted_score = sum(s * dist for s, dist, _ in records) / total_dist
            return round(weighted_score, 2)

        # Naive unweighted arithmetic average
        return round(sum(s for s, _, _ in records) / len(records), 2)

    def prepare_db_session_payload(self, identifier: str, session_idx: int = -1) -> Dict[str, Any]:
        """Formats the session data into a structured payload ready for SQL database insertion."""
        records = self.sessions.get(identifier, [])
        if not records:
            return {}
        score, dist, violations = records[session_idx]
        
        return {
            "driver_or_plate_id": identifier,
            "session_score": score,
            "distance_km": dist,
            "total_violations": len(violations),
            "running_lifetime_score": self.get_driver_score(identifier),
            "violations": [v.to_dict() for v in violations]
        }


# ==============================================================================
# 7. STANDALONE TEST & DEMONSTRATION SIMULATION
# ==============================================================================

if __name__ == "__main__":
    print("======================================================================")
    print("🏎️  DANGEROUS DRIVING DETECTION & BEHAVIOR SCORING PIPELINE TEST")
    print("======================================================================\n")

    store = DriverScoreStore(exposure_normalized=True)

    # -------------------------------------------------------------------------
    # Scenario A: Safe Driver (Plate: "KA01SAFE123") - 100 km drive
    # -------------------------------------------------------------------------
    safe_traj = VehicleTrajectory(vehicle_id=1, plate_number="KA01SAFE123")
    start_t = time.time()
    for i in range(10):
        # Moving straight in Lane 1 at constant 25 m/s (~90 km/h)
        safe_traj.add(TrajPoint(
            ts=start_t + (i * 1.0),
            pos=(100.0, float(i * 25.0)),
            speed=25.0,
            heading=math.pi / 2, # North
            lane_id=1
        ))

    safe_violations = run_detectors(safe_traj)
    safe_score = session_score(safe_violations)
    store.add_session("KA01SAFE123", safe_score, distance_km=100.0, violations=safe_violations)

    print(f"[Driver: KA01SAFE123]")
    print(f" - Violations Detected : {len(safe_violations)}")
    print(f" - Session Score       : {safe_score}/100")
    print(f" - Running Driver Score: {store.get_driver_score('KA01SAFE123')}/100\n")

    # -------------------------------------------------------------------------
    # Scenario B: Reckless Driver (Plate: "DL02DANG999") - Zig-Zagging & Sudden Braking
    # -------------------------------------------------------------------------
    reckless_traj = VehicleTrajectory(vehicle_id=2, plate_number="DL02DANG999")
    t0 = time.time()

    # Simulate rapid lateral oscillation (zig-zagging across lanes)
    for i in range(10):
        lateral_offset = 5.0 * math.sin(i * 1.5)
        speed = 28.0 if i < 8 else 10.0 # Sudden braking at the end (-18 m/s in 1s)
        reckless_traj.add(TrajPoint(
            ts=t0 + (i * 1.0),
            pos=(100.0 + lateral_offset, float(i * 25.0)),
            speed=speed,
            heading=math.pi / 2,
            lane_id=(i % 2) + 1 # Flipping lanes 1 and 2
        ))

    # Add relational context: Tailgating lead vehicle at 0.4s headway
    lead_gap_history = [(t0 + i, 8.0) for i in range(5, 10)] # 8m gap at 28 m/s = ~0.28s headway
    context = {"lead_gap_history": lead_gap_history}

    reckless_violations = run_detectors(reckless_traj, context=context)
    reckless_score = session_score(reckless_violations)
    store.add_session("DL02DANG999", reckless_score, distance_km=15.0, violations=reckless_violations)

    print(f"[Driver: DL02DANG999]")
    print(f" - Violations Detected : {len(reckless_violations)}")
    for v in reckless_violations:
        print(f"   * [{v.vtype.upper()}] Severity: {v.severity}x | Details: {v.details}")
    print(f" - Session Score       : {reckless_score}/100")
    print(f" - Running Driver Score: {store.get_driver_score('DL02DANG999')}/100\n")

    # -------------------------------------------------------------------------
    # Database Insertion Payload Preview
    # -------------------------------------------------------------------------
    db_payload = store.prepare_db_session_payload("DL02DANG999")
    print("----------------------------------------------------------------------")
    print("📦 Database Payload Preview (Ready for PostgreSQL / MongoDB Ingestion):")
    print(json.dumps(db_payload, indent=2))
    print("----------------------------------------------------------------------")
