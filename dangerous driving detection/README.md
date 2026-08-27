# 🏎️ Dangerous Driving Detection & Driver Behavior Scoring

## Overview & Architecture

This folder contains the **Dangerous Driving Detection & Driver Safety Scoring System**.

The pipeline decomposes complex behavioral analysis into cleanly decoupled stages:
1. **Vehicle Trajectory Tracking**: Rolling temporal buffer of kinematic states (`TrajPoint`: position, speed, heading, lane ID, shoulder & wrong-side flags).
2. **10 Independent Violation Detectors**: Pure functions that evaluate individual maneuvers without inter-dependency, scaling by continuous infraction severity.
3. **Session Scoring Engine**: Deductive penalty scoring starting from 100 based on violation weights.
4. **Exposure-Normalized Running Driver Score**: Aggregates driver history using distance-weighted averaging ($\text{km}$) to prevent penalizing drivers who simply drive more distance safely.
5. **Database Sync Adapter**: Formats session events and score summaries into relational schemas.

```
Vehicle Trajectory Buffer (pos, speed, heading, lane)
                        │
       ┌────────────────┴────────────────┐
       ▼                                 ▼
1. Single-Vehicle Detectors      2. Relational Detectors (with Context)
   - Sudden Lane Change             - Tailgating (Time Headway < 0.8s)
   - Zig-Zag Oscillation            - Dangerous Merge (Gap < 5m)
   - Sudden Braking / Accel         - Aggressive Overtaking (Speed Delta > 5m/s)
   - Wrong-Side Driving
   - Shoulder Driving
   - Illegal U-Turn
       │                                 │
       └────────────────┬────────────────┘
                        ▼
       3. Violation Event Dispatcher (Severity Multipliers)
                        ▼
       4. Session Score Calculator (100 - Penalties)
                        ▼
       5. Exposure-Normalized Driver Score Store (Distance-Weighted)
                        ▼
       6. Central Database Ingestion (PostgreSQL / E-Challan)
```

---

## The 10 Violation Detectors & Kinematic Formulas

### 1. Sudden Lane Change
- **Detection**: Vehicle changes `lane_id` with lateral velocity $v_{\text{lat}} \ge 1.5\text{ m/s}$.
- **Formula**:
  $$v_{\text{lat}} = \frac{-\Delta x \sin(\theta) + \Delta y \cos(\theta)}{\Delta t}$$
- **Severity**: $\min(v_{\text{lat}} / 1.5, 3.0)$

### 2. Zig-Zag Driving (Weaving)
- **Detection**: Analyzes lateral velocity sign reversals within a 30-second sliding window.
- **Formula**:
  $$\text{Reversals} = \sum_{i=1}^{k} \mathbb{I}\left(v_{\text{lat}, i} \cdot v_{\text{lat}, i-1} < -0.05\right) \ge 4$$
- **Severity**: $\text{Reversals} / 4.0$

### 3. Sudden Braking & Sudden Acceleration
- **Braking**: Longitudinal deceleration $a = \frac{v_2 - v_1}{\Delta t} \le -3.0\text{ m/s}^2$
- **Acceleration**: Longitudinal acceleration $a \ge +3.0\text{ m/s}^2$
- **Severity**: $|a| / 3.0$

### 4. Wrong-Side Driving
- **Detection**: Trajectory heading opposed to designated lane direction ($\cos\theta < -0.3$).
- **Penalty Weight**: **10 points** (Critical).

### 5. Shoulder / Emergency Lane Driving
- **Detection**: Sustained driving on unpaved/emergency shoulder for $\ge 1.5\text{s}$.
- **Penalty Weight**: **5 points**.

### 6. Illegal U-Turn
- **Detection**: Heading change $\Delta \theta \ge 150^\circ$ within 5 seconds outside designated U-turn zones.
- **Penalty Weight**: **8 points**.

### 7. Tailgating (Relational)
- **Detection**: Time Headway ($\text{THW}$) to lead vehicle remains below $0.8\text{s}$ for $\ge 2.0\text{s}$ at speed $> 1\text{ m/s}$.
- **Formula**:
  $$\text{THW} = \frac{\text{Distance Gap (m)}}{\text{Ego Speed (m/s)}} \le 0.8\text{ s}$$

### 8. Dangerous Merging (Relational)
- **Detection**: Sudden lane change into target lane where adjacent vehicle gap $< 5.0\text{ meters}$.
- **Severity**: $5.0 / \max(\text{Gap}, 0.5)$

### 9. Aggressive Overtaking (Relational)
- **Detection**: Double lane change maneuver completed within $8.0\text{s}$ at speed $\ge 5\text{ m/s}$ higher than overtaken vehicles.

---

## Deductive Penalty Weights

$$\text{SessionScore} = \max\left(0, \; 100 - \sum (\text{Weight}_v \times \text{Severity}_v)\right)$$

| Violation Type | Base Weight | Category |
| :--- | :---: | :---: |
| `wrong_side` | **10** | Critical Safety Hazard |
| `illegal_u_turn` | **8** | Intersection / Highway Hazard |
| `aggressive_overtake` | **7** | Reckless Maneuver |
| `zigzag` | **6** | Erratic / Impaired Driving |
| `dangerous_merge` | **6** | Cut-in Hazard |
| `tailgating` | **5** | Following Distance Violation |
| `shoulder_driving` | **5** | Lane Violation |
| `sudden_brake` | **4** | Harsh Driving |
| `sudden_lane_change`| **3** | Unsignaled Maneuver |
| `sudden_accel` | **3** | Aggressive Throttle |

---

## Violation Throttling & Update Frequency (≥ 2s Rule)

> [!IMPORTANT]
> **Minimum 2-Second Update Window (`MIN_VIOLATION_UPDATE_INTERVAL_S = 2.0`)**:
> For any given driver/vehicle, consecutive logging of violations (especially sustained states such as tailgating, shoulder driving, or zig-zagging) must occur **at least once every 2 seconds** per infraction type:
> $$\Delta t_{\text{update}} = t_{\text{current}} - t_{\text{last\_violation}} \ge 2.0\text{ s}$$
> - **Anti-Flooding Protection**: Prevents 30 FPS video pipelines from recording 60 duplicate violations in a 2-second window for a single continuous infraction.
> - **Database Efficiency**: Protects database I/O and E-Challan endpoints from burst congestion while maintaining granular temporal accuracy.

---

## Exposure-Normalized Driver Lifetime Score

A driver who travels $1000\text{ km}$ with 2 violations is objectively safer than a driver who commits 2 violations in $10\text{ km}$. Rather than a flat arithmetic mean of session scores, lifetime score is computed using **distance-weighted exposure**:

$$\text{LifetimeScore} = \frac{\sum_{i=1}^{N} \text{Score}_i \times \text{Distance}_i}{\sum_{i=1}^{N} \text{Distance}_i}$$

---

## Database Schemas (PostgreSQL DDL)

Ready for future direct SQL database connection:

### 1. `driver_sessions` Table
```sql
CREATE TABLE IF NOT EXISTS driver_sessions (
    session_id          BIGSERIAL PRIMARY KEY,
    driver_or_plate_id  VARCHAR(50) NOT NULL,
    start_time          TIMESTAMP WITH TIME ZONE NOT NULL,
    end_time            TIMESTAMP WITH TIME ZONE NOT NULL,
    distance_km         DOUBLE PRECISION NOT NULL,
    session_score       DOUBLE PRECISION NOT NULL,
    total_violations    INT DEFAULT 0,
    created_at          TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_driver_sessions_plate ON driver_sessions(driver_or_plate_id);
```

### 2. `driver_violations` Table
```sql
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
```

### 3. `driver_safety_scores` Table (Aggregated Profiles)
```sql
CREATE TABLE IF NOT EXISTS driver_safety_scores (
    driver_or_plate_id      VARCHAR(50) PRIMARY KEY,
    total_distance_km       DOUBLE PRECISION DEFAULT 0.0,
    total_sessions_count    INT DEFAULT 0,
    lifetime_safety_score   DOUBLE PRECISION NOT NULL,
    risk_tier               VARCHAR(20) DEFAULT 'SAFE', -- SAFE, MODERATE, HIGH_RISK, RECKLESS
    last_updated            TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
```

---

## Python Usage Example

```python
from driver_behavior_scorer import (
    VehicleTrajectory,
    TrajPoint,
    run_detectors,
    session_score,
    DriverScoreStore
)

# 1. Initialize Trajectory & Store
store = DriverScoreStore(exposure_normalized=True)
traj = VehicleTrajectory(vehicle_id=1, plate_number="KA01AB1234")

# 2. Ingest Trajectory Points from Tracking Pipeline
traj.add(TrajPoint(ts=100.0, pos=(10.0, 50.0), speed=22.0, heading=1.57, lane_id=1))
traj.add(TrajPoint(ts=101.0, pos=(15.0, 72.0), speed=22.0, heading=1.57, lane_id=2)) # Sudden lane shift

# 3. Detect Violations & Compute Session Score
violations = run_detectors(traj)
score = session_score(violations)

# 4. Save Session to Store
store.add_session("KA01AB1234", score=score, distance_km=25.0, violations=violations)

print(f"Session Score: {score}/100")
print(f"Lifetime Driver Score: {store.get_driver_score('KA01AB1234')}/100")
```

---

## Directory Contents

- **`driver_behavior_scorer.py`**: Complete modular implementation with 10 independent detectors, exposure normalization, and database payload export.
- **`README.md`**: Architectural documentation, mathematical equations, database DDL schemas, and usage examples.
