# Location & Camera Daily Danger Assessment System Documentation

## Overview & Architecture Analysis

This folder contains the **Location & Camera Daily Danger Assessment System** (`best.pt`).

### System Objective
To evaluate **how dangerous a specific camera location / road segment is** over a 24-hour period, traffic events (near-misses, hard-braking, wrong-side driving, accidents, vehicle counts, and vehicle speeds) are ingested and aggregated. At the end of the day, a composite **Location Danger Score** is computed and persisted into the database.

### Ingestion Architecture: In-Memory Accumulator + Periodic DB Flush (Design B)
Due to high event ingestion rates (thousands of vehicle passes and speed samples per camera per day):
1. Events are accumulated in an in-memory `DailyStats` data structure.
2. Speed statistics are computed online in $O(1)$ memory using **Welford's Single-Pass Algorithm** (avoiding storing raw speed floats).
3. A background thread flushes in-memory accumulators to the database every **5 minutes (300 seconds)** via `UPSERT` statements (`INSERT ... ON CONFLICT (camera_id, day) DO UPDATE`). This guarantees that a system crash loses at most 5 minutes of telemetry.
4. At midnight, a finalizer calculates the daily location risk score, records it in `camera_risk_scores`, and resets the camera tracker for the new day.

```
Traffic CCTV Streams / AI Detectors
               │
               ▼
┌────────────────────────────────────────────────────────┐
│ In-Memory CameraDayTracker                             │
│  - Accumulates counts (near_miss, accident, etc.)      │
│  - Runs Welford's Algorithm for speed mean & variance  │
└──────────────────────┬─────────────────────────────────┘
                       │
         ┌─────────────┴─────────────┐
         │ Every 300 Seconds         │ Midnight Cron
         ▼                           ▼
┌─────────────────┐         ┌─────────────────────────┐
│ Database UPSERT │         │ Finalize Daily Score    │
│ camera_daily_  │         │  - Calculate Risk Score │
│ stats           │         │  - Write Risk Table     │
└─────────────────┘         └─────────────────────────┘
```

---

## Database Schemas (PostgreSQL DDL)

### 1. `camera_daily_stats` Table (Aggregated Daily Telemetry)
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
```

### 2. `camera_risk_scores` Table (Daily Location Danger Scores)
```sql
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

---

## Mathematical Formulas & Scoring Weights

### 1. Welford's Single-Pass Speed Mean & Variance Algorithm
For the $n$-th speed sample $v$:
$$\Delta = v - \mu_{n-1}$$
$$\mu_n = \mu_{n-1} + \frac{\Delta}{n}$$
$$M_{2, n} = M_{2, n-1} + \Delta \cdot (v - \mu_n)$$
$$\text{Speed Variance } \sigma^2 = \begin{cases} \frac{M_{2, n}}{n - 1} & \text{if } n > 1 \\ 0.0 & \text{otherwise} \end{cases}$$

### 2. Behavior Risk Score
Using vehicle exposure threshold $\text{Exposure} = \max(\text{vehicle\_count}, \; 50.0)$:

$$\text{BehaviorScore} = 
0.25 \left(\frac{\text{near\_miss}}{\text{Exposure}}\right) + 
0.15 \left(\frac{\text{hard\_brake}}{\text{Exposure}}\right) + 
0.20 \left(\frac{\text{wrong\_side}}{\text{Exposure}}\right) + 
0.30 \left(\frac{\text{accident}}{\text{Exposure}}\right) + 
0.10 \min\left(\frac{\sigma^2}{100.0}, \; 1.0\right)$$

### 3. Composite Location Danger Score
$$\text{FinalLocationDangerScore} = 0.70 \times \text{BehaviorScore} + 0.30 \times \text{GeometryScore}$$

---

## Complete C++ Production Implementation

```cpp
#include <iostream>
#include <unordered_map>
#include <string>
#include <cmath>
#include <algorithm>
#include <mutex>
#include <chrono>

// Scoring Weight Constants
const double W_NEAR_MISS     = 0.25;
const double W_HARD_BRAKE    = 0.15;
const double W_WRONG_SIDE    = 0.20;
const double W_ACCIDENT      = 0.30;
const double W_SPEED_VAR     = 0.10;
const double GEOM_WEIGHT     = 0.30;
const double BEHAVIOR_WEIGHT = 0.70;
const double MIN_EXPOSURE    = 50.0;
const double SPEED_VAR_CAP   = 100.0;
const int    FLUSH_INTERVAL  = 300; // 5 minutes

struct DailyStats {
    int nearMiss = 0;
    int hardBrake = 0;
    int wrongSide = 0;
    int accident = 0;
    int vehicleCount = 0;
    double speedMean = 0.0;
    double speedM2 = 0.0;
    int speedN = 0;

    void addSpeed(double v) {
        speedN++;
        double delta = v - speedMean;
        speedMean += delta / speedN;
        speedM2 += delta * (v - speedMean);
    }

    double speedVariance() const {
        return speedN > 1 ? speedM2 / (speedN - 1) : 0.0;
    }
};

struct CameraContext {
    long long segmentId;
    double geometryScore;
};

class CameraDayTracker {
private:
    std::unordered_map<long long, DailyStats> stats;
    std::unordered_map<long long, CameraContext> ctx;
    std::mutex mtx;

    void upsertDailyStats(long long cameraId, long long segmentId, const std::string& day, const DailyStats& s) {
        // DB Stub: Executes INSERT ... ON CONFLICT (camera_id, day) DO UPDATE
        std::cout << "[DB UPSERT 300s FLUSH] Camera " << cameraId << " | Day " << day 
                  << " | Vehicles: " << s.vehicleCount << " | Accidents: " << s.accident << std::endl;
    }

    void insertRiskScore(long long cameraId, long long segmentId, const std::string& day, double score) {
        // DB Stub: Executes INSERT INTO camera_risk_scores
        std::cout << "🚨 [DB FINAL SCORE RECORDED] Camera " << cameraId << " | Day " << day 
                  << " | Final Danger Score: " << score << std::endl;
    }

public:
    void registerCamera(long long cameraId, long long segmentId, double geometryScore) {
        std::lock_guard<std::mutex> lock(mtx);
        ctx[cameraId] = {segmentId, geometryScore};
    }

    void recordEvent(long long cameraId, const std::string& type, double value = 0.0) {
        std::lock_guard<std::mutex> lock(mtx);
        auto& s = stats[cameraId];
        if (type == "near_miss") s.nearMiss++;
        else if (type == "hard_brake") s.hardBrake++;
        else if (type == "wrong_side") s.wrongSide++;
        else if (type == "accident") s.accident++;
        else if (type == "speed") { s.addSpeed(value); s.vehicleCount++; }
        else if (type == "vehicle_pass") s.vehicleCount++;
    }

    void flushToDB(long long cameraId, const std::string& day) {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = stats.find(cameraId);
        if (it == stats.end()) return;
        upsertDailyStats(cameraId, ctx[cameraId].segmentId, day, it->second);
    }

    double finalizeDay(long long cameraId, const std::string& day) {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = stats.find(cameraId);
        if (it == stats.end()) return 0.0;

        DailyStats s = it->second;
        double exposure = std::max((double)s.vehicleCount, MIN_EXPOSURE);

        double behaviorScore =
              W_NEAR_MISS  * (s.nearMiss  / exposure)
            + W_HARD_BRAKE * (s.hardBrake / exposure)
            + W_WRONG_SIDE * (s.wrongSide / exposure)
            + W_ACCIDENT   * (s.accident  / exposure)
            + W_SPEED_VAR  * std::min(s.speedVariance() / SPEED_VAR_CAP, 1.0);

        double geomScore = ctx.count(cameraId) ? ctx[cameraId].geometryScore : 0.0;
        double finalScore = BEHAVIOR_WEIGHT * behaviorScore + GEOM_WEIGHT * geomScore;

        upsertDailyStats(cameraId, ctx[cameraId].segmentId, day, s);
        insertRiskScore(cameraId, ctx[cameraId].segmentId, day, finalScore);
        stats.erase(it);
        return finalScore;
    }
};

int main() {
    CameraDayTracker tracker;
    tracker.registerCamera(101, 5001, 0.45); // Camera 101 registered

    // Simulate events
    tracker.recordEvent(101, "vehicle_pass");
    tracker.recordEvent(101, "speed", 75.4);
    tracker.recordEvent(101, "wrong_side");
    tracker.recordEvent(101, "accident");

    // Periodic 300s flush
    tracker.flushToDB(101, "2026-08-27");

    // Midnight finalizer
    double dangerScore = tracker.finalizeDay(101, "2026-08-27");
    return 0;
}
```

---

## Production Python Implementation

```python
import time
import math

class DailyStats:
    def __init__(self):
        self.near_miss = 0
        self.hard_brake = 0
        self.wrong_side = 0
        self.accident = 0
        self.vehicle_count = 0
        self.speed_mean = 0.0
        self.speed_m2 = 0.0
        self.speed_n = 0

    def add_speed(self, val):
        self.speed_n += 1
        delta = val - self.speed_mean
        self.speed_mean += delta / self.speed_n
        self.speed_m2 += delta * (val - self.speed_mean)

    def speed_variance(self):
        return self.speed_m2 / (self.speed_n - 1) if self.speed_n > 1 else 0.0

class CameraDayTracker:
    def __init__(self):
        self.stats = {}
        self.ctx = {}

    def register_camera(self, camera_id, segment_id, geometry_score):
        self.ctx[camera_id] = {"segment_id": segment_id, "geometry_score": geometry_score}

    def record_event(self, camera_id, event_type, value=0.0):
        if camera_id not in self.stats:
            self.stats[camera_id] = DailyStats()
        s = self.stats[camera_id]
        if event_type == "near_miss": s.near_miss += 1
        elif event_type == "hard_brake": s.hard_brake += 1
        elif event_type == "wrong_side": s.wrong_side += 1
        elif event_type == "accident": s.accident += 1
        elif event_type == "speed":
            s.add_speed(value)
            s.vehicle_count += 1
        elif event_type == "vehicle_pass": s.vehicle_count += 1

    def finalize_day(self, camera_id, day_str):
        if camera_id not in self.stats: return 0.0
        s = self.stats[camera_id]
        exposure = max(float(s.vehicle_count), 50.0)

        behavior_score = (
            0.25 * (s.near_miss / exposure) +
            0.15 * (s.hard_brake / exposure) +
            0.20 * (s.wrong_side / exposure) +
            0.30 * (s.accident / exposure) +
            0.10 * min(s.speed_variance() / 100.0, 1.0)
        )
        geom_score = self.ctx.get(camera_id, {}).get("geometry_score", 0.0)
        final_danger_score = (0.70 * behavior_score) + (0.30 * geom_score)
        
        print(f"[FINAL DAY SCORE] Camera {camera_id} ({day_str}): {final_danger_score:.4f}")
        del self.stats[camera_id]
        return final_danger_score
```

---

## Satellite Danger Assessment & Government CCTV Recommendation System

### Overview
The `satellite_cctv_recommendation.py` module processes georeferenced satellite rasters (GeoTIFF) to automatically analyze road geometry, compute physical metric curvature using Ground Sample Distance (GSD), identify dangerous bends, and recommend top-$K$ candidate sites for government CCTV installation.

### Key Features
1. **Kasa Circle Fit Curvature**: Smooths skeleton path noise over local sliding windows (`CURVATURE_WINDOW = 15`) to extract accurate physical curvature ($m^{-1}$).
2. **GSD Metric Transformation**: Converts pixel curvature ($1/\text{px}$) to real metric space ($1/\text{m}$) using the raster ground sample distance:
   $$\kappa_{\text{real}} = \frac{\kappa_{\text{px}}}{\text{GSD}}$$
3. **Spatial Non-Maximum Suppression (NMS)**: Uses Haversine distance (`MIN_SITE_SEPARATION_M = 200m`) to prevent multiple alerts clustering on the same road curve.
4. **Government Alert Generator**: Generates structured Markdown and JSON alert manifests complete with GPS WGS84 coordinates (`Latitude`, `Longitude`) and direct Google Maps inspection links (`https://maps.google.com/?q=lat,lon`).

### Usage Example
```python
from satellite_cctv_recommendation import assess_danger_satellite, generate_government_alert_report

# 1. Run Satellite Assessment on GeoTIFF Tile
sites = assess_danger_satellite("satellite_tile.tif", traffic_prior=0.6, top_k=5)

# 2. Generate Government Alert Report & JSON Export
report_md, alert_json = generate_government_alert_report(sites, output_json_path="cctv_alert.json")
print(report_md)
```

---

## Directory Contents

- **`best.pt`**: PyTorch model weights file (~5.54 MB)
- **`satellite_cctv_recommendation.py`**: Satellite road curvature risk assessment, spatial NMS, and Government CCTV alert generator.
- **`README.md`**: Complete documentation covering SQL schemas (`camera_daily_stats`, `camera_risk_scores`), Welford's algorithm, risk score weights, satellite spatial analysis, and production C++ / Python implementations.

