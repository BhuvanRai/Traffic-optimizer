import os
import json
import numpy as np
try:
    import rasterio
    from rasterio.transform import xy
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

# Configuration Parameters & Constants
CURVATURE_WINDOW = 15
MIN_PATH_LEN = 30
RISK_WINDOW = 20
RISK_STRIDE = 10
CURVATURE_CAP_PER_M = 0.05  # Radii < 20m correspond to max curvature risk (1.0)
TOP_K_SITES = 10
MIN_SITE_SEPARATION_M = 200.0  # Greedy spatial filter minimum distance in meters

# Scoring Weights for Combined Road Risk
WEIGHT_CURVATURE = 0.70
WEIGHT_TRAFFIC_PRIOR = 0.30


def run_segmentation(image):
    """
    Segmentation stub for Satellite GeoTIFF / RGB inputs.
    In a full pipeline, plug in the trained CNN-Transformer-UNet road segmentation model.
    Returns a binary road mask (2D numpy array).
    """
    if isinstance(image, np.ndarray) and image.ndim == 3:
        h, w = image.shape[1], image.shape[2]
    else:
        h, w = 500, 500
    
    # Synthetic binary mask stub for standalone execution
    mask = np.zeros((h, w), dtype=np.uint8)
    return mask


def get_skeleton_paths(mask):
    """
    Skeleton path extraction stub.
    Returns a list of ordered (row, col) pixel coordinate arrays, one array per road edge.
    """
    # Synthetic curved road path stub for standalone verification if mask is empty
    if np.count_nonzero(mask) == 0:
        h, w = mask.shape
        t = np.linspace(0, 4 * np.pi, 200)
        cols = (w / 2 + (w / 3) * np.sin(t)).astype(int)
        rows = np.linspace(20, h - 20, 200).astype(int)
        cols = np.clip(cols, 0, w - 1)
        rows = np.clip(rows, 0, h - 1)
        synthetic_path = np.column_stack([rows, cols])
        return [synthetic_path]
    
    # Plug in route-resilience skeletonization graph extractor here
    return []


def circle_fit_curvature(points, window=CURVATURE_WINDOW):
    """
    Computes local road curvature using the Kasa circle fitting method over a sliding window.
    Circle fit smooths pixel noise on skeleton lines while localizing sharp bends.
    
    Parameters:
        points: (N, 2) array of (row, col) pixel coordinates.
        window: Sliding window size (odd integer).
        
    Returns:
        curvature: (N,) array of curvature values in pixel-space (1 / radius_px).
    """
    n = len(points)
    curvature = np.zeros(n, dtype=np.float64)
    half = window // 2

    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        pts = points[lo:hi]
        if len(pts) < 5:
            continue

        x = pts[:, 1].astype(np.float64)
        y = pts[:, 0].astype(np.float64)
        A = np.column_stack([x, y, np.ones(len(x))])
        b = x ** 2 + y ** 2
        try:
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            cx, cy = sol[0] / 2.0, sol[1] / 2.0
            r_sq = sol[2] + cx ** 2 + cy ** 2
            if r_sq > 1e-6:
                r = np.sqrt(r_sq)
                curvature[i] = 1.0 / r
            else:
                curvature[i] = 0.0
        except np.linalg.LinAlgError:
            curvature[i] = 0.0

    return curvature


def curvature_px_to_real(curvature_px, gsd_m_per_px):
    """
    Converts curvature from pixel-space (1/px) to physical metric space (1/m)
    using the satellite image Ground Sample Distance (GSD in meters per pixel).
    """
    return curvature_px / max(gsd_m_per_px, 1e-6)


def risk_from_curvature(curvature_real):
    """
    Normalizes real curvature (1/m) to a [0.0, 1.0] risk score based on curvature cap.
    """
    return np.clip(curvature_real / CURVATURE_CAP_PER_M, 0.0, 1.0)


def score_path(points, gsd_m_per_px, traffic_volume_prior=0.5):
    """
    Scores sliding windows along a road skeleton path.
    
    Parameters:
        points: (N, 2) (row, col) pixel coordinates.
        gsd_m_per_px: Ground sample distance in meters per pixel.
        traffic_volume_prior: Normalized prior score [0.0, 1.0] for road class / volume.
        
    Returns:
        windows: List of tuples (combined_risk, center_pixel)
    """
    if len(points) < MIN_PATH_LEN:
        return []

    curv_px = circle_fit_curvature(points)
    curv_real = curvature_px_to_real(curv_px, gsd_m_per_px)
    curv_risk = risk_from_curvature(curv_real)

    windows = []
    for start in range(0, len(points) - RISK_WINDOW, RISK_STRIDE):
        end = start + RISK_WINDOW
        seg_curv_risk = float(np.mean(curv_risk[start:end]))
        
        # Combine curvature risk with traffic volume / road importance prior
        combined_risk = (WEIGHT_CURVATURE * seg_curv_risk) + (WEIGHT_TRAFFIC_PRIOR * traffic_volume_prior)
        combined_risk = float(np.clip(combined_risk, 0.0, 1.0))

        center_px = points[start + RISK_WINDOW // 2]
        windows.append((combined_risk, center_px))

    return windows


def pixel_to_geo(center_px, transform):
    """
    Transforms raster pixel coordinates (row, col) to WGS84 GPS (Longitude, Latitude)
    using the affine geotransform of the satellite tile.
    """
    row, col = center_px
    if HAS_RASTERIO and transform is not None:
        lon, lat = xy(transform, row, col)
        return float(lon), float(lat)
    else:
        # Fallback coordinate mapping stub if raster transform is missing
        base_lon, base_lat = 77.5946, 12.9716  # Sample origin
        lon = base_lon + (col * 0.00001)
        lat = base_lat - (row * 0.00001)
        return lon, lat


def haversine_m(a, b):
    """
    Calculates great-circle distance between two (lon, lat) points in meters using Haversine formula.
    """
    lon1, lat1 = a
    lon2, lat2 = b
    R = 6371000.0  # Earth radius in meters
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    h = np.sin(dphi / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(h))


def select_cctv_sites(all_windows, transform, top_k=TOP_K_SITES, min_separation_m=MIN_SITE_SEPARATION_M):
    """
    Selects top-K candidate sites using greedy spatial filtering (Spatial NMS)
    to ensure recommended CCTV locations maintain a minimum distance separation.
    
    Returns:
        List of tuples: (risk_score, (longitude, latitude), center_pixel)
    """
    ranked = sorted(all_windows, key=lambda w: w[0], reverse=True)
    sites = []

    for risk, center_px in ranked:
        geo = pixel_to_geo(center_px, transform)
        if all(haversine_m(geo, s[1]) >= min_separation_m for s in sites):
            sites.append((risk, geo, center_px))
        if len(sites) >= top_k:
            break

    return sites


def generate_government_alert_report(sites, output_json_path=None):
    """
    Generates a structured Government CCTV Installation Recommendation Alert Report
    containing GPS coordinates, priority ratings, risk scores, and direct Google Maps links.
    """
    report_lines = []
    report_lines.append("# 🚨 GOVERNMENT CCTV INSTALLATION RECOMMENDATION ALERT")
    report_lines.append("## High-Risk Road Geometry & Satellite Hazard Assessment Report\n")
    report_lines.append(f"**Total Priority Sites Identified**: {len(sites)}")
    report_lines.append(f"**Minimum Separation Distance**: {MIN_SITE_SEPARATION_M}m\n")
    report_lines.append("| Rank | Danger Score | Priority | Latitude | Longitude | Google Maps Link |")
    report_lines.append("| :--- | :---: | :---: | :---: | :---: | :--- |")

    export_data = []

    for idx, (risk, (lon, lat), px) in enumerate(sites, start=1):
        if risk >= 0.70:
            priority = "CRITICAL"
        elif risk >= 0.45:
            priority = "HIGH"
        else:
            priority = "MEDIUM"

        maps_link = f"[View Location](https://maps.google.com/?q={lat:.6f},{lon:.6f})"
        report_lines.append(f"| #{idx} | **{risk:.3f}** | `{priority}` | `{lat:.6f}` | `{lon:.6f}` | {maps_link} |")

        export_data.append({
            "rank": idx,
            "danger_score": round(risk, 4),
            "priority": priority,
            "latitude": round(lat, 6),
            "longitude": round(lon, 6),
            "pixel_coordinates": {"row": int(px[0]), "col": int(px[1])},
            "google_maps_url": f"https://maps.google.com/?q={lat:.6f},{lon:.6f}"
        })

    report_content = "\n".join(report_lines)

    if output_json_path:
        with open(output_json_path, "w") as f:
            json.dump(export_data, f, indent=2)
            
    return report_content, export_data


def assess_danger_satellite(image_path, traffic_prior=0.5, top_k=TOP_K_SITES):
    """
    Main entry point for satellite tile danger assessment & CCTV site recommendation.
    
    Parameters:
        image_path: Path to satellite image (GeoTIFF / PNG / JPG).
        traffic_prior: Traffic volume / road priority factor (0.0 to 1.0).
        top_k: Number of CCTV site recommendations to select.
    """
    transform = None
    gsd = 0.5  # Default GSD fallback (0.5 meters per pixel)

    if HAS_RASTERIO and os.path.exists(image_path) and image_path.endswith(('.tif', '.tiff')):
        with rasterio.open(image_path) as src:
            image = src.read()
            transform = src.transform
            gsd = abs(src.res[0])
    else:
        # Synthetic 500x500 image for fallback testing
        image = np.zeros((3, 500, 500), dtype=np.uint8)

    mask = run_segmentation(image)
    paths = get_skeleton_paths(mask)

    all_windows = []
    for points in paths:
        all_windows.extend(score_path(points, gsd, traffic_volume_prior=traffic_prior))

    sites = select_cctv_sites(all_windows, transform, top_k=top_k)
    return sites


if __name__ == "__main__":
    print("--- Running Satellite Road Danger Assessment & CCTV Optimizer ---")
    sites = assess_danger_satellite("sample_satellite_tile.tif", traffic_prior=0.6, top_k=5)
    
    report_md, json_data = generate_government_alert_report(sites, output_json_path="cctv_recommendations_alert.json")
    print("\n" + report_md)
    print("\n[SUCCESS] Alert manifest saved to 'cctv_recommendations_alert.json'")
