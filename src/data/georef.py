"""Selenographic georeferencing for ISRO Chandrayaan-2 OHRC gridded geometry CSVs & GeoJSON export.

Maps OHRC `(row, col)` pixel coordinates to exact Lunar Selenographic `(latitude_deg, longitude_deg)`
using either:
  1. ISRO PRADAN Gridded Geometry CSV (`geometry/calibrated/.../ch2_ohr_ncp_*_g_grd_*.csv`), using
     O(1) RegularGridInterpolator when `(Scan, Pixel)` forms a regular grid (standard PRADAN format)
     or Delaunay `LinearNDInterpolator` for irregular tie-points; or
  2. PDS4 XML corner coordinates bilinear fallback.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator

MOON_RADIUS_M = 1737400.0


def latlon_to_south_polar_stereo(lat_deg: float | np.ndarray, lon_deg: float | np.ndarray) -> tuple[Any, Any]:
    """Convert selenographic `(lat_deg, lon_deg)` to IAU Moon South Polar Stereographic `(X, Y)` meters."""
    phi = np.radians(lat_deg)
    lam = np.radians(lon_deg)
    rho = 2.0 * MOON_RADIUS_M * np.tan(np.pi / 4.0 + phi / 2.0)
    return rho * np.sin(lam), rho * np.cos(lam)


class OHRCGeoreferencer:
    """Pixel-to-selenographic `(lat_deg, lon_deg)` mapper for Chandrayaan-2 OHRC strips."""

    def __init__(
        self,
        shape: tuple[int, int],
        bbox: dict[str, float | None] | None = None,
        geometry_csv: str | Path | None = None,
    ) -> None:
        self.height, self.width = int(shape[0]), int(shape[1])
        self.bbox = bbox or {}
        self._reg_lat: RegularGridInterpolator | None = None
        self._reg_lon: RegularGridInterpolator | None = None
        self._lat_interp: LinearNDInterpolator | None = None
        self._lon_interp: LinearNDInterpolator | None = None
        self.mode = "bbox_bilinear"

        if geometry_csv is not None and Path(geometry_csv).exists():
            self._load_geometry_csv(Path(geometry_csv))

    def _load_geometry_csv(self, csv_path: Path) -> None:
        rows_rc: list[tuple[float, float]] = []
        lats: list[float] = []
        lons: list[float] = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return
            col_map = {c.strip().lower(): c for c in reader.fieldnames}
            lat_k = col_map.get("latitude") or col_map.get("lat")
            lon_k = col_map.get("longitude") or col_map.get("lon")
            px_k = col_map.get("pixel") or col_map.get("sample") or col_map.get("col")
            ln_k = col_map.get("scan") or col_map.get("scanline") or col_map.get("line") or col_map.get("row")
            if not all((lat_k, lon_k, px_k, ln_k)):
                return
            for row in reader:
                try:
                    r = float(row[ln_k])
                    c = float(row[px_k])
                    lat = float(row[lat_k])
                    lon = float(row[lon_k])
                    rows_rc.append((r, c))
                    lats.append(lat)
                    lons.append(lon)
                except (ValueError, KeyError):
                    continue

        if len(rows_rc) < 4:
            return

        # Fast path: check if (Scan, Pixel) forms a complete regular grid (PRADAN standard)
        uniq_r = np.unique([p[0] for p in rows_rc])
        uniq_c = np.unique([p[1] for p in rows_rc])
        if len(uniq_r) * len(uniq_c) == len(rows_rc) and len(uniq_r) >= 2 and len(uniq_c) >= 2:
            r_idx = {v: i for i, v in enumerate(uniq_r)}
            c_idx = {v: j for j, v in enumerate(uniq_c)}
            lat_grid = np.empty((len(uniq_r), len(uniq_c)), dtype=np.float64)
            lon_grid = np.empty((len(uniq_r), len(uniq_c)), dtype=np.float64)
            # Unwrap longitude in radians around pole-crossing strips using (cos, sin) or sin/cos projection
            x_grid = np.empty_like(lat_grid)
            y_grid = np.empty_like(lat_grid)
            for (r, c), la, lo in zip(rows_rc, lats, lons):
                ii, jj = r_idx[r], c_idx[c]
                lat_grid[ii, jj] = la
                lon_grid[ii, jj] = lo
                x_grid[ii, jj], y_grid[ii, jj] = latlon_to_south_polar_stereo(la, lo)
            self._reg_lat = RegularGridInterpolator((uniq_r, uniq_c), lat_grid, bounds_error=False, fill_value=None)
            # Interpolate in (X, Y) South Polar Stereographic to avoid 0/360 antimeridian seam jumps!
            self._reg_x = RegularGridInterpolator((uniq_r, uniq_c), x_grid, bounds_error=False, fill_value=None)
            self._reg_y = RegularGridInterpolator((uniq_r, uniq_c), y_grid, bounds_error=False, fill_value=None)
            self.mode = "pradan_geometry_csv"
            return

        arr_pts = np.asarray(rows_rc, dtype=np.float64)
        self._lat_interp = LinearNDInterpolator(arr_pts, np.asarray(lats, dtype=np.float64))
        self._lon_interp = LinearNDInterpolator(arr_pts, np.asarray(lons, dtype=np.float64))
        self.mode = "pradan_geometry_csv"

    def pixel_to_latlon(self, row: float, col: float) -> tuple[float, float]:
        """Convert `(row, col)` pixel coordinate to `(latitude_deg, longitude_deg)`."""
        if self._reg_lat is not None:
            pt = np.array([[row, col]], dtype=np.float64)
            x = float(self._reg_x(pt)[0])
            y = float(self._reg_y(pt)[0])
            rho = math.hypot(x, y)
            phi = 2.0 * math.atan2(rho, 2.0 * MOON_RADIUS_M) - math.pi / 2.0
            lon = math.degrees(math.atan2(x, y)) % 360.0
            return round(math.degrees(phi), 6), round(lon, 6)

        if self._lat_interp is not None and self._lon_interp is not None:
            lat_v = float(self._lat_interp(row, col))
            lon_v = float(self._lon_interp(row, col))
            if np.isfinite(lat_v) and np.isfinite(lon_v):
                return round(lat_v, 6), round(lon_v, 6)

        ul_lat = self.bbox.get("ul_lat")
        lr_lat = self.bbox.get("lr_lat")
        ul_lon = self.bbox.get("ul_lon")
        lr_lon = self.bbox.get("lr_lon")
        if None in (ul_lat, lr_lat, ul_lon, lr_lon):
            return 0.0, 0.0

        fy = np.clip(row / max(self.height - 1, 1), 0.0, 1.0)
        fx = np.clip(col / max(self.width - 1, 1), 0.0, 1.0)
        lat = float(ul_lat) + fy * (float(lr_lat) - float(ul_lat))
        lon = float(ul_lon) + fx * (float(lr_lon) - float(ul_lon))
        return round(lat, 6), round(lon, 6)


def export_mission_geojson(
    out_path: str | Path,
    georef: OHRCGeoreferencer,
    strip_id: str,
    target_tag: str,
    downsample_factor: int,
    safe_path_cells: list[tuple[int, int]],
    shortest_path_cells: list[tuple[int, int]] | None = None,
    landing_sites: list[dict[str, Any]] | None = None,
) -> Path:
    """Export selenographic GeoJSON FeatureCollection for rover routes and safe landing pads."""
    features: list[dict[str, Any]] = []

    def _cells_to_lonlat(cells: list[tuple[int, int]]) -> list[list[float]]:
        coords = []
        for r, c in cells:
            lat, lon = georef.pixel_to_latlon(r * downsample_factor, c * downsample_factor)
            coords.append([lon, lat])
        return coords

    if safe_path_cells:
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "feature_type": "safe_rover_traverse",
                    "strip_id": strip_id,
                    "target_tag": target_tag,
                    "georef_mode": georef.mode,
                },
                "geometry": {"type": "LineString", "coordinates": _cells_to_lonlat(safe_path_cells)},
            }
        )

    if shortest_path_cells:
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "feature_type": "shortest_baseline_traverse",
                    "strip_id": strip_id,
                    "target_tag": target_tag,
                },
                "geometry": {"type": "LineString", "coordinates": _cells_to_lonlat(shortest_path_cells)},
            }
        )

    for rank, site in enumerate(landing_sites or [], start=1):
        r, c = site["center_cell"]
        lat, lon = georef.pixel_to_latlon(r * downsample_factor, c * downsample_factor)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "feature_type": "safe_landing_pad_24m",
                    "rank": rank,
                    "strip_id": strip_id,
                    "target_tag": target_tag,
                    "safety_score": site["safety_score"],
                    "max_slope_deg": site["max_slope_deg"],
                    "max_hazard_prob": site["max_hazard_prob"],
                    "shadow_fraction": site["shadow_fraction"],
                },
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
            }
        )

    fc = {
        "type": "FeatureCollection",
        "name": f"DRISHTI_{strip_id}",
        "crs": {"type": "name", "properties": {"name": "IAU:30100 (Moon 2000 Selenographic)"}},
        "features": features,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(fc, f, indent=2)
    return out
