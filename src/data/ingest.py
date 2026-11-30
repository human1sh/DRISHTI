"""100% Indian Lunar Data Ingestion — ISRO Chandrayaan-2 OHRC (0.25 m/px) & TMC-2 DEM.

Supports full-strip, memory-mapped ingestion across an entire directory of ISRO PRADAN
Chandrayaan-2 OHRC PDS4 archives (`.zip`, or unzipped `.xml` + `.img` + optional `.csv`
geometry) and optional co-registered ISRO TMC-2 DEMs (`ch2_tmc_ndn_*_dtm_*`).

Zero non-ISRO data fallbacks: strictly enforces Chandrayaan-2 OHRC imagery and tags
every discovered strip against ISRO's priority lunar rover landing zones:
  - CY4_MM4         : Chandrayaan-4 Mons Mouton MM-4 (-84.289 S, 32.808 E)
  - CY5_LUPEX_SDR   : Chandrayaan-5 / LUPEX Shackleton-de Gerlache Ridge (-89.45 S)
  - CY3_SHIV_SHAKTI : Chandrayaan-3 Statio Shiv Shakti (-69.373 S, 32.319 E)
  - GLOBAL_OHRC     : Any other Chandrayaan-2 OHRC strip across the imaged Moon
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter

from src.config import resolve_path


@dataclass
class SolarGeometry:
    """Solar illumination and viewing geometry parsed from a Chandrayaan-2 OHRC PDS4 XML."""

    product_id: str
    instrument: str
    source_mode: str  # "ch2_ohrc_pds4"
    acquisition_utc: str
    pixel_scale_m: float
    solar_incidence_deg: float
    solar_elevation_deg: float
    solar_azimuth_cw_from_north_deg: float
    sun_vector_xy: tuple[float, float]
    shadow_vector_xy: tuple[float, float]
    shadow_length_per_meter_height: float
    emission_angle_deg: float | None = None
    phase_angle_deg: float | None = None
    site_lat_deg: float | None = None
    site_lon_deg: float | None = None
    sub_solar_lat_deg: float | None = None
    sub_solar_lon_deg: float | None = None


def compute_solar_azimuth_from_subsolar(
    site_lat_deg: float,
    site_lon_deg: float,
    sub_solar_lat_deg: float,
    sub_solar_lon_deg: float,
) -> float:
    """Compute local solar azimuth clockwise from North (degrees in [0, 360))."""
    phi1 = math.radians(site_lat_deg)
    phi2 = math.radians(sub_solar_lat_deg)
    dlam = math.radians(sub_solar_lon_deg - site_lon_deg)
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return float(math.degrees(math.atan2(y, x)) % 360.0)


def solar_azimuth_to_image_vectors(
    azimuth_cw_from_north_deg: float,
    north_up: bool = True,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Convert compass azimuth (deg CW from North) to image `(dx_col, dy_row)` unit vectors."""
    rad = math.radians(azimuth_cw_from_north_deg)
    dx_sun = math.sin(rad)
    dy_sun = -math.cos(rad) if north_up else math.cos(rad)
    norm = math.hypot(dx_sun, dy_sun) or 1.0
    sun_vec = (round(dx_sun / norm, 6), round(dy_sun / norm, 6))
    shadow_vec = (round(-sun_vec[0], 6), round(-sun_vec[1], 6))
    return sun_vec, shadow_vec


def build_solar_geometry(
    product_id: str,
    instrument: str,
    source_mode: str,
    acquisition_utc: str,
    pixel_scale_m: float,
    solar_incidence_deg: float,
    solar_azimuth_deg: float,
    emission_angle_deg: float | None = None,
    phase_angle_deg: float | None = None,
    site_lat_deg: float | None = None,
    site_lon_deg: float | None = None,
    sub_solar_lat_deg: float | None = None,
    sub_solar_lon_deg: float | None = None,
) -> SolarGeometry:
    """Construct a complete SolarGeometry record with image-plane illumination vectors."""
    sun_vec, shadow_vec = solar_azimuth_to_image_vectors(solar_azimuth_deg, north_up=True)
    elevation = max(0.1, 90.0 - float(solar_incidence_deg))
    shadow_ratio = math.tan(math.radians(min(89.0, float(solar_incidence_deg))))
    return SolarGeometry(
        product_id=product_id,
        instrument=instrument,
        source_mode=source_mode,
        acquisition_utc=acquisition_utc,
        pixel_scale_m=float(pixel_scale_m),
        solar_incidence_deg=float(solar_incidence_deg),
        solar_elevation_deg=round(elevation, 4),
        solar_azimuth_cw_from_north_deg=round(float(solar_azimuth_deg) % 360.0, 4),
        sun_vector_xy=sun_vec,
        shadow_vector_xy=shadow_vec,
        shadow_length_per_meter_height=round(shadow_ratio, 4),
        emission_angle_deg=emission_angle_deg,
        phase_angle_deg=phase_angle_deg,
        site_lat_deg=site_lat_deg,
        site_lon_deg=site_lon_deg,
        sub_solar_lat_deg=sub_solar_lat_deg,
        sub_solar_lon_deg=sub_solar_lon_deg,
    )


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def parse_pds4_xml(xml_path: str | Path) -> dict[str, Any]:
    """Parse an ISRO Chandrayaan-2 OHRC / TMC-2 PDS4 XML label.

    Follows ISRO ISSDC `ch2_ohrc_data_products_user_guide.pdf` and `ch2_tmc2_data_products_user_guide.pdf`:
    extracts `Axis_Array` (Line, Sample), `data_type` (`UnsignedByte` / `UnsignedLSB2`),
    `offset`, `pixel_resolution`, corner lat/lon bounds, and solar incidence/azimuth angles.
    """
    xml_path = Path(xml_path)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    flat_values: dict[str, list[str]] = {}
    for elem in root.iter():
        name = _strip_ns(elem.tag).lower()
        text = (elem.text or "").strip()
        if text:
            flat_values.setdefault(name, []).append(text)

    def _first_float(keys: list[str], default: float | None = None) -> float | None:
        for k in keys:
            vals = flat_values.get(k.lower())
            if vals:
                try:
                    return float(vals[0])
                except ValueError:
                    continue
        return default

    def _first_str(keys: list[str], default: str = "") -> str:
        for k in keys:
            vals = flat_values.get(k.lower())
            if vals:
                return vals[0]
        return default

    lines, samples = None, None
    for elem in root.iter():
        if _strip_ns(elem.tag).lower() == "axis_array":
            axis_name = ""
            elements = None
            for child in elem:
                ctag = _strip_ns(child.tag).lower()
                if ctag == "axis_name" and child.text:
                    axis_name = child.text.strip().lower()
                elif ctag == "elements" and child.text:
                    elements = int(child.text.strip())
            if axis_name == "line":
                lines = elements
            elif axis_name == "sample":
                samples = elements

    ul_lat = _first_float(["upper_left_latitude", "maximum_latitude"], None)
    lr_lat = _first_float(["lower_right_latitude", "minimum_latitude"], None)
    ul_lon = _first_float(["upper_left_longitude", "westernmost_longitude"], None)
    lr_lon = _first_float(["lower_right_longitude", "easternmost_longitude"], None)

    site_lat = _first_float(["center_latitude", "mean_latitude", "latitude"], None)
    site_lon = _first_float(["center_longitude", "mean_longitude", "longitude"], None)
    if site_lat is None and ul_lat is not None and lr_lat is not None:
        site_lat = 0.5 * (ul_lat + lr_lat)
    if site_lon is None and ul_lon is not None and lr_lon is not None:
        site_lon = 0.5 * (ul_lon + lr_lon)

    incidence = _first_float(
        ["solar_incidence", "solar_incidence_angle", "incidence_angle", "sun_incidence_angle", "solar_zenith_angle"],
        default=75.0,
    )
    azimuth = _first_float(
        ["sun_azimuth", "solar_azimuth", "solar_azimuth_angle", "sub_solar_azimuth"],
        default=None,
    )
    sub_lat = _first_float(["sub_solar_latitude"], None)
    sub_lon = _first_float(["sub_solar_longitude"], None)
    if azimuth is None and all(v is not None for v in (site_lat, site_lon, sub_lat, sub_lon)):
        azimuth = compute_solar_azimuth_from_subsolar(site_lat, site_lon, sub_lat, sub_lon)
    if azimuth is None:
        azimuth = 0.0

    pixel_scale = _first_float(
        ["pixel_resolution", "pixel_resolution_x", "pixel_scale", "spatial_resolution"],
        default=0.25,
    )

    return {
        "product_id": _first_str(["logical_identifier", "product_id", "title"], xml_path.stem),
        "instrument": _first_str(["instrument_name", "name"], "CH2-OHRC"),
        "acquisition_utc": _first_str(["start_date_time", "start_time"], "unknown"),
        "lines": lines,
        "samples": samples,
        "data_type": _first_str(["data_type"], "UnsignedByte"),
        "byte_offset": int(_first_float(["offset"], 0.0) or 0),
        "file_name": _first_str(["file_name"], xml_path.with_suffix(".img").name),
        "pixel_scale_m": float(pixel_scale),
        "solar_incidence_deg": float(incidence),
        "solar_azimuth_deg": float(azimuth),
        "emission_angle_deg": _first_float(["emission_angle"], None),
        "phase_angle_deg": _first_float(["phase_angle"], None),
        "site_lat_deg": site_lat,
        "site_lon_deg": site_lon,
        "bbox": {
            "ul_lat": ul_lat,
            "lr_lat": lr_lat,
            "ul_lon": ul_lon,
            "lr_lon": lr_lon,
        },
        "sub_solar_lat_deg": sub_lat,
        "sub_solar_lon_deg": sub_lon,
    }


def _dtype_from_pds4(data_type: str) -> np.dtype:
    dtype_map = {
        "UnsignedByte": np.dtype(np.uint8),
        "UnsignedLSB2": np.dtype("<u2"),
        "UnsignedMSB2": np.dtype(">u2"),
        "SignedLSB2": np.dtype("<i2"),
        "IEEE754LSBSingle": np.dtype("<f4"),
        "IEEE754MSBSingle": np.dtype(">f4"),
    }
    return dtype_map.get(data_type, np.dtype(np.uint8))


def open_ohrc_memmap(xml_path: str | Path) -> tuple[np.memmap, dict[str, Any]]:
    """Open a full Chandrayaan-2 OHRC `.img` strip as a zero-copy `np.memmap`."""
    xml_path = Path(xml_path)
    meta = parse_pds4_xml(xml_path)
    img_path = xml_path.parent / meta["file_name"]
    if not img_path.exists():
        for ext in (".img", ".IMG"):
            cand = xml_path.with_suffix(ext)
            if cand.exists():
                img_path = cand
                break
    if not img_path.exists():
        raise FileNotFoundError(f"OHRC binary image not found next to XML: {xml_path}")

    lines, samples = meta["lines"], meta["samples"]
    if not lines or not samples:
        raise ValueError(f"PDS4 XML {xml_path} missing Line/Sample Axis_Array dimensions.")

    dtype = _dtype_from_pds4(meta["data_type"])
    mm = np.memmap(
        img_path,
        dtype=dtype,
        mode="r",
        offset=meta["byte_offset"],
        shape=(lines, samples),
    )
    return mm, meta


def load_pds4_image(xml_path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load an entire PDS4 `.img` raster into float32 (intended for unit tests or small strips)."""
    mm, meta = open_ohrc_memmap(xml_path)
    return np.asarray(mm, dtype=np.float32), meta


def normalize_ohrc_patch(patch: np.ndarray, p995: float | None = None) -> np.ndarray:
    """Normalize raw OHRC `uint8` / `uint16` DN patch to `[0, 1]` float32."""
    arr = patch.astype(np.float32)
    if arr.max() <= 1.0:
        return np.clip(arr, 0.0, 1.0)
    if patch.dtype == np.uint8:
        return np.clip(arr / 255.0, 0.0, 1.0)
    scale = p995 if (p995 and p995 > 0) else float(np.percentile(arr[arr > 0], 99.5)) if np.any(arr > 0) else 65535.0
    return np.clip(arr / max(scale, 1e-6), 0.0, 1.0)


def estimate_monocular_slope_deg(
    ortho: np.ndarray,
    solar: dict[str, Any],
    max_photoclinometry_slope_deg: float = 28.0,
) -> np.ndarray:
    """Estimate integrable terrain slope (deg) via Lommel-Seeliger Frankot-Chellappa SfS."""
    from src.physics.photometry import reconstruct_sfs_dem_and_slope

    _, slope_deg = reconstruct_sfs_dem_and_slope(
        ortho=ortho,
        solar=solar,
        smooth_sigma=1.5,
        max_slope_deg=max_photoclinometry_slope_deg,
    )
    return slope_deg


def classify_mission_target(
    site_lat: float | None,
    site_lon: float | None,
    cfg: dict[str, Any],
) -> tuple[str, str]:
    """Tag an OHRC strip with its matching ISRO lunar rover target region."""
    if site_lat is None or site_lon is None:
        return "GLOBAL_OHRC", "Chandrayaan-2 OHRC Global Lunar Strip"

    lon_norm = site_lon % 360.0
    for tag, spec in cfg.get("mission_targets", {}).items():
        t_lat = float(spec["lat_deg"])
        t_lon = float(spec["lon_deg"]) % 360.0
        radius = float(spec.get("search_radius_deg", 2.0))
        # Near the poles (>87 S), longitude converges — check latitude distance primarily
        if abs(t_lat) >= 87.5 and abs(site_lat - t_lat) <= radius:
            return tag, spec["name"]
        dlon = abs(((lon_norm - t_lon + 180.0) % 360.0) - 180.0) * max(0.05, math.cos(math.radians(t_lat)))
        dist = math.hypot(site_lat - t_lat, dlon)
        if dist <= radius:
            return tag, spec["name"]
    return "GLOBAL_OHRC", "Chandrayaan-2 OHRC Global Lunar Strip"


def extract_pradan_zips(directory: Path) -> list[Path]:
    """Auto-extract any ISRO PRADAN `.zip` archives dropped into `directory`."""
    extracted: list[Path] = []
    if not directory.exists():
        return extracted
    for zpath in sorted(directory.glob("*.zip")):
        target_dir = directory / zpath.stem
        if not target_dir.exists():
            target_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(target_dir)
            extracted.append(target_dir)
    return extracted


def find_matching_geometry_csv(xml_path: str | Path) -> Path | None:
    """Locate the PRADAN gridded geometry CSV (`*_g_grd_*.csv`) accompanying an OHRC XML."""
    p = Path(xml_path)
    prefix = p.stem[:29]  # e.g. ch2_ohr_ncp_20241115T1525004388
    # Search inside the unzipped archive root (4 levels up from data/calibrated/YYYYMMDD/)
    for parent in (p.parent, p.parent.parent.parent.parent):
        if parent.exists():
            matches = sorted(parent.rglob(f"{prefix}*g_grd*.csv"))
            if matches:
                return matches[0]
    return None


def compute_sensor_sun_vectors(
    geometry_csv: str | Path | None,
    azimuth_cw_from_north_deg: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Transform compass solar azimuth (deg CW from North) into sensor `(dc, dr)` unit vectors.

    Uses the local Jacobian J mapping sensor `(dc, dr)` to South Polar Stereographic `(dX, dY)`
    from the strip's `g_grd` CSV so descending/ascending or rolled strips orient shadows accurately.
    """
    if geometry_csv is None or not Path(geometry_csv).exists():
        return solar_azimuth_to_image_vectors(azimuth_cw_from_north_deg, north_up=True)

    import csv
    from src.data.georef import latlon_to_south_polar_stereo

    pts: dict[tuple[int, int], tuple[float, float]] = {}
    with open(geometry_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                sc = int(round(float(row.get("Scan") or row.get("Scanline") or row.get("Line"))))
                px = int(round(float(row.get("Pixel") or row.get("Sample"))))
                x, y = latlon_to_south_polar_stereo(float(row["Latitude"]), float(row["Longitude"]))
                pts[(sc, px)] = (x, y)
            except (TypeError, ValueError):
                continue

    scans = sorted({k[0] for k in pts})
    pixs = sorted({k[1] for k in pts})
    if len(scans) < 3 or len(pixs) < 3:
        return solar_azimuth_to_image_vectors(azimuth_cw_from_north_deg, north_up=True)

    sc0, sc1 = scans[len(scans) // 2], scans[len(scans) // 2 + 1]
    px0, px1 = pixs[len(pixs) // 2], pixs[len(pixs) // 2 + 1]
    if not all(k in pts for k in ((sc0, px0), (sc0, px1), (sc1, px0))):
        return solar_azimuth_to_image_vectors(azimuth_cw_from_north_deg, north_up=True)

    x0, y0 = pts[(sc0, px0)]
    xc, yc = pts[(sc0, px1)]
    xr, yr = pts[(sc1, px0)]
    J = np.array(
        [
            [(xc - x0) / max(px1 - px0, 1), (xr - x0) / max(sc1 - sc0, 1)],
            [(yc - y0) / max(px1 - px0, 1), (yr - y0) / max(sc1 - sc0, 1)],
        ],
        dtype=np.float64,
    )
    if abs(np.linalg.det(J)) < 1e-9:
        return solar_azimuth_to_image_vectors(azimuth_cw_from_north_deg, north_up=True)

    rad = math.radians(azimuth_cw_from_north_deg)
    sun_en = np.array([math.sin(rad), math.cos(rad)], dtype=np.float64)
    sun_cr = np.linalg.solve(J, sun_en)
    norm = float(np.linalg.norm(sun_cr)) or 1.0
    sun_vec = (round(float(sun_cr[0] / norm), 6), round(float(sun_cr[1] / norm), 6))
    shadow_vec = (round(-sun_vec[0], 6), round(-sun_vec[1], 6))
    return sun_vec, shadow_vec


class SensorCoRegisteredDEM:
    """Fast sensor-space `(row, col) -> elevation (m)` interpolator from co-registered TMC-2 GeoTIFFs."""

    def __init__(
        self,
        geometry_csv: str | Path,
        tmc2_paths: list[str | Path],
    ) -> None:
        import csv
        from scipy.interpolate import RegularGridInterpolator
        from rasterio.windows import from_bounds
        from src.data.georef import latlon_to_south_polar_stereo

        pts: list[tuple[int, int, float, float]] = []
        with open(geometry_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    sc = int(round(float(row.get("Scan") or row.get("Scanline") or row.get("Line"))))
                    px = int(round(float(row.get("Pixel") or row.get("Sample"))))
                    x, y = latlon_to_south_polar_stereo(float(row["Latitude"]), float(row["Longitude"]))
                    pts.append((sc, px, x, y))
                except (TypeError, ValueError):
                    continue

        scans = np.unique([p[0] for p in pts])
        pixs = np.unique([p[1] for p in pts])
        r_idx = {v: i for i, v in enumerate(scans)}
        c_idx = {v: j for j, v in enumerate(pixs)}

        x_grid = np.empty((len(scans), len(pixs)), dtype=np.float64)
        y_grid = np.empty((len(scans), len(pixs)), dtype=np.float64)
        for sc, px, x, y in pts:
            x_grid[r_idx[sc], c_idx[px]] = x
            y_grid[r_idx[sc], c_idx[px]] = y

        elev_grid = np.full((len(scans), len(pixs)), np.nan, dtype=np.float32)
        bx = (float(x_grid.min()), float(y_grid.min()), float(x_grid.max()), float(y_grid.max()))

        for tpath in tmc2_paths:
            tp = Path(tpath)
            if tp.suffix.lower() != ".tif":
                continue
            with rasterio.open(tp) as src:
                b = src.bounds
                if min(bx[2], b.right) <= max(bx[0], b.left) or min(bx[3], b.top) <= max(bx[1], b.bottom):
                    continue
                win = from_bounds(*bx, transform=src.transform)
                arr = src.read(1, window=win, boundless=True, fill_value=-32768).astype(np.float32)
                w_tf = src.window_transform(win)
                # Sample nearest/bilinear pixel in the windowed TMC-2 sub-raster
                cols_f, rows_f = ~w_tf * (x_grid, y_grid)
                rr = np.rint(rows_f).astype(np.int64)
                cc = np.rint(cols_f).astype(np.int64)
                in_bounds = (rr >= 0) & (rr < arr.shape[0]) & (cc >= 0) & (cc < arr.shape[1])
                sampled = np.full_like(elev_grid, np.nan)
                sampled[in_bounds] = arr[rr[in_bounds], cc[in_bounds]]
                if src.nodata is not None:
                    sampled = np.where(np.isclose(sampled, src.nodata, atol=1.0), np.nan, sampled)
                sampled = np.where(np.abs(sampled) > 1e5, np.nan, sampled)
                fill_mask = np.isnan(elev_grid) & np.isfinite(sampled)
                elev_grid[fill_mask] = sampled[fill_mask]

        self.valid_fraction = float(np.mean(np.isfinite(elev_grid)))
        self.scans = scans.astype(np.float64)
        self.pixs = pixs.astype(np.float64)
        self._elev_interp = RegularGridInterpolator(
            (self.scans, self.pixs),
            np.where(np.isfinite(elev_grid), elev_grid, np.nanmedian(elev_grid) if np.isfinite(elev_grid).any() else 0.0),
            bounds_error=False,
            fill_value=None,
        )
        self._valid_interp = RegularGridInterpolator(
            (self.scans, self.pixs),
            np.isfinite(elev_grid).astype(np.float32),
            method="nearest",
            bounds_error=False,
            fill_value=0.0,
        )

    def sample_window(self, r0: int, r1: int, c0: int, c1: int, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Return `(elev_m, valid_mask)` for sensor window `[r0:r1:step, c0:c1:step]`."""
        rr = np.arange(r0, r1, step, dtype=np.float64)
        cc = np.arange(c0, c1, step, dtype=np.float64)
        RG, CG = np.meshgrid(rr, cc, indexing="ij")
        pts = np.stack([RG.ravel(), CG.ravel()], axis=-1)
        elev = self._elev_interp(pts).reshape(len(rr), len(cc)).astype(np.float32)
        valid = (self._valid_interp(pts).reshape(len(rr), len(cc)) > 0.5)
        return elev, valid


def _find_all_tmc2_tifs(tmc2_dir: Path) -> list[Path]:
    """Return all TMC-2 Derived DTM `.tif` paths discovered under `data/raw/tmc2/`."""
    if not tmc2_dir.exists():
        return []
    return sorted(set(list(tmc2_dir.rglob("*_d_dtm_*.tif")) + list(tmc2_dir.rglob("*_d_dtm_*.TIF"))))


def discover_ohrc_strips(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Discover all local ISRO Chandrayaan-2 OHRC PDS4 strips across `data/raw/ohrc/`.

    Prioritizes CY4 (Mons Mouton MM-4) and CY5/LUPEX (Shackleton-de Gerlache Ridge)
    strips first, followed by CY3 (Statio Shiv Shakti) and all other OHRC strips.
    """
    ohrc_dir = resolve_path(cfg, cfg["paths"]["ohrc_dir"])
    tmc2_dir = resolve_path(cfg, cfg["paths"]["tmc2_dir"])
    ohrc_dir.mkdir(parents=True, exist_ok=True)
    tmc2_dir.mkdir(parents=True, exist_ok=True)

    if bool(cfg["data"].get("auto_extract_pradan_zips", True)):
        extract_pradan_zips(ohrc_dir)
        extract_pradan_zips(tmc2_dir)

    xml_candidates = sorted(ohrc_dir.rglob("*.xml"))
    tmc2_tifs = _find_all_tmc2_tifs(tmc2_dir)
    strips: list[dict[str, Any]] = []

    for xml_path in xml_candidates:
        # Skip geometry/browse/collection XMLs; keep calibrated/raw OHRC image products
        lname = xml_path.name.lower()
        lpath = xml_path.as_posix().lower()
        if any(skip in lname for skip in ("browse", "_b_brw_", "_g_grd_", "collection", "bundle")) or "/browse/" in lpath or "/geometry/" in lpath:
            continue
        try:
            meta = parse_pds4_xml(xml_path)
        except Exception:
            continue
        if not meta["lines"] or not meta["samples"]:
            continue
        img_path = xml_path.parent / meta["file_name"]
        if not img_path.exists():
            alt = xml_path.with_suffix(".img")
            if alt.exists():
                img_path = alt
            else:
                continue

        # Enforce Chandrayaan-2 OHRC only
        inst = meta["instrument"].upper()
        pid = meta["product_id"].upper()
        if "OHR" not in inst and "OHR" not in pid and "CH2_OHR" not in lname.upper():
            continue

        # Enforce timeline cutoff (strictly <= max_acquisition_date / max_acquisition_year)
        d_cfg = cfg.get("data", {})
        max_date = d_cfg.get("max_acquisition_date")
        max_year = d_cfg.get("max_acquisition_year")
        acq_str = str(meta.get("acquisition_utc") or xml_path.stem)
        dm = re.search(r"(20\d{2})[-]?(\d{2})[-]?(\d{2})", acq_str)
        ym = re.search(r"(20\d{2})", acq_str)
        if max_date is not None and dm:
            acq_ymd = f"{dm.group(1)}-{dm.group(2)}-{dm.group(3)}"
            if acq_ymd > str(max_date):
                print(
                    f"[ingest] Skipping {xml_path.stem} (acquisition date {acq_ymd} > max_acquisition_date={max_date})"
                )
                continue
        elif max_year is not None and ym and int(ym.group(1)) > int(max_year):
            print(
                f"[ingest] Skipping {xml_path.stem} (acquisition year {ym.group(1)} > max_acquisition_year={max_year})"
            )
            continue

        target_tag, target_name = classify_mission_target(meta["site_lat_deg"], meta["site_lon_deg"], cfg)
        g_csv = find_matching_geometry_csv(xml_path)
        sun_vec, shadow_vec = compute_sensor_sun_vectors(g_csv, float(meta["solar_azimuth_deg"]))
        solar = build_solar_geometry(
            product_id=meta["product_id"],
            instrument="CH2-OHRC",
            source_mode="ch2_ohrc_pds4",
            acquisition_utc=meta["acquisition_utc"],
            pixel_scale_m=float(meta["pixel_scale_m"] or cfg["data"]["default_ohrc_pixel_scale_m"]),
            solar_incidence_deg=float(meta["solar_incidence_deg"]),
            solar_azimuth_deg=float(meta["solar_azimuth_deg"]),
            emission_angle_deg=meta["emission_angle_deg"],
            phase_angle_deg=meta["phase_angle_deg"],
            site_lat_deg=meta["site_lat_deg"],
            site_lon_deg=meta["site_lon_deg"],
            sub_solar_lat_deg=meta["sub_solar_lat_deg"],
            sub_solar_lon_deg=meta["sub_solar_lon_deg"],
        )
        # Override image-plane vectors with exact sensor-space Jacobian vectors
        solar.sun_vector_xy = sun_vec
        solar.shadow_vector_xy = shadow_vec

        strips.append(
            {
                "strip_id": xml_path.stem,
                "target_tag": target_tag,
                "target_name": target_name,
                "xml_path": str(xml_path),
                "img_path": str(img_path),
                "geometry_csv": str(g_csv) if g_csv else None,
                "tmc2_dem_paths": [str(p) for p in tmc2_tifs],
                "tmc2_dem_path": str(tmc2_tifs[0]) if tmc2_tifs else None,
                "bbox": meta.get("bbox"),
                "shape": [int(meta["lines"]), int(meta["samples"])],
                "data_type": meta["data_type"],
                "byte_offset": meta["byte_offset"],
                "solar": asdict(solar),
            }
        )

    priority = {"CY4_MM4": 0, "CY5_LUPEX_SDR": 1, "CY3_SHIV_SHAKTI": 2, "GLOBAL_OHRC": 3}
    strips.sort(key=lambda s: (priority.get(s["target_tag"], 9), s["strip_id"]))
    return strips


def ingest_ohrc_catalog(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build and save the full-archive ISRO Chandrayaan-2 OHRC strip catalog."""
    strips = discover_ohrc_strips(cfg)
    if not strips:
        ohrc_dir = resolve_path(cfg, cfg["paths"]["ohrc_dir"])
        raise FileNotFoundError(
            f"No ISRO Chandrayaan-2 OHRC PDS4 strips found in {ohrc_dir}.\n"
            "DRISHTI is configured for 100% Indian lunar data (ohrc_only=true, zero non-ISRO fallback).\n"
            "Download calibrated OHRC PDS4 archives (`ch2_ohr_ncp_*.zip`) from ISRO ISSDC PRADAN "
            "(https://chmapbrowse.issdc.gov.in/) into data/raw/ohrc/ and optional TMC-2 DEMs "
            "(`ch2_tmc_ndn_*_d_dtm_*.zip`) into data/raw/tmc2/.\n"
            "Run `python3 main.py pradan-guide` for exact CY4 (Mons Mouton MM-4) and "
            "CY5/LUPEX (Shackleton-de Gerlache Ridge) PRADAN query bounding boxes."
        )

    raw_dir = resolve_path(cfg, cfg["paths"]["raw_dir"])
    catalog = {
        "mission_scope": cfg["project"]["mission_scope"],
        "num_strips": len(strips),
        "counts_by_target": {
            tag: sum(1 for s in strips if s["target_tag"] == tag)
            for tag in sorted({s["target_tag"] for s in strips})
        },
        "strips": strips,
    }
    catalog_path = raw_dir / "ohrc_catalog.json"
    with open(catalog_path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)
    return catalog


def load_tmc2_dem_patch(
    tmc2_path: str | Path,
    out_shape: tuple[int, int],
) -> np.ndarray:
    """Load an ISRO TMC-2 DEM (`.tif` or PDS4 `.xml`/`.img`) resampled to `out_shape`."""
    p = Path(tmc2_path)
    if p.suffix.lower() == ".xml":
        arr, _ = load_pds4_image(p)
        from scipy.ndimage import zoom
        zy = out_shape[0] / max(arr.shape[0], 1)
        zx = out_shape[1] / max(arr.shape[1], 1)
        return zoom(arr, (zy, zx), order=1).astype(np.float32)

    with rasterio.open(p) as src:
        arr = src.read(1, out_shape=out_shape, resampling=Resampling.bilinear).astype(np.float32)
        if src.nodata is not None:
            arr = np.where(np.isclose(arr, src.nodata, rtol=1e-3, atol=1.0), np.nan, arr)
        if np.isnan(arr).any():
            arr = np.where(np.isnan(arr), float(np.nanmedian(arr)), arr)
        return arr


def format_pradan_download_guide(cfg: dict[str, Any]) -> str:
    """Format exact ISRO ISSDC PRADAN search & download instructions for CY3/CY4/CY5 OHRC."""
    lines = [
        "=== ISRO ISSDC PRADAN Download Guide (100% Indian Lunar Data) ===",
        "Portal : https://chmapbrowse.issdc.gov.in/  (or https://pradan.issdc.gov.in/)",
        "Product: Chandrayaan-2 -> OHRC -> CH2_OHR_Calibrated_Product (ch2_ohr_ncp_*.zip, 0.25 m/px)",
        "Optional DEM: Chandrayaan-2 -> TMC-2 -> CH2_TMC_Derived_DTM (ch2_tmc_ndn_*_d_dtm_*.zip, 5 m/px)",
        "",
        "Drop downloaded .zip files directly into:",
        f"  OHRC strips -> {resolve_path(cfg, cfg['paths']['ohrc_dir'])}",
        f"  TMC-2 DEMs  -> {resolve_path(cfg, cfg['paths']['tmc2_dir'])}",
        "",
        "Priority Mission Bounding Boxes:",
    ]
    for tag, spec in cfg.get("mission_targets", {}).items():
        bb = spec["pradan_bbox"]
        lines.append(
            f"  [{tag}] {spec['name']} (target: {spec['lat_deg']}°, {spec['lon_deg']}°)\n"
            f"     PRADAN BBox: Lat [{bb['min_lat']}, {bb['max_lat']}], Lon [{bb['min_lon']}, {bb['max_lon']}]"
        )
    lines.append("")
    lines.append("After downloading, run:  python3 main.py all")
    return "\n".join(lines)
