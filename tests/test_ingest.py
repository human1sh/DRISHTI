"""Unit tests for 100% ISRO Chandrayaan-2 OHRC PDS4 ingestion, CY4/CY5 tagging, and memmap streaming."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.config import load_config
from src.data.ingest import (
    build_solar_geometry,
    classify_mission_target,
    compute_solar_azimuth_from_subsolar,
    discover_ohrc_strips,
    ingest_ohrc_catalog,
    load_pds4_image,
    open_ohrc_memmap,
    parse_pds4_xml,
    solar_azimuth_to_image_vectors,
)
from src.planning.traversability import build_streaming_strip_traversability


def _write_ohrc_strip(directory: Path, stem: str, lat: float, lon: float, h: int = 64, w: int = 64) -> Path:
    img_arr = np.full((h, w), 120, dtype=np.uint8)
    img_arr[10:25, 10:25] = 10  # cast shadow
    img_path = directory / f"{stem}.img"
    img_arr.tofile(img_path)

    xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
    <Product_Observational xmlns="http://pds.nasa.gov/pds4/pds/v1"
                           xmlns:isda="https://isda.issdc.gov.in/pds4/isda/v1">
      <Identification_Area>
        <logical_identifier>urn:isro:isda:ch2_cho.ohrc:data_calibrated:{stem}</logical_identifier>
      </Identification_Area>
      <Observation_Area>
        <Time_Coordinates>
          <start_date_time>2023-08-23T12:34:00Z</start_date_time>
        </Time_Coordinates>
        <Mission_Area>
          <isda:Solar_Incidence_Angle>76.5</isda:Solar_Incidence_Angle>
          <isda:Solar_Azimuth>325.0</isda:Solar_Azimuth>
          <isda:pixel_resolution>0.25</isda:pixel_resolution>
          <isda:upper_left_latitude>{lat + 0.1:.4f}</isda:upper_left_latitude>
          <isda:lower_right_latitude>{lat - 0.1:.4f}</isda:lower_right_latitude>
          <isda:upper_left_longitude>{lon - 0.1:.4f}</isda:upper_left_longitude>
          <isda:lower_right_longitude>{lon + 0.1:.4f}</isda:lower_right_longitude>
        </Mission_Area>
      </Observation_Area>
      <File_Area_Observational>
        <File><file_name>{stem}.img</file_name></File>
        <Array_2D_Image>
          <offset>0</offset>
          <Element_Array><data_type>UnsignedByte</data_type></Element_Array>
          <Axis_Array><axis_name>Line</axis_name><elements>{h}</elements></Axis_Array>
          <Axis_Array><axis_name>Sample</axis_name><elements>{w}</elements></Axis_Array>
        </Array_2D_Image>
      </File_Area_Observational>
    </Product_Observational>
    """
    xml_path = directory / f"{stem}.xml"
    xml_path.write_text(xml_content, encoding="utf-8")
    return xml_path


def test_solar_azimuth_and_vectors_cardinal() -> None:
    sun_v, sh_v = solar_azimuth_to_image_vectors(0.0, north_up=True)
    assert math.isclose(sun_v[0], 0.0, abs_tol=1e-5)
    assert math.isclose(sun_v[1], -1.0, abs_tol=1e-5)
    assert math.isclose(sh_v[1], 1.0, abs_tol=1e-5)


def test_subsolar_azimuth_south_pole_northward() -> None:
    az = compute_solar_azimuth_from_subsolar(-84.289, 32.808, 1.0, 0.0)
    assert 300.0 <= az <= 355.0


def test_mission_target_tagging_cy4_cy5_cy3_global() -> None:
    cfg = load_config()
    assert classify_mission_target(-84.289, 32.808, cfg)[0] == "CY4_MM4"
    assert classify_mission_target(-89.30, 220.0, cfg)[0] == "CY5_LUPEX_SDR"
    assert classify_mission_target(-69.373, 32.319, cfg)[0] == "CY3_SHIV_SHAKTI"
    assert classify_mission_target(-12.5, 180.0, cfg)[0] == "GLOBAL_OHRC"


def test_multi_strip_ohrc_discovery_and_priority_order(tmp_path: Path) -> None:
    cfg = load_config()
    cfg["_project_root"] = str(tmp_path)
    ohrc_dir = tmp_path / "data" / "raw" / "ohrc"
    ohrc_dir.mkdir(parents=True)

    _write_ohrc_strip(ohrc_dir, "ch2_ohr_ncp_global_d_img", lat=-20.0, lon=100.0)
    _write_ohrc_strip(ohrc_dir, "ch2_ohr_ncp_cy5_d_img", lat=-89.2, lon=222.0)
    _write_ohrc_strip(ohrc_dir, "ch2_ohr_ncp_cy4_d_img", lat=-84.29, lon=32.81)

    strips = discover_ohrc_strips(cfg)
    assert [s["target_tag"] for s in strips] == ["CY4_MM4", "CY5_LUPEX_SDR", "GLOBAL_OHRC"]

    # Verify zero-copy memmap and streaming traversability on the CY4 strip
    mm, meta = open_ohrc_memmap(strips[0]["xml_path"])
    assert mm.shape == (64, 64)
    assert math.isclose(meta["pixel_scale_m"], 0.25)

    cfg["tiling"]["tile_size"] = 32
    cfg["planning"]["grid_downsample"] = 8
    trav = build_streaming_strip_traversability(
        mm=mm,
        solar=strips[0]["solar"],
        predict_patch_fn=lambda patch, sol: np.zeros((3, patch.shape[0], patch.shape[1]), dtype=np.float32),
        cfg=cfg,
    )
    assert trav["cost_map"].shape == (8, 8)
    assert math.isclose(trav["cell_size_m"], 2.0)


def test_empty_ohrc_dir_enforces_indian_data_only(tmp_path: Path) -> None:
    cfg = load_config()
    cfg["_project_root"] = str(tmp_path)
    with pytest.raises(FileNotFoundError, match="100% Indian lunar data"):
        ingest_ohrc_catalog(cfg)


def test_pds4_xml_parsing_and_solar_record(tmp_path: Path) -> None:
    xml_path = _write_ohrc_strip(tmp_path, "ch2_ohr_ncp_unit_d_img", lat=-84.289, lon=32.808, h=32, w=48)
    meta = parse_pds4_xml(xml_path)
    assert meta["lines"] == 32 and meta["samples"] == 48
    arr, _ = load_pds4_image(xml_path)
    assert arr.shape == (32, 48)

    geom = build_solar_geometry(
        product_id="CH2_OHR_UNIT",
        instrument="CH2-OHRC",
        source_mode="ch2_ohrc_pds4",
        acquisition_utc="2023-08-23T00:00:00Z",
        pixel_scale_m=0.25,
        solar_incidence_deg=75.0,
        solar_azimuth_deg=330.0,
    )
    assert math.isclose(geom.solar_elevation_deg, 15.0)
    assert geom.shadow_length_per_meter_height > 3.5


def test_max_acquisition_date_cutoff(tmp_path: Path) -> None:
    ohrc_dir = tmp_path / "ohrc"
    ohrc_dir.mkdir(parents=True)
    _write_ohrc_strip(ohrc_dir, "keep_2023_strip", lat=-84.289, lon=32.808, h=32, w=32)
    xml_rej = _write_ohrc_strip(ohrc_dir, "skip_20240401_strip", lat=-89.45, lon=222.70, h=32, w=32)
    xml_rej.write_text(xml_rej.read_text(encoding="utf-8").replace("2023-08-23", "2024-04-01"), encoding="utf-8")

    cfg = load_config()
    cfg["_project_root"] = str(tmp_path)
    cfg["paths"]["ohrc_dir"] = "ohrc"
    cfg["paths"]["tmc2_dir"] = "tmc2"
    cfg["data"]["max_acquisition_date"] = "2024-03-31"
    from src.data.ingest import discover_ohrc_strips

    strips = discover_ohrc_strips(cfg)
    assert [s["strip_id"] for s in strips] == ["keep_2023_strip"]
