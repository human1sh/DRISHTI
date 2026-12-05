"""Numbered chronological diagnostic figures for 5_DRISHTI (100% ISRO CY2 OHRC + TMC-2)."""

from __future__ import annotations

import json
import re
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.config import resolve_path
from src.data.audit import compute_terrain_slope_deg
from src.data.ingest import SensorCoRegisteredDEM, normalize_ohrc_patch, open_ohrc_memmap
from src.models.hazard_unet import load_trained_unet, predict_tile_unet
from src.models.solar_baseline import SolarGeometryBaseline
from src.physics.photometry import reconstruct_sfs_dem_and_slope


def _overlay_hazards(gray: np.ndarray, mask_or_prob: np.ndarray, thr: float | list[float] = 0.5) -> np.ndarray:
    """Create RGB overlay: crater=orange, boulder=yellow, deep_shadow=cyan."""
    g = np.clip(gray, 0.0, 1.0)
    rgb = np.stack([g, g, g], axis=-1).copy()
    thrs = [float(thr)] * 3 if isinstance(thr, (int, float)) else [float(x) for x in thr]
    crater = mask_or_prob[0] >= thrs[0]
    boulder = mask_or_prob[1] >= thrs[1]
    shadow = mask_or_prob[2] >= thrs[2]

    rgb[shadow] = 0.55 * rgb[shadow] + 0.45 * np.array([0.05, 0.72, 0.95])
    rgb[crater] = 0.55 * rgb[crater] + 0.45 * np.array([0.96, 0.42, 0.12])
    rgb[boulder] = 0.25 * rgb[boulder] + 0.75 * np.array([1.00, 0.92, 0.10])
    return np.clip(rgb, 0.0, 1.0)


def _short_utc(acq: str, strip_id: str) -> str:
    """Return compact YYYY-MM-DD HH:MM UTC string and filename tag for chronological sorting."""
    m = re.search(r"(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})", strip_id)
    if m:
        y, mo, d, hh, mm = m.groups()
        return f"{y}-{mo}-{d} {hh}:{mm}Z"
    return str(acq)[:16]


def _compact_utc_tag(strip_id: str, idx: int) -> str:
    """Return filename-safe YYYYMMDDTHHMM chronological tag."""
    m = re.search(r"(\d{8}T\d{4})", strip_id)
    return m.group(1) if m else f"strip{idx:02d}"


def _extract_strip_route_window(
    strip: dict[str, Any],
    routing: dict[str, Any],
    routes_dir: Any,
    ds: int,
) -> dict[str, Any]:
    """Load memory-mapped OHRC strip window, co-registered TMC-2/SfS slope, and A* route geometry."""
    sid = strip["strip_id"]
    solar = strip["solar"]
    scale_m = float(solar["pixel_scale_m"])
    mm, _ = open_ohrc_memmap(strip["xml_path"])
    h, w = mm.shape

    trav_cost = np.load(routes_dir / f"{sid}_traversability_cost.npy")
    slope_grid = np.load(routes_dir / f"{sid}_slope_grid.npy")

    shortest_pts = np.array(routing["paths_cells"]["shortest"])
    safe_pts = np.array(routing["paths_cells"]["safe"])
    all_pts = np.vstack([shortest_pts, safe_pts])
    gr0 = max(0, int(all_pts[:, 0].min()) - 60)
    gr1 = min(trav_cost.shape[0], int(all_pts[:, 0].max()) + 60)
    gc0 = max(0, int(all_pts[:, 1].min()) - 60)
    gc1 = min(trav_cost.shape[1], int(all_pts[:, 1].max()) + 60)

    r0, r1 = gr0 * ds, min(h, gr1 * ds)
    c0, c1 = gc0 * ds, min(w, gc1 * ds)
    step_viz = max(1, (r1 - r0) // 1000)
    ortho_win = normalize_ohrc_patch(np.asarray(mm[r0:r1:step_viz, c0:c1:step_viz]))

    tmc2_paths = strip.get("tmc2_dem_paths") or []
    z_sfs, sfs_slope = reconstruct_sfs_dem_and_slope(ortho_win, solar, smooth_sigma=1.5)
    if strip.get("geometry_csv") and tmc2_paths:
        coreg = SensorCoRegisteredDEM(strip["geometry_csv"], tmc2_paths)
        dem_win, dem_v = coreg.sample_window(r0, r1, c0, c1, step=step_viz)
        dem_win = dem_win[: ortho_win.shape[0], : ortho_win.shape[1]]
        dem_v = dem_v[: ortho_win.shape[0], : ortho_win.shape[1]]
        dem_disp = np.where(dem_v, dem_win, np.nan)
        tmc2_slope = compute_terrain_slope_deg(dem_win, scale_m * step_viz)
        slope_win = np.where(dem_v, tmc2_slope, sfs_slope)
    else:
        dem_disp = z_sfs
        slope_win = sfs_slope

    return {
        "mm": mm,
        "h": h,
        "w": w,
        "scale_m": scale_m,
        "trav_cost": trav_cost,
        "slope_grid": slope_grid,
        "shortest_pts": shortest_pts,
        "safe_pts": safe_pts,
        "gr0": gr0,
        "gr1": gr1,
        "gc0": gc0,
        "gc1": gc1,
        "r0": r0,
        "r1": r1,
        "c0": c0,
        "c1": c1,
        "ortho_win": ortho_win,
        "dem_disp": dem_disp,
        "slope_win": slope_win,
        "extent_km": [0, (c1 - c0) * scale_m / 1000.0, (r1 - r0) * scale_m / 1000.0, 0],
    }


def generate_all_figures(cfg: dict[str, Any]) -> list[str]:
    """Generate numbered chronological diagnostic figures into `outputs/figures/` from real ISRO OHRC data."""
    raw_dir = resolve_path(cfg, cfg["paths"]["raw_dir"])
    figs_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    figs_dir.mkdir(parents=True, exist_ok=True)

    with open(raw_dir / "ohrc_catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    with open(reports_dir / "solar_geometry_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    with open(processed_dir / "tiles_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(reports_dir / "baseline_test_metrics.json", "r", encoding="utf-8") as f:
        base_metrics = json.load(f)
    with open(reports_dir / "unet_test_metrics.json", "r", encoding="utf-8") as f:
        unet_metrics = json.load(f)
    with open(reports_dir / "training_history.json", "r", encoding="utf-8") as f:
        train_hist = json.load(f)
    with open(reports_dir / "routing_comparison_all_strips.json", "r", encoding="utf-8") as f:
        routing_all = json.load(f)
    with open(reports_dir / "onnx_benchmark.json", "r", encoding="utf-8") as f:
        onnx_bench = json.load(f)

    # Sort strips strictly chronologically by UTC acquisition timestamp
    strips = sorted(
        catalog["strips"],
        key=lambda s: (str(s["solar"].get("acquisition_utc", "")), s["strip_id"]),
    )
    primary_strip = max(
        strips,
        key=lambda s: float(routing_all["routes"][s["strip_id"]]["safe_path"]["metrics"]["path_length_m"])
        + (500.0 if s["solar"]["pixel_scale_m"] <= 0.25 else 0.0),
    )
    sid = primary_strip["strip_id"]
    solar = primary_strip["solar"]
    ds = int(cfg["planning"]["grid_downsample"])
    routing = routing_all["routes"][sid]
    routes_dir = processed_dir / "routes"

    win = _extract_strip_route_window(primary_strip, routing, routes_dir, ds)
    mm, h, w, scale_m = win["mm"], win["h"], win["w"], win["scale_m"]
    trav_cost = win["trav_cost"]
    shortest_pts, safe_pts = win["shortest_pts"], win["safe_pts"]
    gr0, gr1, gc0, gc1 = win["gr0"], win["gr1"], win["gc0"], win["gc1"]
    ortho_win, dem_disp, slope_win, extent_km = win["ortho_win"], win["dem_disp"], win["slope_win"], win["extent_km"]

    saved: list[str] = []

    # ------------------------------------------------------------------
    # Figure 01: Real ISRO CY2 OHRC + TMC-2 / SfS Elevation & Solar Audit
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), dpi=160)
    vmax_o = max(0.25, float(np.percentile(ortho_win, 99.5)))
    axes[0].imshow(ortho_win, cmap="gray", vmin=0.0, vmax=vmax_o, extent=extent_km)
    axes[0].set_title(
        f"A. ISRO CY2 OHRC ({scale_m:.2f} m/px)\n{sid}",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[0].set_xlabel("Cross-Track (km)")
    axes[0].set_ylabel("Along-Track (km)")
    sx, sy = solar["sun_vector_xy"]
    cx, cy = 0.22 * extent_km[1], 0.20 * extent_km[2]
    arrow_len = 0.16 * min(extent_km[1], extent_km[2])
    axes[0].annotate(
        "",
        xy=(cx + sx * arrow_len, cy + sy * arrow_len),
        xytext=(cx, cy),
        arrowprops=dict(arrowstyle="->", color="#FFD700", lw=2.5),
    )
    axes[0].text(
        cx,
        cy - 0.12 * extent_km[2],
        f"Sun (inc={solar['solar_incidence_deg']:.1f}°, az={solar.get('solar_azimuth_cw_from_north_deg', solar.get('azimuth_cw_north_deg', 0.0)):.0f}°)",
        color="#FFD700",
        fontsize=8.2,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.68),
    )

    dem_cmap = plt.cm.terrain.copy()
    dem_cmap.set_bad(color="#2c3e50")
    im1 = axes[1].imshow(dem_disp, cmap=dem_cmap, extent=extent_km)
    axes[1].set_title(
        "B. Co-Registered ISRO TMC-2 DEM\n(Dark Slate = PSR Stereo Void → SfS Fill)",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[1].set_xlabel("Cross-Track (km)")
    cbar1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cbar1.set_label("Elevation (m)", fontsize=8.5)

    im2 = axes[2].imshow(np.clip(slope_win, 0, 25), cmap="inferno", extent=extent_km)
    axes[2].contour(
        np.linspace(0, extent_km[1], slope_win.shape[1]),
        np.linspace(0, extent_km[2], slope_win.shape[0]),
        slope_win,
        levels=[float(cfg["planning"]["max_slope_deg"])],
        colors="#00FFFF",
        linewidths=0.7,
    )
    axes[2].set_title(
        f"C. Hybrid TMC-2 + SfS Slope (15° Limit Cyan)\n(>15° Impassable: {np.mean(slope_win > 15.0)*100:.1f}%)",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[2].set_xlabel("Cross-Track (km)")
    cbar2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    cbar2.set_label("Slope (deg)", fontsize=8.5)

    fig.suptitle(
        f"5_DRISHTI — 100% Indian Lunar Data Solar & Terrain Audit | {primary_strip['target_name']}",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = figs_dir / "01_lunar_site_solar_audit.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # ------------------------------------------------------------------
    # Figure 02: Full-Strip Leak-Free 4x4 Spatial Splits & Sample Tile Grid
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.3]})
    step_ov = max(16, h // 1200)
    full_thumb = normalize_ohrc_patch(np.asarray(mm[::step_ov, ::step_ov]))
    axes[0].imshow(full_thumb, cmap="gray", vmin=0.0, vmax=max(0.25, float(np.percentile(full_thumb, 99.5))), aspect="auto")

    strip_meta = next(s for s in manifest["strips"] if s["strip_id"] == sid)
    test_blocks = set(strip_meta["blocks_test"])
    val_blocks = set(strip_meta["blocks_val"])
    br, bc = manifest["block_grid"]
    th, tw = full_thumb.shape
    bh, bw = th / br, tw / bc
    split_colors = {"train": "#2ecc71", "val": "#f39c12", "test": "#e74c3c"}
    for r in range(br):
        for c in range(bc):
            bid = r * bc + c
            sp = "test" if bid in test_blocks else ("val" if bid in val_blocks else "train")
            rect = mpatches.Rectangle(
                (c * bw, r * bh), bw, bh,
                linewidth=1.5, edgecolor=split_colors[sp], facecolor=split_colors[sp], alpha=0.25
            )
            axes[0].add_patch(rect)
            axes[0].text(
                c * bw + bw * 0.5, r * bh + bh * 0.5,
                f"B{bid}\n{sp[0].upper()}",
                color="white", fontsize=7.5, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.65),
            )
    axes[0].set_title(
        f"A. Full {h*scale_m/1000:.1f}×{w*scale_m/1000:.1f} km OHRC Swath\n4×4 Leak-Free Macro-Blocks",
        fontsize=10.0, fontweight="bold",
    )
    axes[0].set_xlabel("Cross-Track")
    axes[0].set_ylabel("Along-Track")

    # Panel B: Montage of 4 real active 256x256 tiles across the 4 OHRC strips with reference masks
    sample_tiles = []
    for st in strips:
        st_tiles = [t for t in manifest["tiles"] if t["strip_id"] == st["strip_id"] and 0.15 <= (1.0 - t["class_fractions"]["deep_shadow"]) <= 0.92]
        if st_tiles:
            st_tiles.sort(key=lambda t: t["class_fractions"]["crater"] + 5.0 * t["class_fractions"]["boulder"], reverse=True)
            sample_tiles.append(st_tiles[0])
    while len(sample_tiles) < 4 and manifest["tiles"]:
        sample_tiles.append(manifest["tiles"][len(sample_tiles)])

    montage_rows = []
    for idx_m in range(0, 4, 2):
        row_imgs = []
        for j_m in range(2):
            d = np.load(sample_tiles[idx_m + j_m]["path"])
            row_imgs.append(_overlay_hazards(d["image"], d["mask"], thr=0.5))
        montage_rows.append(np.concatenate(row_imgs, axis=1))
    montage = np.concatenate(montage_rows, axis=0)
    axes[1].imshow(montage)
    # Stamp chronological UTC acquisition labels onto each montage quadrant
    tile_h, tile_w = montage.shape[0] // 2, montage.shape[1] // 2
    for q_idx in range(min(4, len(sample_tiles))):
        qr, qc = divmod(q_idx, 2)
        st_rec = sample_tiles[q_idx]
        utc_lbl = _short_utc(st_rec.get("solar", {}).get("acquisition_utc", ""), st_rec["strip_id"])
        axes[1].text(
            qc * tile_w + 10,
            qr * tile_h + 22,
            f"Orbit {q_idx + 1}: {utc_lbl}",
            color="#fffa65",
            fontsize=8.0,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.72),
        )
    axes[1].set_title(
        f"B. Chronological Multi-Orbit Hazard Samples (2021 → 2025)\n"
        f"(Train={manifest['tiles_per_split']['train']}, Val={manifest['tiles_per_split']['val']}, Test={manifest['tiles_per_split']['test']} tiles)",
        fontsize=10.0, fontweight="bold",
    )
    axes[1].set_axis_off()
    handles = [
        mpatches.Patch(color="#f56b1f", label=f"Crater ({manifest['class_pixel_fractions_global']['crater']*100:.1f}%)"),
        mpatches.Patch(color="#ffeb1a", label=f"Boulder ({manifest['class_pixel_fractions_global']['boulder']*100:.2f}%)"),
        mpatches.Patch(color="#0db8f2", label=f"Deep Shadow ({manifest['class_pixel_fractions_global']['deep_shadow']*100:.1f}%)"),
    ]
    axes[1].legend(handles=handles, loc="lower right", fontsize=8.5, framealpha=0.90)
    fig.tight_layout()
    p2 = figs_dir / "02_spatial_splits_and_hazards.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # ------------------------------------------------------------------
    # Figure 03: Qualitative Comparison on Held-Out Spatial Test Tiles (Chronological)
    # ------------------------------------------------------------------
    test_tiles = [t for t in manifest["tiles"] if t["split"] == "test"]
    ranked = sorted(
        test_tiles,
        key=lambda t: t["class_fractions"]["crater"] + 8.0 * t["class_fractions"]["boulder"] + 0.5 * (1.0 - t["class_fractions"]["deep_shadow"]),
        reverse=True,
    )[:3]
    ranked = sorted(ranked, key=lambda t: (str(t.get("solar", {}).get("acquisition_utc", "")), t["strip_id"]))
    unet = load_trained_unet(models_dir / "drishti_hazard_unet_best.pt", device="cpu")
    prob_thr_base = float(cfg["evaluation"]["prob_threshold"])
    prob_thr_unet = unet_metrics.get("prob_threshold", prob_thr_base)

    fig, axes = plt.subplots(len(ranked), 4, figsize=(14.5, 3.6 * len(ranked)), dpi=160)
    if len(ranked) == 1:
        axes = axes[None, :]
    col_titles = [
        "CY2 OHRC Input (0.24 m/px)",
        "Reference Truth (TMC-2/SfS+Optical)",
        "Solar-Geometry Baseline",
        "Compact Hazard U-Net (Optical)",
    ]
    for row_idx, rec in enumerate(ranked):
        d = np.load(rec["path"])
        img = d["image"]
        gt = d["mask"]
        baseline = SolarGeometryBaseline(cfg, rec["solar"])
        p_base = baseline.predict_tile(img)
        p_unet = predict_tile_unet(unet, img, rec["solar"])

        panels = [
            img,
            _overlay_hazards(img, gt, thr=0.5),
            _overlay_hazards(img, p_base, thr=prob_thr_base),
            _overlay_hazards(img, p_unet, thr=prob_thr_unet),
        ]
        for col_idx, panel in enumerate(panels):
            ax = axes[row_idx, col_idx]
            if col_idx == 0:
                ax.imshow(panel, cmap="gray", vmin=0.0, vmax=max(0.25, float(np.percentile(panel, 99.5))))
                utc_s = _short_utc(rec.get("solar", {}).get("acquisition_utc", ""), rec["strip_id"])
                ax.set_ylabel(f"{utc_s}\n(B{rec['block_id']})", fontsize=8.0, fontweight="bold")
            else:
                ax.imshow(panel)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=9.8, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Stage 1 Held-Out Spatial Test Tiles — Solar-Geometry Baseline vs. Compact Hazard U-Net", fontsize=11.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p3 = figs_dir / "03_baseline_vs_unet_qualitative.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # ------------------------------------------------------------------
    # Figure 04: Quantitative Stage 1 Metrics & Low-Sun Shadow FAR
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    classes = ["crater", "boulder", "deep_shadow", "macro"]
    x = np.arange(len(classes))
    w_bar = 0.34

    base_f1 = [base_metrics["per_class"][c]["f1"] if c != "macro" else base_metrics["macro"]["f1"] for c in classes]
    unet_f1 = [unet_metrics["per_class"][c]["f1"] if c != "macro" else unet_metrics["macro"]["f1"] for c in classes]
    b1 = axes[0].bar(x - w_bar / 2, base_f1, w_bar, label="Solar-Geometry Baseline", color="#95a5a6")
    b2 = axes[0].bar(x + w_bar / 2, unet_f1, w_bar, label="Compact Hazard U-Net", color="#2980b9")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Crater", "Boulder", "Deep Shadow", "Macro Avg"], fontsize=9)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("F1 Score (Held-Out Test)")
    axes[0].set_title("A. Per-Class & Macro F1 Score", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    far_labels = ["Crater FAR\n(Shadow Zone)", "Boulder FAR\n(Shadow Zone)", "Mean Obstacle\nShadow FAR"]
    base_far = [
        base_metrics["low_sun_shadow_false_alarm_rate"]["crater_far_in_shadow_zone"] * 100.0,
        base_metrics["low_sun_shadow_false_alarm_rate"]["boulder_far_in_shadow_zone"] * 100.0,
        base_metrics["low_sun_shadow_false_alarm_rate"]["mean_obstacle_far_in_shadow_zone"] * 100.0,
    ]
    unet_far = [
        unet_metrics["low_sun_shadow_false_alarm_rate"]["crater_far_in_shadow_zone"] * 100.0,
        unet_metrics["low_sun_shadow_false_alarm_rate"]["boulder_far_in_shadow_zone"] * 100.0,
        unet_metrics["low_sun_shadow_false_alarm_rate"]["mean_obstacle_far_in_shadow_zone"] * 100.0,
    ]
    xf = np.arange(len(far_labels))
    fb1 = axes[1].bar(xf - w_bar / 2, base_far, w_bar, label="Solar-Geometry Baseline", color="#e67e22")
    fb2 = axes[1].bar(xf + w_bar / 2, unet_far, w_bar, label="Compact Hazard U-Net", color="#27ae60")
    axes[1].set_xticks(xf)
    axes[1].set_xticklabels(far_labels, fontsize=8.5)
    axes[1].set_ylabel("False-Alarm Rate (%) — Lower is Better")
    axes[1].set_title("B. South Pole Grazing-Shadow False Alarms", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)
    for bars in (fb1, fb2):
        for bar in bars:
            v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)

    epochs = [e["epoch"] for e in train_hist["history"]]
    tr_l = [e["train_loss"] for e in train_hist["history"]]
    va_l = [e["val_loss"] for e in train_hist["history"]]
    axes[2].plot(epochs, tr_l, label="Train Loss (WBCE+Dice)", color="#2980b9", lw=2.0)
    axes[2].plot(epochs, va_l, label="Val Loss (Spatial Blocks)", color="#e74c3c", lw=2.0, ls="--")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Composite Loss")
    axes[2].set_title(
        f"C. U-Net Convergence ({train_hist['num_params']:,} params, ECE={unet_metrics['calibration']['macro_ece']:.3f})",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[2].legend(fontsize=8.5)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    p4 = figs_dir / "04_stage1_metrics_and_shadow_far.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    # ------------------------------------------------------------------
    # Figure 05: Stage 2 Physics-Aware Traversability Cost Map & A* Route
    # ------------------------------------------------------------------
    sm = routing["shortest_path"]["metrics"]
    sf = routing["safe_path"]["metrics"]
    cost_crop = trav_cost[gr0:gr1, gc0:gc1]
    disp_cost = np.where(np.isfinite(cost_crop), cost_crop, np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=160)
    cmap = plt.cm.magma.copy()
    cmap.set_bad(color="#00d2d3")
    im_c = axes[0].imshow(disp_cost, cmap=cmap, vmin=0.0, vmax=1.0)
    axes[0].plot(shortest_pts[:, 1] - gc0, shortest_pts[:, 0] - gr0, color="#ff4757", ls="--", lw=1.8, label="Shortest-Path A*")
    axes[0].plot(safe_pts[:, 1] - gc0, safe_pts[:, 0] - gr0, color="#2ed573", lw=2.2, label="Hazard-Aware Safe-Path A*")
    axes[0].scatter([routing["start_cell"][1] - gc0], [routing["start_cell"][0] - gr0], c="#ffffff", s=85, marker="^", edgecolor="black", zorder=5, label="24m Safe Landing Pad")
    axes[0].scatter([routing["goal_cell"][1] - gc0], [routing["goal_cell"][0] - gr0], c="#fffa65", s=110, marker="*", edgecolor="black", zorder=5, label="Science Waypoint")
    axes[0].set_title(
        f"A. Traversability Cost Map (Cyan = Slope > 15° Impassable)\nSLZ Safe 24m Grid = {routing['safe_landing_summary']['safe_landing_grid_fraction']*100:.1f}%",
        fontsize=10.2, fontweight="bold",
    )
    axes[0].legend(loc="lower right", fontsize=8.0, framealpha=0.90)
    axes[0].set_axis_off()
    cbar_c = fig.colorbar(im_c, ax=axes[0], fraction=0.046, pad=0.04)
    cbar_c.set_label("Traversability Risk Cost [0–1]", fontsize=8.5)

    axes[1].imshow(ortho_win, cmap="gray", vmin=0.0, vmax=vmax_o)
    scale_x = ortho_win.shape[1] / max(gc1 - gc0, 1)
    scale_y = ortho_win.shape[0] / max(gr1 - gr0, 1)
    axes[1].plot(
        (shortest_pts[:, 1] - gc0) * scale_x,
        (shortest_pts[:, 0] - gr0) * scale_y,
        color="#ff4757", ls="--", lw=1.8,
        label=f"Shortest ({sm['path_length_m']:.0f} m, HazExp={sm['cumulative_hazard_exposure_m']:.0f} m, MaxSlope={sm['max_slope_deg']:.1f}°, {sm['mechanical_energy_wh']:.2f} Wh)",
    )
    axes[1].plot(
        (safe_pts[:, 1] - gc0) * scale_x,
        (safe_pts[:, 0] - gr0) * scale_y,
        color="#00ffff", lw=2.2,
        label=f"Safe-Path ({sf['path_length_m']:.0f} m, HazExp={sf['cumulative_hazard_exposure_m']:.0f} m, MaxSlope={sf['max_slope_deg']:.1f}°, {sf['mechanical_energy_wh']:.2f} Wh)",
    )
    axes[1].scatter([(routing["start_cell"][1] - gc0) * scale_x], [(routing["start_cell"][0] - gr0) * scale_y], c="#2ed573", s=95, marker="^", edgecolor="black", zorder=5)
    axes[1].scatter([(routing["goal_cell"][1] - gc0) * scale_x], [(routing["goal_cell"][0] - gr0) * scale_y], c="#fffa65", s=115, marker="*", edgecolor="black", zorder=5)
    axes[1].set_title(
        f"B. CY5/LUPEX Rover Route Overlay on {scale_m:.2f} m/px CY2 OHRC\n"
        f"(Detour: {routing['comparison']['path_length_detour_pct']:+.1f}% | Hazard Exposure: {-routing['comparison']['hazard_exposure_reduction_pct']:+.1f}%)",
        fontsize=10.2, fontweight="bold",
    )
    axes[1].legend(loc="lower right", fontsize=7.6, framealpha=0.90)
    axes[1].set_axis_off()

    fig.tight_layout()
    p5 = figs_dir / "05_traversability_and_astar_route.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p5))

    # ------------------------------------------------------------------
    # Figure 06: ONNX Runtime FP32 & INT8 Latency, Footprint & Drift Guardrail
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)
    runtimes = ["PyTorch\nFP32", "ONNX RT\nFP32"]
    lat_ms = [onnx_bench["pytorch_fp32"]["latency"]["mean_ms"], onnx_bench["onnx_fp32"]["latency"]["mean_ms"]]
    sizes_kb = [onnx_bench["pytorch_fp32"]["model_size_kb"], onnx_bench["onnx_fp32"]["model_size_kb"]]
    f1_vals = [onnx_bench["pytorch_fp32"]["macro_f1"], onnx_bench["onnx_fp32"]["macro_f1"]]
    iou_vals = [onnx_bench["pytorch_fp32"]["macro_iou"], onnx_bench["onnx_fp32"]["macro_iou"]]
    colors = ["#3498db", "#2ecc71"]
    if "onnx_int8" in onnx_bench:
        runtimes.append("ONNX RT\nINT8")
        lat_ms.append(onnx_bench["onnx_int8"]["latency"]["mean_ms"])
        sizes_kb.append(onnx_bench["onnx_int8"]["model_size_kb"])
        f1_vals.append(onnx_bench["onnx_int8"]["macro_f1"])
        iou_vals.append(onnx_bench["onnx_int8"]["macro_iou"])
        colors.append("#9b59b6")

    xr = np.arange(len(runtimes))
    bars_l = axes[0].bar(xr, lat_ms, color=colors, width=0.52)
    axes[0].set_xticks(xr)
    axes[0].set_xticklabels(runtimes, fontsize=9)
    axes[0].set_ylabel("Mean CPU Latency (ms / 256×256 tile)")
    axes[0].set_title("A. Onboard CPU Inference Latency", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    for b in bars_l:
        v = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(lat_ms) * 0.02, f"{v:.1f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    bars_s = axes[1].bar(xr, sizes_kb, color=colors, width=0.52)
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels(runtimes, fontsize=9)
    axes[1].set_ylabel("Model Artifact Size (KB)")
    axes[1].set_title("B. Embedded Memory Footprint", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    for b in bars_s:
        v = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(sizes_kb) * 0.02, f"{v:.0f} KB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    w_m = 0.34
    bf1 = axes[2].bar(xr - w_m / 2, f1_vals, w_m, label="Macro F1", color="#2980b9")
    biou = axes[2].bar(xr + w_m / 2, iou_vals, w_m, label="Macro IoU", color="#16a085")
    axes[2].axhline(
        onnx_bench["pytorch_fp32"]["macro_f1"] - float(cfg["onnx"]["max_int8_f1_drop"]),
        color="#e74c3c", ls="--", lw=1.3, label=f"F1 Drift Floor (-{cfg['onnx']['max_int8_f1_drop']:.2f})",
    )
    axes[2].set_xticks(xr)
    axes[2].set_xticklabels(runtimes, fontsize=9)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("Held-Out Test Score")
    guard_str = "PASS" if onnx_bench.get("onnx_int8", {}).get("guardrail_passed", True) else "FAIL"
    axes[2].set_title(f"C. Quantization Accuracy Drift ({guard_str})", fontsize=10.5, fontweight="bold")
    axes[2].legend(fontsize=8, loc="lower right")
    axes[2].grid(axis="y", alpha=0.3)
    for bars in (bf1, biou):
        for b in bars:
            v = b.get_height()
            axes[2].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    p6 = figs_dir / "06_onnx_latency_and_drift.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p6))

    # ------------------------------------------------------------------
    # Figures 07..N: Chronological Per-Orbit OHRC Audit & A* Route Panels
    # ------------------------------------------------------------------
    fig_idx = 7
    audit_by_sid = {rec["strip_id"]: rec for rec in audit.get("strips", [])}
    for orbit_num, st in enumerate(strips, start=1):
        st_id = st["strip_id"]
        st_sol = st["solar"]
        st_route = routing_all["routes"].get(st_id)
        if st_route is None:
            continue
        w_st = _extract_strip_route_window(st, st_route, routes_dir, ds)
        o_win = w_st["ortho_win"]
        s_win = w_st["slope_win"]
        tc = w_st["trav_cost"]
        s_pts = w_st["shortest_pts"]
        f_pts = w_st["safe_pts"]
        s_gr0, s_gr1, s_gc0, s_gc1 = w_st["gr0"], w_st["gr1"], w_st["gc0"], w_st["gc1"]
        ext_st = w_st["extent_km"]
        sm_st = st_route["shortest_path"]["metrics"]
        sf_st = st_route["safe_path"]["metrics"]
        utc_lbl = _short_utc(st_sol.get("acquisition_utc", ""), st_id)
        utc_tag = _compact_utc_tag(st_id, orbit_num)
        vmax_st = max(0.25, float(np.percentile(o_win, 99.5)))

        fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), dpi=150)
        axes[0].imshow(o_win, cmap="gray", vmin=0.0, vmax=vmax_st, extent=ext_st)
        sx_o, sy_o = st_sol["sun_vector_xy"]
        cx_o, cy_o = 0.22 * ext_st[1], 0.20 * ext_st[2]
        alen_o = 0.16 * min(ext_st[1], ext_st[2])
        axes[0].annotate(
            "",
            xy=(cx_o + sx_o * alen_o, cy_o + sy_o * alen_o),
            xytext=(cx_o, cy_o),
            arrowprops=dict(arrowstyle="->", color="#FFD700", lw=2.3),
        )
        axes[0].text(
            cx_o,
            cy_o - 0.12 * ext_st[2],
            f"inc={st_sol['solar_incidence_deg']:.1f}°, az={st_sol.get('solar_azimuth_cw_from_north_deg', st_sol.get('azimuth_cw_north_deg', 0.0)):.0f}°",
            color="#FFD700",
            fontsize=8.0,
            fontweight="bold",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.68),
        )
        axes[0].set_title(f"A. CY2 OHRC ({w_st['scale_m']:.2f} m/px)\n{utc_lbl}", fontsize=10.0, fontweight="bold")
        axes[0].set_xlabel("Cross-Track (km)")
        axes[0].set_ylabel("Along-Track (km)")

        im_s = axes[1].imshow(np.clip(s_win, 0, 25), cmap="inferno", extent=ext_st)
        axes[1].contour(
            np.linspace(0, ext_st[1], s_win.shape[1]),
            np.linspace(0, ext_st[2], s_win.shape[0]),
            s_win,
            levels=[float(cfg["planning"]["max_slope_deg"])],
            colors="#00FFFF",
            linewidths=0.7,
        )
        axes[1].set_title(
            f"B. Hybrid TMC-2 + SfS Slope\n(>15° Impassable: {np.mean(s_win > 15.0)*100:.1f}%)",
            fontsize=10.0,
            fontweight="bold",
        )
        axes[1].set_xlabel("Cross-Track (km)")
        fig.colorbar(im_s, ax=axes[1], fraction=0.046, pad=0.04).set_label("Slope (deg)", fontsize=8.5)

        cost_w = tc[s_gr0:s_gr1, s_gc0:s_gc1]
        disp_w = np.where(np.isfinite(cost_w), cost_w, np.nan)
        axes[2].imshow(disp_w, cmap=cmap, vmin=0.0, vmax=1.0)
        axes[2].plot(s_pts[:, 1] - s_gc0, s_pts[:, 0] - s_gr0, color="#ff4757", ls="--", lw=1.7, label=f"Shortest ({sm_st['path_length_m']:.0f} m, Haz {sm_st['cumulative_hazard_exposure_m']:.0f} m)")
        axes[2].plot(f_pts[:, 1] - s_gc0, f_pts[:, 0] - s_gr0, color="#2ed573", lw=2.1, label=f"Safe A* ({sf_st['path_length_m']:.0f} m, Haz {sf_st['cumulative_hazard_exposure_m']:.0f} m)")
        axes[2].scatter([st_route["start_cell"][1] - s_gc0], [st_route["start_cell"][0] - s_gr0], c="#ffffff", s=75, marker="^", edgecolor="black", zorder=5)
        axes[2].scatter([st_route["goal_cell"][1] - s_gc0], [st_route["goal_cell"][0] - s_gr0], c="#fffa65", s=95, marker="*", edgecolor="black", zorder=5)
        axes[2].set_title(
            f"C. Traversability & Safe Route\n(Detour {st_route['comparison']['path_length_detour_pct']:+.1f}% | Haz {-st_route['comparison']['hazard_exposure_reduction_pct']:+.1f}%)",
            fontsize=10.0,
            fontweight="bold",
        )
        axes[2].legend(loc="lower right", fontsize=7.6, framealpha=0.90)
        axes[2].set_axis_off()

        fig.suptitle(
            f"Orbit {orbit_num:02d} ({utc_lbl}) — {st_id} | {st['target_tag']}",
            fontsize=11.0,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        p_orb = figs_dir / f"{fig_idx:02d}_orbit{orbit_num:02d}_{utc_tag}_audit_and_route.png"
        fig.savefig(p_orb, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p_orb))
        fig_idx += 1

    # ------------------------------------------------------------------
    # Final Chronological Figure: Multi-Orbit Temporal Comparison
    # ------------------------------------------------------------------
    x_orb = np.arange(len(strips))
    orb_labels = [f"Orbit {i+1}\n{_short_utc(s['solar'].get('acquisition_utc', ''), s['strip_id'])}" for i, s in enumerate(strips)]
    shadow_pct = [audit_by_sid[s["strip_id"]]["radiometry"]["deep_shadow_fraction"] * 100.0 for s in strips]
    steep_pct = [audit_by_sid[s["strip_id"]]["topography"]["impassable_slope_gt_limit_fraction"] * 100.0 for s in strips]
    slz_pct = [routing_all["routes"][s["strip_id"]]["safe_landing_summary"]["safe_landing_grid_fraction"] * 100.0 for s in strips]

    slope_red = [
        (1.0 - routing_all["routes"][s["strip_id"]]["safe_path"]["metrics"]["mean_slope_deg"] / max(routing_all["routes"][s["strip_id"]]["shortest_path"]["metrics"]["mean_slope_deg"], 1e-6)) * 100.0
        for s in strips
    ]
    energy_red = [
        (1.0 - routing_all["routes"][s["strip_id"]]["safe_path"]["metrics"]["mechanical_energy_wh"] / max(routing_all["routes"][s["strip_id"]]["shortest_path"]["metrics"]["mechanical_energy_wh"], 1e-6)) * 100.0
        for s in strips
    ]
    detour_pct = [routing_all["routes"][s["strip_id"]]["comparison"]["path_length_detour_pct"] for s in strips]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.0), dpi=160)
    w_o = 0.26
    axes[0].bar(x_orb - w_o, shadow_pct, w_o, label="Deep Shadow (%)", color="#0984e3")
    axes[0].bar(x_orb, steep_pct, w_o, label="Slope > 15° (%)", color="#d63031")
    axes[0].bar(x_orb + w_o, slz_pct, w_o, label="24m Safe Landing Grid (%)", color="#00b894")
    axes[0].set_xticks(x_orb)
    axes[0].set_xticklabels(orb_labels, fontsize=8.4)
    axes[0].set_ylabel("Swath Coverage (%)")
    axes[0].set_title("A. Chronological South Pole Environment (CY2 Orbits 1–4)", fontsize=10.3, fontweight="bold")
    axes[0].legend(fontsize=8.2)
    axes[0].grid(axis="y", alpha=0.3)

    w_r = 0.26
    b_slp = axes[1].bar(x_orb - w_r, slope_red, w_r, label="Mean Slope Reduction (%)", color="#27ae60")
    b_eng = axes[1].bar(x_orb, energy_red, w_r, label="Energy Saved (%)", color="#2980b9")
    b_det = axes[1].bar(x_orb + w_r, detour_pct, w_r, label="Path Length Detour (%)", color="#e67e22")
    axes[1].set_xticks(x_orb)
    axes[1].set_xticklabels(orb_labels, fontsize=8.4)
    axes[1].set_ylim(0, max(slope_red + energy_red + detour_pct) * 1.18)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("B. Failsafe Route Efficiency vs. Unconstrained Shortest Baseline", fontsize=10.3, fontweight="bold")
    axes[1].legend(fontsize=8.2)
    axes[1].grid(axis="y", alpha=0.3)
    for bars in (b_slp, b_eng, b_det):
        for bar in bars:
            v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8)

    fig.tight_layout()
    p_sum = figs_dir / f"{fig_idx:02d}_chronological_multi_orbit_summary.png"
    fig.savefig(p_sum, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p_sum))

    return saved
