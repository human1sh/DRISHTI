"""Lunar Photometry (Lommel-Seeliger) and Frankot-Chellappa Integrable Shape-from-Shading.

Real lunar regolith is strongly backscattering and obeys the Lommel-Seeliger photometric
law rather than an isotropic Lambertian law:
    R_LS(i, e) = cos(i) / (cos(i) + cos(e))

When a co-registered ISRO TMC-2 DEM is unavailable for a Chandrayaan-2 OHRC strip,
this module reconstructs an integrable relative elevation map z(x, y) and terrain slope
via Frankot-Chellappa Fourier-domain integration of linearized lunar shading gradients.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter


def lommel_seeliger_factor(incidence_deg: float, emission_deg: float = 0.0) -> float:
    """Compute the Lommel-Seeliger disk function cos(i) / (cos(i) + cos(e))."""
    mu0 = max(1e-4, math.cos(math.radians(min(89.5, max(0.0, incidence_deg)))))
    mu = max(1e-4, math.cos(math.radians(min(89.5, max(0.0, emission_deg)))))
    return float(mu0 / (mu0 + mu))


def normalize_lommel_seeliger(
    image: np.ndarray,
    incidence_deg: float,
    emission_deg: float = 0.0,
    ref_incidence_deg: float = 30.0,
    ref_emission_deg: float = 0.0,
) -> np.ndarray:
    """Photometrically normalize OHRC radiance to standard (i=30 deg, e=0 deg) geometry.

    Removes global brightness attenuation caused by extreme South Pole grazing incidence
    (e.g., 75-85 deg at Mons Mouton / Shackleton) so cross-orbit tiles share consistent
    albedo scale.
    """
    r_obs = lommel_seeliger_factor(incidence_deg, emission_deg)
    r_ref = lommel_seeliger_factor(ref_incidence_deg, ref_emission_deg)
    gain = r_ref / max(r_obs, 1e-4)
    # Soft cap gain to avoid amplifying sensor noise under extreme >86 deg grazing angles
    gain = min(gain, 4.0)
    return np.clip(image.astype(np.float32) * gain, 0.0, 1.0)


def frankot_chellappa_integrate(
    p_grad: np.ndarray,
    q_grad: np.ndarray,
    pixel_scale_m: float = 0.25,
    eps: float = 1e-8,
) -> np.ndarray:
    """Integrate surface gradients (p = dz/dx, q = dz/dy) into height z(x, y) via FFT.

    Enforces the integrability constraint (dp/dy == dq/dx) by projecting the gradient field
    onto the nearest curl-free surface in the 2D Fourier domain (Frankot & Chellappa, 1988):
        Z(wx, wy) = (-j * wx * P(wx, wy) - j * wy * Q(wx, wy)) / (wx^2 + wy^2 + eps)

    Args:
        p_grad: `(H, W)` dimensionless slope dz/dx (meters elevation per meter horizontal).
        q_grad: `(H, W)` dimensionless slope dz/dy.
        pixel_scale_m: Ground sampling distance in meters/pixel.
        eps: Regularization constant for DC / near-zero frequencies.

    Returns:
        Relative elevation map `z` in meters (zero-mean), shape `(H, W)` float32.
    """
    h, w = p_grad.shape
    # Mirror-pad by 16 px to eliminate periodic wrap-around boundary ringing in FFT
    pad = min(16, h // 4, w // 4)
    if pad > 0:
        p_pad = np.pad(p_grad.astype(np.float64), ((pad, pad), (pad, pad)), mode="reflect")
        q_pad = np.pad(q_grad.astype(np.float64), ((pad, pad), (pad, pad)), mode="reflect")
    else:
        p_pad = p_grad.astype(np.float64)
        q_pad = q_grad.astype(np.float64)

    hp, wp = p_pad.shape
    wx = 2.0 * np.pi * np.fft.fftfreq(wp, d=pixel_scale_m)
    wy = 2.0 * np.pi * np.fft.fftfreq(hp, d=pixel_scale_m)
    WX, WY = np.meshgrid(wx, wy)

    P_fft = np.fft.fft2(p_pad)
    Q_fft = np.fft.fft2(q_pad)

    denom = WX**2 + WY**2 + eps
    Z_fft = (-1j * WX * P_fft - 1j * WY * Q_fft) / denom
    Z_fft[0, 0] = 0.0  # Zero DC offset (relative elevation)

    z_pad = np.real(np.fft.ifft2(Z_fft))
    z = z_pad[pad : pad + h, pad : pad + w] if pad > 0 else z_pad
    z = z - float(np.mean(z))
    return z.astype(np.float32)


def reconstruct_sfs_dem_and_slope(
    ortho: np.ndarray,
    solar: dict[str, Any],
    smooth_sigma: float = 1.5,
    max_slope_deg: float = 35.0,
    sunlit_shadow_dn: float = 0.055,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct relative DEM (m) and terrain slope (deg) from a single OHRC strip.

    Linearizes the Lommel-Seeliger reflectance perturbation around flat sunlit regolith:
      delta_I / I_0 ~ (1 / (1 + cos(i)/cos(e))) * tan(i) * (p * sx + q * sy)
    recovers the gradient field along the sun direction, and enforces surface integrability
    using Frankot-Chellappa FFT integration.

    Estimates reference flat-regolith reflectance `I_0` from sunlit pixels (`smooth >
    sunlit_shadow_dn`) rather than all pixels, avoiding 7-10x normalization bias on high-shadow
    South Pole strips (58%-81% deep shadow). Falls back to `valid` if no sunlit pixels exist.
    """
    img = ortho.astype(np.float32)
    valid = img > 0.0
    if not valid.any():
        zeros = np.zeros_like(img, dtype=np.float32)
        return zeros, zeros

    smooth = gaussian_filter(img, sigma=smooth_sigma) if smooth_sigma > 0 else img
    sunlit = valid & (smooth > sunlit_shadow_dn)
    i0 = float(np.median(smooth[sunlit])) if sunlit.any() else float(np.median(smooth[valid]))
    rel = np.where(valid, (smooth - i0) / max(i0, 0.05), 0.0)

    inc_deg = float(solar.get("solar_incidence_deg", 75.0))
    em_deg = float(solar.get("emission_angle_deg") or 0.0)
    mu0 = max(1e-3, math.cos(math.radians(min(88.0, inc_deg))))
    mu = max(1e-3, math.cos(math.radians(min(88.0, em_deg))))
    # Sensitivity of Lommel-Seeliger reflectance to sunward surface tilt
    ls_sens = (mu / (mu0 + mu)) * math.tan(math.radians(min(85.0, inc_deg)))
    # Surface slope projection along sun vector: n_horiz . u_sun = -(p * sx + q * sy)
    sun_tilt = np.clip(rel / max(ls_sens, 0.35), -math.tan(math.radians(max_slope_deg)), math.tan(math.radians(max_slope_deg)))

    sx, sy = solar["sun_vector_xy"]
    # Estimate p = dz/dx and q = dz/dy pointing down-slope opposite sunward bright tilt
    p_est = (-sun_tilt * sx).astype(np.float32)
    q_est = (-sun_tilt * sy).astype(np.float32)

    scale_m = float(solar.get("pixel_scale_m", 0.25))
    z_dem = frankot_chellappa_integrate(p_est, q_est, pixel_scale_m=scale_m)

    gy, gx = np.gradient(z_dem, scale_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope_deg = np.clip(slope_deg, 0.0, max_slope_deg).astype(np.float32)
    return z_dem, slope_deg
