#!/usr/bin/env python
"""
Enhanced TIRF Colocalization Pipeline
======================================

A comprehensive pipeline for analyzing colocalization in TIRF microscopy data
with bead-based channel registration, probabilistic models, and distance metrics.

Key Features:
    - Robust spot detection with adaptive thresholding
    - Affine transformation with RANSAC outlier rejection
    - Dual probability models (bead-based and bio-adaptive)
    - Distance-based colocalization metrics with empirical null
    - Enhanced visualization and comprehensive reporting
    - Progress tracking and detailed logging

Dependencies:
    numpy>=1.20.0
    tifffile>=2021.0.0
    matplotlib>=3.3.0
    scipy>=1.6.0
    scikit-image>=0.18.0

Usage Example:
    python coloc_pipeline.py \
        --beadA beads_channelA.tif \
        --beadB beads_channelB.tif \
        --bioA  sample_channelA.tif \
        --bioB  sample_channelB.tif \
        --bio_projection mean \
        --max_bio_dist 7 \
        --prior 0.1 \
        --n_null_shifts 100 \
        --radii 1 2 3 5 \
        --output_dir results \
        --verbose

Outputs:
    - coloc_results.json: Complete analysis results
    - coloc_summary.png: Visual summary of analysis
    - coloc_fractions.png: Distance-based colocalization plots
    - coloc_detailed.png: Additional diagnostic plots
    - coloc_report.txt: Human-readable summary report

Version: 2.0
"""

import json
import math
import textwrap
import argparse
import warnings
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Any
from datetime import datetime

import numpy as np
import tifffile as tiff
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit
from scipy import stats
from skimage.feature import peak_local_max

warnings.filterwarnings('ignore', category=RuntimeWarning)

# ========================= Configuration Constants ========================= #

DEFAULT_CONFIG = {
    'detection': {
        'min_distance': 3,
        'threshold_factor': 3.0,
        'gaussian_sigma': 1.0,
        'window_size': 9,
    },
    'registration': {
        'max_bead_distance': 5.0,
        'ransac_iterations': 1000,
        'ransac_threshold': 2.0,
    },
    'colocalization': {
        'max_pair_distance': 7.0,
        'prior_coloc': 0.1,
        'sigma_bio_min': 0.8,
        'sigma_bio_max': 3.5,
        'tail_fraction': 0.2,
    },
    'null_model': {
        'n_shifts': 100,
        'max_shift': 30,
    }
}


# =========================== Utility Functions ============================ #

def log_message(msg: str, verbose: bool = True):
    """Print timestamped log message if verbose is enabled."""
    if verbose:
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] {msg}")


def validate_image(img: np.ndarray, name: str) -> None:
    """Validate image array and raise informative errors."""
    if img.size == 0:
        raise ValueError(f"Image '{name}' is empty")
    if not np.isfinite(img).all():
        raise ValueError(f"Image '{name}' contains NaN or Inf values")
    if np.ptp(img) == 0:
        warnings.warn(f"Image '{name}' has no intensity variation")


def gaussian2d(coords: Tuple[np.ndarray, np.ndarray], 
               amp: float, x0: float, y0: float, 
               sigma: float, offset: float) -> np.ndarray:
    """
    Isotropic 2D Gaussian function.
    
    Args:
        coords: Tuple of (Y, X) meshgrid arrays
        amp: Amplitude (peak height above offset)
        x0, y0: Center position
        sigma: Width (standard deviation)
        offset: Background level
        
    Returns:
        Flattened array of Gaussian values
    """
    y, x = coords
    g = offset + amp * np.exp(-(((x - x0) ** 2 + (y - y0) ** 2) / 
                                (2 * sigma ** 2)))
    return g.ravel()


def load_and_project(path: str, 
                     method: str = "max",
                     verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load TIFF stack and project to 2D.
    
    Args:
        path: Path to TIFF file
        method: Projection method ('max' or 'mean')
        verbose: Enable progress messages
        
    Returns:
        Tuple of (original_stack, projected_2d_image)
    """
    log_message(f"Loading {Path(path).name}...", verbose)
    
    try:
        stack = tiff.imread(path)
    except Exception as e:
        raise IOError(f"Failed to load {path}: {e}")
    
    if stack.ndim == 2:
        proj = stack.astype(np.float32)
    elif stack.ndim == 3:
        if method == "max":
            proj = stack.max(axis=0).astype(np.float32)
        elif method == "mean":
            proj = stack.mean(axis=0).astype(np.float32)
        else:
            raise ValueError(f"Unknown projection method: {method}")
    else:
        raise ValueError(f"Expected 2D or 3D image, got shape {stack.shape}")
    
    validate_image(proj, path)
    log_message(f"  Shape: {stack.shape} → {proj.shape}, "
                f"Projection: {method}, Range: [{proj.min():.1f}, {proj.max():.1f}]",
                verbose)
    
    return stack, proj


def detect_spots(image: np.ndarray,
                 min_distance: int = 3,
                 threshold_factor: float = 3.0,
                 gaussian_sigma: float = 1.0,
                 verbose: bool = True) -> np.ndarray:
    """
    Detect spots using Gaussian filtering and adaptive thresholding.
    
    Args:
        image: 2D image array
        min_distance: Minimum distance between peaks (pixels)
        threshold_factor: Threshold = mean + threshold_factor * std
        gaussian_sigma: Sigma for pre-smoothing
        verbose: Enable progress messages
        
    Returns:
        Array of (row, col) coordinates
    """
    smoothed = gaussian_filter(image, sigma=gaussian_sigma)
    mean = smoothed.mean()
    std = smoothed.std()
    threshold = mean + threshold_factor * std
    
    coords = peak_local_max(
        smoothed,
        min_distance=min_distance,
        threshold_abs=threshold,
    )
    
    log_message(f"  Detected {len(coords)} spots "
                f"(threshold={threshold:.1f}, σ={gaussian_sigma})", verbose)
    
    return coords


def fit_gaussians(image: np.ndarray,
                  coords: np.ndarray,
                  window_size: int = 9,
                  verbose: bool = True) -> List[Dict[str, float]]:
    """
    Fit 2D Gaussians around detected spots for subpixel localization.
    
    Args:
        image: 2D image array
        coords: Array of (row, col) integer coordinates
        window_size: Size of fitting window (pixels)
        verbose: Enable progress messages
        
    Returns:
        List of fit dictionaries with keys: row, col, amp, sigma, offset, quality
    """
    half = window_size // 2
    h, w = image.shape
    fits = []
    failed = 0

    for idx, (r, c) in enumerate(coords):
        r0, r1 = max(0, r - half), min(h, r + half + 1)
        c0, c1 = max(0, c - half), min(w, c + half + 1)
        patch = image[r0:r1, c0:c1]
        
        if patch.size < 9:
            failed += 1
            continue

        Y, X = np.mgrid[r0:r1, c0:c1]
        offset0 = float(np.median(patch))
        amp0 = float(patch.max() - offset0)

        if amp0 <= 0:
            failed += 1
            continue

        p0 = [amp0, float(c), float(r), 1.5, offset0]
        
        try:
            popt, pcov = curve_fit(
                gaussian2d,
                (Y, X),
                patch.ravel(),
                p0=p0,
                maxfev=2000,
            )
            amp, x0, y0, sigma, offset = popt
            
            # Quality checks
            if not (0 < sigma < 5) or amp < 0:
                failed += 1
                continue
            
            # Estimate fit quality from covariance
            try:
                perr = np.sqrt(np.diag(pcov))
                quality = 1.0 / (1.0 + perr[1:3].mean())  # based on position errors
            except:
                quality = 0.5
            
            fits.append({
                "row": y0,
                "col": x0,
                "amp": amp,
                "sigma": sigma,
                "offset": offset,
                "quality": quality,
            })
        except Exception:
            failed += 1
            continue

    log_message(f"  Gaussian fitting: {len(fits)} successful, {failed} failed", verbose)
    return fits


def match_spots_ransac(coords_A: np.ndarray,
                       coords_B: np.ndarray,
                       max_dist: float = 5.0,
                       ransac_iterations: int = 1000,
                       ransac_threshold: float = 2.0,
                       verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """
    Match spots with RANSAC outlier rejection for robust registration.
    
    Args:
        coords_A, coords_B: Arrays of (row, col) coordinates
        max_dist: Maximum matching distance (pixels)
        ransac_iterations: Number of RANSAC iterations
        ransac_threshold: Inlier threshold (pixels)
        verbose: Enable progress messages
        
    Returns:
        Tuple of (A_indices, B_indices, distances, inlier_mask)
    """
    if len(coords_A) == 0 or len(coords_B) == 0:
        return np.array([], int), np.array([], int), np.array([]), []

    # Initial nearest-neighbor matching
    tree = cKDTree(coords_B)
    dists, idx = tree.query(coords_A, k=1)
    mask = dists <= max_dist
    A_idx = np.arange(len(coords_A))[mask]
    B_idx = idx[mask]
    d_valid = dists[mask]

    if len(A_idx) == 0:
        return A_idx, B_idx, d_valid, []

    # Enforce 1-1 correspondence
    unique = {}
    for iA, iB, dist in zip(A_idx, B_idx, d_valid):
        if iB not in unique or dist < unique[iB][1]:
            unique[iB] = (iA, dist)

    A_matched = []
    B_matched = []
    d_matched = []
    for iB, (iA, dist) in unique.items():
        A_matched.append(iA)
        B_matched.append(iB)
        d_matched.append(dist)

    A_matched = np.array(A_matched)
    B_matched = np.array(B_matched)
    d_matched = np.array(d_matched)

    # RANSAC for outlier removal if enough points
    if len(A_matched) < 3:
        log_message(f"  Warning: Only {len(A_matched)} matches, skipping RANSAC", verbose)
        return A_matched, B_matched, d_matched, list(range(len(A_matched)))

    best_inliers = []
    best_score = 0
    
    pts_A = coords_A[A_matched]
    pts_B = coords_B[B_matched]
    
    for _ in range(ransac_iterations):
        # Sample 3 points
        sample_idx = np.random.choice(len(pts_A), size=3, replace=False)
        
        try:
            M = fit_affine_transform(pts_B[sample_idx], pts_A[sample_idx])
            transformed = apply_affine(pts_B, M)
            residuals = np.linalg.norm(transformed - pts_A, axis=1)
            inliers = np.where(residuals < ransac_threshold)[0]
            
            if len(inliers) > best_score:
                best_score = len(inliers)
                best_inliers = inliers.tolist()
        except:
            continue

    if len(best_inliers) < 3:
        log_message(f"  Warning: RANSAC found only {len(best_inliers)} inliers", verbose)
        best_inliers = list(range(len(A_matched)))
    
    log_message(f"  RANSAC: {len(best_inliers)}/{len(A_matched)} inliers "
                f"({100*len(best_inliers)/len(A_matched):.1f}%)", verbose)

    return A_matched, B_matched, d_matched, best_inliers


def fit_affine_transform(src_pts: np.ndarray, 
                         dst_pts: np.ndarray) -> np.ndarray:
    """
    Fit 2D affine transformation from source to destination points.
    
    Args:
        src_pts: Nx2 array of (row, col) source coordinates
        dst_pts: Nx2 array of (row, col) destination coordinates
        
    Returns:
        2x3 affine transformation matrix M
    """
    assert src_pts.shape == dst_pts.shape
    N = src_pts.shape[0]
    
    if N < 3:
        raise ValueError(f"Need at least 3 points for affine fit, got {N}")
    
    A = np.zeros((2 * N, 6))
    b = np.zeros((2 * N, 1))

    for i in range(N):
        r, c = src_pts[i]
        rp, cp = dst_pts[i]

        A[2 * i, :] = [r, c, 1, 0, 0, 0]
        b[2 * i, 0] = rp

        A[2 * i + 1, :] = [0, 0, 0, r, c, 1]
        b[2 * i + 1, 0] = cp

    x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    a11, a12, t1, a21, a22, t2 = x.flatten()
    
    return np.array([[a11, a12, t1],
                     [a21, a22, t2]])


def apply_affine(coords: np.ndarray, M: np.ndarray) -> np.ndarray:
    """
    Apply affine transformation to coordinates.
    
    Args:
        coords: Nx2 array of (row, col) coordinates
        M: 2x3 affine transformation matrix
        
    Returns:
        Nx2 array of transformed coordinates
    """
    if len(coords) == 0:
        return coords.copy()
    
    ones = np.ones((coords.shape[0], 1))
    homogeneous = np.hstack([coords, ones])
    return homogeneous @ M.T


def estimate_rayleigh_sigma(dists: np.ndarray) -> float:
    """
    Estimate Rayleigh distribution sigma from distance samples.
    
    For 2D displacement errors with σ_x = σ_y = σ,
    the resulting distance follows Rayleigh(σ).
    E[d²] = 2σ² ⟹ σ = sqrt(E[d²]/2)
    
    Args:
        dists: Array of distances
        
    Returns:
        Estimated sigma parameter
    """
    d = np.asarray(dists)
    d = d[d > 0]
    
    if len(d) == 0:
        return float('nan')
    
    return float(np.sqrt((d ** 2).mean() / 2.0))


def random_density(num_points: int, img_shape: Tuple[int, int]) -> float:
    """
    Calculate spatial density for Poisson random model.
    
    Args:
        num_points: Number of points
        img_shape: (height, width) of image
        
    Returns:
        Density (points per square pixel)
    """
    h, w = img_shape
    area = float(h * w)
    return num_points / area if area > 0 else 0.0


def p_pos_rayleigh(d: np.ndarray, sigma: float) -> np.ndarray:
    """
    Rayleigh probability density for true colocalization model.
    
    Args:
        d: Distances
        sigma: Rayleigh parameter
        
    Returns:
        Probability densities
    """
    d = np.asarray(d)
    
    if sigma <= 0 or np.isnan(sigma):
        return np.zeros_like(d)
    
    return (d / sigma ** 2) * np.exp(-d ** 2 / (2 * sigma ** 2))


def p_rand_poisson(d: np.ndarray, rho: float) -> np.ndarray:
    """
    Nearest-neighbor distance PDF for 2D Poisson process.
    
    Args:
        d: Distances
        rho: Spatial density (points per square pixel)
        
    Returns:
        Probability densities
    """
    d = np.asarray(d)
    
    if rho <= 0:
        return np.zeros_like(d)
    
    return 2 * math.pi * rho * d * np.exp(-math.pi * rho * d ** 2)


def posterior_prob_coloc(d: np.ndarray,
                         sigma_pos: float,
                         rho_rand: float,
                         prior: float = 0.1) -> np.ndarray:
    """
    Bayesian posterior probability of true colocalization.
    
    P(coloc|d) = P(d|coloc)·P(coloc) / [P(d|coloc)·P(coloc) + P(d|rand)·P(rand)]
    
    Args:
        d: Observed distances
        sigma_pos: Rayleigh sigma for true colocalizations
        rho_rand: Spatial density for random model
        prior: Prior probability of colocalization
        
    Returns:
        Posterior probabilities
    """
    d = np.asarray(d)
    p_pos = p_pos_rayleigh(d, sigma_pos)
    p_rand = p_rand_poisson(d, rho_rand)

    # Numerical stability
    p_pos = np.clip(p_pos, 1e-12, None)
    p_rand = np.clip(p_rand, 1e-12, None)

    likelihood_ratio = p_pos / p_rand
    numerator = likelihood_ratio * prior
    denominator = numerator + (1.0 - prior)
    
    return numerator / denominator


def fraction_within_radius(rc1: np.ndarray,
                           rc2: np.ndarray,
                           radii: np.ndarray) -> Dict[float, float]:
    """
    Calculate fraction of points in rc1 with nearest neighbor in rc2 within radius.
    
    Args:
        rc1: Nx2 query points
        rc2: Mx2 reference points
        radii: Array of radii to test
        
    Returns:
        Dictionary mapping radius to fraction
    """
    radii = np.asarray(radii, float)
    
    if len(rc1) == 0 or len(rc2) == 0:
        return {float(r): 0.0 for r in radii}

    tree = cKDTree(rc2)
    d, _ = tree.query(rc1, k=1)
    
    out = {}
    for r in radii:
        out[float(r)] = float((d <= r).mean())
    
    return out


def null_fraction_within_radius(rc1: np.ndarray,
                                rc2: np.ndarray,
                                img_shape: Tuple[int, int],
                                radii: np.ndarray,
                                n_shifts: int = 100,
                                max_shift: int = 30,
                                verbose: bool = True) -> Dict[float, float]:
    """
    Empirical null distribution via random spatial shifts.
    
    Args:
        rc1: Nx2 query points
        rc2: Mx2 reference points to be shifted
        img_shape: (height, width) of image
        radii: Array of radii to test
        n_shifts: Number of random shifts
        max_shift: Maximum shift distance (pixels)
        verbose: Enable progress messages
        
    Returns:
        Dictionary mapping radius to mean fraction across shifts
    """
    radii = np.asarray(radii, float)
    h, w = img_shape
    
    if len(rc1) == 0 or len(rc2) == 0 or h <= 0 or w <= 0:
        return {float(r): 0.0 for r in radii}

    all_dists = []

    for i in range(n_shifts):
        dy = np.random.randint(-max_shift, max_shift + 1)
        dx = np.random.randint(-max_shift, max_shift + 1)
        shifted = rc2.copy()
        shifted[:, 0] += dy
        shifted[:, 1] += dx

        # Keep only in-bounds points
        mask = (
            (shifted[:, 0] >= 0) &
            (shifted[:, 0] < h) &
            (shifted[:, 1] >= 0) &
            (shifted[:, 1] < w)
        )
        shifted = shifted[mask]
        
        if len(shifted) == 0:
            continue

        tree = cKDTree(shifted)
        d, _ = tree.query(rc1, k=1)
        all_dists.append(d)

    if not all_dists:
        log_message("  Warning: No valid shifts generated for null model", verbose)
        return {float(r): 0.0 for r in radii}

    all_dists = np.concatenate(all_dists)
    
    out = {}
    for r in radii:
        out[float(r)] = float((all_dists <= r).mean())
    
    return out


def calculate_statistics(values: np.ndarray) -> Dict[str, float]:
    """Calculate comprehensive statistics for array."""
    if len(values) == 0:
        return {
            'mean': float('nan'),
            'median': float('nan'),
            'std': float('nan'),
            'min': float('nan'),
            'max': float('nan'),
            'q25': float('nan'),
            'q75': float('nan'),
        }
    
    return {
        'mean': float(np.mean(values)),
        'median': float(np.median(values)),
        'std': float(np.std(values)),
        'min': float(np.min(values)),
        'max': float(np.max(values)),
        'q25': float(np.percentile(values, 25)),
        'q75': float(np.percentile(values, 75)),
    }


# =========================== Main Pipeline ============================ #

def run_pipeline(
    path_bead_A: str,
    path_bead_B: str,
    path_bio_A: str,
    path_bio_B: str,
    bead_projection: str = "max",
    bio_projection: str = "mean",
    prior_coloc: float = 0.1,
    max_match_dist_beads: float = 5.0,
    max_pair_dist_bio: float = 7.0,
    bio_sigma_override: Optional[float] = None,
    radii: Tuple[float, ...] = (1.0, 2.0, 3.0, 5.0),
    n_null_shifts: int = 100,
    output_dir: str = ".",
    verbose: bool = True,
) -> Tuple[Dict[str, Any], str, str, str, str]:
    """
    Execute complete colocalization analysis pipeline.
    
    Args:
        path_bead_A, path_bead_B: Paths to bead calibration TIFF files
        path_bio_A, path_bio_B: Paths to biological data TIFF files
        bead_projection: Projection method for beads ('max' or 'mean')
        bio_projection: Projection method for biology ('max' or 'mean')
        prior_coloc: Prior probability of colocalization
        max_match_dist_beads: Maximum distance for bead matching (pixels)
        max_pair_dist_bio: Maximum distance for bio pair candidates (pixels)
        bio_sigma_override: Manual override for bio sigma (optional)
        radii: Distance radii for fraction analysis
        n_null_shifts: Number of shifts for empirical null
        output_dir: Directory for output files
        verbose: Enable detailed progress logging
        
    Returns:
        Tuple of (results_dict, json_path, summary_png, fractions_png, detailed_png)
    """
    radii = np.asarray(radii, float)
    results = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'version': '2.0',
            'input_files': {
                'bead_A': path_bead_A,
                'bead_B': path_bead_B,
                'bio_A': path_bio_A,
                'bio_B': path_bio_B,
            },
            'parameters': {
                'bead_projection': bead_projection,
                'bio_projection': bio_projection,
                'prior_coloc': prior_coloc,
                'max_match_dist_beads': max_match_dist_beads,
                'max_pair_dist_bio': max_pair_dist_bio,
                'bio_sigma_override': bio_sigma_override,
                'radii': radii.tolist(),
                'n_null_shifts': n_null_shifts,
            }
        }
    }

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # ==================== BEAD CALIBRATION ==================== #
    log_message("=" * 60, verbose)
    log_message("STEP 1: BEAD CALIBRATION & CHANNEL REGISTRATION", verbose)
    log_message("=" * 60, verbose)

    _, img_bA = load_and_project(path_bead_A, bead_projection, verbose)
    _, img_bB = load_and_project(path_bead_B, bead_projection, verbose)

    # Normalize for display
    img_bA_disp = (img_bA - img_bA.min()) / (np.ptp(img_bA) + 1e-6)
    img_bB_disp = (img_bB - img_bB.min()) / (np.ptp(img_bB) + 1e-6)

    # Detect bead spots
    log_message("\nDetecting bead spots...", verbose)
    coords_bA = detect_spots(img_bA, verbose=verbose)
    coords_bB = detect_spots(img_bB, verbose=verbose)

    # Fit Gaussians for subpixel localization
    log_message("\nFitting Gaussians to bead spots...", verbose)
    fits_bA = fit_gaussians(img_bA, coords_bA, verbose=verbose)
    fits_bB = fit_gaussians(img_bB, coords_bB, verbose=verbose)
    
    rc_bA = np.array([[f["row"], f["col"]] for f in fits_bA])
    rc_bB = np.array([[f["row"], f["col"]] for f in fits_bB])

    results["beads"] = {
        "num_spots_A": len(rc_bA),
        "num_spots_B": len(rc_bB),
    }

    # Match beads with RANSAC
    log_message("\nMatching bead spots with RANSAC...", verbose)
    idxA_bead, idxB_bead, dists_bead, inliers = match_spots_ransac(
        rc_bA, rc_bB,
        max_dist=max_match_dist_beads,
        ransac_iterations=DEFAULT_CONFIG['registration']['ransac_iterations'],
        ransac_threshold=DEFAULT_CONFIG['registration']['ransac_threshold'],
        verbose=verbose
    )

    if len(inliers) < 3:
        raise RuntimeError(
            f"Insufficient bead matches ({len(inliers)}) for affine transform. "
            "Try adjusting detection or matching parameters."
        )

    # Use only inliers for transform
    matched_bA = rc_bA[idxA_bead[inliers]]
    matched_bB = rc_bB[idxB_bead[inliers]]

    results["beads"]["num_matched_pairs"] = len(matched_bA)
    results["beads"]["inlier_fraction"] = len(inliers) / len(idxA_bead) if len(idxA_bead) > 0 else 0

    # Fit affine transform
    log_message("\nFitting affine transformation...", verbose)
    M = fit_affine_transform(matched_bB, matched_bA)
    results["beads"]["affine_matrix"] = M.tolist()

    # Calculate registration accuracy
    mapped_bB_beads = apply_affine(matched_bB, M)
    residuals = np.linalg.norm(mapped_bB_beads - matched_bA, axis=1)
    sigma_beads = estimate_rayleigh_sigma(residuals)

    residual_stats = calculate_statistics(residuals)
    results["beads"]["residuals"] = residual_stats
    results["beads"]["sigma_rayleigh"] = float(sigma_beads)

    log_message(f"\nRegistration accuracy:", verbose)
    log_message(f"  Mean residual: {residual_stats['mean']:.3f} px", verbose)
    log_message(f"  Median residual: {residual_stats['median']:.3f} px", verbose)
    log_message(f"  Rayleigh σ: {sigma_beads:.3f} px", verbose)

    # ==================== BIOLOGICAL DATA ==================== #
    log_message("\n" + "=" * 60, verbose)
    log_message("STEP 2: BIOLOGICAL DATA ANALYSIS", verbose)
    log_message("=" * 60, verbose)

    _, img_A = load_and_project(path_bio_A, bio_projection, verbose)
    _, img_B = load_and_project(path_bio_B, bio_projection, verbose)
    
    img_A_disp = (img_A - img_A.min()) / (np.ptp(img_A) + 1e-6)
    img_B_disp = (img_B - img_B.min()) / (np.ptp(img_B) + 1e-6)
    h, w = img_A.shape

    # Detect biological spots
    log_message("\nDetecting biological spots...", verbose)
    coords_A = detect_spots(img_A, verbose=verbose)
    coords_B = detect_spots(img_B, verbose=verbose)

    # Fit Gaussians
    log_message("\nFitting Gaussians to biological spots...", verbose)
    fits_A = fit_gaussians(img_A, coords_A, verbose=verbose)
    fits_B = fit_gaussians(img_B, coords_B, verbose=verbose)
    
    rc_A = np.array([[f["row"], f["col"]] for f in fits_A])
    rc_B = np.array([[f["row"], f["col"]] for f in fits_B])

    results["biology"] = {
        "num_spots_A": len(rc_A),
        "num_spots_B": len(rc_B),
    }

    # Apply affine transformation to B channel
    log_message("\nApplying affine transformation to channel B...", verbose)
    rc_B_mapped = apply_affine(rc_B, M)
    
    # Calculate random density
    rho_rand = random_density(len(rc_B), img_A.shape)
    results["biology"]["random_density"] = float(rho_rand)

    # ==================== PAIR IDENTIFICATION ==================== #
    log_message("\n" + "=" * 60, verbose)
    log_message("STEP 3: IDENTIFYING CANDIDATE COLOCALIZED PAIRS", verbose)
    log_message("=" * 60, verbose)

    idx_pairs = []
    dists_pairs = []

    if len(rc_B_mapped) > 0 and len(rc_A) > 0:
        tree = cKDTree(rc_B_mapped)
        # Query multiple neighbors to get all within threshold
        d_nn, idx_nn = tree.query(
            rc_A,
            k=min(10, len(rc_B_mapped)),
            distance_upper_bound=max_pair_dist_bio,
        )
        d_nn = np.atleast_2d(d_nn)
        idx_nn = np.atleast_2d(idx_nn)

        for iA in range(d_nn.shape[0]):
            for k in range(d_nn.shape[1]):
                d = d_nn[iA, k]
                j = idx_nn[iA, k]
                if np.isinf(d) or j >= len(rc_B_mapped):
                    continue
                idx_pairs.append((iA, int(j)))
                dists_pairs.append(float(d))

    dists_pairs = np.array(dists_pairs)
    results["biology"]["num_candidate_pairs"] = len(dists_pairs)
    
    if len(dists_pairs) > 0:
        results["biology"]["pair_distances"] = calculate_statistics(dists_pairs)
        log_message(f"  Found {len(dists_pairs)} candidate pairs", verbose)
        log_message(f"  Distance range: [{dists_pairs.min():.2f}, {dists_pairs.max():.2f}] px", verbose)
    else:
        log_message("  WARNING: No candidate pairs found!", verbose)
        results["biology"]["pair_distances"] = {}

    # ==================== PROBABILITY MODELS ==================== #
    log_message("\n" + "=" * 60, verbose)
    log_message("STEP 4: COLOCALIZATION PROBABILITY MODELS", verbose)
    log_message("=" * 60, verbose)

    prior = float(prior_coloc)

    # Model 1: Bead-based sigma (strict)
    if len(dists_pairs) > 0 and rho_rand > 0 and sigma_beads > 0 and not np.isnan(sigma_beads):
        P_old = posterior_prob_coloc(dists_pairs, sigma_beads, rho_rand, prior)
    else:
        P_old = np.zeros_like(dists_pairs)

    # Model 2: Bio-adaptive sigma
    if bio_sigma_override is not None and bio_sigma_override > 0:
        sigma_bio = float(bio_sigma_override)
        log_message(f"  Using manual σ_bio = {sigma_bio:.3f} px", verbose)
    elif len(dists_pairs) >= 5:
        # Estimate from small-distance tail (likely true colocalizations)
        N = len(dists_pairs)
        k = max(5, int(DEFAULT_CONFIG['colocalization']['tail_fraction'] * N))
        d_small = np.sort(dists_pairs)[:k]
        sigma_data = estimate_rayleigh_sigma(d_small)
        
        # Clamp to reasonable range
        sigma_bio = np.clip(
            sigma_data,
            DEFAULT_CONFIG['colocalization']['sigma_bio_min'],
            DEFAULT_CONFIG['colocalization']['sigma_bio_max']
        )
        log_message(f"  Estimated σ_bio = {sigma_bio:.3f} px from {k} closest pairs", verbose)
    else:
        # Fallback
        sigma_bio = max(1.0, float(sigma_beads))
        log_message(f"  Using fallback σ_bio = {sigma_bio:.3f} px", verbose)

    results["models"] = {
        "prior": prior,
        "sigma_beads": float(sigma_beads),
        "sigma_bio": float(sigma_bio),
    }

    if len(dists_pairs) > 0 and rho_rand > 0 and sigma_bio > 0 and not np.isnan(sigma_bio):
        P_new = posterior_prob_coloc(dists_pairs, sigma_bio, rho_rand, prior)
    else:
        P_new = np.zeros_like(dists_pairs)

    # Summarize probabilities
    if len(P_old) > 0:
        results["models"]["bead_based"] = {
            "statistics": calculate_statistics(P_old),
            "num_high_confidence": int((P_old > 0.5).sum()),
            "num_very_high_confidence": int((P_old > 0.8).sum()),
        }
        log_message(f"\nBead-based model (σ={sigma_beads:.3f} px):", verbose)
        log_message(f"  Mean P(coloc): {P_old.mean():.3f}", verbose)
        log_message(f"  P > 0.5: {(P_old > 0.5).sum()} pairs", verbose)
    else:
        results["models"]["bead_based"] = {}

    if len(P_new) > 0:
        results["models"]["bio_adaptive"] = {
            "statistics": calculate_statistics(P_new),
            "num_high_confidence": int((P_new > 0.5).sum()),
            "num_very_high_confidence": int((P_new > 0.8).sum()),
        }
        log_message(f"\nBio-adaptive model (σ={sigma_bio:.3f} px):", verbose)
        log_message(f"  Mean P(coloc): {P_new.mean():.3f}", verbose)
        log_message(f"  P > 0.5: {(P_new > 0.5).sum()} pairs", verbose)
    else:
        results["models"]["bio_adaptive"] = {}

    # ==================== DISTANCE-BASED METRICS ==================== #
    log_message("\n" + "=" * 60, verbose)
    log_message("STEP 5: DISTANCE-BASED COLOCALIZATION METRICS", verbose)
    log_message("=" * 60, verbose)

    log_message(f"\nCalculating fractions for radii: {radii.tolist()}", verbose)
    frac_A_real = fraction_within_radius(rc_A, rc_B_mapped, radii)
    frac_B_real = fraction_within_radius(rc_B_mapped, rc_A, radii)
    
    log_message(f"Computing empirical null ({n_null_shifts} shifts)...", verbose)
    frac_A_null = null_fraction_within_radius(
        rc_A, rc_B_mapped, img_A.shape, radii, n_shifts=n_null_shifts, verbose=verbose
    )
    frac_B_null = null_fraction_within_radius(
        rc_B_mapped, rc_A, img_A.shape, radii, n_shifts=n_null_shifts, verbose=verbose
    )

    results["distance_metrics"] = {
        "radii_px": [float(r) for r in radii],
        "channel_A_query": {
            "real": frac_A_real,
            "null": frac_A_null,
            "enrichment": {float(r): frac_A_real[float(r)] / frac_A_null[float(r)]
                          if frac_A_null[float(r)] > 0 else float('inf')
                          for r in radii}
        },
        "channel_B_query": {
            "real": frac_B_real,
            "null": frac_B_null,
            "enrichment": {float(r): frac_B_real[float(r)] / frac_B_null[float(r)]
                          if frac_B_null[float(r)] > 0 else float('inf')
                          for r in radii}
        }
    }

    log_message("\nEnrichment vs null (real/null):", verbose)
    for r in radii:
        enrich_A = results["distance_metrics"]["channel_A_query"]["enrichment"][float(r)]
        enrich_B = results["distance_metrics"]["channel_B_query"]["enrichment"][float(r)]
        log_message(f"  r={r:.1f}px: A={enrich_A:.2f}x, B={enrich_B:.2f}x", verbose)

    # ==================== SAVE OUTPUTS ==================== #
    log_message("\n" + "=" * 60, verbose)
    log_message("STEP 6: GENERATING OUTPUTS", verbose)
    log_message("=" * 60, verbose)

    # JSON results
    json_path = output_path / "coloc_results.json"
    with open(json_path, "w", encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    log_message(f"  Saved: {json_path}", verbose)

    # Generate figures
    log_message("  Generating visualizations...", verbose)
    
    summary_png = generate_summary_figure(
        img_bA_disp, img_bB_disp, rc_bA, rc_bB, matched_bA, mapped_bB_beads,
        img_A_disp, img_B_disp, rc_A, rc_B_mapped, idx_pairs,
        dists_pairs, P_old, P_new, sigma_beads, sigma_bio, results,
        output_path / "coloc_summary.png"
    )
    
    fractions_png = generate_fractions_figure(
        radii, frac_A_real, frac_A_null, frac_B_real, frac_B_null,
        output_path / "coloc_fractions.png"
    )
    
    detailed_png = generate_detailed_figure(
        img_A_disp, img_B_disp, rc_A, rc_B_mapped, dists_pairs, P_new,
        sigma_bio, rho_rand, prior,
        output_path / "coloc_detailed.png"
    )

    # Generate text report
    report_path = generate_text_report(results, output_path / "coloc_report.txt")
    log_message(f"  Saved: {report_path}", verbose)

    log_message("\n" + "=" * 60, verbose)
    log_message("PIPELINE COMPLETE!", verbose)
    log_message("=" * 60, verbose)

    return results, str(json_path), str(summary_png), str(fractions_png), str(detailed_png)


# =========================== Visualization Functions ============================ #

def generate_summary_figure(
    img_bA_disp, img_bB_disp, rc_bA, rc_bB, matched_bA, mapped_bB_beads,
    img_A_disp, img_B_disp, rc_A, rc_B_mapped, idx_pairs,
    dists_pairs, P_old, P_new, sigma_beads, sigma_bio, results,
    output_path
):
    """Generate comprehensive summary figure."""
    
    # Prepare RGB overlays
    beads_rgb = np.zeros((*img_bA_disp.shape, 3), float)
    beads_rgb[..., 1] = img_bA_disp
    beads_rgb[..., 0] = img_bB_disp
    beads_rgb[..., 2] = img_bB_disp

    bio_rgb = np.zeros((*img_A_disp.shape, 3), float)
    bio_rgb[..., 1] = img_A_disp
    bio_rgb[..., 0] = img_B_disp
    bio_rgb[..., 2] = img_B_disp

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # Row 1: Bead calibration
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(img_bA_disp, cmap="gray")
    if len(rc_bA) > 0:
        ax1.scatter(rc_bA[:, 1], rc_bA[:, 0], s=30, 
                   edgecolor="lime", facecolor="none", linewidths=1.5)
    ax1.set_title(f"Beads Channel A\n{len(rc_bA)} spots", fontsize=10, fontweight='bold')
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(img_bB_disp, cmap="gray")
    if len(rc_bB) > 0:
        ax2.scatter(rc_bB[:, 1], rc_bB[:, 0], s=30,
                   edgecolor="magenta", facecolor="none", linewidths=1.5)
    ax2.set_title(f"Beads Channel B\n{len(rc_bB)} spots", fontsize=10, fontweight='bold')
    ax2.axis('off')

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(beads_rgb)
    if len(matched_bA) > 0:
        ax3.scatter(matched_bA[:, 1], matched_bA[:, 0], s=50,
                   edgecolor="lime", facecolor="none", linewidths=1.5,
                   label=f"A beads (n={len(matched_bA)})")
        ax3.scatter(mapped_bB_beads[:, 1], mapped_bB_beads[:, 0], s=40,
                   edgecolor="yellow", facecolor="yellow", linewidths=1,
                   marker='+', label="B→A mapped")
        ax3.legend(loc="upper right", fontsize=8)
    mean_resid = results['beads']['residuals']['mean']
    ax3.set_title(f"Bead Registration\nMean residual: {mean_resid:.3f} px", 
                 fontsize=10, fontweight='bold')
    ax3.axis('off')

    # Row 2: Biology overview
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(bio_rgb)
    ax4.set_title(f"Bio RGB Overlay\nA={len(rc_A)}, B={len(rc_B_mapped)} spots",
                 fontsize=10, fontweight='bold')
    ax4.axis('off')

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.imshow(bio_rgb)
    if len(idx_pairs) > 0 and len(P_new) > 0:
        pair_A_coords = np.array([rc_A[iA] for (iA, iB) in idx_pairs])
        P_norm = P_new / (P_new.max() if P_new.max() > 0 else 1.0)
        sc = ax5.scatter(
            pair_A_coords[:, 1], pair_A_coords[:, 0],
            s=40, c=P_norm, cmap="viridis",
            edgecolor="white", linewidths=0.8,
        )
        cbar = plt.colorbar(sc, ax=ax5, fraction=0.046, pad=0.04)
        cbar.set_label("P(coloc) relative", fontsize=8)
    ax5.set_title(f"Candidate Pairs (Bio Model)\nColored by probability",
                 fontsize=10, fontweight='bold')
    ax5.axis('off')

    ax6 = fig.add_subplot(gs[1, 2])
    if len(dists_pairs) > 0:
        eps = 1e-20
        logP_old = np.log10(P_old + eps)
        logP_new = np.log10(P_new + eps)
        ax6.scatter(dists_pairs, logP_old, s=30, alpha=0.6, 
                   label=f"Bead-based (σ={sigma_beads:.2f})")
        ax6.scatter(dists_pairs, logP_new, s=30, marker="x", alpha=0.6,
                   label=f"Bio-adaptive (σ={sigma_bio:.2f})")
        ax6.set_xlabel("Distance (px)", fontsize=9)
        ax6.set_ylabel("log₁₀ P(coloc)", fontsize=9)
        ax6.legend(loc="upper right", fontsize=8)
        ax6.grid(True, alpha=0.3)
        ax6.set_title("Probability Models Comparison", fontsize=10, fontweight='bold')
    else:
        ax6.text(0.5, 0.5, "No pairs", ha="center", va="center")
        ax6.axis('off')

    # Row 3: Statistics
    ax7 = fig.add_subplot(gs[2, :])
    ax7.axis('off')
    
    summary_text = f"""
ANALYSIS SUMMARY
{'='*70}

BEAD CALIBRATION:
  • Channel A: {results['beads']['num_spots_A']} beads detected
  • Channel B: {results['beads']['num_spots_B']} beads detected
  • Matched pairs: {results['beads']['num_matched_pairs']} ({results['beads'].get('inlier_fraction', 0)*100:.1f}% inliers)
  • Registration accuracy: {results['beads']['residuals']['mean']:.3f} ± {results['beads']['residuals']['std']:.3f} px
  • Rayleigh σ: {sigma_beads:.3f} px

BIOLOGICAL DATA:
  • Channel A: {results['biology']['num_spots_A']} spots
  • Channel B: {results['biology']['num_spots_B']} spots
  • Candidate pairs: {results['biology']['num_candidate_pairs']}
  • Random density: {results['biology']['random_density']:.6f} spots/px²

COLOCALIZATION MODELS:
  Bead-based (σ={sigma_beads:.3f} px):
    - Mean P(coloc): {results['models'].get('bead_based', {}).get('statistics', {}).get('mean', float('nan')):.3f}
    - High confidence (P>0.5): {results['models'].get('bead_based', {}).get('num_high_confidence', 0)} pairs
  
  Bio-adaptive (σ={sigma_bio:.3f} px):
    - Mean P(coloc): {results['models'].get('bio_adaptive', {}).get('statistics', {}).get('mean', float('nan')):.3f}
    - High confidence (P>0.5): {results['models'].get('bio_adaptive', {}).get('num_high_confidence', 0)} pairs
"""
    
    ax7.text(0.05, 0.95, summary_text, transform=ax7.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    return str(output_path)


def generate_fractions_figure(radii, frac_A_real, frac_A_null, frac_B_real, frac_B_null, output_path):
    """Generate distance-based fractions comparison figure."""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    r = radii
    A_real = np.array([frac_A_real[float(x)] for x in r])
    A_null = np.array([frac_A_null[float(x)] for x in r])
    B_real = np.array([frac_B_real[float(x)] for x in r])
    B_null = np.array([frac_B_null[float(x)] for x in r])

    # Panel 1: Fractions
    ax1.plot(r, A_real, marker="o", linewidth=2, markersize=8, label="A real")
    ax1.plot(r, A_null, marker="o", linewidth=2, markersize=8, 
             linestyle="--", alpha=0.7, label="A null")
    ax1.plot(r, B_real, marker="s", linewidth=2, markersize=8, label="B real")
    ax1.plot(r, B_null, marker="s", linewidth=2, markersize=8,
             linestyle="--", alpha=0.7, label="B null")
    ax1.set_xlabel("Radius (pixels)", fontsize=11)
    ax1.set_ylabel("Fraction with neighbor ≤ radius", fontsize=11)
    ax1.set_title("Distance-Based Colocalization\nReal vs Empirical Null", 
                 fontsize=12, fontweight='bold')
    ax1.legend(loc="lower right", fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, min(1.1, max(A_real.max(), B_real.max()) * 1.1))

    # Panel 2: Enrichment
    enrich_A = A_real / (A_null + 1e-10)
    enrich_B = B_real / (B_null + 1e-10)
    
    ax2.plot(r, enrich_A, marker="o", linewidth=2, markersize=8, label="Channel A")
    ax2.plot(r, enrich_B, marker="s", linewidth=2, markersize=8, label="Channel B")
    ax2.axhline(y=1, color='red', linestyle='--', alpha=0.5, label="No enrichment")
    ax2.set_xlabel("Radius (pixels)", fontsize=11)
    ax2.set_ylabel("Enrichment (Real / Null)", fontsize=11)
    ax2.set_title("Colocalization Enrichment\nvs Random Model", 
                 fontsize=12, fontweight='bold')
    ax2.legend(loc="best", fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, min(20, max(enrich_A.max(), enrich_B.max()) * 1.1))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    return str(output_path)


def generate_detailed_figure(img_A, img_B, rc_A, rc_B_mapped, 
                            dists_pairs, P_new, sigma_bio, rho_rand, prior,
                            output_path):
    """Generate detailed diagnostic plots."""
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # Channel A with all spots
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(img_A, cmap="gray")
    if len(rc_A) > 0:
        ax1.scatter(rc_A[:, 1], rc_A[:, 0], s=30, 
                   edgecolor="lime", facecolor="none", linewidths=1.5)
    ax1.set_title(f"Channel A: All Spots (n={len(rc_A)})", fontweight='bold')
    ax1.axis('off')

    # Channel B (mapped) with all spots
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(img_B, cmap="gray")
    if len(rc_B_mapped) > 0:
        ax2.scatter(rc_B_mapped[:, 1], rc_B_mapped[:, 0], s=30,
                   edgecolor="magenta", facecolor="none", linewidths=1.5)
    ax2.set_title(f"Channel B (Mapped): All Spots (n={len(rc_B_mapped)})", fontweight='bold')
    ax2.axis('off')

    # Distance histogram
    ax3 = fig.add_subplot(gs[0, 2])
    if len(dists_pairs) > 0:
        ax3.hist(dists_pairs, bins=30, alpha=0.7, edgecolor='black')
        ax3.axvline(sigma_bio, color='red', linestyle='--', 
                   linewidth=2, label=f'σ_bio={sigma_bio:.2f}')
        ax3.set_xlabel("Pair Distance (px)", fontsize=10)
        ax3.set_ylabel("Count", fontsize=10)
        ax3.set_title("Distance Distribution\nof Candidate Pairs", fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, "No pairs", ha="center", va="center")
        ax3.axis('off')

    # Probability distribution
    ax4 = fig.add_subplot(gs[1, 0])
    if len(P_new) > 0:
        ax4.hist(P_new, bins=30, alpha=0.7, edgecolor='black')
        ax4.axvline(0.5, color='red', linestyle='--', 
                   linewidth=2, label='P=0.5 threshold')
        ax4.set_xlabel("P(colocalization)", fontsize=10)
        ax4.set_ylabel("Count", fontsize=10)
        ax4.set_title("Posterior Probability Distribution\n(Bio-Adaptive Model)", 
                     fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, "No pairs", ha="center", va="center")
        ax4.axis('off')

    # Model comparison scatter
    ax5 = fig.add_subplot(gs[1, 1])
    if len(dists_pairs) > 0 and len(P_new) > 0:
        scatter = ax5.scatter(dists_pairs, P_new, c=P_new, 
                            cmap='viridis', s=50, alpha=0.6)
        ax5.axhline(0.5, color='red', linestyle='--', alpha=0.5)
        ax5.set_xlabel("Distance (px)", fontsize=10)
        ax5.set_ylabel("P(colocalization)", fontsize=10)
        ax5.set_title("Probability vs Distance", fontweight='bold')
        plt.colorbar(scatter, ax=ax5, label="P(coloc)")
        ax5.grid(True, alpha=0.3)
    else:
        ax5.text(0.5, 0.5, "No pairs", ha="center", va="center")
        ax5.axis('off')

    # Model curves
    ax6 = fig.add_subplot(gs[1, 2])
    d_range = np.linspace(0, 10, 200)
    p_pos = p_pos_rayleigh(d_range, sigma_bio)
    p_rand = p_rand_poisson(d_range, rho_rand)
    p_post = posterior_prob_coloc(d_range, sigma_bio, rho_rand, prior)
    
    ax6.plot(d_range, p_pos, label=f'Rayleigh (σ={sigma_bio:.2f})', linewidth=2)
    ax6.plot(d_range, p_rand, label=f'Poisson (ρ={rho_rand:.2e})', linewidth=2)
    ax6_twin = ax6.twinx()
    ax6_twin.plot(d_range, p_post, 'r-', label='Posterior P(coloc)', linewidth=2)
    ax6_twin.axhline(0.5, color='red', linestyle='--', alpha=0.5)
    
    ax6.set_xlabel("Distance (px)", fontsize=10)
    ax6.set_ylabel("PDF", fontsize=10, color='blue')
    ax6_twin.set_ylabel("P(colocalization)", fontsize=10, color='red')
    ax6.set_title("Theoretical Model Curves", fontweight='bold')
    ax6.legend(loc='upper left', fontsize=8)
    ax6_twin.legend(loc='upper right', fontsize=8)
    ax6.grid(True, alpha=0.3)
    ax6.tick_params(axis='y', labelcolor='blue')
    ax6_twin.tick_params(axis='y', labelcolor='red')

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    return str(output_path)


def generate_text_report(results: Dict, output_path: Path) -> str:
    """Generate human-readable text report."""
    
    report_lines = [
        "=" * 80,
        "TIRF COLOCALIZATION ANALYSIS REPORT",
        "=" * 80,
        "",
        f"Analysis Date: {results['metadata']['timestamp']}",
        f"Pipeline Version: {results['metadata']['version']}",
        "",
        "INPUT FILES:",
        "-" * 80,
        f"  Bead Channel A:  {results['metadata']['input_files']['bead_A']}",
        f"  Bead Channel B:  {results['metadata']['input_files']['bead_B']}",
        f"  Bio Channel A:   {results['metadata']['input_files']['bio_A']}",
        f"  Bio Channel B:   {results['metadata']['input_files']['bio_B']}",
        "",
        "PARAMETERS:",
        "-" * 80,
    ]
    
    for key, value in results['metadata']['parameters'].items():
        report_lines.append(f"  {key}: {value}")
    
    report_lines.extend([
        "",
        "BEAD CALIBRATION RESULTS:",
        "-" * 80,
        f"  Channel A spots detected: {results['beads']['num_spots_A']}",
        f"  Channel B spots detected: {results['beads']['num_spots_B']}",
        f"  Matched pairs (after RANSAC): {results['beads']['num_matched_pairs']}",
        f"  Inlier fraction: {results['beads'].get('inlier_fraction', 0)*100:.2f}%",
        "",
        "  Registration Residuals:",
    ])
    
    for key, value in results['beads']['residuals'].items():
        report_lines.append(f"    {key}: {value:.4f} px")
    
    report_lines.append(f"    Rayleigh σ: {results['beads']['sigma_rayleigh']:.4f} px")
    
    report_lines.extend([
        "",
        "BIOLOGICAL DATA:",
        "-" * 80,
        f"  Channel A spots: {results['biology']['num_spots_A']}",
        f"  Channel B spots: {results['biology']['num_spots_B']}",
        f"  Candidate pairs: {results['biology']['num_candidate_pairs']}",
        f"  Random density: {results['biology']['random_density']:.6e} spots/px²",
        "",
    ])
    
    if results['biology'].get('pair_distances'):
        report_lines.append("  Pair Distance Statistics:")
        for key, value in results['biology']['pair_distances'].items():
            report_lines.append(f"    {key}: {value:.4f} px")
        report_lines.append("")
    
    report_lines.extend([
        "COLOCALIZATION MODELS:",
        "-" * 80,
        f"  Prior P(coloc): {results['models']['prior']:.3f}",
        f"  Bead-based σ: {results['models']['sigma_beads']:.4f} px",
        f"  Bio-adaptive σ: {results['models']['sigma_bio']:.4f} px",
        "",
    ])
    
    if results['models'].get('bead_based'):
        report_lines.append("  Bead-Based Model:")
        stats = results['models']['bead_based']['statistics']
        for key, value in stats.items():
            report_lines.append(f"    P(coloc) {key}: {value:.4f}")
        report_lines.append(f"    High confidence (P>0.5): {results['models']['bead_based']['num_high_confidence']} pairs")
        report_lines.append(f"    Very high confidence (P>0.8): {results['models']['bead_based']['num_very_high_confidence']} pairs")
        report_lines.append("")
    
    if results['models'].get('bio_adaptive'):
        report_lines.append("  Bio-Adaptive Model:")
        stats = results['models']['bio_adaptive']['statistics']
        for key, value in stats.items():
            report_lines.append(f"    P(coloc) {key}: {value:.4f}")
        report_lines.append(f"    High confidence (P>0.5): {results['models']['bio_adaptive']['num_high_confidence']} pairs")
        report_lines.append(f"    Very high confidence (P>0.8): {results['models']['bio_adaptive']['num_very_high_confidence']} pairs")
        report_lines.append("")
    
    report_lines.extend([
        "DISTANCE-BASED METRICS:",
        "-" * 80,
        f"  Radii tested: {results['distance_metrics']['radii_px']}",
        "",
        "  Channel A Query (fraction with B neighbor within radius):",
    ])
    
    for r in results['distance_metrics']['radii_px']:
        real = results['distance_metrics']['channel_A_query']['real'][r]
        null = results['distance_metrics']['channel_A_query']['null'][r]
        enrich = results['distance_metrics']['channel_A_query']['enrichment'][r]
        report_lines.append(f"    r={r:.1f}px: real={real:.4f}, null={null:.4f}, enrichment={enrich:.2f}x")
    
    report_lines.extend([
        "",
        "  Channel B Query (fraction with A neighbor within radius):",
    ])
    
    for r in results['distance_metrics']['radii_px']:
        real = results['distance_metrics']['channel_B_query']['real'][r]
        null = results['distance_metrics']['channel_B_query']['null'][r]
        enrich = results['distance_metrics']['channel_B_query']['enrichment'][r]
        report_lines.append(f"    r={r:.1f}px: real={real:.4f}, null={null:.4f}, enrichment={enrich:.2f}x")
    
    report_lines.extend([
        "",
        "=" * 80,
        "END OF REPORT",
        "=" * 80,
    ])
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    return str(output_path)


# =========================== CLI Entry Point ============================ #

def main():
    parser = argparse.ArgumentParser(
        description="Enhanced TIRF colocalization pipeline with comprehensive analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Example usage:
            python coloc_pipeline.py \\
                --beadA beads_channel_A.tif \\
                --beadB beads_channel_B.tif \\
                --bioA bio_channel_A.tif \\
                --bioB bio_channel_B.tif \\
                --output_dir results \\
                --verbose
        """)
    )
    
    # Required arguments
    parser.add_argument("--beadA", required=True,
                       help="Path to bead calibration channel A TIFF")
    parser.add_argument("--beadB", required=True,
                       help="Path to bead calibration channel B TIFF")
    parser.add_argument("--bioA", required=True,
                       help="Path to biological data channel A TIFF")
    parser.add_argument("--bioB", required=True,
                       help="Path to biological data channel B TIFF")

    # Projection methods
    parser.add_argument("--bead_projection", default="max", 
                       choices=["max", "mean"],
                       help="Projection method for bead stacks (default: max)")
    parser.add_argument("--bio_projection", default="mean",
                       choices=["max", "mean"],
                       help="Projection method for bio stacks (default: mean)")

    # Model parameters
    parser.add_argument("--prior", type=float, default=0.1,
                       help="Prior P(coloc) for Bayesian models (default: 0.1)")
    parser.add_argument("--max_bead_dist", type=float, default=5.0,
                       help="Maximum distance for bead matching in pixels (default: 5.0)")
    parser.add_argument("--max_bio_dist", type=float, default=7.0,
                       help="Maximum distance for bio pair candidates in pixels (default: 7.0)")
    parser.add_argument("--bio_sigma", type=float, default=None,
                       help="Manual override for bio σ in pixels (optional)")

    # Distance metrics
    parser.add_argument("--radii", type=float, nargs="+",
                       default=[1.0, 2.0, 3.0, 5.0],
                       help="Radii for distance-based metrics in pixels (default: 1 2 3 5)")
    parser.add_argument("--n_null_shifts", type=int, default=100,
                       help="Number of random shifts for null model (default: 100)")

    # Output options
    parser.add_argument("--output_dir", default=".",
                       help="Output directory for results (default: current directory)")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable detailed progress logging")

    args = parser.parse_args()

    try:
        results, json_path, summary_png, fractions_png, detailed_png = run_pipeline(
            path_bead_A=args.beadA,
            path_bead_B=args.beadB,
            path_bio_A=args.bioA,
            path_bio_B=args.bioB,
            bead_projection=args.bead_projection,
            bio_projection=args.bio_projection,
            prior_coloc=args.prior,
            max_match_dist_beads=args.max_bead_dist,
            max_pair_dist_bio=args.max_bio_dist,
            bio_sigma_override=args.bio_sigma,
            radii=tuple(args.radii),
            n_null_shifts=args.n_null_shifts,
            output_dir=args.output_dir,
            verbose=args.verbose,
        )

        print("\n" + "=" * 80)
        print("OUTPUT FILES:")
        print("=" * 80)
        print(f"  Results JSON:      {json_path}")
        print(f"  Summary figure:    {summary_png}")
        print(f"  Fractions figure:  {fractions_png}")
        print(f"  Detailed figure:   {detailed_png}")
        print(f"  Text report:       {Path(args.output_dir) / 'coloc_report.txt'}")
        print("=" * 80)

    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        import traceback
        if args.verbose:
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    import sys
    main()
