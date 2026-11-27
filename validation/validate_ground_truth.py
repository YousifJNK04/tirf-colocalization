"""End-to-end ground-truth validation of coloc_pipeline.py.

Simulates two-channel TIRF images with a KNOWN channel misregistration (shift + rotation +
scale) and a KNOWN colocalized fraction, writes them as TIFF stacks, runs the full pipeline
(spot detection -> Gaussian fitting -> RANSAC bead matching -> affine registration ->
Bayesian colocalization) and compares what it recovers with the truth.

    python validation/validate_ground_truth.py [--coloc 0.7] [--seed 0]
"""
import argparse, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tifffile

from coloc_pipeline import run_pipeline, apply_affine

ap = argparse.ArgumentParser()
ap.add_argument("--coloc", type=float, default=0.7); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n-mol", type=int, default=120); ap.add_argument("--out", default="validation_output")
args = ap.parse_args()
rng = np.random.default_rng(args.seed)

SHAPE = (256, 256); PSF = 1.3; BG = 100; FRAMES = 20
TX, TY, ROT_DEG, SCALE = 2.0, 1.5, 0.3, 0.998          # true channel A -> B mapping


def true_map(xy):
    """Ground-truth A->B transform on (x, y) coordinates, about the image centre."""
    c = np.array([SHAPE[1] / 2, SHAPE[0] / 2]); t = np.deg2rad(ROT_DEG)
    R = SCALE * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return (xy - c) @ R.T + c + np.array([TX, TY])


def render(xy, amp, frames=FRAMES):
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]; img = np.zeros(SHAPE)
    for (x, y), a in zip(xy, amp):
        img += a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * PSF ** 2))
    return np.stack([rng.poisson(img + BG) + rng.normal(0, 5, SHAPE) for _ in range(frames)]).astype(np.float32)


# beads: bright, in both channels
beads_A = rng.uniform(20, 236, (60, 2)); beads_B = true_map(beads_A)
# molecules: a fraction `coloc` carry both dyes; the rest carry one dye only (unlabelled partner)
n = args.n_mol; nc = int(round(args.coloc * n))
mol_A = rng.uniform(20, 236, (n, 2))
mol_B = np.vstack([true_map(mol_A[:nc]) + rng.normal(0, 0.15, (nc, 2)),     # partner of a colocalized molecule
                   rng.uniform(20, 236, (n - nc, 2))])                       # unrelated single-dye molecules

tmp = Path(tempfile.mkdtemp())
for name, xy, amp in [("beadA", beads_A, 3000), ("beadB", beads_B, 2500), ("bioA", mol_A, 600), ("bioB", mol_B, 500)]:
    tifffile.imwrite(tmp / f"{name}.tif", render(xy, np.full(len(xy), amp) * rng.uniform(0.8, 1.2, len(xy))))

res = run_pipeline(str(tmp / "beadA.tif"), str(tmp / "beadB.tif"), str(tmp / "bioA.tif"), str(tmp / "bioB.tif"),
                   prior_coloc=0.5, output_dir=args.out, verbose=False)[0]

# registration error: recovered vs true mapping over a grid of points
M = np.array(res["beads"]["affine_matrix"])
grid = np.stack(np.meshgrid(np.linspace(20, 236, 12), np.linspace(20, 236, 12)), -1).reshape(-1, 2)
# the pipeline's affine maps channel B -> channel A in (row, col) coordinates
mapped_back = apply_affine(true_map(grid)[:, ::-1], M)[:, ::-1]
reg_err = np.linalg.norm(mapped_back - grid, axis=1).mean()

models = res["models"]
est = {k: models[k]["num_high_confidence"] / n for k in ("bead_based", "bio_adaptive") if models.get(k)}
summary = dict(true_coloc_fraction=args.coloc, n_molecules=n,
               estimated_coloc_fraction_P_gt_0_5=est,
               candidate_pairs=res["biology"]["num_candidate_pairs"],
               registration_error_px=float(reg_err), bead_residual_px=res["beads"]["residuals"]["mean"],
               sigma_beads_px=models["sigma_beads"], sigma_bio_px=models["sigma_bio"])
print(json.dumps(summary, indent=1))
json.dump(summary, open(Path(args.out) / "ground_truth_comparison.json", "w"), indent=1)
