# tirf-colocalization

**Bead-registered, Bayesian two-colour colocalization for single-molecule TIRF microscopy, validated end-to-end against simulated ground truth.**

![python](https://img.shields.io/badge/python-3.9+-blue) ![license](https://img.shields.io/badge/license-MIT-green)

Two-colour single-molecule experiments ask how many molecules carry both labels. The answer depends on two things the eye cannot judge. The two camera channels have to be registered to sub-pixel accuracy, and chance overlaps have to be told apart from real pairs. This pipeline handles both:

1. **Spot detection and 2D Gaussian fitting** for sub-pixel localisation.
2. **Channel registration from TetraSpeck beads:** nearest-neighbour matching with RANSAC outlier rejection, then an affine fit.
3. **Bayesian colocalization:** each candidate pair gets a posterior P(coloc) that compares a Rayleigh model of registration error with a Poisson model of chance proximity at the measured spot density. The pipeline runs two error models, one with σ from the bead residuals and one with σ adapted to the sample.
4. **Distance-based metrics** with an empirical null from shifted images, plus figures and a text report.

This was my first single-molecule analysis tool in the Gradinaru Lab. Its colocalization model was later carried into [PyGLIMPSE](https://github.com/YousifJNK04/PyGLIMPSE), which adds traces, photophysics and the full smFRET correction chain.

![example](docs/example_summary_synthetic.png)
*Pipeline output on a simulated dataset (120 molecules, 70% truly colocalized).*

## Validation against ground truth

`validation/validate_ground_truth.py` simulates two-channel image stacks. Channel B is offset by a known shift, rotation and scale, and a chosen fraction of molecules is truly double-labelled. The script runs the full pipeline on those images and compares the output with the truth:

| true colocalized fraction | 0.10 | 0.30 | 0.50 | 0.70 | 0.90 |
|---|---:|---:|---:|---:|---:|
| recovered, sample-adapted model (P > 0.5) | 0.10 | 0.26 | 0.43 | 0.60 | 0.77 |
| recovered, bead-σ model | 0.06 | 0.19 | 0.33 | 0.39 | 0.73 |
| registration error vs true transform (px) | 0.04 | 0.03 | 0.02 | 0.03 | 0.05 |

![validation](docs/validation_calibration.png)

**What this shows:**
- **Registration is essentially exact.** It is within 0.05 px of the true transform, about 8 nm at 167 nm pixels.
- **The colocalized fraction is under-estimated as it grows,** by about 15% relative at 0.7–0.9. Detection drops spots that overlap, and the P > 0.5 cut is conservative, so the sample-adapted model reads as a lower bound.
- **The bead-σ model is too strict for molecules.** Bead residuals (σ ≈ 0.05 px) are much tighter than single-molecule localisation error, which is why the sample-adapted model exists.

## Usage

```bash
pip install -r requirements.txt
python coloc_pipeline.py --beadA beads_A.tif --beadB beads_B.tif \
                         --bioA sample_A.tif --bioB sample_B.tif \
                         --prior 0.1 --radii 1 2 3 5 --output_dir results --verbose

# reproduce the validation table
for c in 0.1 0.3 0.5 0.7 0.9; do python validation/validate_ground_truth.py --coloc $c --out val_$c; done
python validation/plot_calibration.py val_*
```

Outputs are `coloc_results.json`, `coloc_report.txt` and summary, fraction and diagnostic figures.

## License

MIT
