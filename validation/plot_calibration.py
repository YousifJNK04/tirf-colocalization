"""Plot recovered vs true colocalized fraction from validate_ground_truth.py runs.

    for c in 0.1 0.3 0.5 0.7 0.9; do python validation/validate_ground_truth.py --coloc $c --out val_$c; done
    python validation/plot_calibration.py val_*
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = sorted((json.load(open(Path(d) / "ground_truth_comparison.json")) for d in sys.argv[1:]), key=lambda r: r["true_coloc_fraction"])
t = [r["true_coloc_fraction"] for r in runs]
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.6))
for k, c in [("bio_adaptive", "#2f7ed8"), ("bead_based", "#f26b38")]:
    ax[0].plot(t, [r["estimated_coloc_fraction_P_gt_0_5"][k] for r in runs], "o-", c=c, label=k.replace("_", "-") + " model")
ax[0].plot([0, 1], [0, 1], "k--", lw=.8, label="ideal"); ax[0].set_xlabel("true colocalized fraction")
ax[0].set_ylabel("fraction with P(coloc) > 0.5"); ax[0].legend(fontsize=8); ax[0].set_title("colocalization")
ax[1].bar(range(len(runs)), [r["registration_error_px"] for r in runs], color="#1aaf6c")
ax[1].set_xticks(range(len(runs))); ax[1].set_xticklabels([f"{x:.1f}" for x in t]); ax[1].set_xlabel("true colocalized fraction (run)")
ax[1].set_ylabel("registration error (px)"); ax[1].set_title("channel registration vs ground truth")
fig.tight_layout(); fig.savefig("docs/validation_calibration.png", dpi=140); print("saved docs/validation_calibration.png")
