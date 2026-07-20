#!/bin/python
# Regenerate ROC and PR figures directly from saved coordinate CSVs, instead
# of re-running the ML training pipeline. Produces exactly 2 ROC plots and 2
# PR plots:
#   - Vanderbilt: full dataset (LFs + phecodes) plotted together with the
#     singletons-only dataset (LFs + phecodes), full in orange and
#     singletons in blue - mirrors the "full vs. singletons together" plot
#     in manu_predict_from_factors_w_mult_gest.py.
#   - UCSF: LFs + phecodes for the UCSF dataset.
# Uses the same plot_roc/plot_pr styling helpers as
# manu_predict_from_factors_w_mult_gest.py so the figures look identical to
# the originals.
#
# Abin Abraham
# created on: 'now'

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as skmetrics

import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager
import seaborn as sns

bprop = font_manager.FontProperties(family='sans-serif', size=10)

EVAL_ML_DIR = Path("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/eval_ml")
sys.path.append(str(EVAL_ML_DIR))
from helper_plot_func import plot_roc, plot_pr

# %%
# -----------
# Paths
# -----------
VANDERBILT_DIR = EVAL_ML_DIR / "vanderbilt_roc_data"
UCSF_DIR = EVAL_ML_DIR / "ucsf_roc_data"
OUTPUT_DIR = EVAL_ML_DIR / "results" / "roc_pr_plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FULL_COLOR = '#EE8866'
SINGLETON_COLOR = '#77AADD'
UCSF_COLOR = '#44BB99'  # from the same Tol "light" qualitative palette as the two colors above


# %%
# -----------
# FUNCTIONs
# -----------
def load_roc_metrics(csv_path, col_suffix):
    """Rebuild the {'fpr','tpr','roc_auc'} dict that plot_roc() expects, from a saved CSV."""
    df = pd.read_csv(csv_path)
    fpr = df[f"fpr_{col_suffix}"].values
    tpr = df[f"tpr_{col_suffix}"].values
    roc_auc = skmetrics.auc(fpr, tpr)
    return {"fpr": fpr, "tpr": tpr, "roc_auc": roc_auc}


def load_pr_metrics(csv_path, col_suffix):
    """Rebuild the {'pr_curve','rc_curve','avg_prec'} dict that plot_pr() expects, from a saved CSV.

    Also returns pos_prop (the preterm base rate), read off the curve itself:
    sklearn's precision_recall_curve always starts at the "predict everything
    positive" threshold, where recall=1 and precision equals the base rate.
    """
    df = pd.read_csv(csv_path)
    precision = df[f"precision_{col_suffix}"].values
    recall = df[f"recall_{col_suffix}"].values

    # matches sklearn's average_precision_score formula: sum_n (R_n - R_(n-1)) * P_n
    avg_prec = -np.sum(np.diff(recall) * precision[:-1])
    pos_prop = precision[0]

    return {"pr_curve": precision, "rc_curve": recall, "avg_prec": avg_prec}, pos_prop


def synthetic_y_test(pos_prop, n=1_000_000):
    """plot_pr() takes y_test (to compute the class balance for the chance line);
    we only have the base rate, so fabricate a large binary vector with that exact rate."""
    y = np.zeros(n, dtype=int)
    y[: int(round(pos_prop * n))] = 1
    return y


# %%
# -----------
# ROC #1 / PR #1: Vanderbilt full vs. singletons, together
# -----------
full_lf_roc = load_roc_metrics(VANDERBILT_DIR / "lfs_prediction_roc_full.csv", "lfs")
full_phe_roc = load_roc_metrics(VANDERBILT_DIR / "phe_prediction_roc_full.csv", "phe")
singleton_lf_roc = load_roc_metrics(VANDERBILT_DIR / "lfs_prediction_roc_singletons.csv", "lfs")
singleton_phe_roc = load_roc_metrics(VANDERBILT_DIR / "phe_prediction_roc_singletons.csv", "phe")

sns.set(style="ticks", font_scale=1.0, rc={"figure.figsize": (6, 4)})
fig, ax = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False)
plot_roc(ax, full_lf_roc, 'ROC (Vanderbilt)', FULL_COLOR, bprop, linestyle=":", label='LFs-XGB (full)', no_chance=True, legend_outside=True)
plot_roc(ax, full_phe_roc, 'ROC (Vanderbilt)', FULL_COLOR, bprop, linestyle="-", label='PHE-XGB (full)', no_chance=True, legend_outside=True)
plot_roc(ax, singleton_lf_roc, 'ROC (Vanderbilt)', SINGLETON_COLOR, bprop, linestyle=":", label='LFs-XGB (singletons)', no_chance=True, legend_outside=True)
plot_roc(ax, singleton_phe_roc, 'ROC (Vanderbilt)', SINGLETON_COLOR, bprop, linestyle="-", label='PHE-XGB (singletons)', no_chance=False, legend_outside=True)
plt.savefig(OUTPUT_DIR.joinpath('roc-auc_lf_and_phe_pred_ptb_full_vs_singletons.pdf'), bbox_inches='tight')
plt.close(fig)

full_lf_pr, full_lf_pos_prop = load_pr_metrics(VANDERBILT_DIR / "lfs_prediction_pr_full.csv", "lfs")
full_phe_pr, full_phe_pos_prop = load_pr_metrics(VANDERBILT_DIR / "phe_prediction_pr_full.csv", "phe")
singleton_lf_pr, singleton_lf_pos_prop = load_pr_metrics(VANDERBILT_DIR / "lfs_prediction_pr_singletons.csv", "lfs")
singleton_phe_pr, singleton_phe_pos_prop = load_pr_metrics(VANDERBILT_DIR / "phe_prediction_pr_singletons.csv", "phe")

sns.set(style="ticks", font_scale=1.0, rc={"figure.figsize": (6, 4)})
fig, ax = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False)
plot_pr(ax, full_lf_pr, synthetic_y_test(full_lf_pos_prop), 'PR (Vanderbilt)', FULL_COLOR, bprop, linestyle=":", label='LFs-XGB (full)', no_chance=True, legend_outside=True)
plot_pr(ax, full_phe_pr, synthetic_y_test(full_phe_pos_prop), 'PR (Vanderbilt)', FULL_COLOR, bprop, linestyle="-", label='PHE-XGB (full)', no_chance=False, legend_outside=True, chance_color=FULL_COLOR)
plot_pr(ax, singleton_lf_pr, synthetic_y_test(singleton_lf_pos_prop), 'PR (Vanderbilt)', SINGLETON_COLOR, bprop, linestyle=":", label='LFs-XGB (singletons)', no_chance=True, legend_outside=True)
plot_pr(ax, singleton_phe_pr, synthetic_y_test(singleton_phe_pos_prop), 'PR (Vanderbilt)', SINGLETON_COLOR, bprop, linestyle="-", label='PHE-XGB (singletons)', no_chance=False, legend_outside=True, chance_color=SINGLETON_COLOR)
plt.savefig(OUTPUT_DIR.joinpath('pr-auc_lf_and_phe_pred_ptb_full_vs_singletons.pdf'), bbox_inches='tight')
plt.close(fig)


# %%
# -----------
# ROC #2 / PR #2: UCSF
# -----------
ucsf_lf_roc = load_roc_metrics(UCSF_DIR / "lf_prediction_roc_ucsf.csv", "lfs")
ucsf_phe_roc = load_roc_metrics(UCSF_DIR / "phe_prediction_roc_ucsf.csv", "phe")

sns.set(style="ticks", font_scale=1.0, rc={"figure.figsize": (4, 4)})
fig, ax = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False)
plot_roc(ax, ucsf_lf_roc, 'ROC (UCSF)', UCSF_COLOR, bprop, linestyle=":", label='LFs-XGB', no_chance=True)
plot_roc(ax, ucsf_phe_roc, 'ROC (UCSF)', UCSF_COLOR, bprop, linestyle="-", label='PHE-XGB', no_chance=False)
plt.savefig(OUTPUT_DIR.joinpath('roc-auc_lf_and_phe_pred_ptb_ucsf.pdf'))
plt.close(fig)

ucsf_lf_pr, ucsf_lf_pos_prop = load_pr_metrics(UCSF_DIR / "lf_prediction_pr_ucsf.csv", "lfs")
ucsf_phe_pr, ucsf_phe_pos_prop = load_pr_metrics(UCSF_DIR / "phe_prediction_pr_ucsf.csv", "phe")

sns.set(style="ticks", font_scale=1.0, rc={"figure.figsize": (4, 4)})
fig, ax = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False)
plot_pr(ax, ucsf_lf_pr, synthetic_y_test(ucsf_lf_pos_prop), 'PR (UCSF)', UCSF_COLOR, bprop, linestyle=":", label='LFs-XGB', no_chance=True)
plot_pr(ax, ucsf_phe_pr, synthetic_y_test(ucsf_phe_pos_prop), 'PR (UCSF)', UCSF_COLOR, bprop, linestyle="-", label='PHE-XGB', no_chance=False)
plt.savefig(OUTPUT_DIR.joinpath('pr-auc_lf_and_phe_pred_ptb_ucsf.pdf'))
plt.close(fig)

print(f"Saved 2 ROC plots and 2 PR plots to {OUTPUT_DIR}")

# %%
# -----------
# combined summary figure: 1 row x 4 columns
#   1) ROC (Vanderbilt)  2) ROC (UCSF)  3) PR (Vanderbilt)  4) PR (UCSF)
# -----------
sns.set(style="ticks", font_scale=1.0, rc={"figure.figsize": (16, 4)})
fig, axes = plt.subplots(nrows=1, ncols=4, sharex=False, sharey=False)

# 1) ROC (Vanderbilt)
plot_roc(axes[0], full_lf_roc, 'ROC (Vanderbilt)', FULL_COLOR, bprop, linestyle=":", label='LFs-XGB (full)', no_chance=True)
plot_roc(axes[0], full_phe_roc, 'ROC (Vanderbilt)', FULL_COLOR, bprop, linestyle="-", label='PHE-XGB (full)', no_chance=True)
plot_roc(axes[0], singleton_lf_roc, 'ROC (Vanderbilt)', SINGLETON_COLOR, bprop, linestyle=":", label='LFs-XGB (singletons)', no_chance=True)
plot_roc(axes[0], singleton_phe_roc, 'ROC (Vanderbilt)', SINGLETON_COLOR, bprop, linestyle="-", label='PHE-XGB (singletons)', no_chance=False)

# 2) ROC (UCSF)
plot_roc(axes[1], ucsf_lf_roc, 'ROC (UCSF)', UCSF_COLOR, bprop, linestyle=":", label='LFs-XGB', no_chance=True)
plot_roc(axes[1], ucsf_phe_roc, 'ROC (UCSF)', UCSF_COLOR, bprop, linestyle="-", label='PHE-XGB', no_chance=False)

# 3) PR (Vanderbilt)
plot_pr(axes[2], full_lf_pr, synthetic_y_test(full_lf_pos_prop), 'PR (Vanderbilt)', FULL_COLOR, bprop, linestyle=":", label='LFs-XGB (full)', no_chance=True)
plot_pr(axes[2], full_phe_pr, synthetic_y_test(full_phe_pos_prop), 'PR (Vanderbilt)', FULL_COLOR, bprop, linestyle="-", label='PHE-XGB (full)', no_chance=False, chance_color=FULL_COLOR)
plot_pr(axes[2], singleton_lf_pr, synthetic_y_test(singleton_lf_pos_prop), 'PR (Vanderbilt)', SINGLETON_COLOR, bprop, linestyle=":", label='LFs-XGB (singletons)', no_chance=True)
plot_pr(axes[2], singleton_phe_pr, synthetic_y_test(singleton_phe_pos_prop), 'PR (Vanderbilt)', SINGLETON_COLOR, bprop, linestyle="-", label='PHE-XGB (singletons)', no_chance=False, chance_color=SINGLETON_COLOR)

# 4) PR (UCSF)
plot_pr(axes[3], ucsf_lf_pr, synthetic_y_test(ucsf_lf_pos_prop), 'PR (UCSF)', UCSF_COLOR, bprop, linestyle=":", label='LFs-XGB', no_chance=True)
plot_pr(axes[3], ucsf_phe_pr, synthetic_y_test(ucsf_phe_pos_prop), 'PR (UCSF)', UCSF_COLOR, bprop, linestyle="-", label='PHE-XGB', no_chance=False)

plt.tight_layout()
plt.savefig(OUTPUT_DIR.joinpath('roc_pr_combined_4panel.pdf'), bbox_inches='tight')
plt.close(fig)

print(f"Saved combined 4-panel ROC/PR figure to {OUTPUT_DIR.joinpath('roc_pr_combined_4panel.pdf')}")

# %%
