"""
Plot phecode code density (unique phecodes per person per day) over time
relative to delivery.

Each input tensor is phecode x binned_year x individual, a binary indicator
of whether that phecode was recorded for that individual within that 1-year
bin relative to delivery (binned_year 0). Density per person per bin is the
count of unique phecodes recorded (sum over the phecode axis, since entries
are already 0/1) divided by days per year.

Run twice:
  1. On the full cohort tensor.
  2. On the singleton cohort, combining the train + held-out tensor split
     back into one tensor before plotting.
"""
# %% 
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

### PATHS
FULL_DATA_DIR = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/full_data"
SINGLETONS_DATA_DIR = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/singletons_split_data"

FULL_TENSOR_FILE = os.path.join(FULL_DATA_DIR, "tensor_preterm_term_all_race_icd9_no_preg_within_5yr.pickle")
BINNED_YEARS_AXIS_FILE = os.path.join(FULL_DATA_DIR, "binned_years_axis_preterm_term_all_race_icd9_no_preg_within_5yr.pickle")

TRAIN_TENSOR_FILE = os.path.join(SINGLETONS_DATA_DIR, "train_tensor.pickle")
HELD_OUT_TENSOR_FILE = os.path.join(SINGLETONS_DATA_DIR, "held_out_tensor.pickle")
# Note: the singleton train/held-out tensors were split from the full tensor
# along the individual axis only (see split_inputs.py), so they share the
# same phecode and binned-year axes as the full data.

OUT_DIR = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/code_density/output"
os.makedirs(OUT_DIR, exist_ok=True)

DAYS_PER_YEAR = 365.25  # the binned-year axis bins ICD occurrence into 1-year windows relative to delivery

### STYLE
COLOR_LINE = "#2a78d6"
COLOR_BAND = "#2a78d6"
COLOR_MUTED = "#898781"
COLOR_GRID = "#e1e0d9"
COLOR_AXIS = "#c3c2b7"
COLOR_DELIVERY_LINE = "#898781"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

# %% 
def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def compute_density(tensor):
    """
    tensor: phecode x binned_year x individual (binary presence indicator).
    Returns one row per binned year: n individuals, mean/SEM unique
    phecodes per person per day.
    """
    unique_phecode_counts = tensor.sum(axis=0)  # binned_year x individual
    density = unique_phecode_counts / DAYS_PER_YEAR

    n_individuals = density.shape[1]
    mean_density = density.mean(axis=1)
    sem_density = density.std(axis=1, ddof=1) / np.sqrt(n_individuals)

    return pd.DataFrame({
        "n_individuals": n_individuals,
        "mean_unique_phecodes_per_year": unique_phecode_counts.mean(axis=1),
        "mean_density_per_day": mean_density,
        "sem_density_per_day": sem_density,
    })


def plot_density(binned_years, summary_df, title, out_prefix):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)

    n = summary_df["n_individuals"].iloc[0]
    mean = summary_df["mean_density_per_day"].values

    ax.bar(binned_years, mean, width=0.6, color=COLOR_LINE, zorder=3)

    ax.set_xticks(binned_years)
    ax.set_xlabel("Years relative to delivery", color="black")
    ax.set_ylabel("Unique phecodes per person per day", color="black")
    ax.set_title(f"{title}\n(N = {n:,})")
    ax.set_ylim(bottom=0)

    trans = ax.get_xaxis_transform()
    ax.axvline(0, color=COLOR_DELIVERY_LINE, linewidth=1, linestyle="--", zorder=1)
    ax.text(0, 0.97, "Delivery", transform=trans, ha="center", va="top", fontsize=9, color=COLOR_MUTED)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("black")
    ax.tick_params(colors="black")

    fig.tight_layout()
    png_path = os.path.join(OUT_DIR, f"{out_prefix}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    csv_path = os.path.join(OUT_DIR, f"{out_prefix}_summary.csv")
    out_df = summary_df.copy()
    out_df.insert(0, "years_relative_to_delivery", binned_years)
    out_df.to_csv(csv_path, index=False)

    print(f"Saved plot: {png_path}")
    print(f"Saved summary: {csv_path}")

# %% 
### MAIN

print("=== Full cohort ===")
binned_years_axis = load_pickle(BINNED_YEARS_AXIS_FILE)

tensor = load_pickle(FULL_TENSOR_FILE)
print(f"tensor shape: {tensor.shape} (phecode x binned_year x individual)")

summary_full = compute_density(tensor)
plot_density(binned_years_axis, summary_full, "Phecode density around delivery — full cohort", "phecode_density_full_data")

del tensor  # free ~4.6GB before loading the singleton tensors

print("=== Singleton cohort (train + held-out combined) ===")
train_tensor = load_pickle(TRAIN_TENSOR_FILE)
held_out_tensor = load_pickle(HELD_OUT_TENSOR_FILE)
print(f"train shape: {train_tensor.shape}, held-out shape: {held_out_tensor.shape}")

combined_tensor = np.concatenate([train_tensor, held_out_tensor], axis=2)
print(f"combined shape: {combined_tensor.shape}")
del train_tensor, held_out_tensor

summary_singletons = compute_density(combined_tensor)
plot_density(binned_years_axis, summary_singletons, "Phecode density around delivery — singleton cohort", "phecode_density_singletons")

print("Done.")
