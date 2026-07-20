#!/usr/bin/env python3
#
# Scatter comparison of the 22 FDR-surviving PRS x LF pairs, unadjusted
# (rank_33) vs adjusted for multiple gestation (rank_33_mult_gest). One row
# per latent factor (LF01/LF03/LF04/LF06 -- the 4 LFs among the 22 pairs),
# three columns per row, one per estimate in the mediation decomposition:
#   a-path  -- alpha1 (LF ~ PRS + basec), linear scale
#   NIE     -- natural indirect effect, odds ratio, log scale
#   NDE     -- natural direct effect, odds ratio, log scale
# Each point is one PRS x LF pair; horizontal whiskers are the unadjusted 95%
# CI, vertical whiskers the adjusted 95% CI. The dashed diagonal is the y = x
# identity line (adjustment made no difference); points off the diagonal
# shifted by adjusting for multiple gestation. Axis limits are set per row
# (own scale per LF) since the 4 LFs' effect sizes differ enough that a
# shared scale would flatten the smaller ones.
#
# Usage: python3 plot_adjustment_comparison.py

# %%
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from adjustText import adjust_text

import matplotlib.font_manager as font_manager
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

ARIAL_FONT_PATH = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/Arial.ttf"
font_manager.fontManager.addfont(str(ARIAL_FONT_PATH))
arial_font = font_manager.FontProperties(fname=str(ARIAL_FONT_PATH)).get_name()
matplotlib.rcParams['font.family'] = arial_font
matplotlib.rcParams['font.sans-serif'] = [arial_font]

RANK = 33
MEDIATION_DIR = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mediation"
UNADJ_DIR = os.path.join(MEDIATION_DIR, "results", f"rank_{RANK}")
ADJ_DIR = os.path.join(MEDIATION_DIR, "results", f"rank_{RANK}_mult_gest")
OUT_DIR = os.path.join(MEDIATION_DIR, "results", "adjustment_comparison")
os.makedirs(OUT_DIR, exist_ok=True)

BASE_FONT_SIZE = 12
LABEL_FONT_SIZE = 9
TITLE_FONT_SIZE = 14
IDENTITY_COLOR = '#898781'

# candidate OR tick values for the log-scale (NIE/NDE) panels -- fine enough
# near 1.0 that narrow per-LF ranges still get several labeled ticks, plus
# sparser coverage further out for wider ranges (e.g. LF04)
OR_TICK_CANDIDATES = sorted(set(
    [round(0.1 + 0.05 * i, 2) for i in range(58)] + [3, 3.5, 4, 5, 6, 8, 10]
))

plt.rcParams.update({
    'font.size': BASE_FONT_SIZE,
    'axes.labelsize': BASE_FONT_SIZE,
    'xtick.labelsize': BASE_FONT_SIZE,
    'ytick.labelsize': BASE_FONT_SIZE,
    'legend.fontsize': BASE_FONT_SIZE,
    'axes.titlesize': TITLE_FONT_SIZE,
})

# %%
# ---- load + merge unadjusted vs adjusted, restricted to the 22 FDR-surviving pairs ----
unadj_med = pd.read_csv(os.path.join(UNADJ_DIR, "mediation_results.csv"))
adj_med = pd.read_csv(os.path.join(ADJ_DIR, "mediation_results.csv"))
unadj_ap = pd.read_csv(os.path.join(UNADJ_DIR, "apath_results.csv"))
adj_ap = pd.read_csv(os.path.join(ADJ_DIR, "apath_results.csv"))

sig_pairs = unadj_med.loc[unadj_med['pass_nie_fdr'] == True, ['PRS', 'LF']].copy()
assert set(map(tuple, sig_pairs.values)) == set(map(tuple, adj_med.loc[adj_med['pass_nie_fdr'] == True, ['PRS', 'LF']].values)), \
    "unadjusted and adjusted FDR-surviving pair sets differ -- comparison below assumes they match"

MED_COLS = ['PRS', 'LF', 'NDE', 'NDE_ci_lo', 'NDE_ci_hi', 'NIE', 'NIE_ci_lo', 'NIE_ci_hi']
AP_COLS = ['PRS', 'LF', 'alpha1', 'ci_lo', 'ci_hi']

df = sig_pairs.merge(unadj_med[MED_COLS], on=['PRS', 'LF']).merge(
    adj_med[MED_COLS], on=['PRS', 'LF'], suffixes=('_unadj', '_adj')).merge(
    unadj_ap[AP_COLS], on=['PRS', 'LF']).merge(
    adj_ap[AP_COLS], on=['PRS', 'LF'], suffixes=('_unadj', '_adj'))

# trait labels -- only the PRS id is used per-point now (LF is already the row)
meta = pd.read_csv(os.path.join(UNADJ_DIR, "interpretation", "significant_pairs_annotated.csv"))
meta['Trait_ID'] = meta['PRS'].str.replace('^PRS_', '', regex=True)
df = df.merge(meta[['PRS', 'LF', 'Trait_ID']], on=['PRS', 'LF'])
df['label'] = df['Trait_ID']

sig_lfs = sorted(df['LF'].unique(), key=lambda lf: int(lf.replace('LF', '')))
# same LF -> color mapping as plot_forest_plot.py / plot_forest_plot_mult_gest.py
# (tab10, indexed in sig_lf order) so this figure matches the interpretation scripts
_lf_cmap = plt.get_cmap('tab20' if len(sig_lfs) > 10 else 'tab10')
LF_COLORS = {lf: _lf_cmap(i % _lf_cmap.N) for i, lf in enumerate(sig_lfs)}
df['color'] = df['LF'].map(LF_COLORS)

print(f"{len(df)} FDR-surviving pairs across LFs: {sig_lfs}")

METRICS = [
    ('alpha1_unadj', 'ci_lo_unadj', 'ci_hi_unadj', 'alpha1_adj', 'ci_lo_adj', 'ci_hi_adj',
     None, False, 'Model 1 (Exposure-Mediator)', 'Unadjusted, α (95% CI)', 'Adjusted, α (95% CI)'),
    ('NIE_unadj', 'NIE_ci_lo_unadj', 'NIE_ci_hi_unadj', 'NIE_adj', 'NIE_ci_lo_adj', 'NIE_ci_hi_adj',
     1.0, True, 'Indirect Effect (NIE)', 'Unadjusted OR (95% CI)', 'Adjusted OR (95% CI)'),
    ('NDE_unadj', 'NDE_ci_lo_unadj', 'NDE_ci_hi_unadj', 'NDE_adj', 'NDE_ci_lo_adj', 'NDE_ci_hi_adj',
     1.0, True, 'Direct Effect (NDE)', 'Unadjusted OR (95% CI)', 'Adjusted OR (95% CI)'),
]


# %%
def compute_lims_and_ticks(lo, hi, log):
    if log:
        pad = (hi / lo) ** 0.18
        lims = (lo / pad, hi * pad)
        ticks = [t for t in OR_TICK_CANDIDATES if lims[0] <= t <= lims[1]]
        if len(ticks) > 5:  # thin so labels don't collide on narrower panels
            step = len(ticks) / 5
            keep = sorted({min(int(round(i * step)), len(ticks) - 1) for i in range(5)})
            ticks = [ticks[i] for i in keep]
    else:
        pad = 0.18 * (hi - lo)
        lims = (lo - pad, hi + pad)
        ticks = matplotlib.ticker.MaxNLocator(nbins=6).tick_values(*lims)
        ticks = [t for t in ticks if lims[0] <= t <= lims[1]]
    return lims, ticks


def plot_panel(ax, sub, val_unadj, lo_unadj, hi_unadj, val_adj, lo_adj, hi_adj,
                lims, ticks, null_ref=None, log=False, title=None, row_color=None):
    for row in sub.itertuples():
        c = row_color or row.color
        ax.errorbar(getattr(row, val_unadj), getattr(row, val_adj),
                     xerr=[[getattr(row, val_unadj) - getattr(row, lo_unadj)],
                           [getattr(row, hi_unadj) - getattr(row, val_unadj)]],
                     yerr=[[getattr(row, val_adj) - getattr(row, lo_adj)],
                           [getattr(row, hi_adj) - getattr(row, val_adj)]],
                     fmt='o', color=c, ecolor=c, markersize=7, capsize=3, elinewidth=1.2, zorder=3)

    # lims/ticks are precomputed once per metric (column) from the full
    # 22-pair set, and passed in identical across all LF rows -- x and y use
    # the same fixed tick list too, so every panel in a column reads off the
    # same shared scale.
    if log:
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))

    ax.plot(lims, lims, linestyle='--', color=IDENTITY_COLOR, linewidth=1.2, zorder=1)
    if null_ref is not None:
        ax.axvline(null_ref, color='black', linewidth=0.8, zorder=1)
        ax.axhline(null_ref, color='black', linewidth=0.8, zorder=1)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, which='major', color='#e5e4dc', linewidth=0.6, zorder=0)
    if title:
        ax.set_title(title, fontsize=TITLE_FONT_SIZE, pad=10)

    texts = [ax.text(getattr(row, val_unadj), getattr(row, val_adj), row.label,
                      fontsize=LABEL_FONT_SIZE, color='black', zorder=4)
             for row in sub.itertuples()]
    adjust_text(texts, ax=ax, x=sub[val_unadj].tolist(), y=sub[val_adj].tolist(),
                arrowprops=dict(arrowstyle='-', color='#999999', lw=0.5),
                expand_points=(1.6, 1.8), expand_text=(1.1, 1.2), force_text=(0.5, 0.7))


# %%
# one shared (lims, ticks) per metric/column, from the full 22-pair range --
# every LF row in that column plots on the identical x = y scale
col_lims_ticks = []
for (vu, lu, hu, va, la, ha, null_ref, log, title, xlabel, ylabel) in METRICS:
    lo = min(df[lu].min(), df[la].min())
    hi = max(df[hu].max(), df[ha].max())
    col_lims_ticks.append(compute_lims_and_ticks(lo, hi, log))

n_rows = len(sig_lfs)
fig, axes = plt.subplots(n_rows, 3, figsize=(15, 4.6 * n_rows))

for r, lf in enumerate(sig_lfs):
    sub = df.loc[df['LF'] == lf].reset_index(drop=True)
    for c, (vu, lu, hu, va, la, ha, null_ref, log, title, xlabel, ylabel) in enumerate(METRICS):
        ax = axes[r, c]
        lims, ticks = col_lims_ticks[c]
        plot_panel(ax, sub, vu, lu, hu, va, la, ha, lims, ticks, null_ref=null_ref, log=log,
                   title=title if r == 0 else None, row_color=LF_COLORS[lf])
        if r == n_rows - 1:
            ax.set_xlabel(xlabel)
        if c == 0:
            ax.set_ylabel(ylabel)
    # colored row tag, left of the first column, naming which LF this row is
    axes[r, 0].text(-0.42, 0.5, lf, transform=axes[r, 0].transAxes, ha='center', va='center',
                     rotation=90, fontsize=TITLE_FONT_SIZE, fontweight='bold', color=LF_COLORS[lf])

legend_handles = [Line2D([0], [0], linestyle='--', color=IDENTITY_COLOR, linewidth=1.2, label='y = x (no change)')]
fig.legend(handles=legend_handles, loc='lower center', ncol=1,
           bbox_to_anchor=(0.5, -0.012), frameon=False, fontsize=BASE_FONT_SIZE)

fig.suptitle('Effect of adjusting for multiple gestation on the 22 FDR-significant PRS × LF pairs, by latent factor',
             fontsize=TITLE_FONT_SIZE + 1, y=1.005)
fig.tight_layout(rect=(0.02, 0.02, 1, 1))

for ext in ('pdf', 'png'):
    out_path = os.path.join(OUT_DIR, f'adjustment_comparison_rank{RANK}_by_lf.{ext}')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Wrote {out_path}")
plt.close(fig)
