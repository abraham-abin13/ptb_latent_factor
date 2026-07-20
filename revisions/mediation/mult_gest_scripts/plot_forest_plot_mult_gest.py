#!/usr/bin/env python3
#
# PROTOTYPE -- not yet wired into interpret_mediation_results.py.
#
# Two-panel forest plot of FDR-surviving PRS x LF pairs (pass_nie_fdr ==
# True), faceted into one row-block per latent factor (row-block height
# proportional to how many pairs that LF has), so each LF's pairs are fully
# self-contained rather than sharing one long y-axis.
#   Left column  -- a-path (Step 0): alpha1 (LF ~ PRS + basec), linear scale,
#                   reference line at 0. Only the FDR-surviving pairs are
#                   shown (not the full 64-PRS grid), so the two columns read
#                   as one continuous decomposition per pair.
#   Right column -- mediation (Steps 1-2): NIE (bold, primary) and NDE
#                   (muted, secondary) as point + 95% CI whiskers, odds ratio
#                   (log scale), reference line at OR = 1.
#
# Variant of plot_forest_plot.py: reads/writes results/rank_33_mult_gest/
# (rank-33 mediation analysis + the multiple_gestation covariate) instead of
# results/rank_<rank>/.
#
# Usage: python3 plot_forest_plot_mult_gest.py

# %% 
import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
# %matplotlib inline
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from statsmodels.stats.multitest import multipletests

sys.path.append('/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb')
from helper_prs import load_all_prs_data

import matplotlib
import matplotlib.font_manager as font_manager
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

ARIAL_FONT_PATH = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/Arial.ttf"
font_manager.fontManager.addfont(str(ARIAL_FONT_PATH))
arial_font = font_manager.FontProperties(fname=str(ARIAL_FONT_PATH)).get_name()
matplotlib.rcParams['font.family'] = arial_font
matplotlib.rcParams['font.sans-serif'] = [arial_font]



RANK =  33
ALPHA = 0.05

MEDIATION_DIR = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mediation"
RESULTS_DIR = os.path.join(MEDIATION_DIR, "results", "rank_33_mult_gest")
OUT_DIR = os.path.join(RESULTS_DIR, "interpretation", "forest_plot")
os.makedirs(OUT_DIR, exist_ok=True)

APATH_COLOR = '#4a3aa7'  # a-path panel: single accent color (violet)
NIE_COLOR = '#2a78d6'    # mediation panel primary series: strong accent (blue)
NDE_COLOR = '#898781'    # mediation panel secondary series: muted gray
TRAIT_ID_COLOR = '#898781'  # y-tick label: muted gray for the "(PGS**)" id suffix
ROW_DODGE = 0.17         # vertical offset between the NIE and NDE marker within a row
BASE_FONT_SIZE = 8
TITLE_FONT_SIZE = 8

plt.rcParams.update({
    'font.size': BASE_FONT_SIZE,
    'axes.labelsize': BASE_FONT_SIZE,
    'xtick.labelsize': BASE_FONT_SIZE,
    'ytick.labelsize': BASE_FONT_SIZE,
    'legend.fontsize': BASE_FONT_SIZE,
    'legend.title_fontsize': TITLE_FONT_SIZE,
    'axes.titlesize': TITLE_FONT_SIZE,
    'figure.titlesize': TITLE_FONT_SIZE,
})

MED_TICK_CANDIDATES = ([0.1, 0.15, 0.2, 0.25, 0.33, 0.4] + [round(0.5 + 0.1 * i, 2) for i in range(16)]
                       + [2.5, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64])

# %% 
def lf_sort_key(lf):
    return int(lf.replace('LF', ''))


def draw_two_color_ytick_labels(fig, ax, lf, lf_color, sub, fontsize=BASE_FONT_SIZE, gap=0.02):
    # matplotlib tick labels can't mix colors within one string, so "LF01",
    # " -- trait ", and "(PGS**)" are drawn as separate Text artists, chained
    # right-to-left off of each other's measured width (needs a renderer, so
    # call only after the figure's final layout is settled). Returns the
    # created artists so the caller can measure how far left they extend, to
    # place the shared y-axis label without overlapping them.
    renderer = fig.canvas.get_renderer()
    trans = ax.get_yaxis_transform()  # x in axes fraction, y in data coords
    artists = []
    for row in sub.itertuples():
        if isinstance(row.label_trait, str):
            t_id = ax.text(-gap, row.Index, f"({row.Trait_ID})", transform=trans,
                            ha='right', va='center', fontsize=fontsize, color=TRAIT_ID_COLOR, clip_on=False)
            x0 = trans.inverted().transform(t_id.get_window_extent(renderer=renderer))[0, 0]
            t_rest = ax.text(x0, row.Index, f" -- {row.label_trait} ", transform=trans,
                              ha='right', va='center', fontsize=fontsize, color='black', clip_on=False)
            artists.extend([t_id, t_rest])
        else:
            t_rest = ax.text(-gap, row.Index, f" -- {row.Trait_ID}", transform=trans,
                              ha='right', va='center', fontsize=fontsize, color='black', clip_on=False)
            artists.append(t_rest)
        x0 = trans.inverted().transform(t_rest.get_window_extent(renderer=renderer))[0, 0]
        t_lf = ax.text(x0, row.Index, lf, transform=trans, ha='right', va='center',
                        fontsize=fontsize, color=lf_color, clip_on=False)
        artists.append(t_lf)
    return artists

# %%
# ---- load + filter to FDR-surviving pairs ----
mediation = pd.read_csv(os.path.join(RESULTS_DIR, "mediation_results.csv"))

# mediation_analysis.R only BH-corrects NIE_p (its own FDR family, see
# pass_nie_fdr); NDE_p is left raw. Correct it here ourselves rather than
# rerunning the (hour-long, 10k-bootstrap) R pipeline: mediation_results.csv
# already holds one row per a-path-gated pair -- the same family R would use
# -- so BH over this file's NDE_p column reproduces what pass_nde_fdr would
# have been had the R script computed it.
mediation['NDE_p_fdr'] = pd.NA
ok = mediation['NDE_p'].notna()
mediation.loc[ok, 'NDE_p_fdr'] = multipletests(mediation.loc[ok, 'NDE_p'], method='fdr_bh')[1]
mediation['pass_nde_fdr'] = mediation['NDE_p_fdr'].notna() & (mediation['NDE_p_fdr'] < ALPHA)

sig = mediation.loc[mediation['pass_nie_fdr'] == True].copy()
if sig.empty:
    sys.exit(f"No pairs with pass_nie_fdr == True in rank_33_mult_gest's mediation_results.csv")

# bring in the a-path (Step 0) alpha1 + CI for these same pairs
apath = pd.read_csv(os.path.join(RESULTS_DIR, "apath_results.csv"))
sig = sig.merge(apath[['PRS', 'LF', 'alpha1', 'ci_lo', 'ci_hi']]
                .rename(columns={'alpha1': 'apath_alpha1', 'ci_lo': 'apath_ci_lo', 'ci_hi': 'apath_ci_hi'}),
                on=['PRS', 'LF'], how='left')

_, meta_df, _ = load_all_prs_data()
sig['Trait_ID'] = sig['PRS'].str.replace('^PRS_', '', regex=True)
sig = sig.merge(meta_df[['Trait_ID', 'Trait_Category', 'Specific_Trait_Category']],
                on='Trait_ID', how='left')


def row_trait_label(r):
    trait = r.Specific_Trait_Category if isinstance(r.Specific_Trait_Category, str) else r.Trait_Category
    return trait if isinstance(trait, str) else None


sig['label_trait'] = sig.apply(row_trait_label, axis=1)
sig['label'] = sig['LF'] + ' -- ' + sig.apply(
    lambda r: f"{r.label_trait} ({r.Trait_ID})" if isinstance(r.label_trait, str) else r.Trait_ID, axis=1)
# "type" a PRS is grouped by: the specific trait (T2DM, T1DM, BMI, ...),
# falling back to the broader trait category when no specific one is given
sig['type_group'] = sig['Specific_Trait_Category'].fillna(sig['Trait_Category'])

sig_lfs = sorted(sig['LF'].unique(), key=lf_sort_key)
_lf_cmap = plt.get_cmap('tab20' if len(sig_lfs) > 10 else 'tab10')
LF_COLORS = {lf: _lf_cmap(i % _lf_cmap.N) for i, lf in enumerate(sig_lfs)}

# rows sorted so all PRS of the same type sit together (ties broken by NIE,
# strongest first)
facets = {lf: sig.loc[sig['LF'] == lf].sort_values(['type_group', 'NIE'], ascending=[True, False])
                    .reset_index(drop=True)
          for lf in sig_lfs}
row_counts = [len(facets[lf]) for lf in sig_lfs]
n_total = sum(row_counts)

# global x-ranges shared across all facets, per column
apath_min = sig['apath_ci_lo'].min()
apath_max = sig['apath_ci_hi'].max()
apath_xlim = (apath_min - 0.1 * (apath_max - apath_min), apath_max + 0.1 * (apath_max - apath_min))
med_xlim = (0.8, 1.3)
med_ticks = [t for t in MED_TICK_CANDIDATES if med_xlim[0] <= t <= med_xlim[1]]


# %%
# ---- plot: one row-block per LF, height proportional to its pair count ----
fig, axes = plt.subplots(
    len(sig_lfs), 2, figsize=(6, 0.25 * n_total + 0.15 * len(sig_lfs) + 1),
    gridspec_kw={'width_ratios': [1, 1.4], 'height_ratios': row_counts, 'hspace': 0.1, 'wspace': 0.12},
    squeeze=False)

ylabel_jobs = []  # (ax_a, lf, sub) -- drawn after layout settles, see draw_two_color_ytick_labels
for i, lf in enumerate(sig_lfs):
    sub = facets[lf]
    m = len(sub)
    ax_a, ax_m = axes[i, 0], axes[i, 1]

    # left: a-path alpha1
    ax_a.axvline(0, color='black', linestyle='-', linewidth=1, zorder=1)
    for row in sub.itertuples():
        ax_a.errorbar(row.apath_alpha1, row.Index,
                       xerr=[[row.apath_alpha1 - row.apath_ci_lo], [row.apath_ci_hi - row.apath_alpha1]],
                       fmt='o', color=APATH_COLOR, ecolor=APATH_COLOR, markersize=6, capsize=3, zorder=3)
    ax_a.set_yticks(sub.index)
    ax_a.set_yticklabels([])
    ax_a.tick_params(axis='y', length=0)
    ax_a.invert_yaxis()
    ax_a.set_ylim(m - 0.5, -0.5)
    ax_a.set_xlim(apath_xlim)
    ax_a.grid(axis='x', which='major', color='#c3c2b7', linewidth=0.6, zorder=0)
    ax_a.tick_params(axis='x', labelbottom=(i == len(sig_lfs) - 1))
    ylabel_jobs.append((ax_a, lf, sub))

    # right: mediation NIE (primary) + NDE (secondary)
    ax_m.axvline(1.0, color='black', linestyle='--', linewidth=1.6, zorder=1)
    for row in sub.itertuples():
        ax_m.errorbar(row.NIE, row.Index - ROW_DODGE,
                       xerr=[[row.NIE - row.NIE_ci_lo], [row.NIE_ci_hi - row.NIE]],
                       fmt='o', color=NIE_COLOR, ecolor=NIE_COLOR, markersize=6, capsize=3, zorder=3)
        ax_m.errorbar(row.NDE, row.Index + ROW_DODGE,
                       xerr=[[row.NDE - row.NDE_ci_lo], [row.NDE_ci_hi - row.NDE]],
                       fmt='o', color=NDE_COLOR, ecolor=NDE_COLOR,
                       markerfacecolor=NDE_COLOR if row.pass_nde_fdr else 'none',
                       markeredgecolor=NDE_COLOR, markersize=5, capsize=3,
                       alpha=0.7, zorder=2)
    ax_m.set_yticks([])
    ax_m.set_ylim(m - 0.5, -0.5)
    ax_m.set_xscale('log')
    ax_m.set_xlim(med_xlim)
    ax_m.set_xticks(med_ticks)
    ax_m.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax_m.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_m.grid(axis='x', which='major', color='#c3c2b7', linewidth=0.6, zorder=0)
    ax_m.tick_params(axis='x', labelbottom=(i == len(sig_lfs) - 1))

    if i == 0:
        ax_a.text(0, 1.15, 'Model 1', transform=ax_a.transAxes, fontsize=TITLE_FONT_SIZE, color=APATH_COLOR)
        ax_m.text(0, 1.15, 'Model 2', transform=ax_m.transAxes, fontsize=TITLE_FONT_SIZE, color=NIE_COLOR)
    if i == len(sig_lfs) - 1:
        ax_a.set_xlabel('LF change per 1 SD increase in PRS')
        ax_m.set_xlabel('PTB OR per 1 SD increase in PRS')

legend_handles = [
    Line2D([0], [0], marker='o', color=NIE_COLOR, linestyle='', markersize=7,
           label=f'Indirect Effect (FDR p < {ALPHA})'),
    Line2D([0], [0], marker='o', color=NDE_COLOR, markerfacecolor=NDE_COLOR,
           markeredgecolor=NDE_COLOR, linestyle='', markersize=6, alpha=0.7,
           label=f'Direct Effect (FDR p < {ALPHA})'),
    Line2D([0], [0], marker='o', color=NDE_COLOR, markerfacecolor='none',
           markeredgecolor=NDE_COLOR, linestyle='', markersize=6, alpha=0.7,
           label='Direct Effect (n.s.)'),
]
axes[0, 1].legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(1.02, 1.0), framealpha=0.9)

# fig.suptitle(f'Effect of Latent Factor as a Mediator on Preterm Birth', fontsize=TITLE_FONT_SIZE)
fig.tight_layout(rect=(0.16, 0, 1, 0.97))

# two-color y-tick labels need final axes positions + a renderer, so this
# runs after tight_layout rather than inside the main per-facet loop above
fig.canvas.draw()
ytick_artists = []
for ax_a, lf, sub in ylabel_jobs:
    ytick_artists.extend(draw_two_color_ytick_labels(fig, ax_a, lf, LF_COLORS[lf], sub))

# the shared y-axis label's x-position can't be chosen up front: it must sit
# left of whichever two-color ytick label is longest, and that width is only
# known once they're drawn above. Measure their actual leftmost extent
# (display coords) and place the label just outside of it.
renderer = fig.canvas.get_renderer()
min_x_disp = min(t.get_window_extent(renderer=renderer).x0 for t in ytick_artists)
label_x = fig.transFigure.inverted().transform((min_x_disp, 0))[0] - 0.02
fig.text(label_x, 0.5, 'Latent Factor & Polygenic Risk Score',
         va='center', rotation='vertical', fontsize=BASE_FONT_SIZE)

out_path = os.path.join(OUT_DIR, f'manu_forest_plot_rank{RANK}_mult_gest.pdf')
fig.savefig(out_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"Wrote {out_path}")
print(f"{n_total} pairs across {len(sig_lfs)} LFs: {sig_lfs} (row counts: {row_counts})")
