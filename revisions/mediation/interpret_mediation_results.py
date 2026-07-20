#!/bin/python
#
# Interprets the PRS -> LF -> PTB mediation results (mediation_analysis.R
# outputs): annotates the a-path-gated PRS x LF pairs with PRS trait
# metadata (what each PRS actually measures), and profiles the LFs involved
# in those pairs along three axes -- temporal (when relative to delivery),
# phecode-chapter (what kind of comorbidity), and individual-level weights
# (heatmap, annotated by PTB status) -- to help interpret what the mediating
# factors represent clinically.
#
# Usage: python3 interpret_mediation_results.py [rank]  (default 20)
#
# Inputs: results/rank_<rank>/{apath_results,mediation_results,evalue_results,
#   mediation_input}.csv, the configured-rank predelivery phecode/time factor
#   matrices, phecode_definitions1.2.csv (phecode -> chapter/category), and
#   helper_prs.load_all_prs_data()'s PRS trait metadata.
#
# Outputs (results/rank_<rank>/interpretation/):
#   significant_pairs_annotated.csv, phecode_chapter_profile.{csv,png,pdf},
#   top_phecodes_by_lf.csv, temporal_profile.{png,pdf},
#   manhattan_top_phecodes{,_manuscript}.{png,pdf},
#   individual_weights_heatmap.{png,pdf}, interpretation_summary.md
#
# All plots are saved as both PNG and PDF (same basename, different
# extension). individual_weights_heatmap is built entirely from imshow(),
# which is inherently raster -- its PDF embeds a bitmap the same as any
# other imshow-based figure, there is no separate vector version to speak of.

# %%
import os
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from adjustText import adjust_text
from statsmodels.stats.multitest import multipletests
plt.rcParams['font.family'] = 'Arimo'  # Arial not installed on this machine (no sudo);
                                        # Arimo is Google's metrically-compatible, open-licensed Arial substitute

sys.path.append('/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb')
from helper_prs import load_all_prs_data

# ---- PATHS ----
AVAILABLE_RANKS = [5, 10, 15, 20, 25, 30, 35]
RANK=33


MEDIATION_DIR = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mediation"
RESULTS_DIR = os.path.join(MEDIATION_DIR, "results", f"rank_{RANK}")
OUT_DIR = os.path.join(RESULTS_DIR, "interpretation")
PRS_HARMONIZE = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mult_gestations/ptb_prs_assoc/results/2026-07-05_or_comparison_scatter.tsv"

LF_DIR = ("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/"
          f"tensor_decomp/decomposed_tensors/predelivery/multiway_rank_{RANK}")
if not os.path.isdir(LF_DIR):
    sys.exit(f"No decomposition found for rank={RANK} at {LF_DIR}.\n"
              f"Available ranks: {AVAILABLE_RANKS}")

os.makedirs(OUT_DIR, exist_ok=True)

PHECODE_AXIS_FILE = ("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/"
                      "split_input_ml/data/full_data/"
                      "phecode_axis_preterm_term_all_race_icd9_no_preg_within_5yr.pickle")
BINNED_YEARS_AXIS_FILE = ("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/"
                          "split_input_ml/data/predelivery_data/binned_years_axis.pickle")
PHECODE_DEFS_FILE = ("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/"
                      "mult_gestations/data/phecode_definitions1.2.csv")

ALPHA = 0.05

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

# ---- Manhattan-plot-of-top-phecodes constants ----
MANHATTAN_TOP_N = 10   # per-LF candidate pool before the zero-loading filter
MANHATTAN_LABEL_TOP_N = 5  # of each LF's plotted phecodes, label this many (highest-loading first)
MANHATTAN_ZERO_EPS = 1e-9  # exclude phecodes whose loading is exactly (or numerically) zero
MANHATTAN_DODGE = 0.12     # horizontal spacing between LF dots stacked at the same phecode
MANHATTAN_LABEL_INK = '#0b0b0b'
MANHATTAN_BAND_COLOR = '#e1e0d9'
MANHATTAN_CHAPTER_RENAME = {
    'circulatory system': 'circulatory',
    'pregnancy complications': 'pregnancy',
}


def lf_to_v(lf_name):
    return f'V{int(lf_name.replace("LF", ""))}'


def save_fig_multi(fig, out_dir, basename, dpi=150, bbox_inches=None):
    """Save fig as both PNG and PDF under the same basename."""
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out_dir, f'{basename}.{ext}'), dpi=dpi, bbox_inches=bbox_inches)


def short_phecode_label(phenotype, max_len=28):
    if len(phenotype) <= max_len:
        return phenotype
    truncated = phenotype[:max_len]
    if ' ' in truncated:
        truncated = truncated[:truncated.rfind(' ')]
    return truncated + '…'


def build_manhattan_hits(phe_long, sig_lfs, top_n=MANHATTAN_TOP_N,
                          zero_eps=MANHATTAN_ZERO_EPS, dodge=MANHATTAN_DODGE):
    """Per-LF top-N nonzero-loading phecodes, laid out on a shared x-axis
    ordered by phecode number (chapters occupy contiguous phecode ranges by
    construction, so this groups chapters into contiguous blocks -- the same
    role chromosome position plays in a genomic Manhattan plot)."""
    top_rows = []
    for lf in sig_lfs:
        v = lf_to_v(lf)
        top = phe_long.nlargest(top_n, v)[['phecode', 'phenotype', 'category', v]].copy()
        top = top.rename(columns={v: 'loading'})
        top = top.loc[top['loading'].abs() > zero_eps]
        top.insert(0, 'LF', lf)
        top_rows.append(top)
    hits = pd.concat(top_rows, ignore_index=True)

    unique_phecodes = (hits[['phecode', 'category']]
                        .drop_duplicates()
                        .assign(_num=lambda d: d['phecode'].astype(float))
                        .sort_values('_num')
                        .reset_index(drop=True))
    x_of = {p: i for i, p in enumerate(unique_phecodes['phecode'])}
    hits['x'] = hits['phecode'].map(x_of)

    hits['_n_at_x'] = hits.groupby('x')['LF'].transform('count')
    hits['_rank_at_x'] = hits.groupby('x').cumcount()
    hits['x_dodged'] = hits['x'] + (hits['_rank_at_x'] - (hits['_n_at_x'] - 1) / 2) * dodge

    cats = unique_phecodes['category'].tolist()
    runs = []  # (category, start_idx, end_idx), contiguous by phecode-number construction
    start = 0
    for i in range(1, len(cats) + 1):
        if i == len(cats) or cats[i] != cats[start]:
            runs.append((cats[start], start, i - 1))
            start = i
    return hits, unique_phecodes, runs


def plot_manhattan_top_phecodes(hits, unique_phecodes, runs, sig_lfs, out_dir, basename,
                                 figsize=None, dpi=150, label_fontsize=7, chapter_fontsize=9,
                                 marker_size=50, title_fontsize=13, axis_label_fontsize=10,
                                 tick_label_fontsize=9, legend_fontsize=8,
                                 row_y=(-0.045, -0.08)):
    if figsize is None:
        figsize = (max(12, len(unique_phecodes) * 0.35), 6)
    fig, ax = plt.subplots(figsize=figsize)

    # alternating gray/white background band per chapter, purely for visual
    # grouping (not tied to any data threshold)
    for i, (cat, s, e) in enumerate(runs):
        if i % 2 == 0:
            ax.axvspan(s - 0.5, e + 0.5, color=MANHATTAN_BAND_COLOR, alpha=0.5, zorder=0)

    texts = []
    for lf in sig_lfs:
        sub = hits.loc[hits['LF'] == lf]
        ax.scatter(sub['x_dodged'], sub['loading'], color=LF_COLORS[lf], s=marker_size,
                   label=lf, edgecolor='white', linewidth=0.6, zorder=3)

        to_label = sub.nlargest(MANHATTAN_LABEL_TOP_N, 'loading')
        for r in to_label.itertuples():
            texts.append(ax.text(r.x_dodged, r.loading, short_phecode_label(r.phenotype),
                                  fontsize=label_fontsize, color=MANHATTAN_LABEL_INK))

    adjust_text(texts, x=hits['x_dodged'].values, y=hits['loading'].values, ax=ax,
                arrowprops=dict(arrowstyle='-', color='gray', lw=0.5))

    # no default numeric x-ticks; chapter boundaries are conveyed by the
    # alternating background bands instead of tick marks
    ax.set_xticks([])

    tick_pos = [(s + e) / 2 for _, s, e in runs]
    tick_labels = [MANHATTAN_CHAPTER_RENAME.get(cat, cat) for cat, _, _ in runs]
    ax.set_xticks(tick_pos, minor=True)
    ax.set_xticklabels([''] * len(tick_pos), minor=True)
    ax.tick_params(axis='x', which='minor', length=0)

    # horizontal chapter labels, staggered across rows (in axes-fraction y, so
    # the stagger depth doesn't depend on the data's y-range) so adjacent
    # narrow chapters don't run into each other. A leader tick runs from the
    # axis down to each label, so the (possibly farther) later-row labels
    # still read as pointing at their chapter's midpoint.
    row_transform = ax.get_xaxis_transform()
    n_rows = len(row_y)
    for i, (x, label) in enumerate(zip(tick_pos, tick_labels)):
        y = row_y[i % n_rows]
        ax.plot([x, x], [0, y], transform=row_transform, color='#898781',
                linewidth=0.8, clip_on=False, zorder=1)
        ax.text(x, y, label, transform=row_transform, ha='center', va='top',
                fontsize=chapter_fontsize)

    # x-axis label placed below the deepest staggered chapter-label row
    ax.text(0.5, min(row_y) - 0.05, 'Phecode Chapter', transform=ax.transAxes,
            ha='center', va='top', fontsize=axis_label_fontsize)

    ax.set_xlim(-1, len(unique_phecodes))
    ax.margins(y=0.15)
    ax.set_ylim(bottom=0)
    ax.set_ylabel('Factor loading', fontsize=axis_label_fontsize)
    ax.set_title(f'Top {MANHATTAN_TOP_N} Phecodes per Latent Factor\n', fontsize=title_fontsize)
    ax.tick_params(axis='y', labelsize=tick_label_fontsize)
    ax.legend(loc='upper left', framealpha=0.9, fontsize=legend_fontsize, markerscale=0.7,
              handletextpad=0.4, borderpad=0.4, labelspacing=0.3)
    fig.tight_layout()

    save_fig_multi(fig, out_dir, basename, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def plot_manhattan_top_phecodes_faceted(hits, unique_phecodes, runs, sig_lfs, out_dir, basename,
                                         figsize=None, dpi=150, label_fontsize=7, chapter_fontsize=9,
                                         marker_size=50, title_fontsize=13, axis_label_fontsize=10,
                                         tick_label_fontsize=9, facet_label_fontsize=9,
                                         row_y=(-0.045, -0.08), hspace=0.08):
    """Variant of plot_manhattan_top_phecodes with one row (subplot) per LF,
    sharing x/y axes, instead of one shared axis with color-dodged points --
    trades that version's single legend for directly comparable per-LF
    panels at a glance."""
    n_lfs = len(sig_lfs)
    if figsize is None:
        figsize = (max(12, len(unique_phecodes) * 0.35), 1.8 * n_lfs + 1)
    fig, axes = plt.subplots(n_lfs, 1, figsize=figsize, sharex=True, sharey=True, squeeze=False,
                              gridspec_kw={'hspace': hspace})
    axes = axes[:, 0]

    for ax, lf in zip(axes, sig_lfs):
        # alternating gray/white background band per chapter, purely for
        # visual grouping (not tied to any data threshold)
        for i, (cat, s, e) in enumerate(runs):
            if i % 2 == 0:
                ax.axvspan(s - 0.5, e + 0.5, color=MANHATTAN_BAND_COLOR, alpha=0.5, zorder=0)

        sub = hits.loc[hits['LF'] == lf]
        ax.scatter(sub['x'], sub['loading'], color=LF_COLORS[lf], s=marker_size,
                   edgecolor='white', linewidth=0.6, zorder=3)

        texts = [ax.text(r.x, r.loading, short_phecode_label(r.phenotype),
                          fontsize=label_fontsize, color=MANHATTAN_LABEL_INK)
                 for r in sub.nlargest(MANHATTAN_LABEL_TOP_N, 'loading').itertuples()]
        adjust_text(texts, x=sub['x'].values, y=sub['loading'].values, ax=ax,
                    arrowprops=dict(arrowstyle='-', color='gray', lw=0.5))

        # no default numeric x-ticks; chapter boundaries are conveyed by the
        # alternating background bands instead of tick marks
        ax.set_xticks([])
        ax.tick_params(axis='y', labelsize=tick_label_fontsize)
        ax.text(0.01, 0.92, lf, transform=ax.transAxes, ha='left', va='top',
                fontsize=facet_label_fontsize, color=LF_COLORS[lf], fontweight='bold')

    # chapter labels + boundary leader ticks only below the bottom-most
    # facet, staggered across rows same as plot_manhattan_top_phecodes
    ax_bottom = axes[-1]
    tick_pos = [(s + e) / 2 for _, s, e in runs]
    tick_labels = [MANHATTAN_CHAPTER_RENAME.get(cat, cat) for cat, _, _ in runs]
    ax_bottom.set_xticks(tick_pos, minor=True)
    ax_bottom.set_xticklabels([''] * len(tick_pos), minor=True)
    ax_bottom.tick_params(axis='x', which='minor', length=0)

    row_transform = ax_bottom.get_xaxis_transform()
    n_rows = len(row_y)
    for i, (x, label) in enumerate(zip(tick_pos, tick_labels)):
        y = row_y[i % n_rows]
        ax_bottom.plot([x, x], [0, y], transform=row_transform, color='#898781',
                       linewidth=0.8, clip_on=False, zorder=1)
        ax_bottom.text(x, y, label, transform=row_transform, ha='center', va='top',
                       fontsize=chapter_fontsize)
    ax_bottom.text(0.5, min(row_y) - 0.05, 'Phecode Chapter', transform=ax_bottom.transAxes,
                   ha='center', va='top', fontsize=axis_label_fontsize)

    # x/y limits set once and shared (sharex/sharey=True) across every row;
    # the y-max must come from the full (all-LF) data, not whichever row's
    # own subset happens to sit on axes[0], so every panel is on equal footing
    axes[0].set_xlim(-1, len(unique_phecodes))
    axes[0].set_ylim(0, hits['loading'].max() * 1.15)

    fig.supylabel('Factor loading', fontsize=axis_label_fontsize)
    fig.suptitle(f'Top {MANHATTAN_TOP_N} Phecodes per Latent Factor', fontsize=title_fontsize)
    fig.tight_layout()
    fig.subplots_adjust(hspace=hspace)  # tight_layout() recomputes spacing, undoing gridspec_kw above

    save_fig_multi(fig, out_dir, basename, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


# %%
###
###    LOAD MEDIATION RESULTS + PRS METADATA
###
apath = pd.read_csv(os.path.join(RESULTS_DIR, "apath_results.csv"))
mediation = pd.read_csv(os.path.join(RESULTS_DIR, "mediation_results.csv"))
evalue = pd.read_csv(os.path.join(RESULTS_DIR, "evalue_results.csv"))


# - harmonize PRS included in mediation analysis w/ earlier analysis
harmon_prs_df = pd.read_csv(PRS_HARMONIZE, sep='\t')
uniq_prs_ids = ["PRS_" + x for x in harmon_prs_df['Trait_ID'].unique()]

# apath['PRS'].nunique() # 64 
# evalue['PRS'].nunique() # 64 
# missing_ids = set(apath["PRS"].unique()).difference(uniq_prs_ids)
# mediation['PRS'].isin(missing_ids).sum() - # 0 
# no need to rerun the rest of the script - the two removed PRS are only in a-path

# keep only uniq_prs_ids for remaining analysis 
apath = apath.loc[apath['PRS'].isin(uniq_prs_ids)]

# save updated apath file 
apath.to_csv(os.path.join(RESULTS_DIR, "apath_results_harmonized.csv"), index=False)

# bootstrap p-values that landed exactly on 0 (no bootstrap replicate crossed
# the null) are floored to 2/nboot -- the smallest nonzero p resolvable at
# that bootstrap size -- then FDR-corrected fresh, since NIE_p_fdr as loaded
# was computed against the unfloored (anti-conservative) zeros. prop_mediated_p
# is left as-is.
BOOTSTRAP_P_COLS = ['NDE_p', 'NIE_p', 'TE_p']
for p_col in BOOTSTRAP_P_COLS:
    zero_mask = mediation[p_col] == 0
    mediation.loc[zero_mask, p_col] = 2 / mediation.loc[zero_mask, 'nboot']
    mediation[f'{p_col}_fdr'] = multipletests(mediation[p_col], method='fdr_bh')[1]
mediation['pass_nie_fdr'] = mediation['NIE_p_fdr'] < ALPHA
mediation['pass_nde_fdr'] = mediation['NDE_p_fdr'] < ALPHA

_, meta_df, _ = load_all_prs_data()

apath_gated = apath.loc[apath['pass_apath_gate']].copy()
sig = apath_gated.merge(mediation, on=['PRS', 'LF'], how='left', suffixes=('_apath', ''))
sig = sig.merge(evalue[['PRS', 'LF', 'evalue_point', 'evalue_ci']], on=['PRS', 'LF'], how='left')

sig['Trait_ID'] = sig['PRS'].str.replace('^PRS_', '', regex=True)
sig = sig.merge(meta_df, on='Trait_ID', how='left')

col_order = [
    'PRS', 'Trait_Category', 'Specific_Trait_Category', 'Consortia', 'LF',
    'alpha1', 'p_value', 'p_fdr', 'pass_apath_gate',
    'NDE', 'NDE_ci_lo', 'NDE_ci_hi', 'NDE_p', 'NDE_p_fdr',
    'NIE', 'NIE_ci_lo', 'NIE_ci_hi', 'NIE_p', 'NIE_p_fdr', 'pass_nie_fdr',
    'TE', 'TE_ci_lo', 'TE_ci_hi', 'TE_p', 'TE_p_fdr',
    'prop_mediated', 'prop_mediated_ci_lo', 'prop_mediated_ci_hi',
    'evalue_point', 'evalue_ci',
]
sig = sig.loc[:, col_order].sort_values(['LF', 'PRS']).reset_index(drop=True)
sig.to_csv(os.path.join(OUT_DIR, 'significant_pairs_annotated.csv'), index=False)

sig_lfs = sorted(sig['LF'].unique(), key=lambda x: int(x.replace('LF', '')))
nie_survivor_lfs = sorted(sig.loc[sig['pass_nie_fdr'] == True, 'LF'].unique(),
                           key=lambda x: int(x.replace('LF', '')))

print(f"a-path-gated pairs: {sig.shape[0]}, unique LFs: {sig_lfs}")
print(f"LFs with >=1 NIE-FDR survivor: {nie_survivor_lfs}")

# fixed LF -> color mapping, reused across every plot below so a given LF is
# always the same color regardless of which figure it appears in
_lf_cmap = plt.get_cmap('tab20' if len(sig_lfs) > 10 else 'tab10')
LF_COLORS = {lf: _lf_cmap(i % _lf_cmap.N) for i, lf in enumerate(sig_lfs)}

# ---- PIPELINE SUMMARY: how many pairs tested/passed/errored at each step ----
n_prs, n_lf = apath['PRS'].nunique(), apath['LF'].nunique()
n_apath_tested = apath.shape[0]
n_apath_pass = int((apath['pass_apath_gate'] == True).sum())

n_mediation_tested = mediation.shape[0]
n_mediation_errors = int(mediation['error'].notna().sum())
n_mediation_fit = n_mediation_tested - n_mediation_errors
n_nie_pass = int((mediation['pass_nie_fdr'] == True).sum())
mediation_errors = mediation.loc[mediation['error'].notna(), ['PRS', 'LF', 'error']]

print(f"a-path: {n_apath_tested} pairs tested ({n_prs} PRS x {n_lf} LF), "
      f"{n_apath_pass} passed BH-FDR < {ALPHA} (a-path step does not track "
      f"per-pair fit errors -- an lm() failure there halts the R script "
      f"rather than producing a partial row)")
print(f"mediation: {n_mediation_tested} a-path-gated pairs sent to cmest, "
      f"{n_mediation_fit} fit without error, {n_mediation_errors} errored, "
      f"{n_nie_pass} of the fit pairs' NIE passed its own BH-FDR < {ALPHA}")
if n_mediation_errors > 0:
    print("cmest errors:")
    for r in mediation_errors.itertuples():
        print(f"  {r.PRS} x {r.LF}: {r.error}")

# %%
###
###    TEMPORAL PROFILE
###
binned_years = pickle.load(open(BINNED_YEARS_AXIS_FILE, 'rb'))
time_fmatrix = pd.read_csv(os.path.join(LF_DIR, f'rank_{RANK}_time_since_delivery_factors_phe_ortho.csv'))
time_fmatrix.index = binned_years

TEMPORAL_FONT_SIZE = 6
with plt.rc_context({
    'font.size': TEMPORAL_FONT_SIZE,
    'axes.labelsize': TEMPORAL_FONT_SIZE,
    'axes.titlesize': TEMPORAL_FONT_SIZE,
    'xtick.labelsize': TEMPORAL_FONT_SIZE,
    'ytick.labelsize': TEMPORAL_FONT_SIZE,
    'legend.fontsize': TEMPORAL_FONT_SIZE,
    'legend.title_fontsize': TEMPORAL_FONT_SIZE,
    'figure.titlesize': TEMPORAL_FONT_SIZE,
}):
    fig, ax = plt.subplots(figsize=(3.5, 2))
    for lf in sig_lfs:
        style = '-' if lf in nie_survivor_lfs else '--'
        ax.plot(time_fmatrix.index, time_fmatrix[lf_to_v(lf)], style, marker='o', label=lf,
                 color=LF_COLORS[lf], linewidth=0.8, markersize=1)
    ax.set_xlabel('Years relative to delivery (0 = delivery)')
    ax.set_ylabel('Factor Weights')
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    ax.set_title('Temporal trajectories of Latent Factors')
    ax.legend()
    fig.tight_layout()
    save_fig_multi(fig, OUT_DIR, 'temporal_profile', dpi=150)
    plt.close(fig)

peak_year = {lf: time_fmatrix[lf_to_v(lf)].idxmax() for lf in sig_lfs}

# %%
###
###    PHECODE CHAPTER PROFILE
###
phe_labels = pickle.load(open(PHECODE_AXIS_FILE, 'rb'))
phe_fmatrix = pd.read_csv(os.path.join(LF_DIR, f'rank_{RANK}_phecode_factors_phe_ortho.csv'))
phe_fmatrix.index = phe_labels

phecode_defs = pd.read_csv(PHECODE_DEFS_FILE, dtype=str)
phecode_defs['phecode'] = phecode_defs['phecode'].astype(str)
phecode_defs = phecode_defs.set_index('phecode')[['phenotype', 'category']]

phe_long = phe_fmatrix.copy()
phe_long.index.name = 'phecode'
phe_long = phe_long.reset_index().merge(phecode_defs.reset_index(), on='phecode', how='left')
assert phe_long['category'].isna().sum() == 0, "some phecodes missing a chapter/category"

categories = sorted(phe_long['category'].dropna().unique())
category_profile = pd.DataFrame(index=sig_lfs, columns=categories, dtype=float)
for lf in sig_lfs:
    v = lf_to_v(lf)
    category_profile.loc[lf] = phe_long.groupby('category')[v].mean().reindex(categories)
category_profile.to_csv(os.path.join(OUT_DIR, 'phecode_chapter_profile.csv'))

fig, ax = plt.subplots(figsize=(12, 0.5 * len(sig_lfs) + 2))
im = ax.imshow(category_profile.values, aspect='auto', cmap='viridis', zorder=1)
ax.set_xticks(range(len(categories)))
ax.set_xticklabels(categories, rotation=45, ha='right')
ax.set_yticks(range(len(sig_lfs)))
ax.set_yticklabels(sig_lfs)
for tick_label, lf in zip(ax.get_yticklabels(), sig_lfs):
    tick_label.set_color(LF_COLORS[lf])
ax.set_xticks(np.arange(-0.5, len(categories), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(sig_lfs), 1), minor=True)
ax.grid(which='minor', color='#999999', linestyle='-', linewidth=1, zorder=2)
ax.tick_params(which='minor', bottom=False, left=False)
fig.colorbar(im, ax=ax, label='Mean phecode loading')
ax.set_title('Phecode-chapter profile of a-path-gated LFs')
fig.tight_layout()
save_fig_multi(fig, OUT_DIR, 'phecode_chapter_profile', dpi=150)
plt.close(fig)

top_cat = {lf: category_profile.loc[lf].astype(float).idxmax() for lf in sig_lfs}

top_rows = []
for lf in sig_lfs:
    v = lf_to_v(lf)
    top = phe_long.nlargest(15, v)[['phecode', 'phenotype', 'category', v]].copy()
    top = top.rename(columns={v: 'loading'})
    top.insert(0, 'LF', lf)
    top_rows.append(top)
top_phecodes_df = pd.concat(top_rows, ignore_index=True)
top_phecodes_df.to_csv(os.path.join(OUT_DIR, 'top_phecodes_by_lf.csv'), index=False)

# %%
###
###    MANHATTAN PLOT OF TOP PHECODES BY LF
###
manhattan_hits, manhattan_unique_phecodes, manhattan_runs = build_manhattan_hits(phe_long, sig_lfs)

# plot_manhattan_top_phecodes(
#     manhattan_hits, manhattan_unique_phecodes, manhattan_runs, sig_lfs,
#     out_dir=OUT_DIR, basename='manhattan_top_phecodes',
# )
# compact, print-resolution version sized for a manuscript figure
plot_manhattan_top_phecodes(
    manhattan_hits, manhattan_unique_phecodes, manhattan_runs, sig_lfs,
    out_dir=OUT_DIR, basename='manhattan_top_phecodes_manuscript',
    figsize=(3.5, 2), dpi=300, label_fontsize=3, chapter_fontsize=4.5, marker_size=12,
    title_fontsize=6, axis_label_fontsize=7, tick_label_fontsize=6, legend_fontsize=4,
    row_y=(-0.045, -0.085, -0.125),
)

# %%
# one row per LF, sharing x/y axes, instead of one shared axis with
# color-dodged points
plot_manhattan_top_phecodes_faceted(
    manhattan_hits, manhattan_unique_phecodes, manhattan_runs, sig_lfs,
    out_dir=OUT_DIR, basename='manhattan_top_phecodes_faceted',
    figsize=(3.5, 0.9 * len(sig_lfs)), dpi=300, label_fontsize=5, chapter_fontsize=4.5, marker_size=12,
    title_fontsize=6, axis_label_fontsize=6, tick_label_fontsize=6, facet_label_fontsize=6,
    row_y=(-0.045, -0.085, -0.125),
)

# %%
###
###    INDIVIDUAL WEIGHTS HEATMAP
###
input_df = pd.read_csv(os.path.join(RESULTS_DIR, 'mediation_input.csv'))
ind_df = input_df.loc[:, ['GRID', 'PTB'] + sig_lfs].copy()
ind_df['sort_key'] = ind_df[sig_lfs].mean(axis=1)
ind_df = ind_df.sort_values(['PTB', 'sort_key'], ascending=[True, False]).reset_index(drop=True)

fig, (ax_bar, ax_heat) = plt.subplots(
    1, 2, figsize=(2, 6), gridspec_kw={'width_ratios': [0.3, 10]})

ax_bar.imshow(ind_df[['PTB']].values, aspect='auto', cmap='coolwarm', vmin=0, vmax=1,
              interpolation='nearest')
ax_bar.set_xticks([0])
ax_bar.set_xticklabels(['PTB'], rotation=90)
ax_bar.set_yticks([])

vmax = np.nanpercentile(np.abs(ind_df[sig_lfs].values), 98)
im = ax_heat.imshow(ind_df[sig_lfs].values, aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                     interpolation='nearest')
ax_heat.set_xticks(range(len(sig_lfs)))
ax_heat.set_xticklabels(sig_lfs, rotation=45, ha='right')
for tick_label, lf in zip(ax_heat.get_xticklabels(), sig_lfs):
    tick_label.set_color(LF_COLORS[lf])
ax_heat.set_yticks([])
ax_heat.set_ylabel(f'Individuals (n={len(ind_df)}), sorted by PTB then mean LF weight')
fig.colorbar(im, ax=ax_heat, label='Standardized LF weight', shrink=0.5)
fig.suptitle('Individual-level weights on a-path-gated LFs\n(blue strip = term, red strip = preterm)')
fig.tight_layout()
save_fig_multi(fig, OUT_DIR, 'individual_weights_heatmap', dpi=150)
plt.close(fig)

# %%
###
###    INTERPRETATION SUMMARY (markdown)
###
lines = []
lines.append("# Interpreting the mediation results\n")
lines.append(f"{sig.shape[0]} PRS x LF pairs passed the a-path gate, spanning "
             f"{len(sig_lfs)} unique LFs: {', '.join(sig_lfs)}. "
             f"{len(nie_survivor_lfs)} of those LFs have at least one pair whose NIE "
             f"survives its own BH-FDR correction: {', '.join(nie_survivor_lfs)}.\n")

lines.append("## Pipeline overview\n")
lines.append(f"- **a-path gate**: {n_apath_tested} PRS x LF pairs tested "
             f"({n_prs} PRS x {n_lf} LF), {n_apath_pass} passed BH-FDR < {ALPHA}. "
             f"Per-pair fit errors are not tracked at this step -- an lm() failure "
             f"would halt the R script rather than produce a partial row.")
lines.append(f"- **Mediation (cmest)**: {n_mediation_tested} a-path-gated pairs run, "
             f"{n_mediation_fit} fit without error, {n_mediation_errors} errored, "
             f"{n_nie_pass} of the fit pairs' NIE passed its own BH-FDR < {ALPHA}.")
if n_mediation_errors > 0:
    err_list = "; ".join(
        f"{r.PRS} x {r.LF} ({str(r.error).replace(chr(10), ' ')})"
        for r in mediation_errors.itertuples()
    )
    lines.append(f"- cmest errors: {err_list}\n")
else:
    lines.append("- No cmest errors.\n")

trait_counts = (sig.loc[sig['pass_nie_fdr'] == True, 'Trait_Category']
                 .value_counts())
lines.append("## PRS trait categories among NIE-FDR survivors\n")
lines.append(trait_counts.to_frame('n_pairs').to_markdown() + "\n")

lines.append("## Per-LF profile\n")
for lf in sig_lfs:
    rows = sig.loc[sig['LF'] == lf]
    n_survive = int(rows['pass_nie_fdr'].sum())
    partners = (rows[['Trait_Category', 'Specific_Trait_Category']]
                .drop_duplicates()
                .apply(lambda r: f"{r['Trait_Category']} ({r['Specific_Trait_Category']})", axis=1)
                .tolist())
    nie_lo, nie_hi = rows['NIE'].min(), rows['NIE'].max()
    ev_lo, ev_hi = rows['evalue_point'].min(), rows['evalue_point'].max()
    lines.append(f"### {lf}")
    lines.append(f"- Paired with {rows.shape[0]} PRS ({n_survive} survive NIE-FDR): "
                 + "; ".join(sorted(set(partners))))
    lines.append(f"- NIE (odds ratio) range across partners: {nie_lo:.3f} - {nie_hi:.3f}")
    lines.append(f"- E-value (point estimate) range: {ev_lo:.2f} - {ev_hi:.2f}")
    lines.append(f"- Temporal peak: year {peak_year[lf]:+d} relative to delivery "
                 f"(0 = delivery year; predelivery data covers years -4..0)")
    lines.append(f"- Top phecode chapter: {top_cat[lf]} "
                 f"(mean loading {category_profile.loc[lf, top_cat[lf]]:.3f})")
    top3 = top_phecodes_df.loc[top_phecodes_df['LF'] == lf].head(3)
    top3_txt = "; ".join(f"{r.phenotype} ({r.category})" for r in top3.itertuples())
    lines.append(f"- Top 3 phecodes: {top3_txt}\n")

lines.append("## Files in this directory\n")
lines.append("- `significant_pairs_annotated.csv`: all a-path-gated pairs, PRS trait "
              "metadata, full NDE/NIE/TE/proportion-mediated + E-value columns.")
lines.append("- `temporal_profile.{png,pdf}`: LF loading by year relative to delivery.")
lines.append("- `phecode_chapter_profile.{csv,png,pdf}`: mean phecode loading per LF, "
              "summarized by the 17 standard phecode chapters.")
lines.append("- `top_phecodes_by_lf.csv`: top 15 individual phecodes per LF (with "
              "descriptions) for drilling into what a chapter-level bump represents.")
lines.append(f"- `manhattan_top_phecodes.{{png,pdf}}` (+ `_manuscript.{{png,pdf}}` "
              f"print-resolution variant): each LF's top {MANHATTAN_TOP_N} "
              f"nonzero-loading phecodes, plotted by chapter with the top "
              f"{MANHATTAN_LABEL_TOP_N} per LF labeled.")
lines.append("- `individual_weights_heatmap.{png,pdf}`: standardized LF weight per "
              "patient, sorted by PTB status then mean weight, to check whether "
              "preterm cases visibly cluster at high/low ends of these factors.")

with open(os.path.join(OUT_DIR, 'interpretation_summary.md'), 'w') as f:
    f.write("\n".join(lines) + "\n")

print(f"Wrote interpretation outputs to {OUT_DIR}")
