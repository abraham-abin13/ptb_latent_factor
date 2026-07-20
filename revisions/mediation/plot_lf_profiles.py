#!/bin/python
# This script will ...
#
#
#
# Abin Abraham
# created on: 2021-03-02 08:49:12

# %%
import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection


sys.path.append("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mediation")
from helper_analyze_ranks import latentAnalysis, latentWeights

DATE = datetime.now().strftime('%Y-%m-%d')

import matplotlib as mpl
mpl.rcParams.update(mpl.rcParamsDefault)
# %matplotlib inline

import matplotlib
import matplotlib.font_manager as font_manager
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

ARIAL_FONT_PATH = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/Arial.ttf"
font_manager.fontManager.addfont(str(ARIAL_FONT_PATH))
arial_font = font_manager.FontProperties(fname=str(ARIAL_FONT_PATH)).get_name()
matplotlib.rcParams['font.family'] = arial_font
matplotlib.rcParams['font.sans-serif'] = [arial_font]


### PATH
td_filepaths={
        "analysis_label": "predelivery",
        "input_tensor_file": "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/predelivery_data/tensor.pickle",
        "phe_axis_file": "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/full_data/phecode_axis_preterm_term_all_race_icd9_no_preg_within_5yr.pickle",
        "time_axis_file": "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/predelivery_data/binned_years_axis.pickle",
        "grid_axis_file": "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/predelivery_data/grids_axis.pickle",
        "lf_analysis_dir": "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/tensor_decomp/decomposed_tensors/predelivery",
        "fig_output_dir": "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mediation/results/rank_33/lf_profiles",
    }

OUTPUT_DIR=Path("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mediation/results/rank_33/lf_profiles")

short_phe_names_dict = {'circulatory system':'circulatory',
 'congenital anomalies':'congenital',
 'dermatologic':'dermatologic',
 'digestive':'digestive',
 'endocrine/metabolic':'endocrine',
 'genitourinary':'genitourinary',
 'hematopoietic':'hematopoietic',
 'infectious diseases':'infectious',
 'injuries & poisonings': 'injuries',
 'mental disorders':'mental health',
 'musculoskeletal':'musculoskeletal',
 'neoplasms':'neoplasms',
 'neurological':'neurological',
 'pregnancy complications':'pregnancy',
 'respiratory':'respiratory',
 'sense organs':'sensory',
 'symptoms':'symptoms'}

# %%
def get_top_selected_phecodes(pheno_lf_df, phe_df, lfs_to_plot, top_n_phecodes=10,
                              description_label_dict=None):
    """Return the top-weighted phecodes for selected latent factors with metadata."""
    if description_label_dict is None:
        description_label_dict = {}

    top_selected_phe_dfs = []
    phe_metadata_cols = [c for c in ['phenotype', 'description', 'group', 'xind'] if c in phe_df.columns]

    for lf in lfs_to_plot:
        lf_col = f"V{lf}"
        top_lf_phe_df = (
            pheno_lf_df.loc[:, ['phecodes', lf_col]]
            .nlargest(top_n_phecodes, lf_col)
            .rename(columns={lf_col: 'wt'})
            .copy()
        )
        top_lf_phe_df['latent_factor'] = lf_col
        top_lf_phe_df['rank'] = np.arange(1, top_lf_phe_df.shape[0] + 1)
        top_selected_phe_dfs.append(top_lf_phe_df)

    top_selected_phe_df = pd.concat(top_selected_phe_dfs, ignore_index=True)
    top_selected_phe_df = pd.merge(
        top_selected_phe_df,
        phe_df.loc[:, phe_metadata_cols],
        left_on='phecodes',
        right_on='phenotype',
        how='left',
    )

    if 'phenotype' in top_selected_phe_df.columns:
        top_selected_phe_df.drop(columns=['phenotype'], inplace=True)

    if 'description' in top_selected_phe_df.columns:
        top_selected_phe_df['description_short'] = (
            top_selected_phe_df['description'].map(description_label_dict)
            .fillna(top_selected_phe_df['description'])
        )

    keep_cols = [
        c for c in ['latent_factor', 'rank', 'phecodes', 'wt', 'description', 'description_short', 'group', 'xind']
        if c in top_selected_phe_df.columns
    ]
    return top_selected_phe_df.loc[:, keep_cols]


def plot_top_phe(pheno_lf_df, phe_df, lf_colname, lf_col_ind, pax,  patch_height, hide_xticks=True,label_top_n=False, top_marker_size=5, fontsize=6, chapter_fontsize=5):

    phe_merged_df = pd.merge(pheno_lf_df, phe_df, left_on='phecodes', right_on='phenotype')
    phe_df.sort_values('xind', inplace=True)

    cat_list = []
    cat_midpoint = []
    cat_minor = []
    for cat in phe_df['group'].unique():
        vals = phe_df.loc[phe_df['group']==cat, 'xind'].values
        midpoint = (np.min(vals) + np.max(vals))/2
        cat_list.append(cat)
        cat_midpoint.append(midpoint)
        cat_minor.append(np.min(vals))

    # update category label
    cat_list = [short_phe_names_dict[x] for x in cat_list]

    all_bool = phe_merged_df[lf_colname] !=0
    pax.scatter(phe_merged_df.loc[all_bool, 'xind'], phe_merged_df.loc[all_bool, lf_colname],  s=1,alpha=0.8, label='', color='gray', zorder=0)

    bool = top_phe_df['latent_factor'] == lf_colname
    top_plot_df = top_phe_df.loc[bool,:]

    y = top_plot_df.loc[:, 'wt']
    x = top_plot_df.loc[:, 'xind']
    pax.scatter(x, y,  s=top_marker_size, alpha=1, label=lf_colname, color=np.tile(lf_colors[lf_col_ind], (len(x),1)), zorder=2)

    if not label_top_n:
        # label the subplot with the chapter of its single top-weighted phecode,
        # placed just above that point
        top_row = top_plot_df.iloc[0]
        top_chapter = short_phe_names_dict[top_row['group']]
        label_ha = 'left' if top_row['xind'] < phe_df.shape[0] / 2 else 'right'
        pax.text(top_row['xind'], top_row['wt'] + patch_height * 0.05, top_chapter,
                 ha=label_ha, va='bottom', fontsize=chapter_fontsize, fontweight='bold', zorder=3)

    if label_top_n:
        top_phe_lf_df = top_phe_df.loc[
            top_phe_df['latent_factor']==lf_colname,
            ['xind', 'wt', 'phecodes', 'description']
        ].copy()
        top_phe_lf_df['description_short'] = (
            top_phe_lf_df['description'].map(top_phe_description_labels)
            .fillna(top_phe_lf_df['description'])
        )
        for_label_df = top_phe_lf_df.nlargest(label_top_n, 'wt').copy()
        annotation_fontsize = max(fontsize - 3, 4)
        y_offsets = np.linspace(5, 21, for_label_df.shape[0])
        for offset_i, (ind, row) in enumerate(for_label_df.iterrows()):
            label_ha = 'left' if row.xind < phe_df.shape[0] / 2 else 'right'
            x_offset = 4 if label_ha == 'left' else -4
            pax.annotate(
                row.description_short,
                xy=(row.xind, row.wt),
                xytext=(x_offset, y_offsets[offset_i]),
                textcoords='offset points',
                ha=label_ha,
                va='bottom',
                fontsize=annotation_fontsize,
                color=lf_colors[lf_col_ind],
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8),
                arrowprops=dict(arrowstyle='-', color=lf_colors[lf_col_ind], lw=0.3, alpha=0.8),
                annotation_clip=False,
                zorder=4,
            )

    pax.tick_params(axis="x", which="major", length=4)
    pax.set_xticks(cat_midpoint)
    pax.set_xticklabels(cat_list, rotation=90, ha='right', va='center', rotation_mode='anchor', fontsize=chapter_fontsize)
    if hide_xticks:
        pax.tick_params(axis='x', which='both', bottom=False,top=False,labelbottom=False)

    pax.tick_params(axis='y', labelsize=6 )
    pax.set_xlim(0, phe_df.shape[0])
    pax.set_ylim(0, patch_height)

    patches_1 = []
    patches_2 = []
    for i in np.arange(0, len(cat_minor)):

        if (i != (len(cat_minor)-1)):
            rect = mpatches.Rectangle(xy=(cat_minor[i], 0), width=cat_minor[i+1] - cat_minor[i], height=patch_height)
            if (i%2==0):
                patches_1.append(rect)
            else:
                patches_2.append(rect)

        elif i == (len(cat_minor)-1):
            rect = mpatches.Rectangle(xy=(cat_minor[i], 0), width=phe_df.shape[0] - cat_minor[i], height=patch_height)
            if (i%2==0):
                patches_1.append(rect)
            else:
                patches_2.append(rect)

    collection1 = PatchCollection(patches_1, color='lightgray', alpha=0.3, zorder=-1)
    collection2 = PatchCollection(patches_2, color='lightgray', alpha=0, zorder=-1)
    pax.add_collection(collection1)
    pax.add_collection(collection2)
    return pax


def phe_by_chapter(pheno_lf_df, phe_df, rank, lf_colors, fontsize=8, height=4, aspect=1.75, min_dot_size=1, max_dot_size=200):
    plt.subplots_adjust(left=0.3, top=1, bottom =0.3, right=0.95)

# %%
###
###    load data
###


rank=33
this_experiment = latentWeights(td_filepaths['phe_axis_file'],
            td_filepaths['grid_axis_file'],
            td_filepaths['time_axis_file'],
            td_filepaths['lf_analysis_dir'], rank,
            td_filepaths['fig_output_dir'],
            td_filepaths['analysis_label'])

# prepare variables
top_phe_df = this_experiment.get_top_n_phenotypes()
pheno_lf_df = this_experiment.pheno_lf_df
time_lf_df = this_experiment.time_lf_df
individ_lf_df = this_experiment.individ_lf_df
phe_df = this_experiment.phe_df
lf_colors = sns.color_palette("husl", rank)
analysis_label = this_experiment.analysis_label
lf_cols = [f"V{lf}" for lf in np.arange(1,rank+1)]


# %%
### SELECT LFS

lfs_to_plot = [1, 3, 4,6]
lf_cols = [f"V{lf}" for lf in lfs_to_plot]

_lf_cmap = plt.get_cmap('tab20' if len(lfs_to_plot) > 10 else 'tab10')
lf_colors = [_lf_cmap(i % _lf_cmap.N) for i in range(len(lfs_to_plot))]

### TOP PHECODES FOR SELECTED LATENT FACTORS
top_n_phecodes = 3
top_phe_description_labels = {
    'Early or threatened labor; hemorrhage in early pregnancy': 'Early/threatened labor',
    'Other conditions or status of the mother complicating pregnancy, childbirth, or the puerperium': 'Maternal complications',
    'Threatened premature labor': 'Threatened preterm labor',
    'Abdominal pain': 'Abdominal pain',
    'Overweight, obesity and other hyperalimentation': 'Obesity',
    'Obesity': 'Obesity',
    'Hemorrhage in early pregnancy': 'Early pregnancy hemorrhage',
    'Hemorrhage during pregnancy; childbirth and postpartum': 'Pregnancy hemorrhage',
    'Noninflammatory female genital disorders': 'Female genital disorders',
    'Morbid obesity': 'Morbid obesity',
    'Hypertension complicating pregnancy, childbirth, and the puerperium': 'Pregnancy hypertension',
    'Preeclampsia and eclampsia': 'Pre-/eclampsia',
    'Hypertension': 'Hypertension',
    'Essential hypertension': 'Essential hypertension',
    'Other hypertensive complications': 'Hypertensive complications',
    'Sleep apnea': 'Sleep apnea',
    'Hypertensive heart disease': 'Hypertensive heart disease',
    'Obstructive sleep apnea': 'Obstructive sleep apnea',
    'Spinal stenosis of lumbar region': 'Lumbar spinal stenosis',
    'Cancer of urinary organs (incl. kidney and bladder)': 'Urinary organ cancer',
    'Hereditary hemolytic anemias': 'Hereditary hemolytic anemia',
    'Other hereditary hemolytic anemias': 'Other hemolytic anemia',
    'Sickle cell anemia': 'Sickle cell anemia',
    'Other hemoglobinopathies': 'Hemoglobinopathies',
    'Glossitis': 'Glossitis',
    'Varicella infection': 'Varicella',
    'Cancer of mouth': 'Mouth cancer',
    'Cancer of other endocrine glands': 'Endocrine cancer',
    "Reiter's disease": "Reiter's",
    'Precocious sexual development and puberty NEC': 'Precocious puberty',
    'Diabetes or abnormal glucose tolerance complicating pregnancy': 'Pregnancy diabetes',
    'Diabetes mellitus': 'Diabetes mellitus',
    'Type 2 diabetes': 'Type 2 diabetes',
    'Type 1 diabetes': 'Type 1 diabetes',
    'Insulin pump user': 'Insulin pump',
    'Diabetic retinopathy': 'Diabetic retinopathy',
    'Type 1 diabetes with ketoacidosis': 'T1D with ketoacidosis',
    'Hypoglycemia': 'Hypoglycemia',
    'Type 1 diabetes with ophthalmic manifestations': 'T1D eye',
    'Type 1 diabetes with renal manifestations': 'T1D renal',
}

top_selected_phe_df = get_top_selected_phecodes(
    pheno_lf_df,
    phe_df,
    lfs_to_plot,
    top_n_phecodes,
    description_label_dict=top_phe_description_labels,
)



### TIME 
time_y_max = np.ceil(time_lf_df.loc[:, lf_cols].max().max())+0.2
time_y_min= 0
time_xticks = time_lf_df.loc[:, 'time_from_delivery'].values
time_yticks = np.arange(0, time_y_max+1 ,1)
time_xtick_labels = [
    f"{int(v)}≤x<{int(v)+1}" if i < len(time_xticks) - 1 else f"{int(v)}"
    for i, v in enumerate(time_xticks)
]

### PHECODES 
pheno_y_max = pheno_lf_df[lf_cols].max().max().round()+10
pheno_yticks = np.arange(0, pheno_y_max,10)


## INDIVIDUALS
individ_lf_df[lf_cols].max().max()
indv_max = np.round(individ_lf_df[lf_cols].max().max(),3)
indv_min = np.round(individ_lf_df[lf_cols].min().min(),3)

# %%
### PLOTS
ncols=4
fontsize=8
ytick_fontsize=6
fig, axs = plt.subplots(
    nrows=len(lfs_to_plot),
    ncols=ncols,
    sharex=False,
    sharey=False,
    figsize=(5.75, len(lfs_to_plot)*0.7),
    gridspec_kw={'width_ratios': [0.35, 1, 1, 1]},
)
for lfi, lf in enumerate(lfs_to_plot):

    lax = axs[lfi, 0]
    lax.text(0.5, 0.5, f"LF{lf} -", ha='center', va='center',
             fontsize=fontsize, fontweight='bold', color=lf_colors[lfi])
    lax.axis('off')

    tax = axs[lfi, 1]
    tax.plot(time_lf_df['time_from_delivery'], time_lf_df[f'V{lf}'], marker='o', markersize=2, linewidth=1, color=lf_colors[lfi])
    tax.set_ylim(0,time_y_max)
    tax.set_yticks(time_yticks)
    tax.set_yticklabels([int(x) for x in time_yticks], fontsize=ytick_fontsize)
    tax.set_xticks(time_xticks)
    tax.set_xticklabels([int(x) for x in time_xticks], fontsize=ytick_fontsize)
    tax.set_xlabel('Time Since Delivery', fontsize=ytick_fontsize)
    tax.fill_between(time_lf_df['time_from_delivery'], time_lf_df[f'V{lf}'], interpolate=True, color=lf_colors[lfi], alpha=0.2)
    
    is_last_row = (lfi == len(lfs_to_plot) - 1)
    if is_last_row:
        axs[lfi,1].set_xticklabels(time_xtick_labels, rotation=315, ha='left', va='center',
                                    rotation_mode='anchor', fontsize=fontsize)
                                    
    else:
        axs[lfi,1].set_xticklabels('', fontsize=fontsize)


    pax = axs[lfi, 2]
    lf_name=f"V{lf}"
    # lf_ind = lf - 1
    _ = plot_top_phe(pheno_lf_df, phe_df, lf_name, lfi ,pax,  patch_height=pheno_y_max, hide_xticks=(not is_last_row), label_top_n=3, top_marker_size=2, fontsize=fontsize)
    pax.set_yticks(pheno_yticks)
    pax.set_yticklabels([int(x) for x in pheno_yticks], fontsize=ytick_fontsize)
    pax.set_xlabel('Phecodes' if is_last_row else '', fontsize=ytick_fontsize)

    hax = axs[lfi, 3]
    sns.heatmap(np.expand_dims(individ_lf_df[f'V{lf}'].values, axis=-1).T, cbar=True, vmin=indv_min, vmax=indv_max, cmap=sns.light_palette(lf_colors[lfi], as_cmap=True), ax=hax, rasterized=True)
    hax.set_xticklabels('')
    hax.set_yticklabels('')
    hax.set_xlabel('Individuals', fontsize=ytick_fontsize)
    hax.tick_params(length=0, width=0, axis='x', which='major')
    hax.tick_params(length=0, width=0, axis='y', which='major')
    [hax.spines[side].set_linewidth(2) for side in hax.spines.keys()]

    cbar = hax.collections[0].colorbar
    cbar.set_ticks([indv_min, indv_max])
    cbar.set_ticklabels(['min', 'max'], fontsize=ytick_fontsize)
    cbar.ax.tick_params(length=0)

    for ax in [pax, tax]:

        # for ax in axs_.ravel():
        [ax.spines[side].set_linewidth(0.25) for side in ax.spines.keys()]
        ax.tick_params(axis='both', which='both', length=2, width=0.25, direction='in')
        ax.tick_params(axis='x', which='both', length=2, width=0.25, direction='out')



plt.subplots_adjust(hspace=0.25, left=0.05, top=0.98, bottom=0.3)
time_axes = axs[:, 1]
time_left = min(ax.get_position().x0 for ax in time_axes)
time_bottom = min(ax.get_position().y0 for ax in time_axes)
time_top = max(ax.get_position().y1 for ax in time_axes)
fig.text(time_left - 0.045, (time_bottom + time_top) / 2, 'Factor Weights',
         va='center', rotation='vertical', fontsize=ytick_fontsize)
# plt.tight_layout()
plt.savefig(OUTPUT_DIR.joinpath(f"{DATE}_lf_profile.pdf"))
