#!/bin/python
# This script will ...
#
#
#
# Abin Abraham
# created on: 2020-08-04 21:43:09

#!/bin/python
# This script will ...
#
#
#
# Abin Abraham
# created on: 2020-08-04 11:31:16


import os
import sys
import numpy as np

import pandas as pd
from datetime import datetime
import time
import pickle

DATE = datetime.now().strftime('%Y-%m-%d')

from glob import glob

import tensorly as tl
from tensorly.decomposition import parafac


from scipy.spatial import distance
from itertools import combinations 
from sklearn.preprocessing import MinMaxScaler

import matplotlib.pyplot as plt

import matplotlib as mpl
'''import matplotlib.font_manager as font_manager
fpath='/dors/capra_lab/users/abraha1/conda/envs/py36_r_ml/lib/python3.6/site-packages/matplotlib/mpl-data/fonts/ttf/Arial.ttf'
font_dirs = ['/dors/capra_lab/users/abraha1/conda/envs/py36_r_ml/lib/python3.6/site-packages/matplotlib/mpl-data/fonts/ttf', ]
font_files = font_manager.findSystemFonts(fontpaths=font_dirs)
font_list = font_manager.createFontList(font_files)
font_manager.fontManager.ttflist.extend(font_list)'''

mpl.rcParams['font.family'] = 'Arial'

import analysis_conditions_binary as analysis
import analysis_conditions_dates as cd
import demographics_plots
import file_format
import stratify_analysis

import seaborn as sns

from adjustText import adjust_text
###
### paths
###
delivery_file="/dors/capra_lab/users/abraha1/projects/PTB_phewas/data/2020_07_30_longit_topic_modeling/est_delivery_date_at_least_one_icd_cpt_ega.tsv"

tensor_file ="/dors/capra_lab/users/abraha1/projects/PTB_phewas/scripts/2020_07_30_longit_topic_modeling/tensor_test_pheno_white_within_5yr.pickle"
tensor_output_dir="/dors/capra_lab/users/abraha1/projects/PTB_phewas/scripts/2020_07_30_longit_topic_modeling/tensors_from_parafac"

tsne_dir="/dors/capra_lab/users/abraha1/projects/PTB_phewas/scripts/2020_07_30_longit_topic_modeling/temp_tsne"


# %%
###
### main
###

higest_rank = 8

# Load CP with best rank
higest_rank

wt_file ="/dors/capra_lab/users/abraha1/projects/PTB_phewas/scripts/2020_07_30_longit_topic_modeling/tensors_from_parafac/weights_parafrac_rank_8_white_within_5yr.pickle"
factors_file ="/dors/capra_lab/users/abraha1/projects/PTB_phewas/scripts/2020_07_30_longit_topic_modeling/tensors_from_parafac/factors_parafrac_rank_8_white_within_5yr.pickle"
err_file ="/dors/capra_lab/users/abraha1/projects/PTB_phewas/scripts/2020_07_30_longit_topic_modeling/tensors_from_parafac/errors_parafrac_rank_8_white_within_5yr.pickle"

phecode_axis_file="/dors/capra_lab/users/abraha1/projects/PTB_phewas/scripts/2020_07_30_longit_topic_modeling/phecode_axis_test_pheno_white_within_5yr.pickle"
grid_axis_file="/dors/capra_lab/users/abraha1/projects/PTB_phewas/scripts/2020_07_30_longit_topic_modeling/grids_axis_test_pheno_white_within_5yr.pickle"
binned_years_axis_file="/dors/capra_lab/users/abraha1/projects/PTB_phewas/scripts/2020_07_30_longit_topic_modeling/binned_years_axis_test_pheno_white_within_5yr.pickle"

# load factor matrices 
weights = pickle.load(open(wt_file, 'rb'))
factors = pickle.load(open(factors_file, 'rb'))
errors = pickle.load(open(err_file, 'rb'))

phe_axis_labels = pickle.load(open(phecode_axis_file, 'rb'))
grid_labels = pickle.load(open(grid_axis_file, 'rb'))
binned_years_labels = pickle.load(open(binned_years_axis_file, 'rb'))

phecodes_label_file="/dors/capra_lab/users/abraha1/data/phewas/phecode_descrip.tsv"

# %%
# -----------
# phenotype x topic
# -----------


phe_matrix=factors[0]
colors  = sns.color_palette("Set2")

phe_df = pd.read_csv(phecodes_label_file, sep="\t", dtype='str')
keep_phe_df= phe_df.loc[phe_df.phenotype.isin(phe_axis_labels)].copy()


# sort in order of phe_axis_labels
keep_phe_df.set_index('phenotype', inplace=True)
sorted_phe_df = keep_phe_df.loc[phe_axis_labels, :].copy()
sorted_phe_df.reset_index(inplace=True, drop=False) # reset index so phenotype is a variable 


sorted_phe_df.reset_index(inplace=True, drop=False) # reset index to track phe_axis_index
sorted_phe_df.rename(columns={'index':'phe_axis_index'}, inplace=True)

sorted_phe_df.sort_values(['group', 'phenotype'], inplace=True)
sorted_phe_df.reset_index(inplace=True, drop=True)
sorted_phe_df.reset_index(inplace=True, drop=False)
sorted_phe_df.rename(columns={'index':'reordered_index'}, inplace=True)

sorted_phe_df[sorted_phe_df['reordered_index'] != sorted_phe_df['phe_axis_index']]


coords_df = pd.DataFrame()
for group in sorted_phe_df.group.unique(): 
    
    minindex = sorted_phe_df.loc[sorted_phe_df['group']==group].index.min()
    maxindex = sorted_phe_df.loc[sorted_phe_df['group']==group].index.max()
    midindex = np.floor((minindex+maxindex)/2)
    coords_df = coords_df.append(pd.DataFrame({'group':[group], 'min_index':[minindex], 'max_index':[maxindex], 'mid_index':[midindex]}))


color_map_group=dict(zip(sorted_phe_df.group.unique(), sns.color_palette("cubehelix", sorted_phe_df.group.nunique())))
sorted_phe_df['gcolor'] = sorted_phe_df['group'].map(color_map_group)

phe_color_dict = dict(zip(sorted_phe_df['phenotype'], sorted_phe_df['gcolor']))


adjust_index_dict = dict(zip(sorted_phe_df['phenotype'],sorted_phe_df['reordered_index']))

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
scaled_phe_mat = scaler.fit_transform(phe_matrix)


# %%
###
### plots 
###


# %%
sns.set(style="ticks",  font_scale=1.4, rc={"figure.figsize": (12, 8)})
fig, ax_ = plt.subplots()

top_pheno_n=20
for rank in range(8): 
    
    # identify the top n phecodes
    keep_top_ind = np.argsort(scaled_phe_mat[:,rank])[-top_pheno_n:]
    pheno_weight = scaled_phe_mat[:,rank]
    this_phecodes=phe_axis_labels[keep_top_ind]
    xinds = [adjust_index_dict[phe] for phe in this_phecodes]
    phe_colors = [phe_color_dict[phe] for  phe in this_phecodes]
    # pheno_weight[keep_top_ind]+10*10
    ax_.scatter(xinds, [rank/3]*len(xinds), color=phe_colors, edgecolor='k', s=200)
    
    texts = []
    for ind in range(len(this_phecodes)): 
        
        if ((ind % 2) == 0): 
            offset=0.2
        else: 
            offset=-0.2
        
        # text = plt.text(xinds[ind], rank+offset, f"{this_phecodes[ind]}", ha='center', va='center', fontsize=13) 
        # texts.append(text)
    # texts = [plt.text(xinds[ind], rank+, f"{this_phecodes[ind]}", ha='center', va='center', fontsize=13) for ind in range(len(this_phecodes))]
    # adjust_text(texts, only_move={'text':'y'}, lim=100, expand_text=[0.5,1.8], force_text=4, force_point=1.5)
    # for ci, top_ind in enumerate(keep_top_ind): 
    #     phecode=phe_axis_labels[top_ind]
    #     ax_.scatter(top_ind, rank, color=phe_color_dict[phecode], edgecolor='k', s=pheno_weight[top_ind]*400)
    # 
    
    ax_.plot([0,scaled_phe_mat.shape[0]],[rank, rank], color='gray')

# ax_.set_xticks(coords_df['mid_index'].values)

sns.despine(ax=ax_, top=True, right=True)
ax_.set_ylabel("Latent Topic")
ax_.set_xlabel("Phecodes")


# plt.savefig(os.path.join(tensor_output_dir, f'{DATE}_phecode_by_topic_top_{top_pheno_n}_rank_8_lineplot.pdf'))

# ax.set_xlabel("Phecodes")
# ax.set_ylabel("Weights")
# ax.legend(title='Latent Topic Clusters')


# %% - llolipop chart
sns.set(style="ticks",  font_scale=1.0, rc={"figure.figsize": (2, 4)})
fig, axs_ = plt.subplots(nrows=8, sharex=False, sharey=False)

top_pheno_n=20
for rank in range(8): 
    ax_ = axs_[rank]
    # identify the top n phecodes
    keep_top_ind = np.argsort(scaled_phe_mat[:,rank])[-top_pheno_n:]
    pheno_weight = scaled_phe_mat[:,rank]
    this_phecodes=phe_axis_labels[keep_top_ind]
    xinds = [adjust_index_dict[phe] for phe in this_phecodes]
    phe_colors = [phe_color_dict[phe] for  phe in this_phecodes]
    # pheno_weight[keep_top_ind]+10*10
    ax_.scatter(xinds, pheno_weight[keep_top_ind], edgecolor='k', s=20)
    # ax_.plot(xinds, pheno_weight[keep_top_ind], '-')
    
    ax_.set_xticks(xinds)
    ax_.set_xticks([])
    ax_.set_xticklabels([])
    ax_.set_ylim(0,1)
    # ax_.axhline(0,color='gray', linestyle=':')
    ax_.axhline(1,color='gray', linestyle=':')
    # sns.despine(ax=ax_, top=False, right=True, bottom=False, left=True)
    
    if rank ==7: 
        ax_.set_xlabel("Phecodes")
plt.subplots_adjust(hspace=0.5)


# %%
# circular plot

from math import pi

# Set data
df = pd.DataFrame({
'group': ['A','B','C','D'],
'var1': [38, 1.5, 30, 4],
'var2': [29, 10, 9, 34],
'var3': [8, 39, 23, 24],
'var4': [7, 31, 33, 14],
'var5': [28, 15, 32, 14]
})
 
# number of variable
categories=list(phe_axis_labels)
N = len(categories)
 
# We are going to plot the first line of the data frame.
# But we need to repeat the first value to close the circular graph:
# values=df.loc[0].drop('group').values.flatten().tolist()
# values += values[:1]
# values
### this will just be the rank (height)
 
# What will be the angle of each axis in the plot? (we divide the plot / number of variable)
angles = [n / float(N) * 2 * pi for n in range(N)]
# angles += angles[:1]

# %% 
# Initialise the spider plot
sns.set(style="ticks",  font_scale=1.0, rc={"figure.figsize": (2, 4)})
ax_ = plt.subplot(111, polar=True)


top_pheno_n=20
top_df = pd.DataFrame()
for rank in range(8): 

    # identify the top n phecodes
    keep_top_ind = np.argsort(scaled_phe_mat[:,rank])[-top_pheno_n:]
    pheno_weight = scaled_phe_mat[:,rank][keep_top_ind]
    this_phecodes=phe_axis_labels[keep_top_ind]
    xinds = [adjust_index_dict[phe] for phe in this_phecodes]
    phe_colors = [phe_color_dict[phe] for  phe in this_phecodes]
 
    top_df = top_df.append(pd.DataFrame({'rank':[rank]*len(this_phecodes), 'phecodes':this_phecodes, 'pheno_weight':pheno_weight, 'adjust_index':xinds}))
 
    # Plot data
    these_angles = [angles[x] for x in xinds]
    these_angles += these_angles[:1]
    ax_.plot(these_angles, [rank+1]*len(these_angles),'o', linewidth=1, markersize=3)


# ax_.set_xticks(np.pi/180. * np.linspace(180,  -180, 8, endpoint=False))
xticks_flat_ind =coords_df['min_index'].values
xtickslabels_flat_ind =coords_df['group'].values

ax_.set_xticks([angles[x] for x in xticks_flat_ind])
# ax_.set_xticklabels(xtickslabels_flat_ind)
# ax_.set_xticklabels([])
# ax_.set_yticklabels([])

 # Draw ylabels (magnitude)
ax_.set_rticks(np.arange(1,9)) 
ax_.spines['polar'].set_visible(False)


# plt.savefig(os.path.join(tensor_output_dir, f'{DATE}_solar_plot_phecode_by_topic_top_{top_pheno_n}_rank_8.pdf')) 
# plt.savefig(os.path.join(tensor_output_dir, f'{DATE}_solar_plot_no_labels_phecode_by_topic_top_{top_pheno_n}_rank_8.pdf')) 


# %%
descrip_dict = dict(zip(sorted_phe_df['phenotype'], sorted_phe_df['description']))
group_dict = dict(zip(sorted_phe_df['phenotype'], sorted_phe_df['group']))


top_df['description'] = top_df['phecodes'].map(descrip_dict)
top_df['group'] = top_df['phecodes'].map(group_dict)


top_df.sort_values(['rank','pheno_weight'], ascending=False, inplace=True)


top_df.to_csv(os.path.join(tensor_output_dir, f'{DATE}_top20_phecodes_per_latent_topic_rank8.tsv'), sep="\t",index=False)
