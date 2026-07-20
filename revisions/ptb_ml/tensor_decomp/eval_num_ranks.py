#!/bin/python
# This script will ...
#
#
#
# Abin Abraham
# created on: 2020-08-22 23:17:35


import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import time
import pickle

DATE = datetime.now().strftime('%Y-%m-%d')

from glob import glob
from itertools import combinations


from scipy.spatial import distance

import matplotlib.pyplot as plt
import seaborn as sns



# %%
###
###    PATHS
###


DIR="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/tensor_decomp/decomposed_tensors/predelivery"
OUTPUT_DIR="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/tensor_decomp/decomposed_tensors/predelivery"
this_label="predelivery"
this_constraint="phe_ortho"

tensor_file ="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/predelivery_data/tensor.pickle"


# -----------
# functions
# -----------
def calc_jaccard(phe_factors, top_pheno_n=50):

    # JACCARD
    # calculate pairwise jaccard for each topic
    n_phecodes = phe_factors.shape[0]
    top_n_phecodes = (np.argsort(phe_factors, axis=0)[-top_pheno_n:, :]).astype(int)

    # distance.jaccard compares boolean vectors position-by-position, so top phecode
    # indices must be converted to per-phecode indicator vectors before comparing
    indicators = np.zeros((n_phecodes, phe_factors.shape[1]), dtype=int)
    for topic in range(phe_factors.shape[1]):
        indicators[top_n_phecodes[:, topic], topic] = 1

    all_jcds = []
    for ax1,ax2 in  combinations(np.arange(phe_factors.shape[1]), 2):

        jcd = distance.jaccard(indicators[:,ax1], indicators[:,ax2])

        all_jcds.append({'topic_a': ax1, 'topic_b': ax2, "Jaccard": jcd})


    return pd.DataFrame(all_jcds, columns=['topic_a', 'topic_b', 'Jaccard'])

def calc_umass(phe_factors, input_tensor, top_pheno_n=50, ):

    # top phecodes to consider to decide num clusters
    top_n_phecodes = (np.argsort(phe_factors, axis=0)[-top_pheno_n:, :]).astype(int)


    # flatten the input matrix axis, and binarize
    phe_by_grid_matrix = (input_tensor.sum(1) > 0).astype(int)


    # number of times two phecode coocur
    umass_df = pd.DataFrame()
    for this_topic in range(phe_factors.shape[1]):
        # print("On topic {}".format(this_topic))


        all_scores = []
        for wi, wj in combinations(top_n_phecodes[:,this_topic], 2):

            D_wi_wj = np.sum(phe_by_grid_matrix[(wi, wj), :].sum(0) == 2 )
            D_wi = phe_by_grid_matrix[wj, :].sum(0)

            this_score = np.log((D_wi_wj+10e-12)/D_wi)
            all_scores.append(this_score)

        umass_score = np.sum(all_scores)
        umass_df = pd.concat([umass_df, pd.DataFrame({'topic':[this_topic], 'umass_score':[umass_score], 'top_n_phecodes':[top_n_phecodes.shape[0]]})])

    return umass_df

# %%
# -----------
# main
# -----------

# load files
input_tensor = pickle.load(open(tensor_file, 'rb'))
print(f'loaded tensor file: {os.path.basename(tensor_file)}')



# %%
###
###    calculate jaccard and umass
###

# jaccar of 0 ==> complete overlap; 1 ==> no overlap -- max jaccard
all_jaccard_df = pd.DataFrame()
all_umass_df = pd.DataFrame()
all_constraint_df = pd.DataFrame()
all_trial_df = pd.DataFrame()
num_lfs = np.arange(5,40,5)
# num_lfs = np.arange(41,50)
for this_rank in num_lfs:

    print(f"On rank {this_rank} ...")

    colnames=['num_factors','constraint','corcondia','converge','sse','rsq','gcv','n_iters']
    phecode_factor_file=os.path.join(DIR, f'multiway_rank_{this_rank}', f"rank_{this_rank}_phecode_factors_{this_constraint}.csv")
    concord_file = os.path.join(DIR, f'multiway_rank_{this_rank}', f"rank_{this_rank}_corcondia_metrics.csv" )
    trial_file = os.path.join(DIR, f'multiway_rank_{this_rank}', f"rank_{this_rank}_all_trial_pheortho.csv" )


    if not os.path.isfile(phecode_factor_file):
        print("phecode factor file does not exist...")
        # append
        all_jaccard_df = pd.concat([all_jaccard_df, pd.DataFrame({'this_rank':[this_rank], 'constraint':[this_constraint],
                                                            'mean_jaccard':[np.nan]})])
        all_umass_df = pd.concat([all_umass_df, pd.DataFrame({'this_rank':[this_rank], 'constraint':[this_constraint],
                                                            'mean_umass':[np.nan], 'std_umass':[np.nan]})])
        continue

    if not os.path.isfile(concord_file):
        print("concord file does nto exist...")
        continue

    # load files
    concor_df = pd.read_csv(concord_file)
    phe = pd.read_csv(phecode_factor_file).values
    trial_df = pd.read_csv( trial_file, sep=",")
    trial_df['num_factors'] = this_rank

    jaccard_df = calc_jaccard(phe, top_pheno_n=10)
    umass_df = calc_umass(phe, input_tensor, top_pheno_n=10)

    # append
    all_jaccard_df = pd.concat([all_jaccard_df, pd.DataFrame({'this_rank':[this_rank], 'constraint':[this_constraint],
                                                        'mean_jaccard':[jaccard_df['Jaccard'].mean()]})])
    all_umass_df = pd.concat([all_umass_df, pd.DataFrame({'this_rank':[this_rank], 'constraint':[this_constraint],
                                                        'mean_umass':[-1*umass_df['umass_score'].mean()], 'std_umass':[umass_df['umass_score'].std()]})])
    all_trial_df = pd.concat([all_trial_df, trial_df])
    this_concor_df = concor_df.loc[concor_df['ortho']=='ortho'].copy()
    all_constraint_df = pd.concat([all_constraint_df, this_concor_df])
###
# Pickle loaded models?
# pickle.dump(all_jaccard_df, open(os.path.join(OUTPUT_DIR, f"{DATE}_all_jaccard_df.pickle"),'wb')) 
# pickle.dump(all_umass_df, open(os.path.join(OUTPUT_DIR, f"{DATE}_all_umass_df.pickle"),'wb')) 
# pickle.dump(all_constraint_df, open(os.path.join(OUTPUT_DIR, f"{DATE}_all_constraint_df.pickle"),'wb')) 
# pickle.dump(all_trial_df, open(os.path.join(OUTPUT_DIR, f"{DATE}_all_trial_df.pickle"),'wb')) 



# %%
# merge umass/jaccard
combined_df = pd.merge(all_jaccard_df, all_umass_df, on=['this_rank', 'constraint'])
ortho_df = combined_df.query('constraint=="phe_ortho"').reset_index(drop=True)
ortho_df['umass_scaled']=(ortho_df['mean_umass']-ortho_df['mean_umass'].min())/(ortho_df['mean_umass'].max()-ortho_df['mean_umass'].min())
ortho_df['jaccard_umass'] = ortho_df['mean_jaccard'] + ortho_df['umass_scaled']
ortho_df.sort_values('this_rank', inplace=True)


all_constraint_df.rename(columns={'ortho':'constraint', 'NUM_FACS':'num_factors'}, inplace=True)
all_constraint_df = all_constraint_df.loc[all_constraint_df['num_factors']!="NUM_FACS"].copy()
all_constraint_df['num_factors']=all_constraint_df['num_factors'].map(int)
all_constraint_df.sort_values(['constraint','num_factors'], inplace=True)
all_constraint_df.drop_duplicates(inplace=True)
all_constraint_df.sort_values('num_factors',inplace=True)


# %%
# visualize variation in SSE for iterations for a given number of latent factors
sns.pointplot(x="num_factors", y="Rsq", ci="sd", data=all_trial_df)

# %%
sns.set(style="ticks",  font_scale=1.0, rc={"figure.figsize": (12, 8)})
fig,axs = plt.subplots(nrows=3, sharex=False)
plt_df = all_constraint_df[all_constraint_df['constraint']=='ortho'].reset_index(drop=True)
plt_df

axs[0].scatter(plt_df.num_factors, plt_df.SSE,  label='')
axs[0].plot(plt_df.num_factors, plt_df.SSE, '-o',color='orange', label='phe_ortho')
axs[0].set_title("SSE")

axs[1].scatter(plt_df.num_factors, plt_df.Rsq,  label='')
axs[1].plot(plt_df.num_factors, plt_df.Rsq, '-o',color='orange', label='phe_ortho')
axs[1].set_title("Rsq")

axs[2].scatter(plt_df.num_factors, plt_df.GCV,  label='')
axs[2].plot(plt_df.num_factors, plt_df.GCV, '-o',color='orange', label='phe_ortho')
axs[2].set_title("GCV")
axs[2].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
axs[2].set_xlabel('Latent Factors')

for this_ax in axs:
    this_ax.set_xticks(num_lfs)
    this_ax.set_xticklabels([f"{int(x)}" for x in num_lfs])
fig.suptitle(f"{this_label} with {this_constraint} ")
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR,f'{DATE}_r_multiway_sse_rsq_gcv_across_ranks.pdf'))

# %%
###
### plot umass and jaccard
###
#
# plt_df =ortho_df.copy()
# this_analysis='phecodes_ortho'

plt_df =ortho_df.copy()
# this_analysis='nonneg_df'
this_analysis='ortho_df'

sns.set(style="ticks",  font_scale=1.2, rc={"figure.figsize": (12, 8)})
fig, axs = plt.subplots(nrows=3, ncols=1, sharex=False)
fig.subplots_adjust(hspace=0.5)

axs[0].scatter(plt_df.this_rank, plt_df.mean_jaccard,  label='')
axs[1].scatter(plt_df.this_rank, plt_df.umass_scaled,  label='')
axs[2].scatter(plt_df.this_rank, plt_df.jaccard_umass,  label='')

axs[0].plot(plt_df.this_rank[~plt_df.mean_jaccard.isna()], plt_df.mean_jaccard[~plt_df.mean_jaccard.isna()], '-o',color='orange', label='Jaccard (mean)')
axs[1].plot(plt_df.this_rank[~plt_df.mean_jaccard.isna()], plt_df.umass_scaled[~plt_df.mean_jaccard.isna()], '-o',color='blue', label='UMASS (mean)')
axs[2].plot(plt_df.this_rank[~plt_df.jaccard_umass.isna()], plt_df.jaccard_umass[~plt_df.jaccard_umass.isna()], '-o',color='black', label='Jaccard + UMASS')


axs[0].set_title('Jaccard (Mean) for {}'.format(this_analysis))
axs[1].set_title('UMASS (Mean) for {}'.format(this_analysis))
axs[2].set_title('Jaccard + UMASS for {}'.format(this_analysis))

for this_ax in axs:
    this_ax.set_xticks(num_lfs)
    this_ax.set_xticklabels([f"{int(x)}" for x in num_lfs])
fig.suptitle(f"{this_label} with {this_constraint} ")

_ = [axs[x].axvline(plt_df.iloc[plt_df.jaccard_umass.idxmax()]['this_rank'], color='red') for x in range(3)]
fig.savefig(os.path.join(OUTPUT_DIR,f'{DATE}_{this_analysis}_r_multiway_umass_jaccard_across_ranks.pdf'))

