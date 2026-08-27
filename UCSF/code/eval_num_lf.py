#!/bin/python
# This script will ...
#
#
#
# Abin Abraham
# created on: 2020-08-22 23:17:35
# Hannah Takasuka ran/updated March 2025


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


import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import distance

abspath = os.path.abspath(__file__)
dname = os.path.dirname(abspath)
os.chdir(dname)
import plot_latent_factors


###
###    PATHS
###
print(plot_latent_factors.TENSOR_FILENAMES)
TENSOR_FILENAME = plot_latent_factors.TENSOR_FILENAMES[-1]

if "_within_5yr" in TENSOR_FILENAME:
    DIR=f"{plot_latent_factors.set_directories()['output']}\\{TENSOR_FILENAME}\\"
else:
    DIR=f"{plot_latent_factors.set_directories()['output']}\\{TENSOR_FILENAME[:12]}_tensor{TENSOR_FILENAME[12:]}_within_5yr\\"


constraint_dict = {'phe_ortho':'phe_ortho'}#, 'nonneg_only':'nonneg_only'}
phecode_factor_file="rank_{}_phecode_factors_{}.csv"
conc_file="rank_{}_corcondia_metrics.csv"

tensor_file =r"\\ars-data-01.sde.net.ucsf.edu\MyResearchShared\sirotam1_shared\Birth_IRB1722929\projects\ptb_diagnoses_latent-factor-analysis\tensors\2025-02-27_1_tensor_all_term_preterm_within_5yr.pickle"

OUTPUT_DIR=plot_latent_factors.set_directories()['output']


# -----------
# functions
# -----------
def calc_jaccard(phe_factors, top_pheno_n=50):

    # JACCARD
    # calculate pairwise jaccard for each topic
    top_n_phecodes = (np.argsort(phe_factors, axis=0)[-top_pheno_n:, :]).astype(int)
    all_jcds = pd.DataFrame()
    for ax1,ax2 in  combinations(np.arange(phe_factors.shape[1]), 2):

            jcd = distance.jaccard(top_n_phecodes[:,ax1], top_n_phecodes[:,ax2])

            all_jcds = pd.concat([all_jcds,pd.DataFrame({'topic_a':[ax1], 'topic_b':[ax2], "Jaccard": [jcd]})])


    return all_jcds

def calc_umass(phe_factors, input_tensor, top_pheno_n=50, ):
    phe_factors.shape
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

            # count the number of times phecode wi and wj co-occur
            D_wi_wj = np.sum(phe_by_grid_matrix[(wi, wj), :].sum(0) == 2 )
            D_wi = phe_by_grid_matrix[wj, :].sum(0)

            this_score = np.log((D_wi_wj+10e-12)/D_wi)
            all_scores.append(this_score)

        umass_score = np.sum(all_scores)
        umass_df = pd.concat([umass_df,pd.DataFrame({'topic':[this_topic], 'umass_score':[umass_score], 'top_n_phecodes':[top_n_phecodes.shape[0]]})])

    return umass_df


# %%
# -----------
# main
# -----------


# jaccar of 0 ==> complete overlap; 1 ==> no overlap
# maximie jaccard to ensure lowest overlap between topics

# load files
input_tensor = pickle.load(open(tensor_file, 'rb'))
input_tensor.shape

# %%
# jaccard
all_jaccard_df = pd.DataFrame()
all_umass_df = pd.DataFrame()
all_constraint_df = pd.DataFrame()
for this_rank in np.arange(3,36):

    if this_rank == 11:
        continue
    for conkey, this_constraint in constraint_dict.items():
        print(f"On rank {this_rank} for {conkey}...")

        colnames=['num_factors','corcondia','converge','sse','rsq','gcv','n_iters']
        try:
            phecode_factor_file=os.path.join(DIR, f"rank_{this_rank}_phecode_factors_{this_constraint}.csv")
        except FileNotFoundError:
            break
        concord_file = os.path.join(DIR, conc_file.format(this_rank))
        concor_df = pd.read_csv(concord_file)
        phe = pd.read_csv(phecode_factor_file).values
        #break
        jaccard_df = calc_jaccard(phe, top_pheno_n=50)
        umass_df = calc_umass(phe, input_tensor, top_pheno_n=50)

        # append
        all_jaccard_df = pd.concat([all_jaccard_df,pd.DataFrame({'this_rank':[this_rank], #'constraint':[conkey],
                                                            'mean_jaccard':[jaccard_df['Jaccard'].mean()]})])
        all_umass_df = pd.concat([all_umass_df,pd.DataFrame({'this_rank':[this_rank], #'constraint':[conkey],
                                                            'mean_umass':[-1*umass_df['umass_score'].mean()], 'std_umass':[umass_df['umass_score'].std()]})])



        if conkey == "phe_ortho":
            this_concor_df = concor_df#.loc[concor_df['ortho']=='ortho'].copy()
        else:
            this_concor_df = concor_df#.loc[concor_df['ortho']=='nonneg'].copy()



        all_constraint_df = pd.concat([all_constraint_df,this_concor_df])



# %%
# combine
all_umass_df.head()
all_jaccard_df.head()

try:
    combined_df = pd.merge(all_jaccard_df, all_umass_df, on=['this_rank', 'constraint'])
except:
    
    combined_df = pd.merge(all_jaccard_df, all_umass_df, on='this_rank')
    #all_umass_df['constraint'] = "phe_ortho"
    #all_jaccard_df['constraint'] = "phe_ortho"
    #combined_df = pd.merge(all_jaccard_df, all_umass_df, on=['this_rank', 'constraint'])
try:
    nonneg_df = combined_df.query('constraint=="nonneg_only"').reset_index(drop=True)
except:
    nonneg_df = combined_df
ortho_df = combined_df#.query('constraint=="phe_ortho"').reset_index(drop=True)

nonneg_df['umass_scaled']=(nonneg_df['mean_umass']-nonneg_df['mean_umass'].min())/(nonneg_df['mean_umass'].max()-nonneg_df['mean_umass'].min())
ortho_df['umass_scaled']=(ortho_df['mean_umass']-ortho_df['mean_umass'].min())/(ortho_df['mean_umass'].max()-ortho_df['mean_umass'].min())

nonneg_df['jaccard_umass'] = nonneg_df['mean_jaccard'] + nonneg_df['umass_scaled']
ortho_df['jaccard_umass'] = ortho_df['mean_jaccard'] + ortho_df['umass_scaled']

nonneg_df.sort_values('this_rank', inplace=True)
ortho_df.sort_values('this_rank', inplace=True)

#int(nonneg_df.iloc[nonneg_df['jaccard_umass'].idxmax()]['this_rank'])
int(ortho_df.iloc[ortho_df['jaccard_umass'].idxmax()]['this_rank'])

# %%
try:
    all_constraint_df.sort_values(['NUM_FACS'], inplace=True)
    #all_constraint_df.sort_values(['ortho','NUM_FACS'], inplace=True)
except TypeError:
    all_constraint_df = all_constraint_df[all_constraint_df['NUM_FACS'].apply(lambda x: not isinstance(x, str))]
    all_constraint_df.sort_values(['NUM_FACS'], inplace=True)

all_constraint_df.rename(columns={'NUM_FACS':'num_factors'}, inplace=True)
#all_constraint_df.rename(columns={'ortho':'constraint', 'NUM_FACS':'num_factors'}, inplace=True)
# %%
sns.set(style="ticks",  font_scale=1.0, rc={"figure.figsize": (12, 8)})
fig,axs = plt.subplots(nrows=3, sharex=True)
plt_df = all_constraint_df#[all_constraint_df['constraint']=='ortho'].reset_index(drop=True)
#nc_plt_df = all_constraint_df[all_constraint_df['constraint']=='nonneg'].reset_index(drop=True)

axs[0].scatter(plt_df.num_factors, plt_df.SSE,  label='')
axs[0].plot(plt_df.num_factors, plt_df.SSE, '-o',color='orange', label='phe_ortho')
#axs[0].scatter(nc_plt_df.num_factors, nc_plt_df.SSE,  label='')
#axs[0].plot(nc_plt_df.num_factors, nc_plt_df.SSE, '-o',color='black', label='nonneg')
axs[0].set_title("SSE")


axs[1].scatter(plt_df.num_factors, plt_df.Rsq,  label='')
axs[1].plot(plt_df.num_factors, plt_df.Rsq, '-o',color='orange', label='phe_ortho')
#axs[1].scatter(nc_plt_df.num_factors, nc_plt_df.Rsq,  label='')
#axs[1].plot(nc_plt_df.num_factors, nc_plt_df.Rsq, '-o',color='black', label='nonneg')
axs[1].set_title("Rsq")

axs[2].scatter(plt_df.num_factors, plt_df.GCV,  label='')
axs[2].plot(plt_df.num_factors, plt_df.GCV, '-o',color='orange', label='phe_ortho')
#axs[2].scatter(nc_plt_df.num_factors, nc_plt_df.GCV,  label='')
#axs[2].plot(nc_plt_df.num_factors, nc_plt_df.GCV, '-o',color='black', label='nonneg')
axs[2].set_title("GCV")
axs[2].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
# plt.savefig(os.path.join(OUTPUT_DIR,f'{DATE}_r_multiway_sse_rsq_gcv_across_ranks.pdf'))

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

sns.set(style="ticks",  font_scale=1.2, rc={"figure.figsize": (8, 6)})
fig, axs = plt.subplots(nrows=3, ncols=1, sharex=True)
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


_ = [axs[x].axvline(plt_df.iloc[plt_df.jaccard_umass.idxmax()]['this_rank'], color='red') for x in range(3)]
axs[0].suptitle(TENSOR_FILENAME)
plt.xlabel("number of latent factors")
plt.savefig(os.path.join(OUTPUT_DIR,f'{DATE}_{TENSOR_FILENAME}_r_multiway_umass_jaccard_across_ranks.pdf'))
plt_df.to_csv(os.path.join(OUTPUT_DIR,f"{DATE}_{TENSOR_FILENAME}_jaccard_umass.csv"))

# %%
###
###    trials
###


trials_dict={'phe_ortho':'pheortho'}#'nonneg_only':'nonneg', }

trials_ortho_df = pd.DataFrame()
trials_nonneg_df = pd.DataFrame()
for this_rank in np.arange(3,13):

    if this_rank == 11:
        continue
    for cname, contr in trials_dict.items():
        trialsfile = os.path.join(DIR,  f"rank_{this_rank}_all_trial_{contr}.csv")

        trial_df = pd.read_csv(trialsfile)
        trial_df['num_facs'] = this_rank
        trial_df['constraint'] = cname


        if cname == 'nonneg_only':
            trials_nonneg_df = pd.concat([trials_nonneg_df,trial_df])
        else:
            trials_ortho_df = pd.concat([trials_ortho_df,trial_df])

# %%
comb_plt_df = pd.concat([trials_nonneg_df,trials_ortho_df])



# %%
fig, ax =plt.subplots()
sns.lineplot(x="num_facs", y="Rsq", data=comb_plt_df, hue='constraint', ci='sd', err_style='bars', ax=ax)
ax.set_title('Summary over 3 inititalizations: Rsq')
plt.savefig(os.path.join(OUTPUT_DIR,f'{DATE}_r_multiway_rsq_over_trials.pdf'))

# %%
fig, ax =plt.subplots()
sns.lineplot(x="num_facs", y="niter", data=comb_plt_df, hue='constraint', ci='sd', err_style='bars', ax=ax)
ax.set_title('Summary over 3 inititalizations: niter')
plt.savefig(os.path.join(OUTPUT_DIR,f'{DATE}_r_multiway_niter_over_trials.pdf'))

# %%
fig, ax =plt.subplots()
sns.lineplot(x="num_facs", y="SSE", data=comb_plt_df, hue='constraint', ci='sd', err_style='bars', ax=ax)
ax.set_title('Summary over 3 inititalizations: SSE')
plt.savefig(os.path.join(OUTPUT_DIR,f'{DATE}_r_multiway_SSE_over_trials.pdf'))

# %%

# sns.lineplot(x="num_facs", y="Rsq", data=trials_ortho_df, ci='sd', err_style='bars')

trials_nonneg_df.head()
trials_ortho_df.head()
