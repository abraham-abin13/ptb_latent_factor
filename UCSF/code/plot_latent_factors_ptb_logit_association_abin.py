
import analysis_conditions_binary as analysis
import stratify_analysis
import plot_latent_factors as lf

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler
import statsmodels.api as sm
import statsmodels.stats.multitest as smm
from scipy.stats import zscore
DATE = datetime.now().strftime('%Y-%m-%d')
VAND = False
TENSOR_FILENAMES = ["2025-02-28_1_all_preterm", "2025-02-27_1_all_term_preterm", "Vanderbilt_term_preterm",
                    "2025-04-24_1_term", "2025-04-22_1_indicated", "2025-04-22_1_spontaneous"]
TENSOR_FILENAME = TENSOR_FILENAMES[1]
COND_DATA = ["2025-05-16_conditions_binary_24weeks",#"2025-06-23_cl_obvs_preconception_trimester_binned_24weeks",
             "2025-05-26_1_labs_preconception_trimester_binned_24weeks",
             "2025-04-23_conditions_binary", "2025-05-16_conditions_counts_24weeks",
             "2023-07-18_conditions_binary_preconception"][3]

#### UPDATE THIS LINE TO POINT TO YOUR DATA DIRECTORY ####
# Load data 
#input_dir=Path("/home/abraha1/temp/ptb_latent_topics_cache")
#individ_lf = pd.read_csv(input_dir.joinpath("2025-09-23_individ_lf.tsv"), sep="\t")
folders = lf.set_directories()
if VAND:
    num_facs = 33
    individ_lf = pd.read_csv(f'{folders["output"]}\\2025-09-23_individ_lf.tsv', sep='\t').round(3)
else:
    num_facs = 26
    individ_lf = pd.read_csv(f'{folders["output"]}\\2025-09-23_individ_lf.tsv', sep='\t').round(3)
    factors = lf.obtain_latent_factor_data(TENSOR_FILENAME, num_facs)
    cohort, birth_column_names, phecodes_key, filename = analysis.obtain_data(
        cond_file=f"{lf.set_base_directory()}/data/{COND_DATA}.csv")
    cohort = stratify_analysis.add_spont_ind_term_column(cohort)
    cohort["spont_binary"] = cohort["stratify group"] == "spontaneous"
    print(len(cohort))
    print(cohort.columns)
    cohort = cohort.loc[:, ~cohort.columns.duplicated()].copy()  # remove duplicate person_inf_id colname
    cohort = cohort[cohort["stratify group"] !="term"]
    # print(len(cohort), cohort['person_id_inf'].squeeze(axis=1).head())#.unique()), "hi")
    xy = factors['individ'].merge(cohort[['preterm', "person_id_inf"]], 
                                  left_index=True, right_on="person_id_inf")
    xy = factors['individ'].merge(cohort[['spont_binary', "person_id_inf"]], 
                                  left_index=True, right_on="person_id_inf")
    individ_lf = xy

print(individ_lf.head())

#### MAIN ####
if VAND:
    y=individ_lf['bool_preg_type']
else:
    #y = individ_lf['preterm']
    y = individ_lf['spont_binary']
all_lf_df = pd.DataFrame()
for lf_num in np.arange(1,num_facs+1):
    try:
        endo_x = individ_lf.loc[:, [f'V{lf_num}']].values
    except KeyError:
        endo_x = individ_lf.loc[:, [lf_num]].values
    # create a z-score
    endo_x = zscore(endo_x)
    X = sm.add_constant(endo_x)
    #X = endo_x


    model = sm.Logit(y, X)
    results = model.fit()
    lr_df = pd.read_html(results.summary().tables[1].as_html(), header=0, index_col=0)[0]
    lr_df['lf'] = f"V{lf_num}"
    lr_df.reset_index(inplace=True)

    #all_lf_df = all_lf_df.append(lr_df.loc[lr_df['index']=='x1', :])
    all_lf_df = pd.concat([all_lf_df, lr_df.loc[lr_df['index'] == 'x1', :]], ignore_index=True)
print(X.shape, X)

# multiple testing correction over all latents factors
fdr_bool,pval_corr, _, _ = smm.multipletests(all_lf_df.loc[:, 'P>|z|'],  method='fdr_bh')
all_lf_df['pval_corr'] = pval_corr
all_lf_df['fdr_bool'] = fdr_bool


### plotting scripts 
# -----------
# plot assoc of lf with ptb
# -----------
# associaton of LF with PTB vs not PTB
plot_df = all_lf_df.copy()
#plot_df.sort_values(['fdr_bool','lf'], inplace=True)

sns.set(style="ticks",  font_scale=1.0, rc={"figure.figsize": (10, 6)})
fig, ax = plt.subplots(nrows=1, ncols=1, sharex=True, sharey=True)

for i, row in plot_df.iterrows():
    if row['fdr_bool']:
        ax.plot([row['lf'],row['lf']], [row['[0.025'],row['0.975]']], 'r-')
        ax.plot([row['lf'],row['lf']], [row['coef'],row['coef']], 'ro')
    else:
        ax.plot([row['lf'],row['lf']], [row['[0.025'],row['0.975]']], 'k-')
        ax.plot([row['lf'],row['lf']], [row['coef'],row['coef']], 'ko')

#ax.set_title("UCSF")
ticks = ax.get_xmajorticklabels()
ax.set_xticklabels([str(i+1) for i in range(len(ticks))])
ax.set_xlabel("Diagnosis latent factors")
ax.set_ylabel('Logistic regression coefficient\n with spontaneous PTB vs indicated+term births')
plt.show()
