#!/bin/python
#
# Associates latent factors (LFs) from a phenotype tensor decomposition with
# polygenic risk scores (PRS) and preterm birth (PTB) status.
#
# Data:
#   - individual x LF weight matrix (rank-33 tensor decomposition, phe_ortho constraint)
#   - PRS: PGS Catalog/PGC traits (A1C, T1DM, T2DM, CVD, lipids, BMI, WHR, BP,
#     depression, schizophrenia, BMD) + EGG consortium traits (gestational
#     duration, pre/postterm birth, birthweight, head circumference)
#   - 15 genetic PCs, multiple-gestation covariate, delivery/PTB labels
#   - EGG traits are not plotted and not reported in the manuscript 
#
# Regression models (per LF x PRS pair):
#   - Model 1: LF ~ PRS + PCs
#   - Model 2: PTB ~ PRS + LF + PRS:LF + PCs (logistic, interaction)
#   - Model 3: Model 2, restricted to high-variance LFs (>80th percentile)
#   - Model 4: Model 1, preterm-only subjects
#   - Model 5: Model 1, not-preterm-only subjects
#   - Model 6: Model 2 + multiple-gestation covariate; compared against
#
# Checkpointing: all model results are pickled to
#   regression_outputs/regression_results.pickle; reruns load from disk
#   instead of refitting.
#
# Outputs:
#   - regression_outputs/*.tsv           - per-model result + significant-hit tables
#   - regression_plots/*.pdf             - heatmaps (Plots A-C, E) and Model2-vs-6 scatter (Plot D)
#   - tables_for_manuscript/*.tsv        - rounded/formatted tables for the manuscript
#
# Note: for logistic regression model, the statistics is Z; the script overwrite this label to 't' 
#
# created on: 2021-12-06 17:08:48

# %%
import os
import sys
from io import StringIO
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle

from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist
from sklearn.preprocessing import MinMaxScaler
import statsmodels.api as sm
import statsmodels.formula.api as smf
import statsmodels.stats.multitest as smm
os.getcwd()
sys.path.append('/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb')
from helper_prs import load_all_prs_data
DATE = datetime.now().strftime('%Y-%m-%d')


import matplotlib as mpl
mpl.rcParams.update(mpl.rcParamsDefault)

import matplotlib
import matplotlib.font_manager as font_manager
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42


mpl.rcParams['font.family'] = 'Arial'


# %% PATHS
DIR="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/dependencies/"
OUTPUT_DIR=Path("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/results")
this_label="preterm_term_all_race_icd9"
this_constraint="phe_ortho"


# full data set  (og code)
tensor_file ="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/data/preterm_term_all_race_icd9/tensor_preterm_term_all_race_icd9_within_5yr.pickle"

phecode_axis_file = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/full_data/phecode_axis_preterm_term_all_race_icd9_no_preg_within_5yr.pickle"
grid_axis_file="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/full_data/grids_axis_preterm_term_all_race_icd9_no_preg_within_5yr.pickle"
binned_years_axis_file="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/full_data/binned_years_axis_preterm_term_all_race_icd9_no_preg_within_5yr.pickle"
delivery_file = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/eval_ml/est_delivery_date_at_least_one_icd_cpt_ega.tsv"
mult_gest_file ="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mult_gestations/data/gestation_grids.tsv"

### PRS
COHORT_FILE="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/dependencies/white_cohort_for_ptb_assoc.tsv"
COVAR_FILE="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/dependencies/covar_for_ptb_assoc.tsv"
PCA_FILE = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/dependencies/15pc_race_white_merged_filt_imp_v1.eigenvec"



# %% FUNCTIONS
def load_factor_matrix(NUM_LATENT_FACTORS, this_constraint):
    # load factor matrices
    phe_fmatrix = os.path.join(
        DIR,
        f"multiway_rank_{NUM_LATENT_FACTORS}",
        f"rank_{NUM_LATENT_FACTORS}_phecode_factors_{this_constraint}.csv",
    )
    time_fmatrix = os.path.join(
        DIR,    f"multiway_rank_{NUM_LATENT_FACTORS}",
        f"rank_{NUM_LATENT_FACTORS}_time_since_delivery_factors_{this_constraint}.csv",
    )
    # load input tensor axis labels
    phe_labels = pickle.load(open(phecode_axis_file, "rb"))
    grid_labels = pickle.load(open(grid_axis_file, "rb"))
    binned_years_labels = pickle.load(open(binned_years_axis_file, "rb"))
    return phe_labels, grid_labels, binned_years_labels

def load_phe_lf(NUM_LATENT_FACTORS, this_constraint): 

    phe_fmatrix = os.path.join(
        DIR,
        f"multiway_rank_{NUM_LATENT_FACTORS}",
        f"rank_{NUM_LATENT_FACTORS}_phecode_factors_{this_constraint}.csv",
    )
    phe_lf_df = pd.read_csv(phe_fmatrix)
    phe_labels = pickle.load(open(phecode_axis_file, "rb"))

    phe_lf_df.index = phe_labels

    return phe_lf_df


def load_time_lf(NUM_LATENT_FACTORS, this_constraint): 

    time_fmatrix = os.path.join(
        DIR,    f"multiway_rank_{NUM_LATENT_FACTORS}",
        f"rank_{NUM_LATENT_FACTORS}_time_since_delivery_factors_{this_constraint}.csv",
    )
    time_lf_df = pd.read_csv(time_fmatrix)
    binned_years_labels = pickle.load(open(binned_years_axis_file, "rb"))

    time_lf_df.columns = binned_years_labels

    return time_lf_df

def load_indivd_lf(NUM_LATENT_FACTORS, this_constraint, grid_labels, ptb_grids):

    individ_fmatrix = os.path.join(
        DIR,
        f"multiway_rank_{NUM_LATENT_FACTORS}",
        f"rank_{NUM_LATENT_FACTORS}_individ_factors_{this_constraint}.csv",
    )

    indivd_lf_df = pd.read_csv(individ_fmatrix)
    indivd_lf_df['GRID']=grid_labels
    indivd_lf_df['preg_type'] = 'not-preterm'
    indivd_lf_df.loc[indivd_lf_df['GRID'].isin(ptb_grids), 'preg_type'] = 'preterm'
    lfs = [f'V{lf}' for lf in np.arange(1,NUM_LATENT_FACTORS+1)]

    return indivd_lf_df, lfs

def run_regression(analysis_df, x_colnames, pca_col_names, y_colname, transform_x=False, transform_y=False, logit=False, verbose=False):
    # lf_univar_prs_df = run_regression(analysis_df, x_colnames=[prs_column], pca_col_names=pca_col_names, y_colname=this_lf, std_x=True, std_y=True)
    # analysis_df, x_colnames=[prs_column], pca_col_names=pca_col_names, y_colname=this_lf, transform_x='std', transform_y='norm', logit=False


    assert len(y_colname) >1, "y_colname has more than one item"



    data_df = analysis_df.copy()
    standardize = lambda df, col_name: (df[col_name] - df[col_name].mean())/df[col_name].std()

    # independent variables (X)
    updated_x_colnames = []
    if transform_x == "std":
        if verbose:
            print("standardizing dependent variables (X).")
        for x_col in x_colnames:
            data_df[f'std_{x_col}'] = standardize(data_df, x_col)
            updated_x_colnames.append(f'std_{x_col}')
    elif transform_x == "norm":
        if verbose:
            print("normalizing dependent variables (X).")
        for x_col in x_colnames:
            scaler = MinMaxScaler()
            data_df[f'std_{x_col}'] = scaler.fit_transform(data_df.loc[:, [x_col]])
            updated_x_colnames.append(f'std_{x_col}')
    else:
        updated_x_colnames = x_colnames

    # dependent variable (Y)
    if transform_y =="std":
        if verbose:
            print("standardizing independent variables (Y).")
        updated_y_colname = f'std_{y_colname}'
        data_df[updated_y_colname] = standardize(data_df, y_colname)
    elif transform_y == "norm":
        if verbose:
            print("normalizing independent variables (Y).")
        scaler = MinMaxScaler()
        data_df[f'std_{y_colname}'] = scaler.fit_transform(data_df.loc[:, [y_colname]])
        updated_y_colname = f'std_{y_colname}'
    else:
        updated_y_colname = y_colname


    # set up indpeendent (X) and dependent (y) variables
    endo_x = data_df.loc[:, updated_x_colnames + pca_col_names].values
    y=data_df[updated_y_colname]
    X = sm.add_constant(endo_x)

    if logit:
        model = sm.Logit(y, X)
        results = model.fit()
        model_pval = results.llr_pvalue
        nobs = results.nobs
    else:
        model = sm.OLS(y, X)
        results = model.fit()
        model_pval = results.f_pvalue
        nobs = results.nobs

    # parse results
    lr_df = pd.read_html(StringIO(results.summary(xname=['const']+updated_x_colnames+pca_col_names).tables[1].as_html()), header=0,index_col=0)[0]
    lr_df.columns = ['coef','std_err','t','p-value', 'CI_0.025', 'CI_0.975']
    lr_df = lr_df.drop('const').reset_index()
    lr_df.rename({'index':'topic'},inplace=True, axis=1)
    lr_df['lower_err'] = np.array(lr_df['coef']  - lr_df['CI_0.025'])
    lr_df['upper_err'] = np.array(lr_df['CI_0.975']  - lr_df['coef'])
    # lr_df['prs_label'] = prs_column
    lr_df['model_pval'] =model_pval
    lr_df['nobs'] = nobs
    lr_df['independent_variable'] = y_colname
    lr_df['dependent_variable'] = ','.join(x_colnames)

    return lr_df

def prep_ptb_assoc_df_for_plot(data_df, pca_col_names, trait_details_df, ):

    # remove pcs
    prs_names = set(data_df['topic'].unique()).difference(pca_col_names)
    no_pcs_df =  data_df.loc[data_df['topic'].isin(prs_names),:].copy()

    # merge with trait details
    effect_label_df = pd.merge(no_pcs_df, trait_details_df.loc[:, ['Trait_ID', 'Trait_Category', 'Specific_Trait_Category', 'Consortia']], on='Trait_ID',  how='left')

    # modify names
    # effect_label_df.loc[effect_label_df['Mapped Trait(s) (Ontology)']=='diastolic blood pressure', 'Mapped Trait(s) (Ontology)']  = 'blood pressure diastolic'
    # effect_label_df.loc[effect_label_df['Mapped Trait(s) (Ontology)']=='systolic blood pressure', 'Mapped Trait(s) (Ontology)']  = 'blood pressure systolic'
    # effect_label_df['trait_label'] = effect_label_df['Mapped Trait(s) (Ontology)'] +"_" + effect_label_df['prs_label']

    # pvalue correct
    fdr_bool,pval_corr, _, _ = smm.multipletests(    effect_label_df.loc[:, 'p-value'],  method='fdr_bh')
    effect_label_df.loc[:, 'fdr_bh_adjusted_pvalue'] = pval_corr
    effect_label_df['pass_fdr'] = effect_label_df['fdr_bh_adjusted_pvalue']<0.05

    # effect_label_df.sort_values(['trait_label', 'pass_fdr'],inplace=True)
    return effect_label_df

def extract_covariate_effect_df(all_results_df, covar_name, trait_details_df):
    # pull out a single covariate's effect (e.g. mult_gestation) from every PRS x LF model, FDR-correct across those models
    covar_df = all_results_df.loc[all_results_df['topic'] == covar_name].copy()
    covar_df = pd.merge(covar_df, trait_details_df.loc[:, ['Trait_ID', 'Trait_Category', 'Specific_Trait_Category', 'Consortia']], on='Trait_ID', how='left')

    fdr_bool, pval_corr, _, _ = smm.multipletests(covar_df.loc[:, 'p-value'], method='fdr_bh')
    covar_df.loc[:, 'fdr_bh_adjusted_pvalue'] = pval_corr
    covar_df['pass_fdr'] = covar_df['fdr_bh_adjusted_pvalue'] < 0.05

    return covar_df

def set_up_for_heatmap(effect_label_df,mapped_to_each_disease_dict, order_key_each_disease_dict):


    effect_label_df['short_label'] =  effect_label_df['Mapped Trait(s) (Ontology)'].map(mapped_to_each_disease_dict)
    effect_label_df['short_label_order'] =  effect_label_df['short_label'].map(order_key_each_disease_dict)
    effect_label_df.sort_values(['short_label_order'], inplace=True)
    #
    # effect_label_df['short_label'] =  effect_label_df['Mapped Trait(s) (Ontology)'].map(mapped_to_each_disease_dict)
    # effect_label_df.sort_values(['big_category', 'Mapped Trait(s) (Ontology)'], inplace=True)
    # effect_label_df['short_label_prs']= effect_label_df['short_label'] + "_" + effect_label_df['dependent_variable']
    category_col_label='short_label'


    # pvalue correct within each category
    updated_pval_df = pd.DataFrame()
    for ind, gdf in effect_label_df.groupby(category_col_label, sort=False):

        fdr_bool,pval_corr, _, _ = smm.multipletests(    gdf.loc[:, 'p-value'],  method='fdr_bh')
        gdf.loc[:, 'p_adj_per_category'] = pval_corr
        gdf.loc[:, 'is_sig_per_category'] = gdf.loc[:, 'p_adj_per_category'] <0.05
        updated_pval_df = pd.concat([updated_pval_df, gdf])

    # repeat but correct for all tests
    _,all_pval_corr, _, _ = smm.multipletests(    updated_pval_df.loc[:, 'p-value'],  method='fdr_bh')
    updated_pval_df.loc[:, 'p_adj_all_tests'] = all_pval_corr
    updated_pval_df.loc[:, 'is_sig_all_tests'] = updated_pval_df.loc[:, 'p_adj_all_tests'] <0.05

    def anno_pval(x_row):

        if x_row['p_adj_all_tests'] < 0.05:
            return 'A'
        elif x_row['p_adj_per_category'] < 0.05:
            return 'C'
        elif x_row['p-value'] < 0.05:
            return '*'
        else:
            return ''

    updated_pval_df['p_anno'] = updated_pval_df.apply(lambda x: anno_pval(x), axis=1)

    mod_df = pd.DataFrame()
    mod_pval_df = pd.DataFrame()

    for ind, category in enumerate(updated_pval_df[category_col_label].unique()):

        cat_df = updated_pval_df.loc[updated_pval_df[category_col_label] == category, :].copy()
        cat_df.sort_values("Mapped Trait(s) (Ontology)", inplace=True)

        # sort within inner category
        for iind, inner_cat in enumerate(cat_df["Mapped Trait(s) (Ontology)"].unique()):

            inner_cat_df = cat_df.loc[cat_df["Mapped Trait(s) (Ontology)"] == inner_cat].copy()

            heat_df = (
                inner_cat_df.loc[:,["lf", "Polygenic Score (PGS) ID", "coef"],]
                .pivot(index="lf", columns="Polygenic Score (PGS) ID", values="coef")
                .copy()
            )

            pval_df = (
                inner_cat_df.loc[:,["lf", "Polygenic Score (PGS) ID", "p_anno"],]
                .pivot(index="lf", columns="Polygenic Score (PGS) ID", values="p_anno")
                .copy()
            )

            if heat_df.shape[1] != 1:
                cg = sns.clustermap(heat_df, cmap="vlag", center=0)
                plt.close()
                new_col_order = cg.dendrogram_col.reordered_ind
            else:
                new_col_order = 0

            clust_df = heat_df.iloc[:, new_col_order].copy()
            pval_clust_df = pval_df.iloc[:, new_col_order].copy()
            mod_df = pd.concat([mod_df, clust_df], axis=1)
            mod_pval_df = pd.concat([mod_pval_df, pval_clust_df], axis=1)

        if ind == (updated_pval_df[category_col_label].nunique() - 1):
            continue

        mod_df[f"blank_{ind}"] = 0
        mod_df[f"blank1_{ind}"] = 0
        mod_pval_df[f"blank_{ind}"] = ""
        mod_pval_df[f"blank1_{ind}"] = ""



    return mod_df, mod_pval_df

def plot_heatmap_lf_vs_prs(mod_df, mod_pval_df, lf_prs_plot_df, savefig=False):

    sns.set(style="ticks", font_scale=1, rc={"figure.figsize": (13, 5)})
    grid_kws = {"width_ratios": (0.999999, 0.01), "hspace": 0}
    fig, (ax, cbar_ax) = plt.subplots(ncols=2, gridspec_kw=grid_kws)
    sns.heatmap(
        mod_df,
        cmap="PRGn",
        center=0,
        vmin=np.floor(mod_df.min().min()*100)/100,
        vmax=np.floor(mod_df.max().max()*100)/100,
        ax=ax,
        cbar_ax=cbar_ax,
        cbar_kws={"orientation": "vertical"},
        linewidth=0.1,
        linecolor="white",
        annot=mod_pval_df,
        fmt='s',
        xticklabels=True,
    )

    # create label
    temp_df = lf_prs_plot_df.drop_duplicates("Polygenic Score (PGS) ID").copy()
    pgsid_to_name_dict = dict(zip(temp_df["Polygenic Score (PGS) ID"], temp_df["short_label"]))
    new_xlabs = [pgsid_to_name_dict[x.get_text()] if x.get_text().startswith("PG") else "BLANK" for x in ax.get_xticklabels()]


    # cover blank columns
    cover_blank = []
    for i, ix in enumerate(np.where([x == "BLANK" for x in new_xlabs])[0]):
        rect = Rectangle((ix, 0), 1, 9)
        cover_blank.append(rect)

    pc = PatchCollection(cover_blank, facecolor="white", alpha=1, edgecolor=None)
    ax.add_collection(pc)


    ax2_ticks_pos = []
    ax2_ticks_labels = []
    for label in np.unique([x if not x.startswith("BLANK") else "" for x in new_xlabs])[1:]:

        pos_bool = np.where(np.array(new_xlabs) == label)[0]
        ax2_ticks_labels.append(label)

        if len(pos_bool) == 1:
            pos_tick_label = (pos_bool[0] + pos_bool[0] + 1) / 2
            ax2_ticks_pos.append(pos_tick_label)

        elif (len(pos_bool) % 2) != 0:
            pos_tick_label = (pos_bool[0] + pos_bool[-1] + 1) / 2
            ax2_ticks_pos.append(pos_tick_label)

        else:
            pos_tick_label = (pos_bool[0] + pos_bool[-1]) / 2

            if len(pos_bool) % 2 == 0:
                pos_tick_label = pos_tick_label + 0.5

            ax2_ticks_pos.append(pos_tick_label)

        ax.plot([pos_bool[0], pos_bool[-1]+1], [0,0], '-', color='gray', linewidth=0.5)
        ax.plot([pos_bool[0], pos_bool[-1]+1], [8,8], '-', color='gray', linewidth=1, zorder=1)

    # add vertical line at the end of each section
    ix_starts = np.where(np.array(new_xlabs)[:-1] != np.array(new_xlabs)[1:])[0].tolist()
    ix_starts.append(len(new_xlabs))
    x_start = 0
    for count, lab in enumerate(new_xlabs):

        if lab.startswith("BLANK"):
            continue
        if count == (len(new_xlabs) - 1):
            continue
        if lab != new_xlabs[count + 1]:
            ax.plot([count + 1, count + 1], [0, 8], "-", color="gray", linewidth=0.5)
            ax.plot([count + 3, count + 3], [0, 8], "-", color="gray", linewidth=0.5)

    ax.plot([0 , 0], [0, 9], "-", color="gray", linewidth=0.5)
    ax.plot([ax.get_xlim()[-1] , ax.get_xlim()[-1]], [0, 8], "-", color="gray", linewidth=0.5, clip_on=False)


    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(ax2_ticks_pos)
    ax2.set_xticklabels(ax2_ticks_labels, rotation=45, va="bottom", ha="left")


    sns.despine(ax=ax, top=True, bottom=True, left=True, right=True)
    sns.despine(ax=ax2, top=True, bottom=True, left=True, right=True)

    ax.tick_params(which="major", width=0.4, size=3)
    ax2.tick_params(which="major", width=0.4, size=3)
    cbar_ax.tick_params(which="major", width=0.4, size=3)


    # modify x ticks
    new_xticks = []
    new_xticklabels = []
    for xt in ax.get_xticklabels():

        xtext = xt.get_text()
        xtext_pos = xt.get_position()

        if xtext.startswith("blank"):
            continue

        new_xticks.append(xtext_pos[0])
        new_xticklabels.append(xtext)

    ax.set_xticks(new_xticks)
    ax.set_xticklabels(new_xticklabels, fontsize=8)
    ax.set_yticklabels([x.get_text().replace("V", "F") for x in ax.get_yticklabels()])
    ax.set_ylabel("Latent Factor")
    ax.set_xlabel('Polygenic Risk Score ID')
    ax.tick_params(axis='x', length=0)

    plt.subplots_adjust(left=0.05, right=0.95, top=0.8, bottom=0.24, wspace=0.05)

    fig.text(0.937, 0.42, 'Effect Size (Beta)', ha='center', rotation='vertical', fontsize=10)

    if savefig:
        plt.savefig(OUTPUT_DIR.joinpath(f"{DATE}_latentfactor_assoc_with_prs_effect_size_heatmap.pdf"), transparent=True)

def load_white_only_covars(COHORT_FILE, COVAR_FILE):
    white_df = pd.read_csv( COHORT_FILE, sep="\t")
    white_grids = white_df['GRID'].unique()

    # load covariates
    covar_df = pd.read_csv( COVAR_FILE, sep="\t")

    # keep only white_grids
    white_covar_df = covar_df.loc[covar_df['GRID'].isin(white_grids)].copy()

    label_colname = 'binary_delivery'
    white_label_df = white_covar_df.loc[:, ['GRID','delivery']].copy()
    white_label_df[label_colname]= (white_label_df['delivery']=='all_preterm').map(int)
    white_ptb_grids = white_label_df.loc[white_label_df['delivery']=='all_preterm', 'GRID'].values

    return white_label_df, white_ptb_grids

def load_pcs(PCA_FILE, n_pcs=15):
    pca_df=pd.read_csv(PCA_FILE, sep="\t")
    pca_df.drop(columns={'IID'}, inplace=True)
    pca_col_names = [f'PC{num}' for num in np.arange(1,n_pcs+1)]

    return pca_df, pca_col_names

def load_mult_gest_covar(mult_gest_file):
    # dummy-code gestation type; singleton is the reference (0), multiple gestation = 1
    mult_gest_df = pd.read_csv(mult_gest_file, sep="\t")
    mult_gest_df['mult_gestation'] = (mult_gest_df['gestation'] == 'multiple').astype(int)
    return mult_gest_df.loc[:, ['GRID', 'mult_gestation']]

def univar_regress_wrapper(prs_covar_lf_df, prs_col_names, lf_cols, pca_col_names, clustermap_sig_lfs=True, scatter_sig_lf=True, exp_label=''):


    univar_lf_prs_df = pd.DataFrame()
    for ind, prs_column in enumerate(prs_col_names):
        print(f"On {ind} of {len(prs_col_names)}")
        analysis_df = prs_covar_lf_df.loc[:, lf_cols + pca_col_names + [prs_column]].copy()

        for this_lf in lf_cols:
            # LF ~ PRS + PCs  (for each LF and PRS)
            lf_univar_prs_df = run_regression(analysis_df, x_colnames=[prs_column], pca_col_names=pca_col_names, y_colname=this_lf, transform_x='std', transform_y='norm')
            lf_univar_prs_df['Trait_ID'] = prs_column
            lf_univar_prs_df['lf']= this_lf
            univar_lf_prs_df = pd.concat([univar_lf_prs_df, lf_univar_prs_df])



    lf_prs_plot_df = prep_ptb_assoc_df_for_plot(univar_lf_prs_df, pca_col_names, meta_df, )
    sig_lf_prs_plot_df = lf_prs_plot_df[lf_prs_plot_df['pass_fdr'] == True].copy()

    dep2cat = dict(zip(sig_lf_prs_plot_df['dependent_variable'], sig_lf_prs_plot_df['Trait_Category']))
    wide_sig_lf_prs_plot_df = sig_lf_prs_plot_df.pivot(index='dependent_variable', columns='independent_variable', values='pass_fdr').reset_index()
    wide_sig_lf_prs_plot_df['trait'] = wide_sig_lf_prs_plot_df['dependent_variable'].map(dep2cat)
    wide_sig_lf_prs_plot_df.drop(['dependent_variable'], axis=1, inplace=True)
    wide_sig_lf_prs_plot_df.set_index('trait', inplace=True)
    wide_sig_lf_prs_plot_df.columns.name=""
    wide_sig_lf_prs_plot_df.reset_index(inplace=True)
    wide_sig_lf_prs_plot_df.set_index('trait', inplace=True)


    # plot
    if clustermap_sig_lfs:
        sns.set(style="ticks",  font_scale=1.0, rc={"figure.figsize": (8, 8)})
        sns.clustermap(wide_sig_lf_prs_plot_df.apply(pd.to_numeric, errors='coerce').fillna(0))
        plt.savefig(OUTPUT_DIR.joinpath(f'{DATE}_clustermap_fdr-sig_{exp_label}_lf_with_prs_univariate.png'))


    # plot scatter
    if scatter_sig_lf:
        n_plots = sig_lf_prs_plot_df.shape[0]
        nrows= 4
        ncols = int(np.ceil(n_plots/nrows))

        sns.set(style="ticks",  font_scale=1.0, rc={"figure.figsize": (14, 10)})
        fig, axs = plt.subplots(nrows=nrows, ncols=ncols)
        axs = axs.ravel()
        prs_covar_lf_df
        for ind, (_, row) in enumerate(sig_lf_prs_plot_df.iterrows()):

            ax = axs[ind]
            row['dependent_variable']
            row['independent_variable']

            corr_df = prs_covar_lf_df[[row['dependent_variable'], row['independent_variable']]].copy()
            sns.scatterplot(data=corr_df, x=row['dependent_variable'], y=row['independent_variable'],
                            marker='.', alpha=0.5,ax=ax)
            ax.set_title(row['Trait_Category'])
            ax.set_xlabel('PRS')


        plt.tight_layout()
        plt.savefig(OUTPUT_DIR.joinpath(f'{DATE}_scatter_fdr-sig_{exp_label}_lf_with_prs_univariate.png'))



    return sig_lf_prs_plot_df, univar_lf_prs_df, lf_prs_plot_df


def interaction_regress_wrapper(prs_covar_lf_df, prs_col_names, lf_cols, pca_col_names, exp_label='', extra_covar_cols=None):
    # PTB status ~ PRS + LF + PRS*LF + PCs (+ extra_covar_cols)  (for each PRS and LF combination)

    if len(lf_cols) == 0:
        print("No LFs to test.")
        return pd.DataFrame(), pd.DataFrame()

    extra_covar_cols = extra_covar_cols or []
    all_covar_cols = pca_col_names + extra_covar_cols

    standardize = lambda df, col_name: (df[col_name] - df[col_name].mean())/df[col_name].std()

    analysis_base_df = prs_covar_lf_df.copy()
    analysis_base_df['ptb_status'] = (analysis_base_df['preg_type'] == 'preterm').astype(int)

    all_results_df = pd.DataFrame()
    for ind, prs_column in enumerate(prs_col_names):
        print(f"Interaction model: {ind} of {len(prs_col_names)}")

        for this_lf in lf_cols:
            data_df = analysis_base_df.loc[:, [prs_column, this_lf] + all_covar_cols + ['ptb_status']].copy()

            # standardize PRS (same as transform_x='std' in existing model)
            std_prs_col = f'std_{prs_column}'
            data_df[std_prs_col] = standardize(data_df, prs_column)

            # normalize LF via MinMaxScaler (same as transform_y='norm' in existing model)
            norm_lf_col = f'norm_{this_lf}'
            scaler = MinMaxScaler()
            data_df[norm_lf_col] = scaler.fit_transform(data_df.loc[:, [this_lf]])

            # interaction term
            interact_col = f'{std_prs_col}_x_{norm_lf_col}'
            data_df[interact_col] = data_df[std_prs_col] * data_df[norm_lf_col]

            x_colnames = [std_prs_col, norm_lf_col, interact_col]
            result_df = run_regression(data_df, x_colnames=x_colnames, pca_col_names=all_covar_cols, y_colname='ptb_status', transform_x=False, transform_y=False, logit=True)
            result_df['Trait_ID'] = prs_column
            result_df['lf'] = this_lf
            all_results_df = pd.concat([all_results_df, result_df])

    # FDR correct only on interaction terms
    interaction_only_df = all_results_df[all_results_df['topic'].str.contains('_x_')].copy()
    interaction_plot_df = prep_ptb_assoc_df_for_plot(interaction_only_df, all_covar_cols, meta_df)

    return interaction_plot_df, all_results_df


def interaction_formula_regress_wrapper(prs_covar_lf_df, prs_col_names, lf_cols, pca_col_names, exp_label=''):
    # PTB status ~ PRS + LF + PRS:LF + PCs  (formula-based interaction, no manual product term)

    if len(lf_cols) == 0:
        print("No LFs to test.")
        return pd.DataFrame(), pd.DataFrame()

    standardize = lambda df, col_name: (df[col_name] - df[col_name].mean())/df[col_name].std()

    analysis_base_df = prs_covar_lf_df.copy()
    analysis_base_df['ptb_status'] = (analysis_base_df['preg_type'] == 'preterm').astype(int)

    all_results_df = pd.DataFrame()
    for ind, prs_column in enumerate(prs_col_names):
        print(f"Formula interaction model: {ind} of {len(prs_col_names)}")

        for this_lf in lf_cols:
            data_df = analysis_base_df.loc[:, [prs_column, this_lf] + pca_col_names + ['ptb_status']].copy()

            std_prs_col = f'std_{prs_column}'
            data_df[std_prs_col] = standardize(data_df, prs_column)

            norm_lf_col = f'norm_{this_lf}'
            scaler = MinMaxScaler()
            data_df[norm_lf_col] = scaler.fit_transform(data_df.loc[:, [this_lf]])

            q = lambda name: f'Q("{name}")'
            pc_terms = ' + '.join([q(pc) for pc in pca_col_names])
            formula = f'ptb_status ~ {q(std_prs_col)} + {q(norm_lf_col)} + {q(std_prs_col)}:{q(norm_lf_col)} + {pc_terms}'

            model = smf.logit(formula, data=data_df)
            results = model.fit(disp=0)

            lr_df = pd.read_html(StringIO(results.summary().tables[1].as_html()), header=0, index_col=0)[0]
            lr_df.columns = ['coef', 'std_err', 'z', 'p-value', 'CI_0.025', 'CI_0.975']
            lr_df = lr_df.drop('Intercept').reset_index()
            lr_df.rename({'index': 'topic'}, inplace=True, axis=1)
            lr_df['lower_err'] = np.array(lr_df['coef'] - lr_df['CI_0.025'])
            lr_df['upper_err'] = np.array(lr_df['CI_0.975'] - lr_df['coef'])
            lr_df['model_pval'] = results.llr_pvalue
            lr_df['nobs'] = results.nobs
            lr_df['independent_variable'] = 'ptb_status'
            lr_df['dependent_variable'] = f'{prs_column},{this_lf}'
            lr_df['Trait_ID'] = prs_column
            lr_df['lf'] = this_lf
            all_results_df = pd.concat([all_results_df, lr_df])

    interaction_only_df = all_results_df[all_results_df['topic'].str.contains(':')].copy()
    interaction_plot_df = prep_ptb_assoc_df_for_plot(interaction_only_df, pca_col_names, meta_df)

    return interaction_plot_df, all_results_df


def filter_lf_by_variance(prs_covar_lf_df, lf_cols, percentile=80):
    lf_variances = prs_covar_lf_df[lf_cols].var().sort_values(ascending=False)
    print(f"LF variances:\n{lf_variances.to_string()}\n")
    variance_threshold = np.percentile(lf_variances, percentile)
    passing_lfs = lf_variances[lf_variances >= variance_threshold].index.tolist()
    print(f"Variance {percentile}th percentile threshold: {variance_threshold:.6f}")
    print(f"LFs passing variance filter: {len(passing_lfs)} / {len(lf_cols)}")
    if len(passing_lfs) < len(lf_cols):
        print(f"Removed LFs: {sorted(set(lf_cols) - set(passing_lfs))}")
    return passing_lfs


def mod_unclust_heatmap(coef_df, pval_df, plot_title, label_dict, ht=14, wd=27, vmin=None, vmax=None, savefig=False):
    sns.set_theme(style="ticks", font_scale=1.0, rc={"figure.figsize": (27, 24)})
    cmap = sns.diverging_palette(145, 300, s=60, as_cmap=True)

    from scipy.cluster.hierarchy import linkage as _linkage, leaves_list as _leaves_list
    from scipy.spatial.distance import pdist as _pdist

    # cluster columns within each Specific_Trait_Category group
    groups = [col.split("_PGS")[0] for col in coef_df.columns]
    seen_groups = []
    group_col_indices = {}
    for i, g in enumerate(groups):
        if g not in group_col_indices:
            seen_groups.append(g)
            group_col_indices[g] = []
        group_col_indices[g].append(i)

    clustered_col_order = []
    for g in seen_groups:
        indices = group_col_indices[g]
        if len(indices) > 1:
            sub_data = coef_df.iloc[:, indices].fillna(0).values.T
            col_linkage = _linkage(_pdist(sub_data, metric='euclidean'), method='complete')
            order = _leaves_list(col_linkage)
            clustered_col_order.extend([indices[k] for k in order])
        else:
            clustered_col_order.extend(indices)

    coef_df = coef_df.iloc[:, clustered_col_order]
    pval_df = pval_df.iloc[:, clustered_col_order]

    # insert NaN separator columns between groups
    groups = [col.split("_PGS")[0] for col in coef_df.columns]
    plot_coef_df = pd.DataFrame(index=coef_df.index)
    plot_pval_df = pd.DataFrame(index=pval_df.index)
    plot_label_dict = {}
    prev_group = None
    sep_idx = 0
    for col, group in zip(coef_df.columns, groups):
        if prev_group is not None and group != prev_group:
            sep_name = f"__sep_{sep_idx}__"
            plot_coef_df[sep_name] = np.nan
            plot_pval_df[sep_name] = ""
            plot_label_dict[sep_name] = ""
            sep_idx += 1
        plot_coef_df[col] = coef_df[col]
        plot_pval_df[col] = pval_df[col]
        plot_label_dict[col] = label_dict[col]
        prev_group = group
    row_linkage_matrix = _linkage(_pdist(coef_df.fillna(0).values, metric='euclidean'), method='complete')

    cm = sns.clustermap(
        plot_coef_df, figsize=(wd, ht), cmap=cmap, center=0,
        dendrogram_ratio=(0.01, 0.01), col_cluster=False, row_cluster=True,
        row_linkage=row_linkage_matrix,
        tree_kws={"linewidths": 0},
        xticklabels=1, linewidths=.2, linecolor='white',
        cbar_pos=(0.4, 0, 0.2, 0.03),
        cbar_kws={"orientation": "horizontal"},
        vmin=vmin, vmax=vmax
    )
    cm.ax_row_dendrogram.set_visible(False)
    hm_pos = cm.ax_heatmap.get_position()
    dend_pos = cm.ax_row_dendrogram.get_position()
    cm.ax_heatmap.set_position([dend_pos.x0, hm_pos.y0, hm_pos.x1 - dend_pos.x0, hm_pos.height])

    ax = cm.ax_heatmap
    xtick_labels = ax.get_xticklabels()
    is_sep = [x.get_text().startswith("__sep_") for x in xtick_labels]
    top_labels = [plot_label_dict.get(x.get_text(), "") for x in xtick_labels]
    bottom_labels = ["" if s else x.get_text().split("_")[-1] for x, s in zip(xtick_labels, is_sep)]
    ax.xaxis.tick_bottom()
    ax.tick_params(axis="x", labelbottom=True)

    top_ax = ax.figure.add_axes(ax.get_position())
    top_ax.set_frame_on(False)
    top_ax.yaxis.set_visible(False)
    top_ax.set_xlim(ax.get_xlim())
    top_ax.set_xticks(ax.get_xticks())
    top_ax.set_xticklabels(top_labels, rotation=90, ha="center", fontsize=14)
    top_ax.xaxis.tick_top()
    top_ax.tick_params(axis="x", labeltop=True)

    ax.set_xticklabels(bottom_labels, rotation=90, ha='center', fontsize=14)

    for tick, sep in zip(ax.xaxis.get_major_ticks(), is_sep):
        if sep:
            tick.tick1line.set_visible(False)
            tick.tick2line.set_visible(False)
    for tick, sep in zip(top_ax.xaxis.get_major_ticks(), is_sep):
        if sep:
            tick.tick1line.set_visible(False)
            tick.tick2line.set_visible(False)

    cm.ax_heatmap.set_yticklabels(cm.ax_heatmap.get_yticklabels(), rotation=0, horizontalalignment='left', fontsize=14)
    cm.ax_heatmap.tick_params(axis='y', length=4)
    cm.ax_heatmap.set_ylabel('Latent Factors', fontsize=14)
    cm.ax_heatmap.set_xlabel('Polygenic Risk Score', fontsize=14)
    cm.cax.set_xlabel(plot_title, fontsize=14)

    row_order = cm.dendrogram_row.reordered_ind
    reordered_pval_df = plot_pval_df.iloc[row_order, :].reset_index(drop=True)
    reordered_row_labels = plot_pval_df.index[row_order]
    for i in range(reordered_pval_df.shape[0]):
        lf_num = str(reordered_row_labels[i])
        for j in range(reordered_pval_df.shape[1]):
            if is_sep[j]:
                continue
            value = reordered_pval_df.iloc[i, j]
            if value == "***":
                color = '#b20000'
            elif value == "*":
                color = 'black'
            else:
                continue
            rect = Rectangle((j, i), 1, 1, edgecolor=color, linewidth=1.5, facecolor='none')
            ax.add_patch(rect)
            ax.text(j + 0.5, i + 0.5, lf_num, ha='center', va='center',
                    fontsize=14, fontweight='bold', color=color)

    if savefig:
        cm.savefig(savefig)
    plt.show()
    return cm


def split_diag_heatmap(main_effects_df, short_label_dict, manual_order, trait_details_df, plot_title='Main Effects', ht=14, wd=27, savefig=False):
    from matplotlib.patches import Polygon as MplPolygon
    from matplotlib.colors import TwoSlopeNorm

    sns.set_theme(style="ticks", font_scale=1.0)
    lf_cmap = sns.diverging_palette(250, 30, s=80, l=55, as_cmap=True)
    prs_cmap = sns.diverging_palette(145, 300, s=80, l=55, as_cmap=True)

    lf_df = main_effects_df[main_effects_df['topic'].str.startswith('norm_')].copy()
    prs_df = main_effects_df[main_effects_df['topic'].str.startswith('std_')].copy()

    trait_cols = trait_details_df[['Trait_ID', 'Specific_Trait_Category']].drop_duplicates('Trait_ID')
    lf_df = lf_df.merge(trait_cols, on='Trait_ID', how='left')
    prs_df = prs_df.merge(trait_cols, on='Trait_ID', how='left')

    for df in [lf_df, prs_df]:
        df.drop(df.index[~(df['Trait_ID'].str.startswith('PGS') & df['Trait_ID'].isin(short_label_dict.keys()))], inplace=True)
        df['lf_num'] = df['lf'].map(lambda x: int(x.split('V')[-1]))
        df['plot_trait_label'] = df['Trait_ID'].map(short_label_dict)
        df['plot_trait_label'] = pd.Categorical(df['plot_trait_label'], categories=manual_order, ordered=True)
        df['Specific_Trait_Category'] = df['Specific_Trait_Category'].fillna('')
        df['xlab'] = df['Specific_Trait_Category'] + '_' + df['Trait_ID']
        df.sort_values(['plot_trait_label', 'coef'], ascending=True, inplace=True)

    ordered_xlabs = lf_df.drop_duplicates('xlab')['xlab'].tolist()
    xlab_to_label = dict(zip(lf_df['xlab'], lf_df['plot_trait_label'].astype(str)))

    lf_dedup = lf_df.drop_duplicates(subset=['xlab', 'lf_num'])
    prs_dedup = prs_df.drop_duplicates(subset=['xlab', 'lf_num'])
    lf_wide = lf_dedup.pivot(index='lf_num', columns='xlab', values='coef')[ordered_xlabs].sort_index()
    prs_wide = prs_dedup.pivot(index='lf_num', columns='xlab', values='coef')[ordered_xlabs].sort_index()
    lf_pval_wide = lf_dedup.pivot(index='lf_num', columns='xlab', values='p-value')[ordered_xlabs].sort_index()
    prs_pval_wide = prs_dedup.pivot(index='lf_num', columns='xlab', values='p-value')[ordered_xlabs].sort_index()

    lf_pvals_flat = lf_pval_wide.values.ravel()
    lf_fdr_mask = np.full_like(lf_pvals_flat, False, dtype=bool)
    valid_lf = ~np.isnan(lf_pvals_flat)
    lf_fdr_mask[valid_lf] = smm.multipletests(lf_pvals_flat[valid_lf], method='fdr_bh')[0]
    lf_fdr_wide = pd.DataFrame(lf_fdr_mask.reshape(lf_pval_wide.shape), index=lf_pval_wide.index, columns=lf_pval_wide.columns)

    prs_pvals_flat = prs_pval_wide.values.ravel()
    prs_fdr_mask = np.full_like(prs_pvals_flat, False, dtype=bool)
    valid_prs = ~np.isnan(prs_pvals_flat)
    prs_fdr_mask[valid_prs] = smm.multipletests(prs_pvals_flat[valid_prs], method='fdr_bh')[0]
    prs_fdr_wide = pd.DataFrame(prs_fdr_mask.reshape(prs_pval_wide.shape), index=prs_pval_wide.index, columns=prs_pval_wide.columns)

    nrows, ncols = lf_wide.shape

    lf_vals = lf_wide.values.ravel()
    lf_vals = lf_vals[~np.isnan(lf_vals)]
    lf_abs_max = max(abs(lf_vals.min()), abs(lf_vals.max()))
    lf_norm = TwoSlopeNorm(vcenter=0, vmin=-lf_abs_max, vmax=lf_abs_max)

    prs_vals = prs_wide.values.ravel()
    prs_vals = prs_vals[~np.isnan(prs_vals)]
    prs_abs_max = max(abs(prs_vals.min()), abs(prs_vals.max()))
    prs_norm = TwoSlopeNorm(vcenter=0, vmin=-prs_abs_max, vmax=prs_abs_max)

    fig, ax = plt.subplots(figsize=(wd, ht))

    for i in range(nrows):
        for j in range(ncols):
            lf_val = lf_wide.iloc[i, j]
            prs_val = prs_wide.iloc[i, j]

            lf_p = lf_pval_wide.iloc[i, j]
            prs_p = prs_pval_wide.iloc[i, j]

            if not np.isnan(lf_val) and lf_fdr_wide.iloc[i, j]:
                tri = MplPolygon([(j, i), (j, i+1), (j+1, i+1)],
                                 facecolor=lf_cmap(lf_norm(lf_val)), edgecolor='white', linewidth=0.3)
                ax.add_patch(tri)
            if not np.isnan(prs_val) and prs_fdr_wide.iloc[i, j]:
                tri = MplPolygon([(j, i), (j+1, i), (j+1, i+1)],
                                 facecolor=prs_cmap(prs_norm(prs_val)), edgecolor='white', linewidth=0.3)
                ax.add_patch(tri)

            # cell_border = Rectangle((j, i), 1, 1, facecolor='none', edgecolor='black', linewidth=0.3)
            # ax.add_patch(cell_border)

    ax.set_xlim(0, ncols)
    ax.set_ylim(0, nrows)
    ax.invert_yaxis()

    ax.set_xticks(np.arange(ncols) + 0.5)
    ax.set_yticks(np.arange(nrows) + 0.5)
    bottom_labels = [col.split("_")[-1] for col in lf_wide.columns]
    ax.set_xticklabels(bottom_labels, rotation=90, ha='center', fontsize=14)
    ax.set_yticklabels(lf_wide.index, fontsize=14)

    top_labels = [xlab_to_label.get(col, '') for col in lf_wide.columns]
    top_ax = ax.twiny()
    top_ax.set_xlim(ax.get_xlim())
    top_ax.set_xticks(np.arange(ncols) + 0.5)
    top_ax.set_xticklabels(top_labels, rotation=90, ha='center', fontsize=14)

    groups = [col.split("_PGS")[0] for col in lf_wide.columns]
    prev_group = None
    for j, group in enumerate(groups):
        if prev_group is not None and group != prev_group:
            ax.axvline(x=j, color='white', linewidth=3, zorder=5)
        prev_group = group

    ax.set_ylabel('Latent Factors', fontsize=14)
    ax.set_xlabel('Polygenic Risk Score', fontsize=14)
    ax.tick_params(axis='y', length=4)

    lf_cbar_ax = fig.add_axes([0.15, -0.06, 0.3, 0.02])
    lf_sm = plt.cm.ScalarMappable(cmap=lf_cmap, norm=lf_norm)
    lf_sm.set_array([])
    lf_cbar = fig.colorbar(lf_sm, cax=lf_cbar_ax, orientation='horizontal')
    lf_cbar.set_label('LF Effect Size', fontsize=14)

    prs_cbar_ax = fig.add_axes([0.55, -0.06, 0.3, 0.02])
    prs_sm = plt.cm.ScalarMappable(cmap=prs_cmap, norm=prs_norm)
    prs_sm.set_array([])
    prs_cbar = fig.colorbar(prs_sm, cax=prs_cbar_ax, orientation='horizontal')
    prs_cbar.set_label('PRS Effect Size', fontsize=14)

    sns.despine(ax=ax, top=True, bottom=True, left=True, right=True)
    sns.despine(ax=top_ax, top=True, bottom=True, left=True, right=True)

    plt.tight_layout()
    if savefig:
        fig.savefig(savefig, bbox_inches='tight')
    plt.show()
    return fig, ax


def load_short_labels():
    prs_plot_file = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/dependencies/2024-12-16_ptb_assoc_with_prs_effect_size_grouped_for_plot.csv"
    prs_plot_df = pd.read_csv(prs_plot_file)
    short_label_dict = prs_plot_df.loc[:,['topic','Trait Label']].set_index('topic').to_dict()['Trait Label']
    manual_order = ['A1C', 'T1DM', 'T2DM', 'CVD', 'TGs', 'Cholesterol', 'HDL', 'LDL', 'BMI', 'WHR', 'SBP', 'DBP', 'Depression', 'Schizophrenia', 'BMD']
    return short_label_dict, manual_order


def add_sig_and_xlab(df):
    df = df.copy()
    df['lf_num'] = df['lf'].map(lambda x: int(x.split('V')[-1]))
    df['sig_marker'] = ''
    df.loc[df["p-value"] < 0.05, 'sig_marker'] = '*'
    df.loc[df["pass_fdr"] == True, 'sig_marker'] = '***'
    df['Specific_Trait_Category'] = df['Specific_Trait_Category'].fillna('')
    df.sort_values(['Specific_Trait_Category', 'lf'], inplace=True)
    df['xlab'] = df['Specific_Trait_Category'] + "_" + df['Trait_ID']
    return df


def filter_to_pgs(df, short_label_dict, manual_order):
    filt = df.loc[df['Specific_Trait_Category'] != "", :].copy()
    filt = filt.loc[
        filt['Trait_ID'].str.startswith("PGS") & filt['Trait_ID'].isin(short_label_dict.keys()), :
    ].copy()
    filt['plot_trait_label'] = filt['Trait_ID'].map(short_label_dict)
    filt['plot_trait_label'] = pd.Categorical(filt['plot_trait_label'], categories=manual_order, ordered=True)
    filt.sort_values(['plot_trait_label', 'coef'], ascending=True, inplace=True)
    return filt


def pivot_to_wide(df, value_col='coef'):
    short_dict = df.loc[:, ['xlab', 'plot_trait_label']].set_index('xlab').to_dict()['plot_trait_label']
    df = df.drop_duplicates(subset=['xlab', 'lf_num'], keep='first')
    val_wide = df.pivot(index='xlab', columns='lf_num', values=value_col).T.copy()
    pval_wide = df.pivot(index='xlab', columns='lf_num', values='sig_marker').T.copy()
    val_wide = val_wide.loc[:, val_wide.columns.notna()]
    pval_wide = pval_wide.loc[:, pval_wide.columns.notna()]
    return val_wide, pval_wide, short_dict


def interaction_regress_varfilt_wrapper(prs_covar_lf_df, prs_col_names, lf_cols, pca_col_names, percentile=80, exp_label=''):
    # PTB status ~ PRS + LF + PRS*LF + PCs  (variance-filtered LFs only)

    filtered_lf_cols = filter_lf_by_variance(prs_covar_lf_df, lf_cols, percentile)

    interaction_plot_df, all_results_df = interaction_regress_wrapper(
        prs_covar_lf_df, prs_col_names, filtered_lf_cols, pca_col_names, exp_label=exp_label)

    return interaction_plot_df, all_results_df, filtered_lf_cols


# %% 
# -----------
# MAIN
# -----------

###
###    LOAD DATA
###

# tensor decomp and labels
NUM_LATENT_FACTORS = 33   # 18 was the best
input_tensor = pickle.load(open(tensor_file, 'rb'))
phe_labels, grid_labels, binned_years_labels = load_factor_matrix(NUM_LATENT_FACTORS, this_constraint)


# load delivery information
delivery_df = pd.read_csv(delivery_file, sep="\t")
ptb_grids = delivery_df.loc[delivery_df['consensus_label'] == 'preterm', 'GRID'].unique()
term_grids = delivery_df.loc[delivery_df['consensus_label'] == 'term', 'GRID'].unique()

# load latent factor (individ x lf) weight matrix
individ_lf, lf_cols = load_indivd_lf(NUM_LATENT_FACTORS, this_constraint, grid_labels, ptb_grids)
phe_df = load_phe_lf(NUM_LATENT_FACTORS, this_constraint)

# load prs data
all_prs_df, meta_df, prs_col_names = load_all_prs_data()

# load PCS
pca_df, pca_col_names = load_pcs(PCA_FILE, n_pcs=15)

# three way merge
temp_merge_lf_df = pd.merge(all_prs_df, pca_df, on='FID', how='inner')
prs_covar_lf_df = pd.merge(temp_merge_lf_df, individ_lf, left_on='FID', right_on='GRID', how='inner')
prs_covar_lf_df.drop(columns={'GRID'}, inplace=True)
# remove PGS000116  -> opposite direction to the other PRSs


# %% 
# save regression inputs

# regression_inputs_dir = OUTPUT_DIR.joinpath('regression_inputs')
# regression_inputs_dir.mkdir(exist_ok=True)
# prs_covar_lf_df.to_csv(regression_inputs_dir.joinpath('prs_covar_lf_df.csv'), index=False)
# with open(regression_inputs_dir.joinpath('prs_col_names.txt'), 'w') as f:
#     f.write('\n'.join(prs_col_names))
# with open(regression_inputs_dir.joinpath('lf_cols.txt'), 'w') as f:
#     f.write('\n'.join(lf_cols))
# with open(regression_inputs_dir.joinpath('pca_col_names.txt'), 'w') as f:
#     f.write('\n'.join(pca_col_names))


# %% 
###
###    REGRESSION MODELS
###

# ------ MODEL 1: LF ~ PRS + PCs  (repeat for each LF and PRS) --------
sig_lf_prs_plot_df, univar_lf_prs_df, all_lf_prs_plot_df = univar_regress_wrapper(prs_covar_lf_df, prs_col_names, lf_cols, pca_col_names, clustermap_sig_lfs=False, scatter_sig_lf=False, exp_label='')


# ------ MODEL 2: PTB status ~ PRS + LF + PRS*LF + PCs  (repeat for each LF and PRS) --------
interaction_plot_df, interaction_all_results_df = interaction_regress_wrapper(prs_covar_lf_df, prs_col_names, lf_cols, pca_col_names, exp_label='interaction')


# ------ MODEL 3: model 2 but filter out LF w/ low variance --------
varfilt_interaction_plot_df, varfilt_interaction_all_df, filtered_lf_cols = interaction_regress_varfilt_wrapper(prs_covar_lf_df, prs_col_names, lf_cols, pca_col_names, percentile=80, exp_label='interaction_varfilt')


# ------ MODEL 4: Preterm birth Only LF ~ PRS + PCs  --------
preterm_prs_covar_lf_df = prs_covar_lf_df[prs_covar_lf_df['preg_type']=='preterm'].copy()
pre_sig_lf_prs_plot_df, pre_univar_lf_prs_df, ptb_lf_prs_plot_df = univar_regress_wrapper(preterm_prs_covar_lf_df, prs_col_names, lf_cols, pca_col_names, clustermap_sig_lfs=False, scatter_sig_lf=False, exp_label='preterm')
pre_sig_lf_prs_plot_df.loc[pre_sig_lf_prs_plot_df['Specific_Trait_Category'].isna(), 'Specific_Trait_Category'] = pre_sig_lf_prs_plot_df.loc[pre_sig_lf_prs_plot_df['Specific_Trait_Category'].isna(), 'Trait_Category']

# ------ MODEL 5: NOT-PRETERM birth Only LF ~ PRS + PCs  --------
not_preterm_prs_covar_lf_df = prs_covar_lf_df[prs_covar_lf_df['preg_type']=='not-preterm'].copy()
nopre_sig_lf_prs_plot_df, nopre_univar_lf_prs_df, no_ptb_lf_prs_plot_df = univar_regress_wrapper(not_preterm_prs_covar_lf_df, prs_col_names, lf_cols, pca_col_names, clustermap_sig_lfs=False, scatter_sig_lf=False, exp_label='not-preterm')
nopre_sig_lf_prs_plot_df.loc[nopre_sig_lf_prs_plot_df['Specific_Trait_Category'].isna(), 'Specific_Trait_Category'] = nopre_sig_lf_prs_plot_df.loc[nopre_sig_lf_prs_plot_df['Specific_Trait_Category'].isna(), 'Trait_Category']

# ------ MODEL 6: MODEL2 + MULTIPLE_GESTATIONS --------
# PTB status ~ PRS + LF + PRS*LF + PCs + mult_gestation  (singleton = reference)
mult_gest_df = load_mult_gest_covar(mult_gest_file)
mult_gest_prs_covar_lf_df = pd.merge(prs_covar_lf_df, mult_gest_df, left_on='FID', right_on='GRID', how='inner')
mult_gest_prs_covar_lf_df.drop(columns={'GRID'}, inplace=True)

mult_gest_interaction_plot_df, mult_gest_interaction_all_results_df = interaction_regress_wrapper(
    mult_gest_prs_covar_lf_df, prs_col_names, lf_cols, pca_col_names,
    exp_label='interaction_mult_gest', extra_covar_cols=['mult_gestation'])

# effect of the mult_gestation covariate itself, across every PRS x LF model (singleton = reference)
mult_gest_covar_effect_df = extract_covariate_effect_df(mult_gest_interaction_all_results_df, 'mult_gestation', meta_df)

# ------ COMPARE MODEL 2 vs MODEL 6: interaction effect size, and newly-significant hits --------
model2_vs_model6_df = pd.merge(
    interaction_plot_df.loc[:, ['Trait_ID', 'lf', 'coef', 'p-value', 'fdr_bh_adjusted_pvalue', 'pass_fdr']],
    mult_gest_interaction_plot_df.loc[:, ['Trait_ID', 'lf', 'coef', 'p-value', 'fdr_bh_adjusted_pvalue', 'pass_fdr']],
    on=['Trait_ID', 'lf'], suffixes=('_model2', '_model6'),
)
model2_vs_model6_df['coef_delta'] = model2_vs_model6_df['coef_model6'] - model2_vs_model6_df['coef_model2']
newly_sig_in_model6_df = model2_vs_model6_df.loc[
    model2_vs_model6_df['pass_fdr_model6'] & ~model2_vs_model6_df['pass_fdr_model2']
].copy()



print(f"Interaction terms FDR-significant in Model 2: {model2_vs_model6_df['pass_fdr_model2'].sum()} / {model2_vs_model6_df.shape[0]}")
print(f"Interaction terms FDR-significant in Model 6: {model2_vs_model6_df['pass_fdr_model6'].sum()} / {model2_vs_model6_df.shape[0]}")
print(f"Interaction terms newly FDR-significant in Model 6 (not sig. in Model 2): {newly_sig_in_model6_df.shape[0]}")


# %%
###
###    CHECKPOINT - SAVE OR LOAD 
###
regression_outputs_dir = OUTPUT_DIR.joinpath('regression_outputs')
regression_outputs_dir.mkdir(exist_ok=True)
regression_results_file = regression_outputs_dir.joinpath('regression_results.pickle')


if regression_results_file.exists():

    with open(regression_results_file, 'rb') as f:
        regression_results = pickle.load(f)

    sig_lf_prs_plot_df = regression_results['model1_univar_all']['sig_plot_df']
    univar_lf_prs_df = regression_results['model1_univar_all']['all_results_df']
    all_lf_prs_plot_df = regression_results['model1_univar_all']['all_plot_df']

    interaction_plot_df = regression_results['model2_interaction']['plot_df']
    interaction_all_results_df = regression_results['model2_interaction']['all_results_df']

    varfilt_interaction_plot_df = regression_results['model3_interaction_varfilt']['plot_df']
    varfilt_interaction_all_df = regression_results['model3_interaction_varfilt']['all_results_df']
    filtered_lf_cols = regression_results['model3_interaction_varfilt']['filtered_lf_cols']

    pre_sig_lf_prs_plot_df = regression_results['model4_univar_preterm']['sig_plot_df']
    pre_univar_lf_prs_df = regression_results['model4_univar_preterm']['all_results_df']
    ptb_lf_prs_plot_df = regression_results['model4_univar_preterm']['all_plot_df']

    nopre_sig_lf_prs_plot_df = regression_results['model5_univar_not_preterm']['sig_plot_df']
    nopre_univar_lf_prs_df = regression_results['model5_univar_not_preterm']['all_results_df']
    no_ptb_lf_prs_plot_df = regression_results['model5_univar_not_preterm']['all_plot_df']

    mult_gest_interaction_plot_df = regression_results['model6_interaction_mult_gest']['plot_df']
    mult_gest_interaction_all_results_df = regression_results['model6_interaction_mult_gest']['all_results_df']
    mult_gest_covar_effect_df = regression_results['model6_interaction_mult_gest']['mult_gest_covar_effect_df']
    model2_vs_model6_df = regression_results['model6_interaction_mult_gest']['model2_vs_model6_comparison']
    newly_sig_in_model6_df = regression_results['model6_interaction_mult_gest']['newly_sig_in_model6']

    print(f"Loaded pickled regression results from {regression_results_file}")
else:
    regression_results = {
        'model1_univar_all': {
            'sig_plot_df': sig_lf_prs_plot_df,
            'all_results_df': univar_lf_prs_df,
            'all_plot_df': all_lf_prs_plot_df,
        },
        'model2_interaction': {
            'plot_df': interaction_plot_df,
            'all_results_df': interaction_all_results_df,
        },
        'model3_interaction_varfilt': {
            'plot_df': varfilt_interaction_plot_df,
            'all_results_df': varfilt_interaction_all_df,
            'filtered_lf_cols': filtered_lf_cols,
        },
        'model4_univar_preterm': {
            'sig_plot_df': pre_sig_lf_prs_plot_df,
            'all_results_df': pre_univar_lf_prs_df,
            'all_plot_df': ptb_lf_prs_plot_df,
        },
        'model5_univar_not_preterm': {
            'sig_plot_df': nopre_sig_lf_prs_plot_df,
            'all_results_df': nopre_univar_lf_prs_df,
            'all_plot_df': no_ptb_lf_prs_plot_df,
        },
        'model6_interaction_mult_gest': {
            'plot_df': mult_gest_interaction_plot_df,
            'all_results_df': mult_gest_interaction_all_results_df,
            'mult_gest_covar_effect_df': mult_gest_covar_effect_df,
            'model2_vs_model6_comparison': model2_vs_model6_df,
            'newly_sig_in_model6': newly_sig_in_model6_df,
        },
    }

    with open(regression_results_file, 'wb') as f:
        pickle.dump(regression_results, f)

    for model_name, model_results in regression_results.items():
        for result_name, result_data in model_results.items():
            if isinstance(result_data, pd.DataFrame):
                result_data.to_csv(regression_outputs_dir.joinpath(f'{model_name}_{result_name}.tsv'), sep="\t", index=False)

    sig_hits_dir = regression_outputs_dir.joinpath('sig_hits')
    sig_hits_dir.mkdir(exist_ok=True)
    sig_lf_prs_plot_df.to_csv(sig_hits_dir.joinpath('model1_univar_all_sig_hits.tsv'), sep="\t", index=False)
    interaction_plot_df.loc[interaction_plot_df['p-value'] < 0.05].to_csv(sig_hits_dir.joinpath('model2_interaction_sig_hits.tsv'), sep="\t", index=False)
    mult_gest_interaction_plot_df.loc[mult_gest_interaction_plot_df['p-value'] < 0.05].to_csv(sig_hits_dir.joinpath('model6_interaction_mult_gest_sig_hits.tsv'), sep="\t", index=False)
    newly_sig_in_model6_df.to_csv(sig_hits_dir.joinpath('model6_newly_sig_vs_model2_hits.tsv'), sep="\t", index=False)


# %% 
###
###    PLOTTING
###

regression_plots_dir = OUTPUT_DIR.joinpath('regression_plots')
regression_plots_dir.mkdir(exist_ok=True)

# %% 
# --- 
# --- PLOT A: INTERACTION EFFECTS (MODEL 2) ---
# --- 
df = add_sig_and_xlab(interaction_plot_df)
short_label_dict, manual_order = load_short_labels()
filt = filter_to_pgs(df, short_label_dict, manual_order)
coef_wide, pval_wide, short_dict = pivot_to_wide(filt)
# cm = mod_unclust_heatmap(coef_wide, pval_wide, "Title", short_dict, savefig=regression_plots_dir.joinpath(f'{DATE}_heatmap_coef.pdf'))

# plot Z-statitics 
# NOTE: this is actually a Z stat but the script changes the Z to t 
t_wide, pval_wide, short_dict = pivot_to_wide(filt, value_col='t')
cm = mod_unclust_heatmap(t_wide, pval_wide, "Z-statistic", short_dict, ht=14, wd=28, savefig=regression_plots_dir.joinpath(f'{DATE}_heatmap_interaction_effect.pdf'))


# %%
# --- 
# --- PLOT B: PRS EFFECT ON LF (MODEL 1: LF ~ PRS + PCs) ---
# --- 
df = add_sig_and_xlab(all_lf_prs_plot_df)
short_label_dict, manual_order = load_short_labels()
filt = filter_to_pgs(df, short_label_dict, manual_order)
coef_wide, pval_wide, short_dict = pivot_to_wide(filt)
cm = mod_unclust_heatmap(coef_wide, pval_wide, "Effect Size (Beta)", short_dict, ht=14, wd=28,
                          savefig=regression_plots_dir.joinpath(f'{DATE}_model1_heatmap_coef.pdf'))

# plot t-statitics 
t_wide, pval_wide, short_dict = pivot_to_wide(filt, value_col='t')
cm = mod_unclust_heatmap(t_wide, pval_wide, "T-statistic", short_dict, ht=14, wd=28, savefig=regression_plots_dir.joinpath(f'{DATE}_model1_heatmap_t-statistic.pdf'))


# %%
# --- 
# --- PLOT C: MAIN EFFECT OF MULTIPLE GESTATION (MODEL 6: PTB~ PRS*LF +PCS + Mult-Gest) ---
# --- 

# note - multiple gestation is signfinicant as a main effect across all models with similar effect sizes 
### PLOT MODEL 6: MULTIPLE GESTATION EFFECT SIZE (LF x PRS)
df = add_sig_and_xlab(mult_gest_covar_effect_df)
short_label_dict, manual_order = load_short_labels()
filt = filter_to_pgs(df, short_label_dict, manual_order)
coef_wide, pval_wide, short_dict = pivot_to_wide(filt)
model6_title = (
    'Model 6: PTB status ~ std(PRS) + norm(LF) + std(PRS):norm(LF) + PC1-15 + mult_gestation (ref=singleton)\n'
    'Effect Size (Beta) of Multiple Gestation'
)
cm = mod_unclust_heatmap(coef_wide, pval_wide, model6_title, short_dict, ht=14, wd=28,
                          savefig=regression_plots_dir.joinpath(f'{DATE}_model6_heatmap_mult_gestation_effect.pdf'))


# %%
# --- 
# --- PLOT D: INTERACTION EFFECT AFTER ADJUSTING FOR MULTIPLE GESTATION --- 
# --- 

def fdr_pair_category(row):
    if row['pass_fdr_model2'] and row['pass_fdr_model6']:
        return 'Both'
    elif row['pass_fdr_model2'] and not row['pass_fdr_model6']:
        return 'Model 2 only'
    elif not row['pass_fdr_model2'] and row['pass_fdr_model6']:
        return 'Model 6 only'
    else:
        return 'Neither'

model2_vs_model6_df['FDR Significant'] = model2_vs_model6_df.apply(fdr_pair_category, axis=1)
fdr_pair_palette = {
    'Both': 'indianred',
    'Neither': 'gray',
    'Gestation Unadjusted': 'steelblue',
    'Gestation Adjusted': 'goldenrod',
}

sns.set_theme(style="ticks", font_scale=1.0, rc={"figure.figsize": (6, 6)})
fig, ax = plt.subplots()
sns.scatterplot(
    data=model2_vs_model6_df, x='coef_model2', y='coef_model6',
    hue='FDR Significant', hue_order=['Both', 'Gestation Unadjusted', 'Gestation Adjusted', 'Neither'],
    palette=fdr_pair_palette, alpha=0.6, ax=ax,
)
lims = [
    min(model2_vs_model6_df['coef_model2'].min(), model2_vs_model6_df['coef_model6'].min()),
    max(model2_vs_model6_df['coef_model2'].max(), model2_vs_model6_df['coef_model6'].max()),
]
ax.plot(lims, lims, '--', color='gray', linewidth=1, zorder=0)
ax.set_xlabel('Gestation Unadjusted \n Interaction Effect Size (Beta)')
ax.set_ylabel('Gestation Adjusted \n Interaction Effect Size (Beta)')
ax.set_title(f'Adjusting for Multiple Gestation\nnewly FDR-significant associations: {newly_sig_in_model6_df.shape[0]} / {model2_vs_model6_df.shape[0]}')
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig(regression_plots_dir.joinpath(f'{DATE}_model2_vs_model6_interaction_coef_scatter.pdf'), transparent=True)


# %%
# --- 
# --- PLOT E: DIRECT EFFECTS OF PRS AND LF (not corrected for gestation) --- 
# --- 

### PLOT DIRECT EFFECTS OF PRS AND LF
main_effects_df = interaction_all_results_df[
    (interaction_all_results_df['topic'].str.startswith('std_') | 
     interaction_all_results_df['topic'].str.startswith('norm_')) &
    ~interaction_all_results_df['topic'].str.contains('_x_')
].copy()

fig, ax = split_diag_heatmap(
    main_effects_df, short_label_dict, manual_order, meta_df,
    plot_title='Effect Size', ht=14, wd=28,
    savefig=regression_plots_dir.joinpath(f'{DATE}_split_diag_main_effects.pdf')
)

# %%
### TABLES FOR MANUSCRIPT

tables_for_manuscript_dir = OUTPUT_DIR.joinpath('tables_for_manuscript')
tables_for_manuscript_dir.mkdir(exist_ok=True)

DROP_COLS = ['topic', 'independent_variable', 'dependent_variable', 'lower_err', 'upper_err', 'model_pval']
FIXED_DECIMAL_COLS = ['coef', 'std_err', 't', 'z', 'CI_0.025', 'CI_0.975']


def round_sig(x, sig=3):
    # round to a fixed number of significant figures rather than decimal places,
    # since FDR-corrected p-values can be many orders of magnitude smaller than 0.001
    if pd.isna(x) or x == 0:
        return x
    return round(x, -int(np.floor(np.log10(abs(x)))) + (sig - 1))


def prep_table_for_manuscript(df, logit_model=False):
    out_df = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()
    if logit_model and 't' in out_df.columns:
        out_df.rename(columns={'t': 'z'}, inplace=True)
    for col in FIXED_DECIMAL_COLS:
        if col in out_df.columns:
            out_df[col] = out_df[col].round(3)
    for col in ['p-value', 'fdr_bh_adjusted_pvalue']:
        if col in out_df.columns:
            out_df[col] = out_df[col].map(lambda x: round_sig(x, 3))
    if 'nobs' in out_df.columns:
        out_df['nobs'] = out_df['nobs'].astype(int)
    return out_df


# MODEL 1 - LF~PRS+PCs  (OLS, so 't' stays as a genuine t-statistic)
model1_sig_table = prep_table_for_manuscript(regression_results['model1_univar_all']['sig_plot_df'], logit_model=False)
model1_all_table = prep_table_for_manuscript(regression_results['model1_univar_all']['all_plot_df'], logit_model=False)
model1_sig_table.to_csv(tables_for_manuscript_dir.joinpath('model1_univar_all_sig.tsv'), sep="\t", index=False)
model1_all_table.to_csv(tables_for_manuscript_dir.joinpath('model1_univar_all_full.tsv'), sep="\t", index=False)

# MODEL 2 - PTB~ PRS*LF +PCS  (logit, so 't' -> 'z')
model2_table = prep_table_for_manuscript(regression_results['model2_interaction']['plot_df'], logit_model=True)
model2_table.to_csv(tables_for_manuscript_dir.joinpath('model2_interaction.tsv'), sep="\t", index=False)

# MODEL 6 - PTB~ PRS*LF +PCS + Mult-Gest  (logit, so 't' -> 'z')
model6_table = prep_table_for_manuscript(regression_results['model6_interaction_mult_gest']['plot_df'], logit_model=True)
model6_mult_gest_covar_table = prep_table_for_manuscript(
    regression_results['model6_interaction_mult_gest']['mult_gest_covar_effect_df'], logit_model=True)
model6_table.to_csv(tables_for_manuscript_dir.joinpath('model6_interaction_mult_gest.tsv'), sep="\t", index=False)
model6_mult_gest_covar_table.to_csv(
    tables_for_manuscript_dir.joinpath('model6_mult_gestation_covariate_effect.tsv'), sep="\t", index=False)

# MODEL 2 vs MODEL 6 comparison
model2_vs_model6_table = regression_results['model6_interaction_mult_gest']['model2_vs_model6_comparison'].copy()
for col in ['coef_model2', 'coef_model6', 'coef_delta']:
    model2_vs_model6_table[col] = model2_vs_model6_table[col].round(3)
for col in ['p-value_model2', 'fdr_bh_adjusted_pvalue_model2', 'p-value_model6', 'fdr_bh_adjusted_pvalue_model6']:
    model2_vs_model6_table[col] = model2_vs_model6_table[col].map(lambda x: round_sig(x, 3))
model2_vs_model6_table.to_csv(tables_for_manuscript_dir.joinpath('model2_vs_model6_comparison.tsv'), sep="\t", index=False)

# MODEL 2 - direct (main) effects of PRS and LF, not corrected for gestation  (logit, so 't' -> 'z')
main_effects_table = prep_table_for_manuscript(main_effects_df, logit_model=True)
main_effects_table.to_csv(tables_for_manuscript_dir.joinpath('model2_main_effects.tsv'), sep="\t", index=False)
