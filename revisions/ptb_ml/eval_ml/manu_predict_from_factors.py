#!/bin/python
# This script will will use lf factor weights ot predict preterm birth. No delivery type codes are used in the latent factor generation.
# I modified this script for manuscript revisions. 
# Of note: input data is now split into train adn held out chunk before laten factor decomposition. ML training is done on train and evaluated on test chunk.
#
# Abin Abraham
# created on: 'now'

# %% 
import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import pickle

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
from sklearn.metrics import confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns
# from sklearn.metrics import PrecisionRecallDisplay
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

import matplotlib as mpl
import matplotlib.font_manager as font_manager
bprop = font_manager.FontProperties(family='sans-serif', size=10)


DATE = datetime.now().strftime('%Y-%m-%d')


sys.path.append("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/eval_ml")
from hyperopt_xgb_func import run_xgb
from helper_make_feat_func import  create_held_out 
from helper_plot_func import plot_roc, plot_pr
from train_test_rf import compute_metrics


# %%
# -----------
# Paths
# -----------
DIR="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/tensor_decomp/decomposed_tensors" # path for tensor decomposition items 
this_label="preterm_term_all_race_icd9_no_preg"
this_constraint="phe_ortho"

input_dir ="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/split_data"
full_input_dir= "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/full_data"

# train chunk
tensor_file = os.path.join(input_dir, "train_tensor.pickle")
grid_axis_file= os.path.join(input_dir, "train_grids_axis.pickle")

# held out chunk 
held_tensor_file = os.path.join(input_dir, "held_out_tensor.pickle")
held_grid_axis_file= os.path.join(input_dir, "held_out_grids_axis.pickle")

# phecode and time since delivery file 
phecode_axis_file = os.path.join(full_input_dir,  "phecode_axis_preterm_term_all_race_icd9_no_preg_within_5yr.pickle")
binned_years_axis_file= os.path.join(full_input_dir, "binned_years_axis_preterm_term_all_race_icd9_no_preg_within_5yr.pickle")

delivery_file = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/eval_ml/est_delivery_date_at_least_one_icd_cpt_ega.tsv"
demo_file = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/eval_ml/complete_demographics.tsv"

OUTPUT_DIR=Path("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/eval_ml/results")
svfig = lambda x: plt.savefig(OUTPUT_DIR.joinpath(f'{DATE}_{x}.pdf'))


# %%
# -----------
# FUNCTIONs
# -----------
def make_performance_df(y_test, preds, proba):

    if (len(np.unique(y_test)) == 2):
        acu = metrics.accuracy_score(y_test, preds)
        bl_acu = metrics.balanced_accuracy_score(y_test, preds, adjusted=True)
        roc_auc_macro = metrics.roc_auc_score(y_test, proba[:,1])
        roc_auc_wt = np.nan


        pr_df = pd.DataFrame(metrics.precision_recall_fscore_support(y_test, preds), index=['Precision','Recall','F1','Count'])
        auc_df = pd.DataFrame({'accu':acu,'bl_accu':bl_acu,'roc_auc_macro':roc_auc_macro,'roc_auc_wt':roc_auc_wt}, index=[0])


    return auc_df, pr_df

# logistic regression
def run_logistic_regression(X_train, y_train, X_test, y_test,):


    lr_clf = LogisticRegression(random_state=0, max_iter=10000,solver='liblinear', class_weight='balanced')
    lr_clf.fit(X_train, y_train)
    lr_pred = lr_clf.predict(X_test)
    lr_proba = lr_clf.predict_proba(X_test)
    lr_auc_df, lr_pr_df = make_performance_df(y_test, lr_pred, lr_proba)
    lr_conf_matrix_df = pd.DataFrame(confusion_matrix(y_test, lr_pred))
    lr_metrics_results = compute_metrics(y_test, lr_pred, lr_proba[:, 1])

    return lr_clf, lr_auc_df, lr_metrics_results, lr_conf_matrix_df

def get_confusion_matrix(model, X_test, y_test ):


    y_pred = model.predict(X_test)


    # confusion matrix on test set
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=('not-preterm', 'preterm'))
    disp.plot(cmap='Blues')

    return cm, disp

def prepare_phecode_data(tensor_file, grid_labels, phe_labels, ptb_grids, term_grids):
    """
    Load tensor with phecodes and prepare data for prediction.
    
    Args:
        tensor_file: Path to tensor file
        grid_labels: Grid labels
        phe_labels: Phecode labels
        ptb_grids: Preterm birth grids
        term_grids: Term grids
        
    Returns:
        tuple: (X_phe, y_phe, phe_df) - predictor values, labels, and dataframe
    """
    # load tensor with phecodes - note this only opens the train chunk 
    tensor  =   pickle.load(open(tensor_file, 'rb'))
    tensor.shape

    # collapse time dimension by summing
    phe_df = pd.DataFrame(np.sum(tensor ,1 ), columns=grid_labels, index=phe_labels).T
    phe_df.reset_index(inplace=True)
    phe_df.rename(columns={'index':'GRID'}, inplace=True)

    phe_df['preg_type'] = pd.array([pd.NA] * len(phe_df), dtype="string")
    phe_df.loc[phe_df['GRID'].isin(ptb_grids), 'preg_type'] = 'preterm'
    phe_df.loc[phe_df['GRID'].isin(term_grids), 'preg_type'] = 'term'

    n_before = len(phe_df)
    phe_df = phe_df.dropna(subset=['preg_type'])
    print(f"removed {n_before - len(phe_df)} grids due to NaN preg_type")
    print(f"phe_df: {phe_df.shape}")
    print(f"preterm proportion: {(phe_df['preg_type']=='preterm').mean():.3f}")

    # create predictor and output labels
    X_phe = phe_df.loc[:,phe_labels].values
    y_phe = ((phe_df['preg_type']=='preterm')*1).values
    
    return X_phe, y_phe, phe_df


# %%
# -----------
# load data
# -----------
NUM_LATENT_FACTORS = 33   

# load factor matrices
phe_fmatrix = os.path.join(
    DIR,
    f"multiway_rank_{NUM_LATENT_FACTORS}",
    f"rank_{NUM_LATENT_FACTORS}_phecode_factors_{this_constraint}.csv",
)
time_fmatrix = os.path.join(
    DIR,
    f"multiway_rank_{NUM_LATENT_FACTORS}",
    f"rank_{NUM_LATENT_FACTORS}_time_since_delivery_factors_{this_constraint}.csv",
)
individ_fmatrix = os.path.join(
    DIR,
    f"multiway_rank_{NUM_LATENT_FACTORS}",
    f"rank_{NUM_LATENT_FACTORS}_individ_factors_{this_constraint}.csv",
)
held_out_individ_fmatrix = os.path.join(
    DIR,
    f"multiway_rank_{NUM_LATENT_FACTORS}",
    f"rank_{NUM_LATENT_FACTORS}_held_out_individ_factors_{this_constraint}.csv",
)

# load input tensor axis labels
phe_labels = pickle.load(open(phecode_axis_file, "rb"))
grid_labels = pickle.load(open(grid_axis_file, "rb"))
binned_years_labels = pickle.load(open(binned_years_axis_file, "rb"))

len(phe_labels)
len(grid_labels)


# load data
delivery_df = pd.read_csv(delivery_file, sep="\t")
ptb_grids = delivery_df.loc[delivery_df['consensus_label'] == 'preterm', 'GRID'].unique()
term_grids = delivery_df.loc[delivery_df['consensus_label'] == 'term', 'GRID'].unique()


# %%
models_shelf = dict()


# -----------
# train models on latent factor input 
# -----------
###
###    latent factors dataset prediction
###

# format lf dataset
indivd_lf_df = pd.read_csv(individ_fmatrix)
indivd_lf_df['GRID']=grid_labels

# indivd_lf_df['preg_type'] = np.nan
indivd_lf_df['preg_type'] = pd.array([pd.NA] * len(indivd_lf_df), dtype="string")
indivd_lf_df.loc[indivd_lf_df['GRID'].isin(ptb_grids), 'preg_type'] = 'preterm'
indivd_lf_df.loc[indivd_lf_df['GRID'].isin(term_grids), 'preg_type'] = 'term'


# this is the held out chunk of individuals 
held_indivd_lf_df = pd.read_csv(held_out_individ_fmatrix)
held_grid_labels = pickle.load(open(held_grid_axis_file, "rb"))
held_indivd_lf_df['GRID']=held_grid_labels

held_indivd_lf_df['preg_type'] = pd.array([pd.NA] * len(held_indivd_lf_df), dtype="string")
held_indivd_lf_df.loc[held_indivd_lf_df['GRID'].isin(ptb_grids), 'preg_type'] = 'preterm'
held_indivd_lf_df.loc[held_indivd_lf_df['GRID'].isin(term_grids), 'preg_type'] = 'term'

# remove grids taht don't have a delivery label
n_train_before = len(indivd_lf_df)
n_test_before = len(held_indivd_lf_df)
indivd_lf_df = indivd_lf_df.dropna(subset=['preg_type'])
held_indivd_lf_df = held_indivd_lf_df.dropna(subset=['preg_type'])
print(f"removed {n_train_before - len(indivd_lf_df)} train and {n_test_before - len(held_indivd_lf_df)} test grids due to NaN preg_type")
print(f"indivd_lf_df: {indivd_lf_df.shape}, held_indivd_lf_df: {held_indivd_lf_df.shape}")
print(f"train preterm: {(indivd_lf_df['preg_type']=='preterm').mean():.3f}, test preterm: {(held_indivd_lf_df['preg_type']=='preterm').mean():.3f}")

# create predictor and output labels
predictors =  [x for x in indivd_lf_df.columns if x.startswith("V")]
X_train = indivd_lf_df.loc[:,predictors].values
y_train = ((indivd_lf_df['preg_type']=='preterm')*1).values

X_test = held_indivd_lf_df.loc[:,predictors].values
y_test = ((held_indivd_lf_df['preg_type']=='preterm')*1).values

# %% - SANITY CHECK! 
held_indivd_lf_df['preg_type'].value_counts()
indivd_lf_df['preg_type'].value_counts()

# %% - Run models 
# run xgboost model
max_evals=10
eval_metric='aucpr'
best_xgb_rf, metrics_results, metrics_df, model_params, trial_df = run_xgb(X_train, y_train, X_test, y_test, max_evals, eval_metric)

# run logistic regression model
lr_clf, lr_auc_df, lr_metrics_results, lr_conf_matrix_df =  run_logistic_regression(X_train, y_train, X_test, y_test)


# save
models_shelf['lf_xgb'] = dict()
models_shelf['lf_xgb']['metrics_result']= metrics_results
models_shelf['lf_xgb']['y_test']= y_test
models_shelf['lf_logreg'] = dict()
models_shelf['lf_logreg']['metrics_result']= lr_metrics_results



# %%
###
###    phecodes based prediction
###


# load tensor with phecodes 
# train chunk
X_phe, y_phe, phe_df = prepare_phecode_data(tensor_file, grid_labels, phe_labels, ptb_grids, term_grids)
# held out chunk 
held_X_phe, held_y_phe, held_phe_df = prepare_phecode_data(held_tensor_file, held_grid_labels, phe_labels, ptb_grids, term_grids)


# run xgboost model
phe_best_xgb_rf, phe_metrics_results, phe_metrics_df, phe_model_params, phe_trial_df = run_xgb(X_phe, y_phe, held_X_phe, held_y_phe,  1, eval_metric)

# logistic regression
lr_phe_clf, lr_phe_auc_df, lr_phe_metrics_results, lr_phe_conf_matrix_df =  run_logistic_regression(X_phe, y_phe, held_X_phe, held_y_phe)

# save
models_shelf['phe_xgb'] = dict()
models_shelf['phe_xgb']['metrics_result']= phe_metrics_results
models_shelf['phe_logreg'] = dict()
models_shelf['phe_logreg']['metrics_result']= lr_phe_metrics_results

# pickle.dump(models_shelf, open(OUTPUT_DIR.joinpath('lf_phe_model_evals_dict.pickle'),'wb') )
# %%
# -----------
# model evaluation
# -----------

# %%
### ROC AUC
sns.set(style="ticks",  font_scale=1.0, rc={"figure.figsize": (4, 4)})
fig, ax = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False)
plot_roc(ax, models_shelf['lf_xgb']['metrics_result'], 'ROC', '#EE8866', bprop, linestyle=":", label='LFs-XGB', no_chance=True)
plot_roc(ax, models_shelf['phe_xgb']['metrics_result'], 'ROC', '#EE8866', bprop, linestyle="-", label='PHE-XGB', no_chance=False)

# plot_roc(ax,  models_shelf['lf_logreg']['metrics_result'], 'ROC', '#EE8866', bprop, linestyle=":", label='LFs-LR', no_chance=True)
# plot_roc(ax, models_shelf['phe_logreg']['metrics_result'], 'ROC', '#BBCC33', bprop, linestyle="-", label='PHE-LR', no_chance=False)



svfig('roc-auc_lf_and_phe_pred_ptb')

### PR AUC
sns.set(style="ticks",  font_scale=1.0, rc={"figure.figsize": (4, 4)})
fig, ax = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False)
plot_pr(ax, models_shelf['lf_xgb']['metrics_result'], y_test, 'PR', '#EE8866', bprop,linestyle=":", label='LFs-XGB', no_chance=True)
plot_pr(ax, models_shelf['phe_xgb']['metrics_result'], held_y_phe, 'PR', '#EE8866', bprop,linestyle="-", label='PHE-XGB', no_chance=False)



svfig('pr-auc_lf_and_phe_pred_ptb')

