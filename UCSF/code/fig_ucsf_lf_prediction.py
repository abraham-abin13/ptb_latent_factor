# -*- coding: utf-8 -*-
"""
Created on 6/15/2026

@author: htakasuka
"""
import analysis_conditions_binary as analysis
import analysis_xgboost as axg
import bin_labs_time
import plot_latent_factors as lf
import file_format
import stratify_analysis

import os
import locale
from typing import List, Dict

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, mean_squared_error, auc, precision_recall_curve, f1_score, average_precision_score
from sklearn.preprocessing import StandardScaler, RobustScaler, MaxAbsScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
try: import xgboost as xgb
except ModuleNotFoundError: print("xgboost not imported")

COND_DATA = ["2025-12-11_conditions_binary_24weeks",
             "2025-05-16_conditions_binary_24weeks",#"2025-06-23_cl_obvs_preconception_trimester_binned_24weeks",
             "2025-05-26_1_labs_preconception_trimester_binned_24weeks",
             "2025-04-23_conditions_binary", "2025-05-16_conditions_counts_24weeks",][3]
COMPARISON = ["term", "preterm"]
DELIVERY_PHENOTYPES = ['Persons encountering health services in circumstances related to reproduction',
 'Late pregnancy and failed induction', 'Early onset of delivery', 'Normal delivery']
DELIVERY_CODES = ["P636.2", "P650.0", "P645.0"]
RUN_LF = 0
DEM_COLS_CATEGORIES = ["MATEDUC_simplified", "INSPRIVATE"]
PARAMS_PHECODE_MODEL = {'objective': 'binary:logistic', 'colsample_bytree': 0.6832789266325925, 'eval_metric': 'map', 'gamma': 0.015582043555953452, 'grow_policy': None, 'interaction_constraints': None, 'learning_rate': None, 'max_bin': None, 'max_cat_threshold': None, 'max_cat_to_onehot': None, 'max_delta_step': None, 'max_depth': 93, 'max_leaves': None, 'min_child_weight': 10.0, 'monotone_constraints': None, 'multi_strategy': None, 'n_jobs': 1, 'num_parallel_tree': None, 'random_state': None, 'reg_alpha': None, 'reg_lambda': None, 'sampling_method': None, 'scale_pos_weight': np.float64(2.932720232333011), 'subsample': 0.7146658195078652, 'tree_method': None, 'validate_parameters': None, 'verbosity': 0, 'alpha': 0.03598166620137005, 'eta': 0.15942101767771175, 'lambda': 0.023072603259747967, 'num_boost_rounds': 74.0, 'seed': 3257}
PARAMS_LF = {'objective': 'binary:logistic', 'colsample_bytree': 0.662887597515835, 'eval_metric': 'map', 'gamma': 0.02460421001888719, 'grow_policy': None, 'interaction_constraints': None, 'learning_rate': None, 'max_bin': None, 'max_cat_threshold': None, 'max_cat_to_onehot': None, 'max_delta_step': None, 'max_depth': 30, 'max_leaves': None, 'min_child_weight': 25.0, 'monotone_constraints': None, 'multi_strategy': None, 'n_jobs': 1, 'num_parallel_tree': None, 'random_state': None, 'reg_alpha': None, 'reg_lambda': None, 'sampling_method': None, 'scale_pos_weight': np.float64(2.932720232333011), 'subsample': 0.7023544288497925, 'tree_method': None, 'validate_parameters': None, 'verbosity': 0, 'alpha': 0.0976269480226105, 'eta': 0.0007215980385362769, 'lambda': 0.11398975811822518, 'num_boost_rounds': 46.0, 'seed': 3257}
PARAMS_90TRAIN_LFS = {'objective': 'binary:logistic', 'base_score': None, 'booster': 'gbtree', 'callbacks': None, 'colsample_bylevel': None, 'colsample_bynode': None, 'colsample_bytree': 0.5289262556663736, 'device': None, 'early_stopping_rounds': None, 'enable_categorical': False, 'eval_metric': 'aucpr', 'feature_types': None, 'feature_weights': None, 'gamma': 0.38058099198032963, 'grow_policy': None, 'importance_type': None, 'interaction_constraints': None, 'learning_rate': None, 'max_bin': None, 'max_cat_threshold': None, 'max_cat_to_onehot': None, 'max_delta_step': None, 'max_depth': 95, 'max_leaves': None, 'min_child_weight': 15.0, 'missing': np.nan, 'monotone_constraints': None, 'multi_strategy': None, 'n_estimators': None, 'n_jobs': 1, 'num_parallel_tree': None, 'random_state': None, 'reg_alpha': None, 'reg_lambda': None, 'sampling_method': None, 'scale_pos_weight': np.float64(2.932720232333011), 'subsample': 0.837215429208125, 'tree_method': None, 'validate_parameters': None, 'verbosity': 0, 'alpha': 0.02566854951793609, 'eta': 0.0008926157554156198, 'lambda': 0.004716160650446059, 'num_boost_rounds': 26.0, 'seed': 3257}

def main() -> None:
    fig = plt.figure(figsize=(13, 7))

    cohort, birth_column_names, phecodes_key = axg.obtain_data(drop_sparse_data=False)
    
    for i, label in enumerate(('A)', 'B)')):
        ax = fig.add_subplot(1, 2, i + 1)
        ax.text(-0.1, 1.05, label, transform=ax.transAxes,
                fontsize=14, va='top', ha='left')
        """if 'A' in label:
            
            plot_roc_no_folds(xg_outputs['lfs']['y_prob'], xg_outputs['lfs']['y_actual'], label='UCSF-LFs-XGB', ax=ax)
            ax.set_title('ROC on UCSF term-downsampled cohort,\n 26 latent factors calculated from entire cohort')
        elif 'B' in label:
            
            plot_precision_recall_no_folds(xg_outputs['lfs']['y_prob'], xg_outputs['lfs']['y_actual'], label='UCSF-LFs-XGB', ax=ax)
            ax.set_title('PR on UCSF term-downsampled cohort,\n 26 latent factors calculated from entire cohort')"""
        if 'A' in label:
            xg_outputs = {}
            run='phecodes'
            cohort, birth_column_names, phecodes_key = axg.obtain_data(drop_sparse_data=False)
            cohort, cohort_test = axg.reduce_term_births_to_vanderbilt_percent(cohort)
            print(len(cohort), len(cohort_test), "train test cohort sizes")
            X_int_categories_test = axg.get_input_data(cohort_test, birth_column_names)
            y_int_categories_test, y_le = axg.preprocess_categorical_column(cohort_test.loc[X_int_categories_test.index, :],
                                                                   comparison=COMPARISON)  # y.unique())
            X_int_categories = axg.get_input_data(cohort, birth_column_names)
            y_int_categories, y_le = axg.preprocess_categorical_column(cohort.loc[X_int_categories.index, :], comparison=COMPARISON, le=None)#y.unique())
            print(y_int_categories.shape, y_int_categories_test.shape)
            xg_output, xgb_model = axg.run_xgb_no_folds(X_int_categories, y_int_categories,
                                                    X_int_categories_test, y_int_categories_test, np.array(['term', 'preterm']), PARAMS_PHECODE_MODEL, hyperopt=False)
            xg_outputs[run]=xg_output
            fpr_phe_xgb, tpr_phe_xgb = plot_roc_no_folds(xg_outputs['phecodes']['y_prob'], xg_outputs['phecodes']['y_actual'], label='UCSF-PHE-XGB', ax=ax)

            
            cohort, cohort_test = obtain_cohort_lfs_90percent()
            phecodes = analysis.get_phecode_columns(cohort)
            print(cohort_test.columns)
            X_int_categories_test = cohort_test.drop(
                columns=birth_column_names + ["stratify group", "MATEDUC_simplified"]
                        + phecodes, errors='ignore')
            y_int_categories_test, y_le = axg.preprocess_categorical_column(cohort_test.loc[X_int_categories_test.index, :],
                                                                        comparison=COMPARISON)  # y.unique())
            X_int_categories = cohort.drop(columns=birth_column_names + ["stratify group", "MATEDUC_simplified"]
                                                   + phecodes, errors='ignore')
            print(X_int_categories.shape, X_int_categories_test.shape, set(X_int_categories.columns)-set(X_int_categories_test.columns), "set difference")
            # print(list(X_int_categories.index))

            y_int_categories, y_le = axg.preprocess_categorical_column(cohort.loc[X_int_categories.index, :],
                                                                   comparison=COMPARISON)  # y.unique())
            y_classes = np.array(['term', 'preterm'])
            xg_output, xgb_model = axg.run_xgb_no_folds(X_int_categories, y_int_categories,
                                                        X_int_categories_test, y_int_categories_test, y_classes,
                                                        params=PARAMS_90TRAIN_LFS,
                                                        hyperopt=False)
            fpr_lfs_xgb, tpr_lfs_xgb = plot_roc_no_folds(xg_output['y_prob'], xg_output['y_actual'], label='UCSF-LFs-XGB', ax=ax)
            xg_outputs['lfs'] = xg_output

            ax.set_title('ROC on 10% held out UCSF term-downsampled cohort,\n 26 latent factors calculated from other 90%')
            pd.DataFrame({'fpr_phe': fpr_phe_xgb, 'tpr_phe': tpr_phe_xgb, }).to_csv(
                str(lf.set_base_directory()) + f"/output/2025-02-27_1_tensor_all_term_preterm_within_5yr_term-downsampled_20percent-ptb_90percent-train_10-test/phe_prediction_roc_ucsf.csv", index=False)
            pd.DataFrame({'fpr_lfs': fpr_lfs_xgb, 'tpr_lfs': tpr_lfs_xgb}).to_csv(str(lf.set_base_directory())+f"/output/2025-02-27_1_tensor_all_term_preterm_within_5yr_term-downsampled_20percent-ptb_90percent-train_10-test/lf_prediction_roc_ucsf.csv", index=False)
        elif 'B' in label:
            p_phe, r_phe = plot_precision_recall_no_folds(xg_outputs['phecodes']['y_prob'], xg_outputs['phecodes']['y_actual'], label='UCSF-PHE-XGB', ax=ax)
            p_lfs, r_lfs = plot_precision_recall_no_folds(xg_outputs['lfs']['y_prob'], xg_outputs['lfs']['y_actual'], label='UCSF-LFs-XGB', ax=ax)
            ax.set_title('PR on 10% held out UCSF term-downsampled cohort,\n 26 latent factors calculated from other 90%')
            pd.DataFrame({'precision_phe': p_phe, 'recall_phe': r_phe}).to_csv(
                str(lf.set_base_directory()) + f"/output/2025-02-27_1_tensor_all_term_preterm_within_5yr_term-downsampled_20percent-ptb_90percent-train_10-test/phe_prediction_pr_ucsf.csv", index=False)
            pd.DataFrame(
                {'precision_lfs': p_lfs, 'recall_lfs': r_lfs}).to_csv(
                str(lf.set_base_directory()) + f"/output/2025-02-27_1_tensor_all_term_preterm_within_5yr_term-downsampled_20percent-ptb_90percent-train_10-test/lf_prediction_pr_ucsf.csv", index=False)

    plt.subplots_adjust(wspace=0.45, hspace=0.715)
    
    

    fig.tight_layout()
    plt.savefig(str(lf.set_base_directory())+f"/images/fig_ucsf_lf_prediction_precision_recall_roc.pdf")
    plt.savefig(str(lf.set_base_directory())+f"/images/fig_ucsf_lf_prediction_precision_recall_roc.png")
    plt.show()

def obtain_cohort_lfs():
    cohort, birth_column_names, phecodes_key = axg.obtain_data(drop_sparse_data=False)
    indiv_ids_axis_file = lf.set_directories()[
                              'tensors'] + "/2025-02-27_1_person_id_infs_axis_all_term_preterm_5years_postpreg_within_5yr.csv"
    indiv_ids_axis = pd.read_csv(indiv_ids_axis_file, header=None).squeeze().to_list()
    cohort_lfs = lf.obtain_latent_factor_data("2025-02-27_1_all_term_preterm", 26)['individ']
    #cohort_lfs = pd.DataFrame(zscore(cohort_lfs, axis=0))
    cohort_lfs.index = pd.Index(indiv_ids_axis).astype('int')
    phecodes = analysis.get_phecode_columns(cohort)
    cohort = axg.one_hot_demo(cohort)
    cohort = cohort_lfs.merge(cohort, left_index=True, right_on='person_id_inf',)
    birth_column_names.remove("MATAGE")
    
    cohort, cohort_test = axg.reduce_term_births_to_vanderbilt_percent(cohort)
    print(len(cohort), len(cohort_test), "train test cohort sizes")
    X_int_categories_test = cohort_test.drop(columns=birth_column_names + ["stratify group", "MATEDUC_simplified"]
                                           + phecodes)
    y_int_categories_test, y_le = axg.preprocess_categorical_column(cohort_test.loc[X_int_categories_test.index, :],
                                                           comparison=COMPARISON)  # y.unique())
    X_int_categories = cohort.drop(columns=birth_column_names + ["stratify group", "MATEDUC_simplified"]
                                   + phecodes)
    print(X_int_categories.head())
    return X_int_categories, X_int_categories_test, y_int_categories_test

def obtain_cohort_lfs_90percent():
    cohort, birth_column_names, phecodes_key = axg.obtain_data(drop_sparse_data=False)
    indiv_ids_axis_train = pd.read_csv(lf.set_directories()[
                              'data'] + "/train90percent_downsampled-term_person_ids_inf.csv").squeeze().to_list()
    indiv_ids_axis_test = pd.read_csv(lf.set_directories()[
                               'data'] + "/test10percent_downsampled-term_person_ids_inf.csv").squeeze().to_list()
    indiv_ids_axis = indiv_ids_axis_train + indiv_ids_axis_test
    print(len(indiv_ids_axis_train), len(indiv_ids_axis_test), len(indiv_ids_axis_train)+len(indiv_ids_axis_test))
    #cohort_lfs = lf.obtain_latent_factor_data("2025-02-27_1_all_term_preterm", 26)['individ']
    cohort_lfs = lf.obtain_latent_factor_data("2025-02-27_1_tensor_all_term_preterm_within_5yr_term-downsampled_20percent-ptb_90percent-train_10-test",
                                              26)['individ']
    print(len(cohort_lfs))
    #cohort_lfs = pd.DataFrame(zscore(cohort_lfs, axis=0))
    cohort_lfs.index = pd.Index(indiv_ids_axis).astype('int')
        
    phecodes = analysis.get_phecode_columns(cohort)
    cohort = axg.one_hot_demo(cohort)
    cohort = cohort_lfs.merge(cohort, left_index=True, right_on='person_id_inf',)
    #axg.birth_column_names.remove("MATAGE")

    cohort, cohort_test = axg.reduce_term_births_to_vanderbilt_percent(cohort_latent_factors=cohort)
    return cohort, cohort_test

def plot_precision_recall_no_folds(y_proba, y_actual, ax=None, label=''):
    if not ax:
        f, ax = plt.subplots(1, 1)
        f.set_figheight(6)
        f.set_figwidth(6.5)
    precision, recall, _ = precision_recall_curve(y_actual, y_proba)
    auc = average_precision_score(y_actual, y_proba)
    if "PHE" in label:
        linestyle = 'solid'
    else:
        linestyle = 'dotted'

    ax.plot(recall, precision, color='indianred', linestyle=linestyle,
            label=label+r' (AUC = %0.2f)' % (average_precision_score(y_actual, y_proba)),
            lw=1.5, alpha=.8)
    if "LF" in label:
        ax.axhline(y=y_actual.sum() / len(y_actual), color='grey', linestyle='--', label='chance')

    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.legend(loc='best', fontsize='small')
    return precision, recall
    #plt.savefig(str(lf.set_base_directory())+f"/images/precision_recall{["", "_latent factor weights"][RUN_LF]}.png")


def plot_roc_no_folds(y_prob, y_actual, ax=None, label=''):
    if not ax:
        f, ax = plt.subplots(1, 1)
        f.set_figheight(6)
        f.set_figwidth(6.5)
    fpr_interpolate = np.linspace(0, 1, 100)

    fpr, tpr, _ = sklearn.metrics.roc_curve(y_actual, y_prob)
    if "PHE" in label:
        linestyle = 'solid'
    else:
        linestyle = 'dotted'
    ax.plot(fpr, tpr, color='indianred', linestyle=linestyle,
            label=label+r' (AUC = %0.2f)' % (sklearn.metrics.roc_auc_score(y_actual, y_prob)),
            lw=1.5, alpha=.8)
    if "LF" in label:
        ax.plot([0, 1], [0, 1], color='grey', linestyle='--', label='chance')

    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='best', fontsize='small')
    return fpr, tpr

if __name__ == "__main__":
    main()
    