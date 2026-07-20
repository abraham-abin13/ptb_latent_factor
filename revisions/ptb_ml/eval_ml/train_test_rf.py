#!/bin/python
# This script will train, test and report model evaluation metrics.
#
#
#
# Abin Abraham
# created on: 2018-11-27 15:23:36
# Py 3.6.2
# Scikit  0.19.0
# Pandas 0.23.4
# Numpy 1.13.1


import os
import sys
import time
import numpy as np
import pandas as pd
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from datetime import datetime
from scipy.interpolate import interp1d
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit


DATE = datetime.now().strftime('%Y-%m-%d')

# -----------
# FUNCTIONS
# -----------


def load_labels(delivery_labels_file):
    """
    Loads delivery label for the earliest occuring delivery in dataset.

    Params
    ------
    delivery_labels_file : str
        full path to tsv file with at least following columns:
        'GRID':                 (e.g. R200000594)
        'consensus_delivery':   (date of delivery,Y-M-D, e.g. 2006-04-05)
        'delivery_id':          (concat delivery date_GRID, e.g. 2006-04-05_R200000594)
        'consensus_label':      (preterm, term, postterm; e.g. preterm )

    Returns
    -------
    final_labels_df: pandas.DataFrame
        Dataframe with GRID, delivery_date, and label
    """

    # load delivery dates
    print("Loading delivery labels...")
    delivery_date_df = pd.read_csv(delivery_labels_file, sep="\t")
    # delivery_date_df = pd.read_csv(DELIVERY_LABELS_FILE, sep="\t" , nrows=5000) # ***** *TEST *** ***
    delivery_date_df.sort_values(['GRID', 'consensus_delivery'], inplace=True, ascending=True)
    earliest_delivery = ~delivery_date_df.duplicated(subset='GRID', keep='first')

    # take the earliest delivery on record
    delivery_date_dict = delivery_date_df[earliest_delivery].groupby('GRID').min()['consensus_delivery'].to_dict()

    # create dataframe with grid, date, and label
    store_grid, store_devlivery_date, store_label = [], [], []
    for index, grid_delivery_date in enumerate(delivery_date_dict.items()):
        print("\t{} out of {}".format(index, len(delivery_date_dict))) if ((index % 5000) == 0) else None

        grid, delivery_date = grid_delivery_date
        delivery_id = '_'.join([delivery_date, grid])
        delivery_label = delivery_date_df.loc[delivery_date_df['delivery_id']
                                              == delivery_id, 'consensus_label'].values[0]

        store_grid.append(grid)
        store_devlivery_date.append(delivery_date)
        store_label.append(delivery_label)

    label_df = pd.DataFrame({'GRID': store_grid, 'delivery_date': store_devlivery_date, 'label': store_label})

    # remove None Label
    final_labels_df = label_df.loc[label_df['label'] != 'None'].copy()

    print("\tCreated delivery-type labels df with shape:{},{}".format(final_labels_df.shape[0], final_labels_df.shape[1]))

    return final_labels_df


def load_X_y(feature_file, label_df, add_features_files=[]):
    """
        Load 'feature_file', inner join files in 'add_features_files', then output 'X_mat', 'y_labels' and full 'merged_df'.


        Params
        ------
        feature_file : str
            full path to tsv file with GRIDS x FEATURES (first column should be GRIDS) with header
        label_df : pandas.DataFrame
            one row per 'GRID' and its 'delivery_date' and its classification 'label'
        add_features_files : list of str
            each str should be full path to tsv file with GRID column and one column per feature to add


        Returns
        -------
        X_mat : numpy.array
            GRID by FEATURE array with values from feature file
        y_labels : numpy.array (GRID x 1 )
            1 for 'preterm' class, 0 for negative class
        merged_df : pandas.DataFrame
            full dataframe used to create X_mat and y_labels with headers
    """
    stime = time.time()
    print("Loading X and y matrices...")

    # load feature matrix
    feat_df = pd.read_csv(feature_file, sep="\t")

    feat_merged_df = feat_df.copy()

    # add new feature columns
    for add_file in add_features_files:
        orig_shape = feat_merged_df.shape

        add_feat_df = pd.read_csv(add_file, sep="\t")
        feat_merged_df = pd.merge(feat_merged_df, add_feat_df, how='inner', on='GRID')
        print("\tinner joining feature file:\n\t{}".format(add_file))
        print("\tshape changed from {} --> {}".format(orig_shape, feat_merged_df.shape))

    # merge label to feat_df
    merged_df = pd.merge(feat_merged_df, label_df.loc[:, ['GRID', 'label']], how='inner', on='GRID')

    # prepare matrices for classfication in order of GRIDS in label_df
    X_mat = merged_df.iloc[:, 1:-1].values
    y_labels = merged_df.label.apply(lambda x: 1 if x == 'preterm' else 0).values

    print("\tDone creating X_mat {} and y_labels. Took {:.2f} seconds".format(X_mat.shape, time.time()-stime))

    return X_mat, y_labels, merged_df


def load_X_y_multilabel(feature_file, label_df, add_features_files=[]):
    """
        Load 'feature_file', inner join files in 'add_features_files', then output 'X_mat', 'y_labels' and full 'merged_df'.
        * * * will handle multilabels (i.e. very_ptb, late_ptb, ptb, term, etc...) * * *

        Params
        ------
        feature_file : str
            full path to tsv file with GRIDS x FEATURES (first column should be GRIDS) with header

        label_df : pandas.DataFrame
            one row per 'GRID' and its 'delivery_date' and its classification 'label'

        add_features_files : list of str
            each str should be full path to tsv file with GRID column and one column per feature to add


        NOTE:
            - multi-labels are mapped to 0...N where N is the number of unique elements in 'label' column

        Returns
        -------
        X_mat : numpy.array
            GRID by FEATURE array with values from feature file
        y_labels : numpy.array (GRID x 1 )
            1 for 'preterm' class, 0 for negative class
        merged_df : pandas.DataFrame
            full dataframe used to create X_mat and y_labels with headers
    """
    stime = time.time()
    print("Loading X and y matrices...")

    # load feature matrix
    feat_df = pd.read_csv(feature_file, sep="\t")

    feat_merged_df = feat_df.copy()

    # add new feature columns
    for add_file in add_features_files:
        orig_shape = feat_merged_df.shape

        add_feat_df = pd.read_csv(add_file, sep="\t")
        feat_merged_df = pd.merge(feat_merged_df, add_feat_df, how='inner', on='GRID')
        print("\tinner joining feature file:\n\t{}".format(add_file))
        print("\tshape changed from {} --> {}".format(orig_shape, feat_merged_df.shape))

    # merge label to feat_df
    merged_df = pd.merge(feat_merged_df, label_df.loc[:, ['GRID', 'label']], how='inner', on='GRID')

    # prepare matrices for classfication in order of GRIDS in label_df
    X_mat = merged_df.iloc[:, 1:-1].values

    label_encoding_dict= dict(zip( np.sort(merged_df.label.unique()), np.arange(merged_df.label.nunique())  ))
    y_labels = merged_df.label.map(label_encoding_dict).values

    print("\tDone creating X_mat {} and y_labels. Took {:.2f} seconds".format(X_mat.shape, time.time()-stime))

    return X_mat, y_labels, merged_df


def compute_metrics(y_true, y_pred, probas_):
    ''' calcualte evaluation metrics for y_true, y_pred, and probas_ (probability of the positive class) '''
    pr_score = metrics.precision_score(y_true, y_pred)
    rc_score = metrics.recall_score(y_true, y_pred)
    f1_score = metrics.f1_score(y_true, y_pred)

    # pr curve
    pr_curve, rc_curve, _ = metrics.precision_recall_curve(y_true, probas_)
    avg_prec = metrics.average_precision_score(y_true, probas_)

    # roc curve
    fpr, tpr, _ = metrics.roc_curve(y_true, probas_)
    auc_trap = metrics.auc(fpr, tpr)  # trap rule area calc
    # roc_auc_default = metrics.roc_auc_score(y_true, probas_)

    # confusion matrix
    tn, fp, fn, tp = metrics.confusion_matrix(y_true, y_pred).ravel()

    # brier_score
    brier_score = metrics.brier_score_loss(y_true, probas_, sample_weight=None, pos_label=1)

    results_dict = {'pr_score': pr_score, 'rc_score': rc_score, 'f1_score': f1_score,
                    'fpr': fpr, 'tpr': tpr, 'pr_curve': pr_curve, 'rc_curve': rc_curve, 'avg_prec': avg_prec,
                    'roc_auc': auc_trap,
                    'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
                    'brier_score': brier_score}

    return results_dict


def metrics_to_df(cv_iter, results_dict):
    '''
    convert results dictionary to dataframe
    '''

    total_n = results_dict['tn'] + results_dict['fp'] + results_dict['fn'] + results_dict['tp']
    temp_df = pd.DataFrame({
        'cv_iter': [cv_iter],
        'precision': results_dict['pr_score'],
        'recall': results_dict['rc_score'],
        'f1': results_dict['f1_score'],
        'roc_auc': results_dict['roc_auc'],
        'avg_pr': results_dict['avg_prec'],
        'tn_count': results_dict['tn'],
        'fp_count': results_dict['fp'],
        'fn_count': results_dict['fn'],
        'tp_count': results_dict['tp'],
        'brier_score': results_dict['brier_score'],
        'total_count': total_n})

    return temp_df


def run_rf(X_mat, y_labels, num_cross_val=10, rf_depth=10):
    '''
    Run a random forest classifier using StratifiedShuffleSplit to generate train and test splits.
    '''
    cross_val = StratifiedShuffleSplit(num_cross_val, test_size=0.2, train_size=0.8, random_state=0)
    cross_val.get_n_splits(X_mat, y_labels)

    rf_clf = RandomForestClassifier(max_depth=rf_depth, random_state=0, class_weight="balanced")

    # intialize storage variables
    store_recall, store_precision, store_avg_pr = [], [], []
    store_fpr, store_tpr, store_aucs = [], [], []
    store_brier = []
    cv_test_df = pd.DataFrame()
    cv_train_df = pd.DataFrame()

    for loop_ind, train_ind_test_ind in enumerate(cross_val.split(X_mat, y_labels)):

        print("Training and Cross-Validating Set {} out of {}".format(loop_ind, num_cross_val))
        train_ind, test_ind = train_ind_test_ind[0], train_ind_test_ind[1]

        # train
        rf_clf.fit(X_mat[train_ind], y_labels[train_ind])

        # predict
        y_pred_test = rf_clf.predict(X_mat[test_ind])
        y_pred_train = rf_clf.predict(X_mat[train_ind])
        probas_test = rf_clf.predict_proba(X_mat[test_ind])[:, 1]
        probas_train = rf_clf.predict_proba(X_mat[train_ind])[:, 1]

        test_results = compute_metrics(y_labels[test_ind], y_pred_test, probas_test)
        train_results = compute_metrics(y_labels[train_ind], y_pred_train, probas_train)

        # store values for ROC
        store_aucs.append(test_results['roc_auc'])
        store_fpr.append(test_results['fpr'])
        store_tpr.append(test_results['tpr'])

        # store values for PR Cruve
        store_recall.append(test_results['rc_curve'])
        store_precision.append(test_results['pr_curve'])
        store_avg_pr.append(test_results['avg_prec'])

        # brier_score
        store_brier.append(test_results['brier_score'])

        # convert metrics to df and append
        temp_test_df = metrics_to_df(loop_ind, test_results)
        temp_train_df = metrics_to_df(loop_ind, train_results)
        cv_test_df = cv_test_df.append(temp_test_df)
        cv_train_df = cv_train_df.append(temp_train_df)

    return cv_test_df, cv_train_df, store_fpr, store_tpr, store_aucs, store_recall, store_precision, store_avg_pr, store_brier


def plot_roc(store_fpr, store_tpr, aucs, plt_prefix='', roc_fig_file=None):
    '''
    plot auroc curve(s) with mean and std; save if a roc_fig_file is provided

        INPUTS:
            * store_fpr, store_tpr, aucs: a list where each element represents data for one curve
            * plt_prefix: label to add to the title of plot
            * roc_fig_file: full path to save file
            * savefig: boolean to save or not save figure

        note: first three must be a list; will not plot mean and std if only one curve
    '''
    print("Creating roc plot.....")

    interp_fpr = np.linspace(0, 1, 100)
    store_tpr_interp = []

    ax = plt.figure()
    plt.plot([0, 1], [0, 1], linestyle='--', lw=4, color='r', label='Chance', alpha=.8)

    # plot each cv iteration
    for cv_iter, fpr_tpr_auc in enumerate(zip(store_fpr, store_tpr, aucs)):
        # set_trace()
        fpr, tpr, auc = fpr_tpr_auc
        plt.plot(fpr, tpr, lw=4, alpha=0.9, label="#{}(AUC={:.3f})".format(cv_iter, auc))

        lin_fx = interp1d(fpr, tpr, kind='linear')
        interp_tpr = lin_fx(interp_fpr)

        # store_tpr_interp.append(np.interp(mean_fpr, fpr, tpr))
        # store_tpr_interp[-1][0] = 0.0
        store_tpr_interp.append(interp_tpr)

    # plot mean and std only if more than one curve present
    if len(store_fpr) != 1:
        # plot mean, sd, and shade in between
        mean_tpr = np.mean(store_tpr_interp, axis=0)
        # mean_tpr[-1] = 1.0
        mean_auc = metrics.auc(interp_fpr, mean_tpr)
        std_auc = np.std(aucs)
        plt.plot(interp_fpr, mean_tpr, color='b',
                 label="Mean(AUC={:.2f}+/-{:.2f})".format(mean_auc, std_auc),
                 lw=2, alpha=.8)

        std_tpr = np.std(store_tpr_interp, axis=0)
        tprs_upper = np.minimum(mean_tpr + 2*std_tpr, 1)
        tprs_lower = np.maximum(mean_tpr - 2*std_tpr, 0)
        plt.fill_between(interp_fpr, tprs_lower, tprs_upper, color='grey', alpha=.2,
                         label="+/- 2 S.D.")

    # ax.set_xlim([0, 1])
    # ax.set_ylim([0, 1])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC for {}:\nPrediting PTB vs. non-PTB'.format(plt_prefix))
    plt.legend(loc="lower right")
    # plt.axis('equal')
    
    if roc_fig_file:
        plt.savefig(roc_fig_file)
        print("\tDone. AUROC curve saved to:\n\t{}".format(roc_fig_file))

    return ax


def plot_pr(precisions, recalls, avg_prs, plt_prefix, pr_fig_file=None, pos_prop=None):
    ''' plot PR curve(s) with mean and std; save if pr_fig_file is provided

        INPUTS:
            * precisions, recalls, avg_prs: must be a list where each element represents data for one curve
            * plt_prefix: label to add to the title of plot
            * pr_fig_file: full path to save file
            * pos_prop: total true positives / total samples (i.e. proportion of positves)

        note: first three must be a list; will not plot mean and std if only one curve
    '''
    print("Creating PR curve plot ...")
    # mean_rc = np.linspace(0, 1, 100)
    interp_rc = np.linspace(0, 1, 100)

    store_pr_interp = []
    ax = plt.figure()

    # plot line of random chance
    if pos_prop:
        plt.plot([0, 1], [pos_prop, pos_prop], linestyle='--', lw=4,
                 color='r', label='Chance({:.3f})'.format(pos_prop), alpha=.8)

    # plot each cv_iter
    for cv_iter, pr_rc_avg in enumerate(zip(precisions, recalls, avg_prs)):

        pr_array, rc_array, pr_avg = pr_rc_avg
        # plt.plot(rc_array, pr_array, lw=1, color='k', alpha=0.4)
        plt.step(rc_array, pr_array, lw=4, alpha=0.8, where='post', label="#{}(AvgPR={:.3f})".format(cv_iter, pr_avg))

        # interpolate recall to have the same length array for taking mean
        lin_fx = interp1d(rc_array, pr_array, kind='linear')
        interp_pr = lin_fx(interp_rc)
        store_pr_interp.append(interp_pr)

    # set_trace()

    # plot mean and std only if more than one curve present
    if len(precisions) != 1:
        # mean and std
        mean_pr = np.mean(store_pr_interp, axis=0)
        mean_avg_pr = np.mean(avg_prs)
        std_avg_pr = np.std(avg_prs)

        # std of each pr-curve
        std_pr = np.std(store_pr_interp, axis=0)
        pr_upper = np.minimum(mean_pr + 2*std_pr, 1)
        pr_lower = np.maximum(mean_pr - 2*std_pr, 0)
        plt.fill_between(interp_rc, pr_lower, pr_upper, color='grey', alpha=.2,
                         label="+/- 2 S.D.")

        plt.plot(interp_rc, mean_pr, color='b',
                 label="Mean(AUC={:.2f}+/-{:.2f})".format(mean_avg_pr, std_avg_pr), lw=2, alpha=0.8)

    plt.ylim([0.0, 1.0])
    plt.xlim([0.0, 1.0])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('PR Curve for {}:\nPrediting PTB vs. non-PTB'.format(plt_prefix))
    plt.legend(loc="lower right")
    plt.axis('equal')

    if pr_fig_file:
        plt.savefig(pr_fig_file)
        print("\tPR curve saved to:\n\t{}".format(pr_fig_file))

    return ax

# -----------
# MAIN
# -----------


if __name__ == "__main__":

    if len(sys.argv) == 1:
        # run with default args:
        print("Running with development test settings...")

        feature_data_dir = "/dors/capra_lab/users/abraha1/projects/PTB_phenotyping/data/ptb_predict_machine_learning/feature_matrices"
        feature_file_path = os.path.join(feature_data_dir, "phecodes_all_feat_mat.tsv")
        delivery_labels_file_path = "/dors/capra_lab/users/abraha1/projects/PTB_phenotyping/data/combined_cohorts_07_12_2018/full_dataset_characterization/est_delivery_date_at_least_one_icd_cpt_ega.tsv"
        output_suffix = 'demo'
        output_dir = "/dors/capra_lab/users/abraha1/projects/PTB_phenotyping/scripts/rand_forest_ptb_classification/out"

    else:
        # run with arguments passed in
        parser = argparse.ArgumentParser(description='train, test RF model')

        # REQUIRED ARGUMENTS IN ORDER
        parser.add_argument('feature_file', action='store', type=str)
        parser.add_argument('delivery_labels_file', action='store', type=str)
        parser.add_argument('output_suffix', action='store', type=str)
        parser.add_argument('output_dir', action='store', type=str)

        results = parser.parse_args()

        # retrieve passed arguments
        feature_file_path = results.feature_file
        delivery_labels_file_path = results.delivery_labels_file
        output_suffix = results.output_suffix
        output_dir = results.output_dir

    # -----------
    # PATHS
    # -----------

    FEATURE_FILE = feature_file_path
    DELIVERY_LABELS_FILE = delivery_labels_file_path

    OUTPUT_DIR = output_dir
    ROC_FIG_FILE = os.path.join(OUTPUT_DIR, "roc_rf_predict_ptb_{}_{}.png".format(output_suffix, DATE))
    PR_FIG_FILE = os.path.join(OUTPUT_DIR, "PR_rf_predict_ptb_{}_{}.png".format(output_suffix, DATE))
    EVAL_TEST_DF_FILE = os.path.join(OUTPUT_DIR, "test_metrics_rf_predict_ptb_{}_{}.tsv".format(output_suffix, DATE))
    EVAL_TRAIN_DF_FILE = os.path.join(OUTPUT_DIR, "train_metrics_rf_predict_ptb_{}_{}.tsv".format(output_suffix, DATE))

    AGE_FILE = "/dors/capra_lab/users/abraha1/projects/PTB_phenotyping/data/ptb_predict_machine_learning/demographics/years_at_delivery_matrix.tsv"
    DEMOG_FILE = "/dors/capra_lab/users/abraha1/projects/PTB_phenotyping/data/ptb_predict_machine_learning/demographics/demographics_matrix.tsv"
    PRS_FILE = "/dors/capra_lab/users/abraha1/projects/PTB_phenotyping/scripts/polygenic_risk_scores/zhang_with_covars/GRID_PRS.tsv"

    # -----------
    # MAIN
    # -----------

    # load data
    temp_dir = "/dors/capra_lab/users/abraha1/projects/PTB_phenotyping/data/ptb_predict_machine_learning/temp_variables"
    final_labels_df = pd.read_csv(os.path.join(temp_dir, "labels_first_delivery_processed.tsv"), sep="\t")

    # final_labels_df = load_labels(DELIVERY_LABELS_FILE)
    add_feat_files = [PRS_FILE, AGE_FILE]
    X_mat, y_labels, _ = load_X_y_new(FEATURE_FILE, final_labels_df, add_feat_files)

    # train and test
    (cv_test_df, cv_train_df,
     store_fpr, store_tpr, store_aucs,
     store_recall, store_precision, store_avg_pr, stor_brier) = run_rf(X_mat, y_labels, num_cross_val=3, rf_depth=50)

    # plots
    ax = plot_roc(store_fpr, store_tpr, store_aucs, output_suffix, ROC_FIG_FILE)
    ax = plot_pr(store_precision, store_recall, store_avg_pr, output_suffix, PR_FIG_FILE)

    # write
    # cv_test_df.to_csv(EVAL_TEST_DF_FILE, sep="\t", index=False)
    # cv_train_df.to_csv(EVAL_TRAIN_DF_FILE, sep="\t", index=False)

    print("Done with Random Forest Prediction of PTB for {}.\n Outputs are in {}".format(output_suffix, OUTPUT_DIR))
