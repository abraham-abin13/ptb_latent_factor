# -*- coding: utf-8 -*-
"""
Created on Wed Apr 30 12:51:47 2025

@author: htakasuka
"""
import sys
# sys.path.append("..") # Adds higher directory to python modules path.
import analysis_conditions_dates as cd
import analysis_xgboost as axgb
import analysis_conditions_binary as analysis
import plot_latent_factors as lf
import stratify_analysis

from typing import List, Dict

import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix, mean_squared_error, auc, precision_recall_curve, f1_score, \
    average_precision_score
from sklearn.preprocessing import StandardScaler, RobustScaler, MaxAbsScaler


COND_DATA = ["2025-05-16_conditions_binary_24weeks",  # "2025-06-23_cl_obvs_preconception_trimester_binned_24weeks",
             "2025-05-26_1_labs_preconception_trimester_binned_24weeks",
             "2025-04-23_conditions_binary", "2025-05-16_conditions_counts_24weeks", ][0]
COMPARISON = [["term", "spontaneous"], ["spontaneous", "term"], ["indicated", "spontaneous"], ["term", "indicated"]][-2]
NUM_KFOLD = 5
DEM_COLS_CATEGORIES = ["MATEDUC_simplified", "INSPRIVATE"]


def main() -> None:
    cohorts, birth_column_names, = obtain_data([40], comparison=COMPARISON)#[24, 28, 32, 34, 36, 40, 100])
    for label, data in cohorts.items():
        xg_outputs, models, params = axgb.clean_data_run_xgb(data, COMPARISON)
        precision, recall, mean_precision = axgb.calculate_average_precision(xg_outputs.y_prob, xg_outputs.y_actual)
        one_timefilter = Data(precision, recall, mean_precision, xg_outputs.y_prob, xg_outputs.y_actual)
        pr_data = {}
        pr_data[label] = one_timefilter
    feature_importances_phecodes_df = pd.Series(models[-1].feature_importances_,
                                                index=axgb.get_input_data(data).columns).sort_values(
        ascending=False)
    feature_importances_phenotypes_df = analysis.convert_phecode_to_phenotype(feature_importances_phecodes_df.head())
    # .applymap(lambda x: isinstance(x, (int, float))).head())
    feature_importances_phecodes_df.head(10)


def obtain_data(weeks_after_pregnancy_thresholds: List, comparison=COMPARISON) -> Dict:
    data = {}
    cohort = cd.get_conds_dates_and_perinataldb_births(birth_file=f"{analysis.DIRECTORY}/data/2023-04-26_births.csv")
    for weeks_threshold in weeks_after_pregnancy_thresholds:
        cohort_1time_threshold = cd.filter_conditions_dates(cohort, weeks_threshold)
        cohort_1time_threshold = cd.create_binary_conditions(cohort_1time_threshold)
        cohort_1time_threshold, birth_column_names, phecodes_key = analysis.obtain_data(cond_df=cohort_1time_threshold, births_file=f"{analysis.DIRECTORY}/data/2023-04-26_births.csv")
        cohort_1time_threshold = stratify_analysis.add_spont_ind_term_column(cohort_1time_threshold)
        cohort_1time_threshold = analysis.add_maternal_edu_simplified_column(cohort_1time_threshold)
        cohort_1time_threshold = cohort_1time_threshold[(cohort_1time_threshold["stratify group"] == comparison[0]) | (cohort_1time_threshold["stratify group"] == comparison[1])]
        cohort_1time_threshold = analysis.insert_spline_in_df(cohort_1time_threshold, "MATAGE")
        print(cohort_1time_threshold.shape, "this cohort shape")
        data[weeks_threshold] = cohort_1time_threshold
    return data, birth_column_names,


class Data:
    def __init__(self, precision, recall, mean_precision, y_prob, y_actual):
        self.precision = precision
        self.recall = recall
        self.mean_precision = mean_precision
        self.y_prob = y_prob
        self.y_actual = y_actual
        #self.time_filter = time_filter


def plot_precision_recall(pr_data, param=None, ax=None):
    if not ax:
        f, ax = plt.subplots(1, 1)
        f.set_figheight(6)
        f.set_figwidth(6.5)
    for weeks, onefilter_data in pr_data.items():
        ax.plot(onefilter_data.recall, onefilter_data.precision,  # color='b',
                label=f"{weeks} weeks after conception cutoff "+r'(PR AUC = %0.2f), average of 5 kfolds' % (average_precision_score(onefilter_data.y_actual, onefilter_data.y_prob)),
                lw=2, alpha=.8)

    ax.axhline(y=onefilter_data.y_actual.sum() / len(onefilter_data.y_actual), color='grey', linestyle='--', label='chance')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.legend(loc='best', fontsize='small')
    ax.set_title(
        f'Predicting {COMPARISON[1]} from {COMPARISON[0]}, {NUM_KFOLD} kfold splits\n {COND_DATA}\n {param}')



def obtain_data_x(omop_file=COND_DATA, drop_sparse_data=False):
    if isinstance(omop_file, list):
        omop_data_list = []
        for file in omop_file:
            omop_data_list.append(pd.read_csv(f"{lf.set_base_directory()}/data/{file}.csv"))
        omop_df = omop_data_list[0]
        for i in range(1, len(omop_data_list)):
            omop_df = analysis.merge_births_conds(omop_df, omop_data_list[i], join='outer')
            if "conditions" not in omop_file[i]:
                scaler = sklearn.preprocessing.MinMaxScaler()
                # scaler = sklearn.preprocessing.RobustScaler(quantile_range=(5.0, 95.0), with_centering=False)
                omop_df = pd.DataFrame(scaler.fit_transform(omop_df), columns=omop_df.columns, index=omop_df.index)

        omop_df = omop_df.reset_index(names='person_id')
    else:
        omop_df = pd.read_csv(f"{lf.set_base_directory()}/data/{omop_file}.csv")
    cohort, birth_column_names, phecodes_key = analysis.obtain_data(
        births_file=f"{analysis.DIRECTORY}/data/2023-04-26_births.csv",
        cond_df=omop_df)
    print("cohort shpae", cohort.shape)
    cohort = stratify_analysis.add_spont_ind_term_column(cohort)
    cohort = analysis.add_maternal_edu_simplified_column(cohort)
    cohort = cohort[(cohort["stratify group"] == COMPARISON[0]) | (cohort["stratify group"] == COMPARISON[1])]
    cohort = analysis.insert_spline_in_df(cohort, "MATAGE")
    return cohort, birth_column_names, phecodes_key


def obtain_data_x(weeks_after_pregnancy_thresholds: List) -> Dict:
    data = {}
    cohort = cd.get_conds_dates_and_perinataldb_births(birth_file=f"{analysis.DIRECTORY}/data/2023-04-26_births.csv")
    for weeks_threshold in weeks_after_pregnancy_thresholds:
        cohort_1time_threshold = cd.filter_conditions_dates(cohort, weeks_threshold)
        data[weeks_threshold] = cohort_1time_threshold
    return data


if __name__ == "__main__":
    main()
