#!/usr/bin/python3
"""
Hannah Takasuka, rotation in the Capra Lab
"""
#import sys
#sys.path.append("..")  # Adds higher directory to python modules path.
import analysis_conditions_binary as analysis
import plot_conditions_dates as cd
import plot_demographics
import plot_latent_factors as lf
import file_format
import single_plots
import stratify_analysis

import math
import os
import time
from typing import List, Tuple, Union, Dict

try: from adjustText import adjust_text
except: pass
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import pathlib
import pandas as pd
import seaborn as sns
from scipy import stats
import sklearn
import statsmodels.api as sm

X_LABEL = "Phecode Diagnosis"
NUM_FACS_PLOT = 3

TENSOR_FILENAMES = ["2025-02-28_1_all_preterm", "2025-02-27_1_all_term_preterm", "Vanderbilt_term_preterm",
                    "2025-04-24_1_term", "2025-04-22_1_indicated", "2025-04-22_1_spontaneous"]
TENSOR_FILENAME = TENSOR_FILENAMES[1]
COND_DATA = ["2025-05-16_conditions_binary_24weeks",#"2025-06-23_cl_obvs_preconception_trimester_binned_24weeks",
             "2025-05-26_1_labs_preconception_trimester_binned_24weeks",
             "2025-04-23_conditions_binary", "2025-05-16_conditions_counts_24weeks",
             "2023-07-18_conditions_binary_preconception"][-1]


def main() -> None:
    """Description"""
    if "Vanderbilt" in TENSOR_FILENAME:
        num_facs_file = 33
    else:
        num_facs_file = 26
    factors = lf.obtain_latent_factor_data(TENSOR_FILENAME, num_facs_file)
    cohort, birth_column_names, phecodes_key, filename = analysis.obtain_data(cond_file=f"{lf.set_base_directory()}/data/{COND_DATA}.csv")
    print(len(cohort))
    cohort = cohort.loc[:,~cohort.columns.duplicated()].copy()  # remove duplicate person_inf_id colname
    #print(len(cohort), cohort['person_id_inf'].squeeze(axis=1).head())#.unique()), "hi")
    xy = factors['individ'].merge(cohort[['preterm', "person_id_inf"]], left_index=True, right_on="person_id_inf")
    output_stats_list = []
    for factor_num in range(1, num_facs_file+1):
        logit_mod = sm.Logit(xy["preterm"], xy[factor_num])
        result = logit_mod.fit()

        output_stats = pd.DataFrame({'coef': result.params[factor_num],
                             'CI_lower': result.conf_int(alpha=0.05, cols=None)[1][factor_num],
                             'CI_upper': result.conf_int(alpha=0.05, cols=None)[0][factor_num],
                                     'pval_unadj': result.pvalues[factor_num]}, index=[factor_num])
        output_stats_list.append(output_stats)
        break
    stats_all_factors = pd.concat(output_stats_list)
    stats_all_factors["p_fdr"] = analysis.calculate_p_value_fdr_correction(list(stats_all_factors['pval_unadj']))
    print(stats_all_factors)
    print(xy.head())
    plt.hist(xy[1])
    plt.title("latent factor 1 weights per individual")
    plt.xlabel("weight value")
    plt.ylabel("# of individuals")
    #print(result.summary())
    print(xy['preterm'].value_counts())
    cohort_pids = list(cohort["person_id_inf"])
    cohort_pids.sort()
    print(list(factors['individ'].index)[:5])
    print(len(cohort), cohort_pids[:5])
    #plot_factor_weights_heatmaps(num_facs_file)

    #with file_format.HiddenPrints():
    #    plot_first_factors_different_runs()

    plt.show()


if __name__ == "__main__":
    main()
