#!/usr/bin/python3
"""
Hannah Takasuka
July 2026
"""

import analysis_conditions_binary as analysis
import plot_demographics as dp
import plot_conditions_dates as cd
import stratify_analysis


import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import (inset_axes, #InsetPosition,
                                                  mark_inset)
import numpy as np
import pandas as pd


def main(cohort_cd=None) -> None:
    matplotlib.use('Qt5Agg')
    matplotlib.rcParams['font.sans-serif'] = "Arial"  # set default font
    if cohort_cd is None:
        cohort_cd = cd.get_cohort_patients_conds_dates(f"{analysis.DIR_LF}/data/2025-12-01_conditions_raw.csv")
        
    f, ax = plt.subplots(1, 1)
    plot_diagnoses_time_before_after_delivery_stratified_hist(cohort_cd, ax=ax, log=False)
    plt.show()

def plot_diagnoses_time_before_after_delivery_stratified_hist(cohort_with_diagnosis_dates: pd.DataFrame, log=True, ax=None) -> None:
    if ax is None:
        f, ax = plt.subplots(1, 1)
    ax.set_title("Diagnosis Time Distribution")
    ax.set_xlabel("Years before/after Delivery")
    ax.set_ylabel("Count of unique phecodes per person per day (density)")
    group_titles = cohort_with_diagnosis_dates['stratify group'].dropna().unique()
    group_visit_days_dict = {**dict.fromkeys(group_titles, False)}
    all_days = []
    print(cohort_with_diagnosis_dates.columns)
    for group in group_titles:
        print(group)
        print(cohort_with_diagnosis_dates.loc[
            cohort_with_diagnosis_dates[stratify_analysis.STRATIFY_GROUP] == group]
            .drop_duplicates(subset=['phecode', 'condition_date_minus_dob_years', 'person_id'])
            .condition_date_minus_dob_years.to_list()[:5])
        group_visit_days_dict[group] = cohort_with_diagnosis_dates.loc[
                cohort_with_diagnosis_dates[stratify_analysis.STRATIFY_GROUP] == group].drop_duplicates(subset=['phecode', 'condition_date_minus_dob_years', 'person_id']).condition_date_minus_dob_years.to_list()
        all_days += group_visit_days_dict[group]

    bins = np.histogram(all_days, bins=14, range=(-7, 7))[1]
    colors = []
    print(group_visit_days_dict.keys())
    for group in group_visit_days_dict.keys():
        colors.append(dp.constants.COLORS[group.capitalize()])
    ax.hist(group_visit_days_dict.values(), bins=bins, histtype='bar', density=True,
            label=list(group_visit_days_dict.keys()), log=log, color=colors)
    ax.legend()
    print('domne')


#cohort_num_diag, cohort_cd = cd.get_cohort_patients_conds_dates(f"{analysis.DIR_LF}/data/2025-12-01_conditions_raw.csv")
if __name__ == "__main__":
    #cohort_cd = main()
    main(cohort_cd)
