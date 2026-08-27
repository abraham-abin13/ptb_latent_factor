#!/usr/bin/python3
"""
Hannah Takasuka
January 2023 - March 2025
"""
import datetime
import os
import time
from typing import Dict, List

import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import (inset_axes, #InsetPosition,
                                                  mark_inset)
import numpy as np
import pandas as pd
try:
    from tableone import TableOne
except:
    pass

import analysis_conditions_binary as analysis #if spyder module not found error, run entire file with I>
import constants
import plot_demographics as dp
import file_format
import stratify_analysis

CONDS_RAW_FILENAME = f"{analysis.DIR_LF}/data/2025-12-01_conditions_raw.csv"
DEBUG = False  # only use first 50 entries to make the code run faster
DROP_DUPLICATE_PHECODES = True
COND_DATES = "conditions_raw"

#df labels: (can be edited)
FIRST_VISIT = "first visit, years before conception"
ALL_VISIT_DATES = "diagnoses days before conception"

def main(cohort=None, conds_raw=None) -> None:
    matplotlib.rcParams['font.sans-serif'] = "Arial"  # set default font
    if not isinstance(cohort, pd.DataFrame):
        cohort, conds_raw = get_cohort_patients_conds_dates(CONDS_RAW_FILENAME)

    plot_dates_box_whisker_stratified(cohort, "total_diagnoses")

    '''plot_dates_box_whisker_stratified(cohort, FIRST_VISIT,
                                    title="Time in EHR before Conception",
                                    ylabel="years before conception")'''

    plot_diagnoses_time_before_conception_stratified(cohort)

    #table = make_table_spont_ind(cohort)
    #print(make_table_spont_ind(cohort).tabulate(tablefmt="fancy_grid"))
    '''table = make_table_spont_ind_visit_dates(cohort)
    print(table.tabulate(tablefmt="fancy_grid"))'''
    filename_date_version = file_format.format_filename_with_date("demographics_table_dates.csv", DEBUG)
    #table.to_csv(filename_date_version)
    plot_top_conditions_dates(conds_raw, CONDS_RAW_FILENAME)
    plt.show()


def get_cohort_patients_conds_dates(raw_conds_filename=None) -> pd.DataFrame:
    if 'ubuntu' in os.getcwd():
        cohort, _, phecodes_key, _ = analysis.obtain_data(DEBUG, analysis.DIR_AWS_S3,
                                                   births_file=f"{analysis.DIR_AWS_S3}/data/2023-04-26_births.csv")
    else:
        cohort, _, phecodes_key, _ = analysis.obtain_data(DEBUG, analysis.DIRECTORY,
                                                   births_file=f"{analysis.DIRECTORY}/data/2023-04-26_births.csv")
    cohort.drop('preterm', axis='columns')
    conditions_dates = get_conds_dates(filename=raw_conds_filename)
    print("length conditions_raw file: ", len(conditions_dates))
    cohort_conditions_filtered = filter_for_overlapping_maternal_ids(conditions_dates, cohort)
    print("length conditions_raw after filtering for overlapping IDs: ", len(cohort_conditions_filtered))
    cohort_conditions_filtered =stratify_analysis.add_spont_ind_term_column(cohort_conditions_filtered)
    person_diagnosis_dates = get_visits_with_diagnosis_per_patient(cohort_conditions_filtered).rename(ALL_VISIT_DATES)
    print(person_diagnosis_dates.head())
    #cohort[ALL_VISIT_DATES] = person_diagnosis_dates
    cohort = cohort.join(person_diagnosis_dates)
    cohort = cohort.dropna(subset=ALL_VISIT_DATES)
    #print(cohort[ALL_VISIT_DATES].shape, cohort[ALL_VISIT_DATES].head())
    #cohort = cohort.dropna(subset=ALL_VISIT_DATES)
    cohort[FIRST_VISIT] = cohort[ALL_VISIT_DATES].map(lambda x: min(x).days / 365.25)
    cohort_num_diagnoses = add_total_diagnoses_column(conditions_dates, cohort)
    cohort_num_diagnoses = stratify_analysis.add_spont_ind_term_column(cohort_num_diagnoses)
    cohort_num_diagnoses =  cohort_num_diagnoses.loc[:, ~ cohort_num_diagnoses.columns.duplicated()].copy()
    return cohort_num_diagnoses, cohort_conditions_filtered


def get_conds_dates_and_perinataldb_births(multiple_same_condition_per_person=True, debug=False, birth_file=None, conds_file=None, directory=analysis.DIRECTORY) -> pd.DataFrame:
    perinatal_db_cohort = analysis.obtain_birth_data(file=birth_file) #perinatal database adds {'preterm', 'person_id_mom'} columns which might not actually add anything. I'm confused why the raw conditions file also seems to have PDB data. Maybe Jean already combined, but it probably doesn't matter too much because the births file isn't that large anyway.
    if conds_file:
        omop_cohort = get_conds_dates(filename=conds_file, directory=directory)
    else:
        omop_cohort = get_conds_dates(multiple_same_condition_per_person=multiple_same_condition_per_person,
                                      debug=debug, exclude='inf', directory=directory)
    common_column_names = set(perinatal_db_cohort.columns)&set(omop_cohort.columns)
    common_column_names.remove('person_id_inf')
    omop_cohort_dropped_duplicate_cols = omop_cohort.drop(labels=list(common_column_names), axis='columns')
    conditions_births = perinatal_db_cohort.merge(omop_cohort_dropped_duplicate_cols, how='right', on='person_id_inf', copy=True)
    return conditions_births


def get_conds_dates(filename=None, multiple_same_condition_per_person=True, debug=False, exclude=None, directory=analysis.DIRECTORY) -> pd.DataFrame:
    directories = analysis.set_directories(directory)
    if debug:
        conditions_dates = pd.read_csv(f"{directories['data']}\\2024-12-16_conditions_raw_debug1000.csv")
    else:
        if multiple_same_condition_per_person:
            file = COND_DATES
        else:
            file = "conditions_dates"
        if not filename:
            filename = file_format.find_recent_datetime_file(file, directories[analysis.DATA_FOLDER], exclude)
        print(filename)
        print(f"raw conditions file uploading. This takes ~5-13 minutes locally or 1 minute on RAE server. Started at {datetime.datetime.now().time()}")
        start_time = time.time()
        if "2025-04-23" in filename:
            conditions_dates = pd.read_csv(filename, encoding="cp1252", nrows=2467900)
        else:
            conditions_dates = pd.read_csv(filename, encoding="cp1252")
        print(f"raw conditions file uploaded. {(time.time()-start_time)//60} minutes elapsed. Starting to add demographics column(s).")
    conditions_dates = add_cond_time_from_delivery_and_conception(conditions_dates)
    print('Added demographics column(s). Data upload complete')
    return conditions_dates


def filter_for_overlapping_infant_ids(conditions_dates: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    cohort_person_ids_inf = list(cohort.index)
    raise TabError('I think cohort index is actually maternal ids')
    cohort_conditions = conditions_dates.loc[conditions_dates[analysis.ID_INF].isin(cohort_person_ids_inf)]
    return cohort_conditions

def filter_for_overlapping_maternal_ids(conditions_dates: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    cohort_person_ids_mat = list(cohort.index)
    cohort_conditions = conditions_dates.loc[conditions_dates['person_id'].isin(cohort_person_ids_mat)]
    return cohort_conditions


def get_visits_with_diagnosis_per_patient(df: pd.DataFrame) -> Dict:
    df = df.copy()
    df['condition_days_before_conception'] = pd.to_datetime(df["preg_start"]) - pd.to_datetime(
        df['condition_start_date'])
    df = df.copy()
    df_no_duplicates = df.drop_duplicates(subset=[analysis.ID_INF, 'condition_days_before_conception'], keep='first')
    df_no_duplicates = df_no_duplicates.set_index(analysis.ID_INF)
    return df_no_duplicates.groupby(level=0)['condition_days_before_conception'].apply(list)


def reformat_visits_per_patient_to_years_list(cohort: pd.DataFrame) -> List:
    person_diagnosis_dates = cohort["diagnoses days before conception"].to_dict()
    diagnoses_days_before_pregnancy_2d = list(person_diagnosis_dates.values())
    diagnoses_days_before_pregnancy_dt = [item for sublist in diagnoses_days_before_pregnancy_2d for item in sublist]
    diagnoses_days_before_pregnancy = [i.days for i in diagnoses_days_before_pregnancy_dt]
    diagnoses_years_before_pregnancy = [x / 365.25 for x in diagnoses_days_before_pregnancy]
    return diagnoses_years_before_pregnancy


def bin_condition_years_from_delivery(cohort:pd.DataFrame, binarize=True, weeks=False) -> pd.DataFrame:
    # calculate difference between deliery date and date of code
    for string_datetime in ("condition_start_date", "DELDATE"):
        cohort[string_datetime] = pd.to_datetime(cohort[string_datetime])
    cohort["time_from_delivery"] = (cohort.condition_start_date - cohort.DELDATE)
    cohort["binned_years_from_delivery"] = cohort.time_from_delivery // np.timedelta64(1, "D") // 365

    # negative years are before delivery
    # positive year bins are after delivery
    # 5 years before and 5 years after
    if weeks:
        end_time_years = weeks*7/365
    else:
        end_time_years = 5
    within_5yrs_df = cohort[(cohort["binned_years_from_delivery"] < end_time_years) & (cohort["binned_years_from_delivery"] > -5)].copy()
    if binarize:
        return within_5yrs_df[~within_5yrs_df.duplicated(subset=["person_id_inf", "phecode", "binned_years_from_delivery"], keep="first")].copy()
    else:
        return within_5yrs_df


def drop_low_count_phecodes(cohort: pd.DataFrame) -> pd.DataFrame:
    # remove phecode with low prevalence
    #       - code prevalence = # of individuals with at least one occurence of a code / total number of individuals
    #       - remove codes with prevalence less than 0.5%
    person_id_inf_by_phe_df = (cohort.groupby(["person_id_inf", "phecode"]).size().reset_index())
    person_id_inf_by_phe_df.rename(columns={0: "count"}, inplace=True)

    phe_summary_df = person_id_inf_by_phe_df.groupby("phecode").size().reset_index()
    phe_summary_df.rename(columns={0: "phe_count"}, inplace=True)
    phe_summary_df["prevalence_percent"] = (phe_summary_df["phe_count"] / cohort.person_id_inf.nunique() * 100)
    phe_summary_df["is_rare"] = phe_summary_df["prevalence_percent"] < 0.005

    keep_phe_codes = phe_summary_df.loc[~phe_summary_df["is_rare"], "phecode"].values
    # remove codes with low prevalence
    common_binarized_within5yrs_df = cohort.loc[cohort.phecode.isin(keep_phe_codes)].copy()
    common_binarized_within5yrs_df["binarized_count"] = 1
    return common_binarized_within5yrs_df

def plot_years_histogram(years: List) -> None:
    fig, ax = plt.subplots()
    ax.hist(years)
    ax.set_xlabel("Years Before Conception")
    ax.set_ylabel("Number of visits with a diagnosis")
    ax.invert_xaxis()


def add_total_diagnoses_column(conditions_dates: pd.DataFrame, cohort_no_num_diag: pd.DataFrame) -> pd.DataFrame:
    personid_num_diagnoses = analysis.obtain_distribution("person_id_inf", conditions_dates)
    df_num_diagnoses = pd.Series(personid_num_diagnoses, name="total_diagnoses")
    cohort_with_num_diagnoses = pd.concat(
        [df_num_diagnoses, cohort_no_num_diag], axis=1, join='inner')
    cohort_with_num_diagnoses = analysis.define_preterm(cohort_with_num_diagnoses)
    return cohort_with_num_diagnoses


def add_cond_time_from_delivery_and_conception(cohort: pd.DataFrame):
    cohort_with_na_length = len(cohort)
    cohort = cohort.dropna(subset='DELDATE')
    print(f"Dropped {cohort_with_na_length-len(cohort)} NA DELDATE individuals")
    for column in ['DELDATE', 'condition_start_date', 'preg_start']:
        dash_bool = cohort[column].str.contains("-", na=False)
        cohort_dash_dates = cohort.loc[dash_bool]
        #print(len(cohort_dash_dates), cohort_dash_dates[column].head())
        cohort_dash_dates[column] = pd.to_datetime(cohort[column], format='%Y-%m-%d')
        cohort_slash_and_na_dates = cohort.loc[~dash_bool]
        #print(len(cohort_slash_and_na_dates), cohort_slash_and_na_dates[column].head())
        if len(cohort_slash_and_na_dates):
            cohort_slash_and_na_dates[column] = pd.to_datetime(cohort[column], format='%m/%d/%Y')
            cohort = pd.concat([cohort_dash_dates, cohort_slash_and_na_dates])
        else:
            cohort = cohort_dash_dates
        formats = ['%m/%d/%Y', '%Y-%m-%d']
    cohort['condition_date_minus_dob_years'] = (cohort['condition_start_date'] - cohort['DELDATE']).apply(lambda x: x.days/365)
    cohort['condition_date_minus_conception_years'] = (cohort['condition_start_date'] - cohort['preg_start']).apply(lambda x: x.days/365)
    return cohort
#conds_raw_datetime_format_attempt = add_cond_time_from_delivery_and_conception(conds_raw)


def reduce_to_one_condition_per_day_per_person(df: pd.DataFrame):
    c_maxes = df.groupby(['person_id_inf', 'condition_date_minus_dob_years']).phecode.transform(max)
    df = df.loc[df.phecode == c_maxes]
    return df


def reduce_to_first_condition_date_per_person(df: pd.DataFrame):
    '''c_maxes = df.groupby(['person_id_inf', 'phecode']).condition_start_date.transform(min)
    df = df.loc[df.condition_start_date == c_maxes]'''
    return df.loc[df.groupby(['person_id_inf', 'phecode'])['condition_start_date'].idxmin()]

def plot_dates_box_whisker_stratified(cohort, variable, outliers=False, violin=False, title=None, ylabel=None) -> None:
    #stratified_cohort = stratify_analysis.stratify_spont_ind_preterm(cohort, term_separate=True)
    stratified_cohort = stratify_analysis.add_spont_ind_term_column(cohort)
    dp.plot_box_whisker_violin({"indicated": list(stratified_cohort[stratified_cohort["stratify group"] == "indicated"][
                                                      variable]),
                                "spontaneous": list(stratified_cohort[stratified_cohort["stratify group"] == "spontaneous"][
                                                        variable]),
                                "term": list(stratified_cohort[stratified_cohort["stratify group"] == "term"][variable])}, variable, violin, title, ylabel,
                               outliers)


def plot_diagnoses_time_before_conception_stratified_hist(cohort_with_diagnosis_dates: pd.DataFrame, log=True, ax=None) -> None:
    if ax:
        ax.set_title("Diagnosis Time Distribution")
        ax.set_xlabel("Years before Conception")
        ax.set_ylabel("Number of visits with a diagnosis (density)")
    else:
        plt.figure()
        plt.xlabel("Years before Conception")
        plt.ylabel("Number of visits with a diagnosis (density)")
    group_titles = analysis.obtain_distribution(stratify_analysis.STRATIFY_GROUP, cohort_with_diagnosis_dates)
    '''group_visit_days_per_patient_dict = {**dict.fromkeys((group_titles.keys()), False)}
    for group in group_titles.keys():
        group_visit_days_per_patient_dict[group] = cohort_with_diagnosis_dates.loc[
            cohort_with_diagnosis_dates[stratify_analysis.STRATIFY_GROUP] == group]
        group_visit_days_per_patient_dict[group] = group_visit_days_per_patient_dict[group][
            "diagnoses days before conception"]'''

    group_visit_days_dict = {**dict.fromkeys((group_titles.keys()), False)}
    all_days = []

    for group in group_titles.keys():
        group_visit_days_dict[group] = reformat_visits_per_patient_to_years_list(
            cohort_with_diagnosis_dates.loc[
                cohort_with_diagnosis_dates[stratify_analysis.STRATIFY_GROUP] == group])
        all_days += group_visit_days_dict[group]

    bins = np.histogram(all_days, bins=24)[1]
    for group in group_titles.keys():
        if not ax:
            plt.hist(group_visit_days_dict[group], bins=bins, histtype='bar', density=True,
                    label=group, alpha=0.75, log=log, color=constants.COLORS[group.capitalize()])
            plt.legend()
            lower_x, upper_x = plt.xlim()
            plt.xlim(upper_x, lower_x)

    if ax:
        colors = []
        for group in group_visit_days_dict.keys():
            colors.append(constants.COLORS[group.capitalize()])
        ax.hist(group_visit_days_dict.values(), bins=bins, histtype='bar', density=True,
                label=list(group_visit_days_dict.keys()), log=log, color=colors)
        lower_x, upper_x = ax.get_xlim()
        ax.set_xlim(upper_x, lower_x)
        ax.yaxis.tick_right()
    ax2 = plt.axes([0, 0, 1, 1])
    ax2.yaxis.tick_right()
    # Manually set the position and relative size of the inset axes within ax1
    ip = ax.insetaxes([0.02, 0.2, 0.61, 0.7]) #might need to update this with the depreciation of insetposition
    ax2.set_axes_locator(ip)
    #axins = inset_axes(ax, ax2, loc1=2, loc2=4, bbox_to_anchor=(.08, 0.35))#, bbox_transform=axfft.figure.transFigure)

    ax2.hist(group_visit_days_dict.values(), bins=bins, histtype='bar', density=True,
                label=list(group_visit_days_dict.keys()), log=log, color=colors)
    ax2.legend()
    patch, pp1,pp2 = mark_inset(ax, ax2, loc1=1, loc2=1, linewidth=0.75, fc="None", ec='k', alpha=0.4, clip_on=True, zorder=1)

    pp1.loc1 = 3
    pp1.loc2 = 4
    pp2.loc1 = 4
    pp2.loc2 = 3

    x1, x2, y1, y2 = 22.2, 8, 0, 0.003  # specify the limits
    ax2.set_xlim(x1, x2)  # apply the x-limits
    ax2.set_ylim(y1, y2)  # apply the y-limits
    ax2.set_xticks([])

    #mark_inset(ax, axins, loc1=1, loc2=3, fc="none", ec="0.5")





def plot_diagnoses_time_before_conception_stratified(cohort_with_diagnosis_dates: pd.DataFrame) -> None:
    plt.figure()
    group_titles = analysis.obtain_distribution(stratify_analysis.STRATIFY_GROUP, cohort_with_diagnosis_dates)
    group_visit_days_dict = {**dict.fromkeys((group_titles.keys()), False)}
    all_days = []

    for group in group_titles.keys():
        group_visit_days_dict[group] = reformat_visits_per_patient_to_years_list(
            cohort_with_diagnosis_dates.loc[
                cohort_with_diagnosis_dates[stratify_analysis.STRATIFY_GROUP] == group])
        all_days += group_visit_days_dict[group]

    dp.plot_box_whisker_violin({"indicated": list(group_visit_days_dict["indicated"]),
                        "spontaneous": list(group_visit_days_dict["spontaneous"]),
                        "term": list(group_visit_days_dict["term"])}, ylabel="Years before Conception", title="Time of Visits with a Diagnosis")


def make_table_spont_ind(df_spont_ind: pd.DataFrame):
    """return tableone"""
    df = dp.add_columns_all_preterm_and_overall(df_spont_ind).copy()
    df_combined_edu = analysis.add_maternal_edu_simplified_column(df)
    median_min_max = [FIRST_VISIT] #TODO add all visits
    mean_sd_titles = []
    for column_title in median_min_max:
        mean_sd_title = f"{column_title}_sd"
        df_combined_edu[mean_sd_title] = df_combined_edu[column_title]
        mean_sd_titles.append(mean_sd_title)
    table = TableOne(df_combined_edu,
                     columns=[FIRST_VISIT]+mean_sd_titles,
                     groupby=[stratify_analysis.STRATIFY_GROUP], overall=False, nonnormal=median_min_max,
                     min_max=median_min_max)
    return table


def make_table_spont_ind_visit_dates(df_spont_ind: pd.DataFrame):
    """return tableone"""
    df = dp.add_columns_all_preterm_and_overall(df_spont_ind)
    df = df.explode(ALL_VISIT_DATES, ignore_index=True)
    df[ALL_VISIT_DATES] = df[ALL_VISIT_DATES].map(lambda x: x.days/365.25)
    column_title = ALL_VISIT_DATES
    mean_sd_title = f"{column_title}_sd"
    df[mean_sd_title] = df[column_title]
    table = TableOne(df,
                     columns=[mean_sd_title, ALL_VISIT_DATES],
                     groupby=[stratify_analysis.STRATIFY_GROUP], overall=False, nonnormal=ALL_VISIT_DATES,
                     min_max=ALL_VISIT_DATES)
    return table


def filter_conditions_dates(cohort: pd.DataFrame, weeks_after_pregnancy=24, before=True):
    cohort.preg_start = pd.to_datetime(cohort.DELDATE) - pd.to_timedelta(cohort.GAWEEKS, unit='W').copy()
    cohort['time_from_preg_start_years'] = (pd.to_datetime(
        cohort.condition_start_date) - cohort.preg_start).dt.days / 365
    if before:
        cohort_conds_before_24_weeks = cohort[cohort['time_from_preg_start_years'] <= (weeks_after_pregnancy * 7 / 365)]
    else:
        cohort_conds_before_24_weeks = cohort[cohort['time_from_preg_start_years'] >= (weeks_after_pregnancy * 7 / 365)]
    return cohort_conds_before_24_weeks.copy()

def filter_conditions_dates_from_deldate(cohort: pd.DataFrame, weeks_after_delivery=0, before=True):
    cohort['time_from_delivery_years'] = (pd.to_datetime(
        cohort.condition_start_date) - cohort.DELDATE).dt.days / 365
    if before:
        cohort_conds_before_24_weeks = cohort[cohort['time_from_delivery_years'] <= (weeks_after_delivery * 7 / 365)]
    else:
        cohort_conds_before_24_weeks = cohort[cohort['time_from_delivery_years'] >= (weeks_after_delivery * 7 / 365)]
    return cohort_conds_before_24_weeks.copy()

def create_binary_conditions(cohort: pd.DataFrame) -> pd.DataFrame:
    conds_binary = (
        cohort[['person_id', 'phecode']]
        .drop_duplicates()
        .assign(presence=1)
        .pivot_table(index='person_id', columns='phecode', values='presence', fill_value=0)
        #.reset_index()
    )
    return analysis.add_p_to_numeric_cols(conds_binary)


def create_counts_conditions(cohort: pd.DataFrame) -> pd.DataFrame:
    conds_counts = (
        cohort.groupby(['person_id', 'phecode'])
        .size().unstack(fill_value=0)
    )
    return analysis.add_p_to_numeric_cols(conds_counts)

def plot_conditions_dates_hist(cohort_conditions_dates: pd.DataFrame) -> None:
    for range in (None, (-5, 5)):
        plt.hist(cohort_conditions_dates['condition_date_minus_dob_years'], log=True, range=range)
        plt.xlabel('condition date minus date of birth (years)\n includes multiple conditions per person per day')
        plt.ylabel('# of conditions')
        plt.figure()
    one_cond_per_day = reduce_to_one_condition_per_day_per_person(cohort_conditions_dates)
    for range in (None, (-5, 5)):
        plt.hist(one_cond_per_day['condition_date_minus_dob_years'], log=True, range=range)
        plt.xlabel('condition date minus date of birth (years)\nreduced to max 1 condition per person per day')
        plt.ylabel('# of conditions')
        plt.figure()
    end_date_difference = (pd.to_datetime(cohort_conditions_dates['condition_end_date'])-pd.to_datetime(cohort_conditions_dates['condition_start_date'])).dropna()
    plt.hist(end_date_difference.dt.days/365, log=True)
    plt.xlabel('condition end date minus start date (years)')
    plt.ylabel('# of condition instances')
    plt.title(f'conditions with valid end dates (there are {6906767-len(end_date_difference)} NA entries)')

def plot_top_conditions_dates(conds_raw: pd.DataFrame, filename="2025-04-23_conditions_raw?", 
                              vars=["Cervical incompetence",
                                      "Problems associated with amniotic cavity and membranes",
                                      "Threatened premature labor",
                                      "Infertility, female",
                                      "Type 2 diabetes",
                                      "Other high-risk pregnancy"
                                      ]) -> pd.DataFrame:
    n_rows = 2
    n_cols = 3
    fig, axs = plt.subplots(n_rows, n_cols)
    birthtypes = ["spontaneous", "indicated", "term"]
    df=conds_raw(cohort.columns)
    if DROP_DUPLICATE_PHECODES:
        df = reduce_to_first_condition_date_per_person(df)
    for i, var in enumerate(vars):
        col = i % n_cols
        row = i // n_cols
        ax = axs[row, col]
        if i > n_cols * n_rows: break
        data = {}
        for birthtype in birthtypes:
            try:
                data_one_birthtype_one_phecode = df.loc[(df["stratify group"] == birthtype) & 
                                              (df['phenotype']==var)]['condition_date_minus_conception_years']
                #print(d.head(), len(d))
                if len(data_one_birthtype_one_phecode):
                    data[birthtype] = list(data_one_birthtype_one_phecode)
            except KeyError:
                print("keyerror", var)
                continue
        y_pos = np.arange(len(data.keys()))
        ticklabels = [label.title()[:4] + f" (n={len(data[label])})" for label in list(data.keys())]
        try:
            #print(data.values(),y_pos)
            ax.violinplot(data.values(),y_pos, orientation='horizontal', showextrema=False)
            ax.set_yticks(y_pos, labels=ticklabels)
        except TypeError:
            ax.violinplot(data.values(),y_pos, showextrema=False)
            ax.set_xticks(y_pos, labels=ticklabels)
            ax.set_ylabel('condition date minus\nconception date (years)')
        
        #ax.invert_yaxis()
        #
        ax.set_title(var[:24]+"\n"+var[24:48])
    fig.suptitle(filename[filename.rfind("202"):-4]+
                 f""" ({conds_raw.person_id_inf.nunique()} individuals, 
{conds_raw.phecode.nunique()} unique phecodes, {len(df)} person+phecode entries,
duplicates of same phecode per person on different dates are {['not ', ''][DROP_DUPLICATE_PHECODES]}
dropped)""")
    fig.show()
    plt.show()

if __name__ == "__main__":
    #cohort, conds_raw = get_cohort_patients_conds_dates(CONDS_RAW_FILENAME)
    main(cohort, conds_raw) #run line not entire file if you do this 
    main()


