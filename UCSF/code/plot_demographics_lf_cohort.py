from typing import Dict, List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

try: from tableone import TableOne, load_dataset
except: print("TableOne not imported")

import analysis_conditions_binary as analysis
import analysis_xgboost
import constants
import file_format
import plot_latent_factors as lf
import stratify_analysis

DEBUG = False  # only use first 50 entries to make the code run faster
PLOT = True
ADJUSTED_ODDS = False

FILENAME = "not_stratified_phenotypes_pvalues.csv"
PHECODES_PER_PATIENT = 'num_phecodes_per_patient'

def main() -> None:
    directories = analysis.set_directories()
    cohort = pd.read_csv(f'{directories["data"]}\\2025-02-03_births.csv')
    print("right after upload", cohort.EpicID_mom.value_counts().value_counts())
    cohort = stratify_analysis.add_spont_ind_term_column(cohort)

    cohort['preterm'] = cohort.GAWEEKS < 37
    print('add spont ind and preterm', cohort.EpicID_mom.value_counts().value_counts())
    person_ids_axis_filename = lf.DIRECTORY+"/tensors/2025-02-27_1_person_id_infs_axis_all_term_preterm_5years_postpreg_within_5yr.csv"
    person_ids_in_tensor = pd.read_csv(person_ids_axis_filename, header=None)
    print(len(cohort), 'pdb len before')
    print(cohort.columns)
    cohort = cohort.loc[:, ~cohort.columns.duplicated()]

    print(len(person_ids_in_tensor[0].to_list()), person_ids_in_tensor[0].to_list()[:5])
    print(cohort.columns)
    cohort_in_tensor = cohort[cohort["person_id_inf"].isin(person_ids_in_tensor[0].to_list())]
    print(len(cohort_in_tensor), 'pdb len after filtering for tensor person ids')
    print(cohort_in_tensor.EpicID_mom.value_counts().value_counts())
    print(cohort_in_tensor["person_id_inf"].head())
    print(len(cohort_in_tensor[cohort_in_tensor.GAWEEKS > 36]))
    print(cohort_in_tensor[cohort_in_tensor.GAWEEKS > 36].PRETERM.value_counts(dropna=False))
    print(len(cohort_in_tensor[(cohort_in_tensor['stratify group']=="term") & (cohort_in_tensor.GAWEEKS <37)]))

    cohort_moms_from_tensor_all_infs = cohort[cohort["person_id_mom"].isin(cohort.person_id_mom)]
    print("cohort moms all infs", len(cohort_moms_from_tensor_all_infs))
    # Sort by mom and infant DOB
    cohort_moms_from_tensor_all_infs = cohort_moms_from_tensor_all_infs.sort_values(["person_id_mom", "DELDATE"])

    # Label infants in DOB order
    cohort_moms_from_tensor_all_infs["infant_order"] = (cohort_moms_from_tensor_all_infs.groupby("person_id_mom")
                                                        .cumcount())
    print(cohort_moms_from_tensor_all_infs.infant_order.value_counts())
    cohort_in_tensor_2 = cohort_moms_from_tensor_all_infs[cohort_moms_from_tensor_all_infs["person_id_inf"].isin(person_ids_in_tensor[0].to_list())]
    print(cohort_in_tensor_2.infant_order.value_counts())



    table = make_table_spont_ind(cohort_in_tensor)
    #table.tableone = table.tableone[['spontaneous', 'indicated', 'all preterm', 'term', 'overall']]
    print(table.tabulate(tablefmt="fancy_grid"))
    filename_date_version = file_format.format_filename_with_date("demographics_table.csv", DEBUG)
    table.to_csv(filename_date_version)

def make_table_spont_ind(df):
    """"return tableone"""
    df = add_columns_all_preterm_and_overall(df)
    df_combined_edu = analysis.add_maternal_edu_simplified_column(df)
    median_min_max = [analysis.AGE]#, PHECODES_PER_PATIENT]
    mean_sd_titles = []
    for column_title in median_min_max:
        mean_sd_title = f"{column_title}_sd"
        df_combined_edu[mean_sd_title] = df_combined_edu[column_title]
        mean_sd_titles.append(mean_sd_title)
    table = TableOne(df_combined_edu, categorical=[analysis.RACE, analysis.INS_PRIVATE, analysis.EDU_SIMP],
                     columns=[analysis.RACE, analysis.AGE, analysis.INS_PRIVATE, analysis.EDU_SIMP,
                              ] + mean_sd_titles,
                     groupby=stratify_analysis.STRATIFY_GROUP, overall=False, nonnormal=median_min_max,
                     min_max=median_min_max)
    return table

def add_columns_all_preterm_and_overall(df_spont_ind: pd.DataFrame) -> pd.DataFrame:
    df = df_spont_ind.copy()
    additional_df_columns = {"all preterm": df_spont_ind[df_spont_ind[analysis.PRETERM] == True],
                             "term GAWEEKS determination": df_spont_ind[df_spont_ind[analysis.PRETERM] == False],
                             "overall": df_spont_ind}
    for title, sub_df in additional_df_columns.items():
        sub_df[stratify_analysis.STRATIFY_GROUP] = title
        #df = df.append(sub_df, ignore_index=True)
        df = pd.concat([df, sub_df], ignore_index=True)
    return df

if __name__ == "__main__":
    main()