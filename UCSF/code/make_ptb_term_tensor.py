#!/bin/python
# This script will
#
#
#
# Abin Abraham
# created on: 2020-07-30 19:48:08


import numpy as np
import os
import pathlib
import pickle
import sys

import pandas as pd
from datetime import datetime

sys.path.append("..") # Adds higher directory to python modules path.
import analysis
import conditions_dates_analysis_plots as cd

DATE = datetime.now().strftime("%Y-%m-%d")
DEBUG = False

###
#   paths
###

cohort_label='preterm_term_all_race_icd9'
phe_icd9_file = "/dors/capra_lab/users/abraha1/projects/PTB_phewas/data/2020_07_30_longit_topic_modeling/raw_data/phecodes_from_icd9_delivery_cohort.tsv"
# phe_icd10_file = "/dors/capra_lab/users/abraha1/projects/PTB_phewas/data/2020_07_30_longit_topic_modeling/raw_data/phecodes_from_icd10_delivery_cohort.tsv"
delivery_file = "/dors/capra_lab/users/abraha1/projects/PTB_phewas/data/2020_07_30_longit_topic_modeling/raw_data/est_delivery_date_at_least_one_icd_cpt_ega.tsv"
demo_file = "/dors/capra_lab/users/abraha1/projects/PTB_phewas/data/2020_07_30_longit_topic_modeling/raw_data/complete_demographics.tsv"
tensor_output_dir = f"{pathlib.Path(__file__).parent.resolve()}/input_tensors/preterm_term_all_race_icd9"


# %%
# -----------
# main
# -----------

births = analysis.obtain_birth_data(base_directory=analysis.DIRECTORY)
if DEBUG:
    all_phe_df = pd.read_csv("2024-12-16_conditions_raw_debug1000.csv")
else:
    all_phe_df = cd.get_conds_dates()
first_delivery_df = all_phe_df

common_column_names = set(births.columns)&set(all_phe_df.columns)
common_column_names.remove('person_id_inf')
all_phe_df_dropped_duplicate_cols = all_phe_df.drop(labels=list(common_column_names), axis='columns')
conditions_births = births.merge(all_phe_df_dropped_duplicate_cols, how='right', on='person_id_inf', copy=True)

# ptbperson_id_infs = first_delivery_df.loc[first_delivery_df["consensus_label"] == "preterm", "person_id_inf"].values
ptbgrids = conditions_births.loc[:, "person_id_inf"].values
phe_all_race_df = conditions_births.copy()

# calculate difference between deliery date and date of code
for string_datetime in ("condition_start_date", "dob_inf"):
    phe_all_race_df[string_datetime] = pd.to_datetime(phe_all_race_df[string_datetime])
phe_all_race_df["time_from_delivery"] = (phe_all_race_df.condition_start_date - phe_all_race_df.dob_inf)
phe_all_race_df["binned_years_from_delivery"] = phe_all_race_df.time_from_delivery // np.timedelta64(1, "D") // 365

# negative years are before delivery
# positive year bins are after delivery
# 5 years before and 5 years after
# binarize
within_5yrs_df = phe_all_race_df[(phe_all_race_df["binned_years_from_delivery"] < 5) & (phe_all_race_df["binned_years_from_delivery"] > -5)].copy()
binarized_within_5yrs_df = within_5yrs_df[~within_5yrs_df.duplicated(subset=["person_id_inf", "phecode", "binned_years_from_delivery"], keep="first")].copy()

# remove phecode with low prevalence
#       - code prevalence = # of individuals with at least one occurence of a code / total number of individuals
#       - remove codes with prevalence less than 0.5%
person_id_inf_by_phe_df = (binarized_within_5yrs_df.groupby(["person_id_inf", "phecode"]).size().reset_index())
person_id_inf_by_phe_df.rename(columns={0: "count"}, inplace=True)

phe_summary_df = person_id_inf_by_phe_df.groupby("phecode").size().reset_index()
phe_summary_df.rename(columns={0: "phe_count"}, inplace=True)
phe_summary_df["prevalence_percent"] = (phe_summary_df["phe_count"] / binarized_within_5yrs_df.person_id_inf.nunique() * 100)
phe_summary_df["is_rare"] = phe_summary_df["prevalence_percent"] < 0.005

keep_phe_codes = phe_summary_df.loc[~phe_summary_df["is_rare"], "phecode"].values

# remove codes with low prevalence
common_binarized_within5yrs_df = binarized_within_5yrs_df.loc[binarized_within_5yrs_df.phecode.isin(keep_phe_codes)].copy()
common_binarized_within5yrs_df["binarized_count"] = 1


#
# Create Tensor
#

# a3d = np.array(list(pdf.groupby('a').apply(pd.DataFrame.as_matrix)))
to_tensor_df = common_binarized_within5yrs_df.loc[
    :, ["person_id_inf", "phecode", "binned_years_from_delivery", "binarized_count"]
].copy()


phecode_axis = np.sort(to_tensor_df.phecode.unique())
binned_years_axis = np.sort(to_tensor_df.binned_years_from_delivery.unique())
person_id_infs_axis = np.sort(to_tensor_df.person_id_inf.unique())
# to_tensor_df.query("phecode=='636.2'") contains preterm birth phecode
pickle.dump(
    phecode_axis,
    open(
        os.path.join(
            tensor_output_dir,
            f"phecode_axis_{cohort_label}_within_5yr.pickle",
        ),
        "wb",
    ),
)
pickle.dump(
    binned_years_axis,
    open(
        os.path.join(
            tensor_output_dir,
            f"binned_years_axis_{cohort_label}_within_5yr.pickle",
        ),
        "wb",
    ),
)
pickle.dump(
    person_id_infs_axis,
    open(
        os.path.join(
            tensor_output_dir,
            f"person_id_infs_axis_{cohort_label}_within_5yr.pickle",
        ),
        "wb",
    ),
)


# %%
# preallocate tensor
phe_tensor = np.zeros((len(phecode_axis), len(binned_years_axis), len(person_id_infs_axis)))
# create tensor
for z_ind, this_person_id_inf in enumerate(person_id_infs_axis):
    # this_person_id_inf = "R212583382"
    print(f"{z_ind:,} out of {len(person_id_infs_axis)}")
    # wide df
    wide_this_person_id_inf_df = (
        to_tensor_df.loc[to_tensor_df["person_id_inf"] == this_person_id_inf]
        .pivot(
            index="phecode",
            columns="binned_years_from_delivery",
            values="binarized_count",
        )
        .reset_index()
    )

    # fill missing columns
    this_cols = wide_this_person_id_inf_df.columns.tolist()
    this_cols.remove("phecode")
    missing_cols = set(binned_years_axis) - set(this_cols)

    for newcol in missing_cols:
        wide_this_person_id_inf_df[newcol] = np.nan

    # reorder columns
    wide_this_person_id_inf_df = wide_this_person_id_inf_df.loc[
        :, ["phecode"] + list(binned_years_axis)
    ].copy()

    # fill missing phecodes
    missing_phecodes = set(phecode_axis) - set(wide_this_person_id_inf_df.phecode.values)
    miss_df = pd.DataFrame({"phecode": list(missing_phecodes)})
    for newcol in binned_years_axis:
        miss_df[newcol] = np.nan
    wide_this_person_id_inf_df = pd.concat([wide_this_person_id_inf_df, miss_df], ignore_index=True, sort=True)

    # sort phecode according to order
    wide_this_person_id_inf_df.set_index("phecode", inplace=True)
    this_sorted_slice = wide_this_person_id_inf_df.loc[phecode_axis, binned_years_axis].copy()

    phe_tensor[:, :, z_ind] = this_sorted_slice.fillna(0).values


# %%
# -----------
# check tensor
# -----------


pickle.dump(
    phe_tensor,
    open(
        os.path.join(
            tensor_output_dir, f"tensor_{cohort_label}_within_5yr.pickle"
        ),
        "wb",
    ),
)
print("saved")
