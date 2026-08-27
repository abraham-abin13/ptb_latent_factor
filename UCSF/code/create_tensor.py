#!/usr/bin/python3
"""
Hannah Takasuka
January 2023 - March 2025
"""
import sys
sys.path.append("..") # Adds higher directory to python modules path.
sys.path.append("o:/projects/ptb_latent-factor-analysis/code")
import analysis_conditions_binary as analysis
import plot_conditions_dates as cd
import plot_latent_factors as lf
import plot_demographics
import file_format
import stratify_analysis

import datetime
import os

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import scipy.io
from tqdm import tqdm
directories = analysis.set_directories()

COHORT_LABEL = ['spontaneous', 'indicated', 'term', 'all_preterm', 'all_term_preterm'][0]
weeks = [24, False][1]

directories = analysis.set_directories()
conditions_births = cd.get_conds_dates_and_perinataldb_births(birth_file=f'{directories["data"]}\\2023-07-18_births.csv', conds_file=f"{directories['data']}\\2023-07-18_conditions_raw.csv")
plot_demographics.plot_conditions_dates_hist(conditions_births)
ptbgrids = conditions_births.loc[:, "person_id_inf"].values
# %%
if COHORT_LABEL == 'all_term_preterm':
    cohort = conditions_births.copy()
elif COHORT_LABEL == 'all_preterm':
    cohort = conditions_births.loc[conditions_births[analysis.PRETERM] == True]
elif COHORT_LABEL == 'term':
    cohort = conditions_births.loc[conditions_births[analysis.PRETERM] == False]
else:
    cohort = stratify_analysis.stratify_spont_ind_preterm(conditions_births.copy())[COHORT_LABEL]
binarized_within_5yrs_df = cd.bin_condition_years_from_delivery(cohort, binarize=True, weeks=weeks)
common_binarized_within5yrs_df = cd.drop_low_count_phecodes(binarized_within_5yrs_df)

tensor_output_dir = lf.set_directories()['tensors']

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
for axis_label, data in {"phecode": phecode_axis, "binned_years": binned_years_axis, "person_id_infs": person_id_infs_axis}.items():
    filename_date_version = file_format.format_filename_with_date(f"{axis_label}_axis_{COHORT_LABEL}_5years_postpreg_within_5yr.csv", debug=False)
    np.savetxt(os.path.join(tensor_output_dir,filename_date_version), data, delimiter=",")
    filename_date_version = file_format.format_filename_with_date(f"{axis_label}_axis_{COHORT_LABEL}_5years_postpreg_within_5yr.pickle", debug=False)
    pickle.dump(
        data,
        open(os.path.join(tensor_output_dir,filename_date_version),"wb",),)


# %%
# preallocate tensor
phe_tensor = np.zeros((len(phecode_axis), len(binned_years_axis), len(person_id_infs_axis)))
# create tensor
for z_ind, this_person_id_inf in tqdm(enumerate(person_id_infs_axis)):
    # this_person_id_inf = "R212583382"
    #print(f"{z_ind:,} out of {len(person_id_infs_axis)}")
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
            tensor_output_dir, file_format.format_filename_with_date(f"tensor_{COHORT_LABEL}_within_5yr_24weeks.pickle", debug=False),
        ),
        "wb",
    ),
)
def convert_numpy_3d_to_pd_df_multiindex(array: np.array):
    names = ['phecode', 'binned_years', 'infant_id']
    index = pd.MultiIndex.from_product([range(s)for s in array.shape], names=names)
    df = pd.DataFrame({'A': array.flatten()}, index=index)['A']
    df = df.unstack(level='phecode').swaplevel()#.sort_index()
    return df

tensor_df = convert_numpy_3d_to_pd_df_multiindex(phe_tensor)
filename_path = os.path.join(tensor_output_dir,file_format.format_filename_with_date(f"tensor_{COHORT_LABEL}_within_5yr_24weeks.mat", debug=False))
scipy.io.savemat(filename_path, mdict={"out": phe_tensor})
print("done")