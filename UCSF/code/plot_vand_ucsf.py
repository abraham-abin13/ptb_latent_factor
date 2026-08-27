#!/usr/bin/python3
"""
Hannah Takasuka, PhD student, Capra Lab
April 2025
"""
import analysis_conditions_binary as analysis
import file_format
import plot_latent_factors as lf

import os
from typing import List, Tuple, Union, Dict

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib_venn import venn2
import numpy as np
import pandas as pd
import pickle
from scipy import stats
import seaborn as sns

TENSOR_FILENAME = ["2025-02-28_1_all_preterm", "2025-02-27_1_all_term_preterm"][1]
rounded = ["", " rounded"][0]

def main() -> None:
    """Description"""
    #phecode_factors, ucsf_factors, vand_factors = obtain_phenotype_data()
    ucsf_factors = lf.obtain_latent_factor_data("2025-02-27_1_all_term_preterm", num_factors_file=26)
    vand_factors = lf.obtain_latent_factor_data("Vanderbilt_term_preterm", num_factors_file=33)
    plot_factor_weights_heatmap(ucsf_factors, vand_factors)
    plt.show()


def obtain_phenotype_data(vand_file=None, ucsf_file=None, rounded=False, tensor_file=False) -> pd.DataFrame:
    phecode_factors_full, ucsf_factors, vand_factors = obtain_data_phecode_frequency_tensor(vand_file, ucsf_file, rounded)
    pheno_count = obtain_data_phenotype_counts(tensor_file)
    phecodes_counts_factors = pd.merge(phecode_factors_full, pheno_count, how='outer', left_index=True,
                                       right_on='phecode')
    return phecodes_counts_factors, ucsf_factors, vand_factors


def obtain_data_phecode_frequency_tensor(vand_file=None, ucsf_file=None, rounded=False)\
        -> Tuple[pd.DataFrame, Dict, Dict]:
    """Description
    Args:
    vand_file: filename and directory
    ucsf_file: filename and directory of tensor
    Returns:
    variable_y: Y
    """
    if not vand_file:
        vand_file = "Vanderbilt_term_preterm"
    if not ucsf_file:
        ucsf_file = TENSOR_FILENAME
    ucsf_factors = lf.obtain_latent_factor_data(ucsf_file, num_factors_file=26, phenotype_conversion=False)
    print(ucsf_factors['phecode'].shape)
    vand_factors = lf.obtain_latent_factor_data(vand_file, num_factors_file=33,
                                                phenotype_conversion=False)
    print(vand_factors['phecode'].shape)
    if rounded:
        vand_factors['phecode'] = analysis.round_phecodes_take_max(vand_factors['phecode'])
        print(vand_factors['phecode'].shape)
        ucsf_factors['phecode'] = analysis.round_phecodes_take_max(ucsf_factors['phecode'])
        print(ucsf_factors['phecode'].shape)
    phecode_factors = vand_factors['phecode'].merge(ucsf_factors['phecode'], how='outer', left_index=True, right_index=True,
                                                                     suffixes=('_Vand', '_UCSF'))
    phecode_factors = phecode_factors.fillna(0)
    print(phecode_factors.shape)
    return phecode_factors, ucsf_factors, vand_factors


def obtain_data_phenotype_counts(tensor_file=False) -> pd.DataFrame:
    """If no tensor file, pull counts file. if tensor file, recalculate counts with the tensor file"""
    if tensor_file:
        folders = lf.set_directories()
        ucsf = pd.read_pickle(
            open(f"{folders['tensors']}\\{tensor_file[:12]}_tensor{tensor_file[12:]}_within_5yr.pickle", 'rb'))
        axis_values = pd.read_csv(
            f'{folders["tensors"]}\\{tensor_file[:12]}_phecode_axis{tensor_file[12:]}_5years_postpreg_within_5yr.csv',
            index_col=False, header=None).round(1)
        axis_values_list = list(axis_values.iloc[:, 0].values)
        phecode_count = np.sum(ucsf, (1, 2))
        ucsf_df = pd.DataFrame(phecode_count)
        ucsf_df.index = axis_values_list
        ucsf_df.columns = ['ucsf_count']

        vanderbilt = pd.read_csv(
            f"{folders['output']}\\Vanderbilt_term_preterm\\individual_phecode_duration_delivery_type.tsv", sep="\t")
        # vanderbilt = vanderbilt.loc[vanderbilt.delivery=='preterm']
        vanderbilt = vanderbilt.phecode.value_counts().to_frame()
        vanderbilt.columns = ['vand_count']
        vanderbilt.index.name = None
        vand_ucsf = pd.merge(vanderbilt, ucsf_df, how='outer', left_index=True, right_index=True)

        phenotype_count = analysis.convert_phecode_to_phenotype(vand_ucsf)
        sum = phenotype_count.sum(numeric_only=True)
        for school in ["vand", "ucsf"]:
            phenotype_count[f"{school}_percent"] = phenotype_count[f"{school}_count"] / sum[f"{school}_count"]

        directories = lf.set_directories()
        filename_date_version = file_format.format_filename_with_date("ucsf_vand_phecode_counts.csv", debug=False)
        phenotype_count.to_csv(os.path.join(directories['output'], filename_date_version))
        return phenotype_count.fillna(0)
    else:
        return file_format.find_recent_datetime_file_to_df("ucsf_vand_phecode_counts.csv",
                                                           lf.set_directories()['output'], index_col=0)


def plot_factor_weights_heatmap(ucsf_factors:Dict, vand_factors:Dict):
    '''for key in list(ucsf_factors.keys())[1:]:
        ucsf_factors[key].columns = [i.replace("V", "") for i in ucsf_factors[key].columns]
        ucsf_factors[key].index = [int(i) for i in ucsf_factors[key].index]
        vand_factors[key].columns = [i.replace("V", "") for i in vand_factors[key].columns]'''
    fig, ((ax1, ax2, ax_phe_vand), (ax3, ax4, ax_phe_ucsf)) = plt.subplots(2, 3, figsize=(18, 12), height_ratios=[0.54, 0.46])

    ax1.text(-0.17, 1, "A)", transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top', ha='left')
    sns.heatmap(vand_factors["time_since_delivery"].T, cmap='Blues', ax=ax1, vmax=3,
                cbar_kws={'label': 'temporal latent factor weights', 'location': 'top'})
    ax1.set_ylabel("Vanderbilt latent factors")
    ax1.set_xlabel("years after delivery")
    ax1.tick_params(axis='y', labelrotation=0)

    ax2.text(-0.17, 1, "B)", transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top', ha='left')
    print(vand_factors["individ"].T.head())
    sns.heatmap(vand_factors["individ"].T, cmap='Greens', ax=ax2, vmax=0.055,
                cbar_kws={'label': "individuals' latent factor weights", 'location': 'top'})
    ax2.set_ylabel("Vanderbilt latent factors")
    ax2.set_xlabel("individuals")
    ax2.tick_params(axis='y', labelrotation=0)

    ax_phe_vand.text(-0.17, 1, "C)", transform=ax_phe_vand.transAxes, fontsize=16, fontweight='bold', va='top', ha='left')
    df = vand_factors["phecode"].set_index('phecode')
    phecode_ticks = df.reset_index().phe_category.drop_duplicates().index
    phe_category_ticks = [label[:6] for label in df.phe_category.drop_duplicates()]
    sns.heatmap(df.drop(columns='phe_category').T, cmap='Oranges', ax=ax_phe_vand,
                #xticklabels=(),
                cbar_kws={'label': "phecode latent factor weights", 'location': 'top'})
    ax_phe_vand.set_xticks(ticks=phecode_ticks, labels=phe_category_ticks)
    ax_phe_vand.set_ylabel("Vanderbilt latent factors")
    ax_phe_vand.set_xlabel("phecodes")
    ax_phe_vand.tick_params(axis='y', labelrotation=0)

    ax3.text(-0.17, 1, "D)", transform=ax3.transAxes, fontsize=16, fontweight='bold', va='top', ha='left')
    sns.heatmap(ucsf_factors["time_since_delivery"].T, cmap='Blues', cbar=False, ax=ax3, vmax=3)
    ax3.tick_params(axis='x', labelrotation=0)
    ax3.tick_params(axis='y', labelrotation=0)
    ax3.set_ylabel("UCSF latent factors")
    ax3.set_xlabel("years after delivery")

    ucsf_factors["individ"].index = [i for i in range(len(ucsf_factors["individ"]))]
    ax4.text(-0.17, 1, "E)", transform=ax4.transAxes, fontsize=16, fontweight='bold', va='top', ha='left')
    sns.heatmap(ucsf_factors["individ"].T, cmap='Greens', ax=ax4, vmax=0.055, cbar=False)
    ax4.set_ylabel("UCSF latent factors")
    ax4.set_xlabel("individuals")

    ax_phe_ucsf.text(-0.17, 1, "F)", transform=ax_phe_ucsf.transAxes, fontsize=16, fontweight='bold', va='top',
                     ha='left')
    df = ucsf_factors["phecode"].set_index('phecode')
    phecode_ticks = df.reset_index().phe_category.drop_duplicates().dropna().index
    phe_category_ticks = [label[:6] for label in df.phe_category.drop_duplicates().dropna()]
    sns.heatmap(df.drop(columns='phe_category').T, cmap='Oranges', ax=ax_phe_ucsf,
                cbar=False)
    ax_phe_ucsf.set_xticks(ticks=phecode_ticks, labels=phe_category_ticks)
    ax_phe_ucsf.set_ylabel("UCSF latent factors")
    ax_phe_ucsf.set_xlabel("phecodes")
    ax_phe_ucsf.tick_params(axis='y', labelrotation=0)


def convert_pval_to_bh(pvals: pd.DataFrame) -> pd.DataFrame:
    pvals_1d = pvals.stack(dropna=False)
    pvals_1d_index = pvals_1d.index
    pvals_1d_fdr_np = stats.false_discovery_control(pvals_1d)
    pvals_1d_fdr_df = pd.DataFrame(pvals_1d_fdr_np, index=pvals_1d_index)
    pvals_2d_fdr_df = pvals_1d_fdr_df.unstack()
    return pvals_2d_fdr_df


def convert_pval_2d_to_stars_2d(pvals: pd.DataFrame) -> pd.DataFrame:
    #analysis.round_sig_figs_pandas(less_than_05)
    bool_df = pvals < 0.05
    stars = bool_df.applymap(lambda x: "*" if x else "")
    return stars


def convert_pval_2d_to_stars_2d_x(pvals: pd.DataFrame) -> pd.DataFrame:
    #analysis.round_sig_figs_pandas(less_than_05)
    stars = None
    for index, threshold in enumerate(0.05):#, 0.001, 0.001):
        bool_df = pvals < threshold
        if index == 0:
            stars = bool_df.applymap(lambda x: "*" if x else "")
        else:
            stars = bool_df.applymap(lambda x: "*"*index if x else stars)
    return stars


def plot_spearman(vand_ucsf_df: pd.DataFrame, norm=None, top_phecodes=None, num_first_facs=10, ax=None):
    first_factors_col_names = ([f"{i}_Vand" for i in range(1, num_first_facs + 1)] +
                               [f"{i}_UCSF" for i in range(1, num_first_facs + 1)])
    factors = vand_ucsf_df.loc[:, first_factors_col_names]
    # ax.set_xticklabels(factors.columns)

    if top_phecodes:
        spearman_2d, pvals = calculate_spearman(vand_ucsf_df, top_phecodes=top_phecodes,
                                                plot_first_factors=num_first_facs)
    else:
        spearman_2d = pd.DataFrame(stats.spearmanr(factors).statistic[num_first_facs:, :num_first_facs],
                                   index=[f"{i + 1}_UCSF" for i in range(num_first_facs)],
                                   columns=[f"{i + 1}_Vand" for i in range(num_first_facs)])
        pvals = pd.DataFrame(stats.spearmanr(factors).pvalue[num_first_facs:, :num_first_facs],
                             index=[f"{i + 1}_UCSF" for i in range(num_first_facs)], columns=[f"{i + 1}_Vand" for i in range(num_first_facs)])  #
    corrected_pvals = convert_pval_to_bh(pvals)
    pval_stars_2d = convert_pval_2d_to_stars_2d(corrected_pvals)


    if norm:
        norm = TwoSlopeNorm(vmin=-norm, vcenter=0, vmax=norm)
    else:
        norm = TwoSlopeNorm(vmin=-spearman_2d.abs().max(axis=None), vcenter=0, vmax=spearman_2d.abs().max(axis=None))
    if not ax:
        fig, ax = plt.subplots()
        if top_phecodes:
            fig.suptitle(f"{top_phecodes} highest weighted phecodes each UCSF factor, * pvalBH<0.05")
        else:
            fig.suptitle(f"Correlation of {len(factors)}{rounded} phecode weights, * pvalBH<0.05")
    sns.heatmap(spearman_2d, cmap='bwr', norm=norm, annot=pval_stars_2d, fmt='',
                cbar_kws={'label': 'spearman correlation'}, ax=ax)

    ax.set_xlabel(f'first {num_first_facs} of 33 factors phecode weights')
    ax.set_ylabel(f'first {num_first_facs} of 26 factors phecode weights')
    return spearman_2d, corrected_pvals, find_highest_spearman_pairs(spearman_2d, vand_ucsf_df)


def calculate_spearman(vand_ucsf_df: pd.DataFrame, top_phecodes=50, plot_first_factors=10):
    df_list = []
    pval_list = []
    for i in range(plot_first_factors):
        ucsf_50_highest_phecodes_this_factor = vand_ucsf_df.nlargest(top_phecodes, f'V{i + 1}_UCSF')

        cols = list(ucsf_50_highest_phecodes_this_factor)
        # move the column to head of list using index, pop and insert
        cols.insert(0, cols.pop(cols.index(f'V{i + 1}_UCSF')))
        cols = cols[:plot_first_factors + 1]
        ucsf_50_highest_phecodes_this_factor = ucsf_50_highest_phecodes_this_factor.loc[:, cols]
        # plt.figure()
        # sns.heatmap(stats.spearmanr(ucsf_50_highest_phecodes_this_factor).statistic, cmap='Blues', cbar_kws={'label': 'spearman correlation'},)
        spearman_this_ucsf_factor_all_vand = stats.spearmanr(ucsf_50_highest_phecodes_this_factor)

        try:
            p_this_ucsf_factor_all_vand = spearman_this_ucsf_factor_all_vand.pvalue[0, 1:]
            spearman_this_ucsf_factor_all_vand = spearman_this_ucsf_factor_all_vand.statistic[0, 1:]
            l = []
            for col in ucsf_50_highest_phecodes_this_factor.iloc[:, 1:]:
                l.append(len(ucsf_50_highest_phecodes_this_factor[col].unique()) - 1)
            # print(f"successful spearman matrix {i+1}_UCSF", l)
        except TypeError:
            l = []
            nonzero_columns = []
            spearman_this_ucsf_factor_all_vand_list = []
            p_this_ucsf_factor_all_vand_list = []
            for col in ucsf_50_highest_phecodes_this_factor.iloc[:, 1:]:
                if len(ucsf_50_highest_phecodes_this_factor[col].unique()) > 1:
                    nonzero_columns.append(col)
                    spearman = stats.spearmanr(ucsf_50_highest_phecodes_this_factor[[f"V{i + 1}_UCSF", col]])
                    spearman_this_ucsf_factor_all_vand_list.append(spearman.statistic)
                    p_this_ucsf_factor_all_vand_list.append(spearman.pvalue)
                else:
                    spearman_this_ucsf_factor_all_vand_list.append(np.nan)
                    p_this_ucsf_factor_all_vand_list.append(np.nan)
                l.append(len(ucsf_50_highest_phecodes_this_factor[col].unique()) - 1)
            spearman_this_ucsf_factor_all_vand = pd.Series(spearman_this_ucsf_factor_all_vand_list,
                                                           name=f"V{i + 1}_UCSF")
            p_this_ucsf_factor_all_vand = pd.Series(p_this_ucsf_factor_all_vand_list, name=f"V{i + 1}_UCSF")
            if not nonzero_columns:
                spearman_this_ucsf_factor_all_vand = np.empty((plot_first_factors,))
                spearman_this_ucsf_factor_all_vand[:] = np.nan
                p_this_ucsf_factor_all_vand = spearman_this_ucsf_factor_all_vand

            # print(ucsf_50_highest_phecodes_this_factor.head(6))
        df_list.append(pd.Series(spearman_this_ucsf_factor_all_vand, name=f'{i + 1}_UCSF'))
        pval_list.append(pd.Series(p_this_ucsf_factor_all_vand, name=f'{i + 1}_UCSF'))
    spearman_2d = pd.concat(df_list, axis=1).T
    spearman_2d.columns = [f"{i}_Vand" for i in range(1, plot_first_factors + 1)]
    pval_2d = pd.concat(pval_list, axis=1).T.fillna(1)
    pval_2d.columns = [f"{i}_Vand" for i in range(1, plot_first_factors + 1)]
    return spearman_2d, pval_2d


def find_highest_spearman_pairs(spearman_2d: pd.DataFrame, phe_count_weights:pd.DataFrame) -> pd.DataFrame:
    highest_corr_pairs = pd.melt(spearman_2d, ignore_index=False).reset_index()
    highest_corr_pairs.columns = ('UCSF_factor', "Vand_factor", "spearman")
    highest_corr_pairs = highest_corr_pairs.sort_values("spearman", ascending=False, key=abs)
    ucsf_cat, vand_cat = determine_phe_cat(phe_count_weights)
    sp_pairs = pd.merge(highest_corr_pairs, ucsf_cat, how='left', right_index=True, left_on='UCSF_factor')
    sp_pairs = pd.merge(sp_pairs, vand_cat, how='left', right_index=True, left_on='Vand_factor')
    return sp_pairs


def determine_phe_cat(phenotypes_counts_factors: pd.DataFrame, num_facs=20):
    highest_phe_categories = {}
    for school in ["UCSF", "Vand"]:
        df_list = []
        for i in range(num_facs):
            df = phenotypes_counts_factors.nlargest(10, f'{i+1}_{school}').loc[:, [f'{i+1}_{school}','phe_category']]
            largest_pheno = phenotypes_counts_factors.nlargest(2, f'{i+1}_{school}').reset_index(names='phenotype').loc[:, [f'{i+1}_{school}','phenotype']]
            most_common_phe_category_dict = df.phe_category.value_counts().head(1).to_dict()
            most_common_phe_category_count = int(list(most_common_phe_category_dict.values())[0])
            most_common_phe_category = list(most_common_phe_category_dict.keys())[0]
            if most_common_phe_category_count >4:
                str_index = most_common_phe_category.find(" ")
                if str_index != -1:
                    highest_phe_categories[f'{i+1}_{school}'] = most_common_phe_category[:str_index]
                else:
                    highest_phe_categories[f'{i + 1}_{school}'] = most_common_phe_category
            else:
                str_list = []
                for phe_category, count in df.phe_category.value_counts().items():
                    if count > 1:
                        str_list.append(f'{phe_category[:3]}')
                string_joined = ' / '.join(str_list)
                #if string_joined
                highest_phe_categories[f'{i+1}_{school}'] = ' / '.join(str_list)
            df_list.append(df)
        #pd.concat(df_list).to_csv(f"10_highest_phenotypes_per_factor_{school}.csv")
    return pd.Series(highest_phe_categories, name='UCSF_phe_cat').iloc[:num_facs], pd.Series(highest_phe_categories, name='Vand_phe_cat').iloc[num_facs:]


if __name__ == "__main__":
    main()
