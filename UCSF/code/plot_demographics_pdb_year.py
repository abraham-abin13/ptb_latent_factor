#!/usr/bin/python3
"""
Hannah Takasuka
January 2025
"""

from datetime import datetime
from typing import Dict, List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
from tableone import TableOne, load_dataset

import analysis_conditions_binary as analysis
import stratify_analysis

DEBUG = False  # only use first 50 entries to make the code run faster
PLOT = True
ADJUSTED_ODDS = False

FILE = ["2025-01-02_births.csv", "2023-03-26_pdk_from_pdb_and_2025-09-25_pdb_extract.csv"][1]

def main() -> None:
    """Description"""
    d = analysis.set_directories()
    cohort = analysis.obtain_birth_data(file=d['data']+'\\'+FILE)
    cohort = stratify_analysis.add_spont_ind_term_column(cohort)
    births_count_year = count_births_per_year(cohort)
    for end_year in (2020, 2021):
        df_twoyears = births_count_year[['2019', str(end_year)]]
        print(df_twoyears)
        df_twoyears = calculate_proportions_ztest_columns(df_twoyears)
        df = calculate_chi_squared(df_twoyears)
        print(df)
        #print(f"spont_ind_term_perinataldatabase_2019-{end_year}_stats.csv")
        #df.to_csv(f"spont_ind_term_perinataldatabase_2019-{end_year}_stats.csv")

    plot_percentage_and_count(births_count_year)


# create_pre_post_2020_column(df: pd.DataFrame) -> pd.DataFrame:
#    cohort['dob_inf_year'] = df["dob_inf"].map(lambda x: datetime.strptime(x, '%Y-%m-%d').year)

def count_births_per_year(perinatal_database_df: pd.DataFrame, save_csv=True) -> pd.DataFrame:
    perinatal_database_df['dob_inf_year'] = perinatal_database_df["dob_inf"].map(lambda x: datetime.strptime(x, '%Y-%m-%d').year)
    table = TableOne(perinatal_database_df[[stratify_analysis.STRATIFY_GROUP, 'dob_inf_year']],
                     categorical=[stratify_analysis.STRATIFY_GROUP], groupby='dob_inf_year')

    births_count_year = table.tableone
    births_count_year.columns = births_count_year.columns.droplevel()
    births_count_year = births_count_year.replace('', 0)
    if save_csv:
        births_count_year.to_csv('spont_ind_term_perinataldatabase_bybirthyear.csv')
    births_count_year.index = births_count_year.index.droplevel()
    births_count_year = remove_df_parentheses(births_count_year)
    births_count_year.rename(index={"": "total births"})
    return births_count_year


def remove_df_parentheses(df: pd.DataFrame) -> pd.DataFrame:
    """Remove all characters after first parentheses"""
    df = df.map(lambda x: float(remove_parenthesis(x)))
    return df


def remove_parenthesis(value: str) -> str:
    value = str(value)
    index = value.find("(")
    if index == -1:
        return value
    else:
        return value[:index]


def calculate_proportions_ztest_columns(df: pd.DataFrame) -> pd.DataFrame:
    all_births_count = [df.iloc[0, 0], df.iloc[0, 1]]
    for index, row in enumerate(df.index):
        birth_subtype_count = [df.iloc[index, 0], df.iloc[index, 1]]
        stat, p = proportions_ztest(birth_subtype_count, all_births_count)
        df.loc[row, 'proportions_ztest_stat'] = stat
        df.loc[row, 'proportions_ztest_p'] = p
    return df


def calculate_chi_squared(df: pd.DataFrame) -> pd.DataFrame:
    print(list(df.iloc[1:, 1]))
    result = stats.chisquare(list(df.iloc[1:, 1]), list(df.iloc[1:, 0]/df.iloc[0, 0]*df.iloc[0, 1]))
    df_no_overall = df#.iloc[1:, :]
    df_no_overall["chi-squared GOF test statistic"] = result.statistic
    df_no_overall["chi-squared p-value"] = result.pvalue
    return df_no_overall


def plot_percentage_and_count(df: pd.DataFrame) -> None:
    df_2010_2021 = df[list(map(str, range(2010, 2025)))]
    fig, axs = plt.subplots(3, 1, sharex=True)
    fig.subplots_adjust(hspace=0.05)  # adjust space between Axes
    fig.suptitle("Births at UCSF")

    for label in ('indicated', 'spontaneous'):
        for ax in (axs[0], axs[1]):
            ax.plot(df_2010_2021.loc[label], label=label)
        axs[2].plot(df_2010_2021.loc[label]/df_2010_2021.iloc[0])
    for ax in (axs[0], axs[1]):
        ax.plot(df_2010_2021.loc["term"], color='m', label="term")
    axs[0].set_ylim(900, 3000)
    axs[1].set_ylim(25, 275)
    format_broken_axes(axs[0], axs[1])
    vals = axs[2].get_yticks()
    axs[2].set_yticklabels(['{:,.0%}'.format(x) for x in vals])
    axs[2].set_xlabel('year')
    fig.text(0.032, 0.66, 'count', va='center', rotation='vertical')
    axs[2].set_ylabel('% of births')
    axs[0].legend()
    plt.show()


def format_broken_axes(ax1, ax2, slanted_line_size=0.5) -> None:
    # hide the spines between ax and ax2
    ax1.spines.bottom.set_visible(False)
    ax2.spines.top.set_visible(False)
    ax1.xaxis.tick_top()
    ax1.tick_params(labeltop=False)  # don't put tick labels at the top
    ax2.xaxis.tick_bottom()

    # Now, let's turn towards the cut-out slanted lines.
    # We create line objects in axes coordinates, in which (0,0), (0,1),
    # (1,0), and (1,1) are the four corners of the Axes.
    # The slanted lines themselves are markers at those locations, such that the
    # lines keep their angle and position, independent of the Axes size or scale
    # Finally, we need to disable clipping.
    kwargs = dict(marker=[(-1, -slanted_line_size), (1, slanted_line_size)], markersize=12,
                  linestyle="none", color='k', mec='k', mew=1, clip_on=False)
    ax1.plot([0, 1], [0, 0], transform=ax1.transAxes, **kwargs)
    ax2.plot([0, 1], [1, 1], transform=ax2.transAxes, **kwargs)


if __name__ == "__main__":
    main()
