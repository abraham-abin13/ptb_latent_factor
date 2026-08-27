#!/usr/bin/python3
"""
Hannah Takasuka, rotation in the Capra Lab
January 2023
"""

import analysis_conditions_binary as analysis
import file_format
import plot_latent_factors as lf
import stratify_analysis

try: from adjustText import adjust_text
except: pass
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import math
from typing import List, Tuple, Union

# dataframe labels (can be edited)
X_LABEL = "Phecode Diagnosis"
LOG_P_VALUE = '-log10 p-value'
LOG_OR_COEF = 'log10 or'
LOG_LABEL = 'log10'
NORMALIZED_01_OR = "normalized OR"
N_TERM = "n_term"

# CSV value (can't be edited)
PREGNANCY_CATEGORY = ["pregnancy complications"]


def main() -> None:
    """Description"""
    phecode_data = import_and_process_data()
    plot_manhattan(phecode_data)
    # print(get_top_pvalues_table(non_pregnancy_phecode_data))

    plt.show()


def import_and_process_data(file=None, separate_pregnancy=False) -> Tuple:
    """Import a diagnosis phenotype logistic regression analysis file and convert to one dataframe or dataframes split
    by pregnancy and non-pregnancy phenotypes with additional log-scale columns

     :param file: directory and filename; if none, the most recent file will be searched for and used

     :returns: pregnancy phenotypes dataframe, non-pregnancy phenotypes dataframe
     """
    phenotype_regression = import_data(file)
    return process_phenotype_data(phenotype_regression, separate_pregnancy)


def import_data(file=None) -> Tuple:
    """Import a diagnosis phenotype logistic regression analysis file and convert to one dataframe or dataframes split
    by pregnancy and non-pregnancy phenotypes with additional log-scale columns

     :param file: directory and filename; if none, the most recent file will be searched for and used

     :returns: phenotypes dataframe
     """
    if not file:
        directories = lf.set_directories()
        phenotype_regression = file_format.find_recent_datetime_file_to_df(
            analysis.FILENAME, directories["output_logreg"], index_col=0)
    else:
        try:
            phenotype_regression = pd.read_csv(file, index_col=0)
        except FileNotFoundError:
            directories = lf.set_directories()
            phenotype_regression = file_format.find_recent_datetime_file_to_df(
                file, directories["output_logreg"], index_col=0)
    return phenotype_regression


def import_data_jean(file=None) -> Tuple:
    """Import a diagnosis phenotype logistic regression analysis file and convert to one dataframe or dataframes split
    by pregnancy and non-pregnancy phenotypes with additional log-scale columns

     :param file: directory and filename; if none, the most recent file will be searched for and used

     :returns: phenotypes dataframe
     """
    if not file:
        directories = analysis.set_directories(analysis.DIRECTORY)
        phenotype_regression = file_format.find_recent_datetime_file_to_df(
            analysis.FILENAME, directories[analysis.OUTPUT_FOLDER], index_col=8) #TODO update index_col to analysis.PHENOTYPE
    else:
        try:
            phenotype_regression = pd.read_csv(file, index_col=analysis.PHENOTYPE)
        except FileNotFoundError:
            directories = analysis.set_directories(analysis.DIRECTORY)
            phenotype_regression = file_format.find_recent_datetime_file_to_df(
                file, directories[analysis.OUTPUT_FOLDER], index_col=analysis.PHENOTYPE)
    return phenotype_regression


def process_phenotype_data(df: pd.DataFrame, separate_pregnancy=False) -> Union[Tuple, pd.DataFrame]:
    phenotype_regression = df
    try:
        p = phenotype_regression[analysis.P_VALUES]
    except KeyError:
        p = phenotype_regression["pval"]
    phenotype_regression[LOG_P_VALUE] = -np.log10(p.to_numpy())
    for variable in (analysis.OR_COEFF, analysis.OR_CI_LOWER, analysis.OR_CI_UPPER):
        phenotype_regression[f"{LOG_LABEL} {variable}"] = \
            np.log10(phenotype_regression[variable].to_numpy())

    try:
        phenotype_regression = phenotype_regression.sort_values(analysis.PHENOTYPE_CATEGORY)
    except KeyError:
        phenotype_regression = phenotype_regression.sort_values("category")
    if separate_pregnancy:
        data_split_pregnancy = stratify_analysis.stratify_cohort_if_col_value(phenotype_regression,
                                                                              analysis.PHENOTYPE_CATEGORY,
                                                                              PREGNANCY_CATEGORY)
        return data_split_pregnancy.values()
    else:
        return phenotype_regression


def get_top_pvalues_table(phenotype_regression: pd.DataFrame, num_pvalues=10) -> None:
    #display(phenotype_regression)
    #phenotype_regression.style
    df_sorted = phenotype_regression.sort_values(analysis.P_VALUES).head(num_pvalues)
    df = df_sorted[[analysis.OR_COEFF, analysis.P_VALUES, analysis.P_VALUES_FDR]]
    df = analysis.round_sig_figs_pandas(df, 2)
    for column_title in (analysis.N_PRETERM, analysis.N_TOTAL):
        df[column_title] = df_sorted[column_title]

    df = df.assign(N_TERM=df[analysis.N_TOTAL] - df[analysis.N_PRETERM])
    df = df.drop(columns=[analysis.N_TOTAL])
    #df = df.head(num_pvalues)
    '''fig, ax = plt.subplots()
    font = {'size': 30}

    matplotlib.rc('font', **font)
    # hide axes
    fig.patch.set_visible(False)
    ax.axis('off')
    ax.axis('tight')

    ax.table(cellText=df.values, colLabels=df.columns, loc='center')

    fig.tight_layout()'''
    return df


def plot_manhattan(phenotype_regression: pd.DataFrame, y=analysis.P_VALUES) -> None:
    fig = plt.figure(figsize=(14, 8))  # Set the figure size
    ax = fig.add_subplot(111)
    plot_manhattan_one_axis(ax, phenotype_regression, y=y)
    add_phecode_labels(phenotype_regression)


def plot_manhattan_one_axis(ax: matplotlib.axes.Axes, df: pd.DataFrame, labels=True, y=analysis.P_VALUES):
    df[X_LABEL] = range(len(df))
    colors = ['darkred', 'darkgreen', 'darkblue', 'gold']
    x_labels = []
    x_labels_pos = []
    df_grouped = df.groupby(analysis.PHENOTYPE_CATEGORY)

    for num, (name, group) in enumerate(df_grouped):
        splot = sns.scatterplot(data=group, x=X_LABEL, y=y, color=colors[num % len(colors)], ax=ax)
        splot.set(yscale="log")

        x_labels.append(name)
        x_labels_pos.append(
            (group[X_LABEL].iloc[-1] - (group[X_LABEL].iloc[-1] - group[X_LABEL].iloc[0]) / 2))
    ax.invert_yaxis()
    ax.axhline(0.05, color="#7F7F7F", ls=(0, (5, 5)), alpha=0.8, zorder=0)
    if labels:
        ax.set_xticks(x_labels_pos)
        ax.set_xticklabels(x_labels, rotation=90)
        for position in ("top", "right"):
            ax.spines[position].set_color('none')
    else:
        ax.set(xlabel=None)
        for position in ('bottom', 'top', 'right'):
            ax.spines[position].set_color('none')
        #ax.tick_params(labelcolor='k', left=True)
        ax.tick_params(axis='x', colors="None")
    return ax, x_labels, x_labels_pos


def remove_axis_lines_ticks(ax: matplotlib.axes.Axes, top=True, bottom=True, left=True, right=True):
    all_positions = ('top', 'bottom', 'left', 'right')
    for index, position_bool in enumerate((top, bottom, left, right)):
        if position_bool:
            ax.spines[all_positions[index]].set_color('none')
    ax.tick_params(labelcolor='None', top=top, bottom=bottom, left=left, right=right)


def add_phecode_labels(phenotype_regression: pd.DataFrame, y_threshold=None, ax=None, num_labels=7) -> None:
    phenotype_regression[X_LABEL] = range(len(phenotype_regression))
    if not y_threshold:
        y_threshold = get_nth_lowest_pvalue(phenotype_regression, num_labels)

    phenotypes = list(phenotype_regression.index)
    texts = []
    for index, (x, y) in enumerate(zip(phenotype_regression[X_LABEL],
                                       phenotype_regression[analysis.P_VALUES])):
        if 0 < y <= y_threshold:
            label = phenotypes[index]
            if len(label) > 20:
                label = '\n'.join([label[i:i+20] for i in range(0, len(label), 20)])
            if ax:
                texts.append(ax.text(x, y, label))
            else:
                texts.append(plt.text(x, y, label))
    plotted_points = phenotype_regression[[X_LABEL, analysis.P_VALUES]].dropna()
    plot_texts_repel_labels(texts, plotted_points[X_LABEL], plotted_points[analysis.P_VALUES], ax=ax)


def get_nth_lowest_pvalue(df: pd.DataFrame, n: int) -> float:
    p_values_no_nan_no_zeros = [x for x in df.pvalues_fdr_corrected if
                                (not math.isnan(x)) and (x > 0)]
    sorted_pvalues = sorted(p_values_no_nan_no_zeros)
    y_threshold = sorted_pvalues[n-1]
    return y_threshold


def plot_repel_labels(x, y, labels, num_labels=None, ax=None) -> None:
    """Plot text on a matplotlib plot around scatterplot points

    :param x: x positions of all coordinates
    :param y: y positions of all coordinates
    :param labels: labels for all coordinates
    :param num_labels: the first n coordinates will be labeled
    """
    if not num_labels:
        num_labels = len(x)
    texts = []
    for phecode_index, (x_i, y_i) in enumerate(zip(x, y)):
        if phecode_index < num_labels:
            label = labels[phecode_index]
            texts.append(plt.text(x_i, y_i, label))
    plot_texts_repel_labels(texts[:num_labels], x, y, ax=ax)


def plot_texts_repel_labels(texts: List[plt.text], x, y, ax=None) -> None:
    """Plot texts, with repel lines around x and y coordinates so that texts do not overlap

    :param texts: text objects which contain coordinates and labels
    :param x: all x coordinates to avoid overlap with repelled labels
    :param y: all y coordinates to avoid overlap with repelled labels
    :param ax: matplotlib.pyplot axis object
    """
    adjust_text(texts, x, y, ax=ax, arrowprops=dict(arrowstyle="-", color='black', lw=0.5))


if __name__ == "__main__":
    main()
