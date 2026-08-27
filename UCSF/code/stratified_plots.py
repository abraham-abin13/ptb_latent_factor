#!/usr/bin/python3
"""
Hannah Takasuka, PhD student mentored by Tony Capra, PhD
January-November 2023

\brief
    Imports logistic regression results (odds ratios, confidence intervals, p values for diagnosis phenotypes) to plot a
    log odds-odds plot

"""
import math
from typing import List

import analysis_conditions_binary as analysis
import constants
import file_format
import single_plots
import stratify_analysis

import brokenaxes
import forestplot as fp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression

SIGNIFICANCE_P_FDR = 0.05
STRATIFY_COMPARISON = "spont"
ALL_STRATIFY_LABELS = {"spont": ("spontaneous", "indicated"), "32": ("<32", "32-36")}
STRATIFY_LABELS = ALL_STRATIFY_LABELS[STRATIFY_COMPARISON]

SPONT_FILENAME = [r"2025-04-23_1_spontaneous_adjusted_phenotypes_pvalues.csv"][-1]
IND_FILENAME = r"2025-04-23_1_indicated_adjusted_phenotypes_pvalues.csv"

PHECODE_COL = "Unnamed: 0"

#dataframe labels (can be changed)
SIG_CATEGORY = "p_fdr_category"


def main() -> None:
    """Description"""
    matplotlib.rcParams['font.sans-serif'] = "Arial"  # set default font
    matplotlib.use('Qt5Agg')
    combined_dfs = obtain_df(STRATIFY_COMPARISON)
    #df = combined_dfs.loc[constants.IND_SIG_ROBUST]

    #plot_phecodes_odds_ratios(combined_dfs.loc[constants.IND_SIG_ROBUST_NO_OUTLIERS], logscale=True)
    #plot_significant_phecodes_odds_ratios(df, logscale=True, error_bars=True)
    #plot_significant_phecodes_odds_ratios_broken_axis(df)
    #df = filter_for_significant_phenotypes_combined_table(combined_dfs)
    #df = combined_dfs.loc[constants.IND_SIG_ROBUST]
    #plot_forest_plot(df, logscale=True)

    #plot_unfiltered_phecodes_odds_ratios_p_values(combined_dfs)
    plot_manhattan_plots(combined_dfs)
    plt.tight_layout()
    plt.show()


def obtain_df(test=STRATIFY_COMPARISON) -> pd.DataFrame:
    """Creates concatenated dataframe of stratified diagnosis phenotype logistic regression analysis
    values

    :param test: name of the stratify test, either "spont" to indicate the spontaneous vs. indicated test, or "32" to
    indicate the early vs. late preterm test
    :returns: multi-index dataframe of phenotype logistic regression data and stratified label
    """
    if test == list(ALL_STRATIFY_LABELS.keys())[1]:
        file_prefix_1 = f"{stratify_analysis.LESS_THAN_LABEL}{stratify_analysis.EARLY_PRETERM_THRESHOLD_WEEKS}"
        file_prefix_2 = stratify_analysis.THRESHOLD_AND_MORE_LABEL
        phecode_data_1 = single_plots.import_and_process_data(
            f"{file_prefix_1}{stratify_analysis.FILENAME}")
        phecode_data_2 = single_plots.import_and_process_data(
            f"{file_prefix_2}{stratify_analysis.FILENAME}")
    elif test == list(ALL_STRATIFY_LABELS.keys())[0]:
        #phecode_data_1 = single_plots.process_phenotype_data(single_plots.import_data_jean(f"{STRATIFY_LABELS[0]}_adj_odds_ratios.csv"))
        #phecode_data_2 = single_plots.process_phenotype_data(single_plots.import_data_jean(f"{STRATIFY_LABELS[1]}_adj_odds_ratios.csv"))
        '''phecode_data_1 = single_plots.process_phenotype_data(
            single_plots.import_data_jean(r"\\ars-data-01.sde.net.ucsf.edu\MyResearchShared\sirotam1_shared\Birth_IRB1722929\projects\ptb_diagnoses\output\01_revisions\2024-06-04_spontaneous_adj_odds_ratios.csv"))
        phecode_data_2 = single_plots.process_phenotype_data(
            single_plots.import_data_jean(r"\\ars-data-01.sde.net.ucsf.edu\MyResearchShared\sirotam1_shared\Birth_IRB1722929\projects\ptb_diagnoses\output\01_revisions\2024-06-04_indicated_adj_odds_ratios.csv"))
        #Hannah's analysis'''
        print(f"{stratify_analysis.STRATIFY_DATA_VALUES[0]}{stratify_analysis.FILENAME}")
        phecode_data_1 = single_plots.import_and_process_data(
            f"{stratify_analysis.STRATIFY_DATA_VALUES[0]}{stratify_analysis.FILENAME}")
        phecode_data_2 = single_plots.import_and_process_data(
            f"{stratify_analysis.IND}{stratify_analysis.FILENAME}")
    else:
        raise ValueError(f"Test not correctly entered. Update to be {' or '.join(list(ALL_STRATIFY_LABELS.keys()))}, or "
                         f"update this function.")
    stratified_dfs = [phecode_data_1, phecode_data_2]
    return pd.concat(stratified_dfs, axis=1, keys=STRATIFY_LABELS)


def move_stratify_label_to_column(df: pd.DataFrame) -> pd.DataFrame:
    stratify_labels = list(df.columns.levels[0])
    dfs = []
    for stratify_label in stratify_labels:
        try:
            df_stratified_group = df[stratify_label]
            df_stratified_group[stratify_analysis.STRATIFY_GROUP] = stratify_label
            dfs.append(df_stratified_group)
        except KeyError:
            print(f"{stratify_label} does not exist")
    return pd.concat(dfs)


def obtain_filenames(file=None): #TODO
    directories = analysis.set_directories()
    filename = file_format.find_recent_datetime_file(
        file, directories[analysis.BASE_DIRECTORY_KEY])


def filter_for_significant_phenotypes_combined_table(df: pd.DataFrame, sig_categories=None) -> pd.DataFrame:
    stratify_labels = list(df.columns.levels[0])
    df_0 = df.loc[((df[(stratify_labels[0], analysis.P_VALUES_FDR)] < 0.0023) #SIGNIFICANCE_P_FDR) #TODO
                   | (df[(stratify_labels[1], analysis.P_VALUES_FDR)] < 0.0023))]#SIGNIFICANCE_P_FDR))] #TODO
    df_0 = df_0.loc[(df[(stratify_labels[1], analysis.P_VALUES_FDR)] > 0)]

    if sig_categories:
        df_0 = add_p_fdr_significance_category(df_0)
    print(f"{len(df)-len(df_0)} non-significant phecodes dropped.")
    return df_0


def add_p_fdr_significance_category(df: pd.DataFrame):
    stratify_labels = list(df.columns.levels[0])
    sig_labels = []
    for stratify_label in stratify_labels:
        sig_label = f"p_fdr<0.05_{stratify_label}"
        sig_labels.append(sig_label)
        df[sig_label] = df[(stratify_label, analysis.P_VALUES_FDR)] < SIGNIFICANCE_P_FDR
    df[SIG_CATEGORY] = df[sig_labels].idxmax(axis=1)
    df[SIG_CATEGORY] = df[SIG_CATEGORY].map(lambda a: list(a))
    df[SIG_CATEGORY] = df[SIG_CATEGORY].map(lambda a: "".join(a))
    df = df.drop(sig_labels, axis=1)
    return df


def plot_unfiltered_phecodes_odds_ratios_p_values(combined_dfs: pd.DataFrame) -> None:
    stratify_labels = list(combined_dfs.columns.levels[0])
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1)
    fig.suptitle(
        f'{stratify_analysis.CONDITION_LABEL} pre-term pregnancy risk factors identification')

    ax1.scatter(combined_dfs[stratify_labels[0]][single_plots.LOG_P_VALUE],
                combined_dfs[stratify_labels[1]][single_plots.LOG_P_VALUE], alpha=0.1)
    ax1.set_xlabel(f'{stratify_labels[0]} -log10 p value')
    ax1.set_ylabel(f'{stratify_labels[1]} -log10 p value')

    ax2.scatter(combined_dfs[stratify_labels[0]][single_plots.LOG_OR_COEF],
                combined_dfs[stratify_labels[1]][single_plots.LOG_OR_COEF], alpha=0.1)
    ax2.set_xlabel(f'{stratify_labels[0]} log10 odds ratio')
    ax2.set_ylabel(f'{stratify_labels[1]} log10 odds ratio')

    ax3.scatter(combined_dfs[stratify_labels[0]][analysis.OR_COEFF],
                combined_dfs[stratify_labels[1]][analysis.OR_COEFF], alpha=0.1)
    ax3.set_xlabel(f'{stratify_labels[0]} odds ratio')
    ax3.set_ylabel(f'{stratify_labels[1]} odds ratio')


def set_equal_xy_scale(ax: matplotlib.axes.Axes) -> None:
    """Set x and y axes of plot to be the same scale
    :param ax: axis object of the plot
    """
    lims = [np.min([ax.get_xlim(), ax.get_ylim()]),  # min of both axes
            np.max([ax.get_xlim(), ax.get_ylim()])]  # max of both axes
    ax.set_aspect('equal')
    ax.set_xlim(lims)
    ax.set_ylim(lims)


def add_xy_equal_line(ax: matplotlib.axes.Axes, label="$y = x$ reference") -> None:
    """add a y=x reference line to plot
    :param ax: axis object of the plot
    :param label: legend label to add to the plot for the x=y line
    """
    lims = [np.min([ax.get_xlim(), ax.get_ylim()]),  # min of both axes
            np.max([ax.get_xlim(), ax.get_ylim()])]  # max of both axes
    ax.plot(lims, lims, 'k-', alpha=0.25, zorder=0, label=label)

def add_axis_equal_line(ax: matplotlib.axes.Axes, label="$y = 1$ reference") -> None:
    """add an axis reference line to plot
    :param ax: axis object of the plot
    :param label: legend label to add to the plot for the x=y line
    """
    number = file_format.find_first_number_in_string(label)
    if "x" in label and ax.get_xlim()[0] < number < ax.get_xlim()[1]:
        ax.plot([number, number], ax.get_ylim(), 'k-', alpha=0.25, zorder=0, label=label)
    elif "y" in label and ax.get_ylim()[0] < number < ax.get_ylim()[1]:
        ax.plot(ax.get_xlim(), [number, number], 'k-', alpha=0.25, zorder=0, label=label)
    else:
        print("**************neither axis")

def plot_significant_phecodes_odds_ratios(combined_df: pd.DataFrame, error_bars=False, logscale=False):
    stratify_labels = list(combined_df.columns.levels[0])
    significant_phecodes = filter_for_significant_phenotypes_combined_table(combined_df, sig_categories=True)
    fig, ax = plt.subplots()
    x = significant_phecodes[stratify_labels[0]][f"{analysis.OR_COEFF}"]
    y = significant_phecodes[stratify_labels[1]][f"{analysis.OR_COEFF}"]

    splot = sns.scatterplot(x=x, y=y, hue=significant_phecodes[SIG_CATEGORY])
    if logscale:
        splot.set(xscale="log", yscale="log")
    set_equal_xy_scale(ax)
    add_xy_equal_line(ax)

    plt.xlabel(f'{stratify_labels[0]} odds ratio')
    plt.ylabel(f'{stratify_labels[1]} odds ratio')


def plot_phecodes_odds_ratios(phecodes_stratified: pd.DataFrame, logscale=False, num_labels=5) -> None:
    """Plot odds-odds plot of the phenotypes with the 1st stratify category on the x-axis and the 2nd on the y-axis
    :param phecodes_stratified: multi-index dataframe with stratify labels as the first index
    :param logscale: whether to plot in linear or log scale
    :param num_labels: the number of most significant phecodes to label in text
    """
    stratify_labels = list(phecodes_stratified.columns.levels[0])
    fig, ax = plt.subplots()
    try:
        phecodes_stratified = phecodes_stratified.sort_values(by=(stratify_labels[1], analysis.P_VALUES))
    except KeyError:
        phecodes_stratified = phecodes_stratified.sort_values(by=(stratify_labels[1], "pval"))
    x = phecodes_stratified[stratify_labels[0]][f"{analysis.OR_COEFF}"]
    y = phecodes_stratified[stratify_labels[1]][f"{analysis.OR_COEFF}"]

    splot = sns.scatterplot(x=x, y=y)
    if logscale:
        splot.set(xscale="log", yscale="log")
    set_equal_xy_scale(ax)
    add_linear_regression(ax, x, y)
    add_xy_equal_line(ax)
    add_axis_equal_line(ax, "$y = 1$ reference")
    add_axis_equal_line(ax, "$x = 1$ reference")

    single_plots.plot_repel_labels(x, y, phecodes_stratified.index, num_labels)
    plt.xlabel(f'{stratify_labels[0]} odds ratio')
    plt.ylabel(f'{stratify_labels[1]} odds ratio')
    plt.title("Indicated Significant and Robust Phenotypes: Preterm Birth Odds")
    ax.legend()


def add_linear_regression(ax, x, y) -> None:
    """Add linear regression line to plot with legend label of the equation
    :param ax: axis object of plot
    :param x: x coordinates
    :param y: y coordinates"""
    x_numpy = np.array(x).reshape((-1, 1))
    y_numpy = np.array(y)
    x_lim = ax.get_xlim()
    regressor = LinearRegression()
    regressor.fit(x_numpy, y_numpy)
    r_2 = regressor.score(x_numpy, y_numpy)
    y_pred = regressor.predict(np.array([x_lim]).reshape((-1, 1)))
    slope = regressor.coef_
    intercept = regressor.intercept_
    ax.plot(x_lim, y_pred, 'tab:blue', alpha=0.5,
             label='$y={:.1f}x+{:.1f}$'.format(float(slope), float(intercept)) + ', $R^2 = {:.2f}$'.format(r_2))


def plot_significant_phecodes_odds_ratios_broken_axis_x(combined_df: pd.DataFrame, logscale=False):
    stratify_labels = list(combined_df.columns.levels[0])
    significant_phecodes = combined_df
    #significant_phecodes = filter_for_significant_phenotypes_combined_table(combined_df, sig_categories=True)

    # fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
    fig = plt.figure()
    ax = fig.add_subplot(111)  # The big subplot
    ax1 = fig.add_subplot(121, sharey=ax)
    ax2 = fig.add_subplot(122, sharey=ax)

    plt.subplots_adjust(wspace=0.15) # Make the spacing between the two axes a bit smaller

    # Turn off axis lines and ticks of the big subplot
    single_plots.remove_axis_lines_ticks(ax)

    x = significant_phecodes[stratify_labels[0]][f"{analysis.OR_COEFF}"]
    y = significant_phecodes[stratify_labels[1]][f"{analysis.OR_COEFF}"]

    for axis in (ax1, ax2):
        splot = sns.scatterplot(x=x, y=y, ax=axis)#, hue=significant_phecodes[SIG_CATEGORY])
        add_xy_equal_line(axis)
        axis.set_xlabel("")
        if logscale:
            splot.set(xscale="log", yscale="log")

    # zoom-in / limit the view to different portions of the data
    ax1.set_xlim(1E-10, 5E-7)  # outliers only
    ax2.set_xlim(5E-1, 1E2)  # most of the data
    ax1.set_ylim(5E-1, 2E2)

    # hide the spines between ax and ax2
    ax1.spines['right'].set_visible(False)
    ax2.spines['left'].set_visible(False)
    ax1.yaxis.tick_left()
    # ax1.tick_params(labelright='off')
    ax2.yaxis.tick_right()

    add_broken_axis_mark(ax1, ax2)

    ax2.set_ylabel("")
    ax1.set_ylabel(f'{stratify_labels[1]} odds ratio')
    ax.set_xlabel(f'{stratify_labels[0]} odds ratio')
    ax.set_title("Indicated and Spontaneous Significant Phenotypes: Odds Ratios")
    ax2.get_legend().remove()

def plot_significant_phecodes_odds_ratios_broken_axis(combined_df: pd.DataFrame, num_labels=5):
    stratify_labels = list(combined_df.columns.levels[0])
    combined_df = combined_df.sort_values(by=(stratify_labels[1], "pval"))
    #significant_phecodes = filter_for_significant_phenotypes_combined_table(combined_df, sig_categories=True)

    # fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
    fig = plt.figure()
    bax = brokenaxes.brokenaxes(
        xlims=((5E-6, 2E-5), (5E-1, 20)),
        #ylims=((5E-1, 12),),
        hspace=.15,
        xscale='log',
        yscale='log',
    )

    x = combined_df[stratify_labels[0]][f"{analysis.OR_COEFF}"]
    y = combined_df[stratify_labels[1]][f"{analysis.OR_COEFF}"]

    x_no_outliers = combined_df.loc[constants.IND_SIG_ROBUST_NO_OUTLIERS][stratify_labels[0]][f"{analysis.OR_COEFF}"]
    y_no_outliers = combined_df.loc[constants.IND_SIG_ROBUST_NO_OUTLIERS][stratify_labels[1]][f"{analysis.OR_COEFF}"]

    bax.loglog(x, y, ".", alpha=0.25)
    add_linear_regression(bax.axs[1], x_no_outliers, y_no_outliers)
    add_xy_equal_line(bax.axs[1])
    bax.axs[0].set_ylim(bax.axs[1].get_ylim())
    for axis in bax.axs:
        add_axis_equal_line(axis, "$y = 1$ reference")
        add_axis_equal_line(axis, "$x = 1$ reference")
    print(bax.axs, "type bax[1")
    print(bax.axs[1].get_xlim(), bax.axs[1].get_ylim())
    print(x.head())
    print(np.log(x)[:5])

    x_range = bax.axs[1].get_xlim()[1] - bax.axs[1].get_xlim()[0]
    width_ratios = [np.log(i[1]) - np.log(i[0]) for i in ((5E-6, 2E-5), (5E-1, 20))]
    print(width_ratios)
    y_range = bax.axs[1].get_ylim()[1] - bax.axs[1].get_ylim()[0]
    y_range = np.log(bax.axs[1].get_ylim()[1]) - np.log(bax.axs[1].get_ylim()[0])
    for index, phenotype in combined_df.head(2).iterrows():
        bax.text(phenotype[stratify_labels[0]][f"{analysis.OR_COEFF}"],
                 phenotype[stratify_labels[1]][f"{analysis.OR_COEFF}"]+0.02,
                 index)

    #single_plots.plot_repel_labels(x/width_ratios[1], np.log(y)/y_range, combined_df.index, ax=bax.axs[1], num_labels=num_labels)
    bax.set_ylabel(f'{stratify_labels[1]} odds ratio')
    bax.set_xlabel(f'{stratify_labels[0]} odds ratio',labelpad=30)


    bax.axs[1].legend(loc='lower right')
    bax.axs[0].set_ylim(bax.axs[1].get_ylim())

    bax.set_title("Indicated Robust and Significant Phenotypes: Preterm Birth Odds")


def add_broken_axis_mark(ax1: matplotlib.axes.Axes, ax2: matplotlib.axes.Axes):
    """Now, let's turn towards the cut-out slanted lines.
    We create line objects in axes coordinates, in which (0,0), (0,1),
    (1,0), and (1,1) are the four corners of the axes.
    The slanted lines themselves are markers at those locations, such that the
    lines keep their angle and position, independent of the axes size or scale
    Finally, we need to disable clipping."""
    d = .015  # proportion of vertical to horizontal extent of the slanted line
    kwargs = dict(transform=ax1.transAxes, color='k', clip_on=False, linestyle=None, mew=1)
    ax1.plot((1 - d, 1 + d), (-d, +d), **kwargs)
    ax1.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)

    kwargs.update(transform=ax2.transAxes)  # switch to the bottom axes
    ax2.plot((-d, +d), (1 - d, 1 + d), **kwargs)
    ax2.plot((-d, +d), (-d, +d), **kwargs)


def plot_manhattan_plots(df: pd.DataFrame, same_ylim=False):
    fig = plt.figure(figsize=(14, 8))  # Set the figure size
    axs = fig.subplots(2, 2, width_ratios=[0.8, 0.2])

    min_pvalue = 100
    sub_axs = []

    for index, stratify_label in enumerate(list(df.columns.levels[0])):
        df_stratified = df[stratify_label]
        axs[index, 0], x_labels, x_labels_pos = (
            single_plots.plot_manhattan_one_axis(axs[index, 0], df_stratified[df_stratified.phe_category != 'pregnancy complications'], labels=index))
        single_plots.add_phecode_labels(df_stratified[df_stratified.phe_category != 'pregnancy complications'],
                                        num_labels=5, ax=axs[index, 0],)
        axs[index, 1], x_labels, x_labels_pos = (
            single_plots.plot_manhattan_one_axis(axs[index, 1], df_stratified[df_stratified.phe_category == 'pregnancy complications'], labels=index))

        single_plots.add_phecode_labels(df_stratified[df_stratified.phe_category == 'pregnancy complications'], ax=axs[index, 1], num_labels=3)
        axs[index, 0].set_title(f"{stratify_label}")
        axs[index, 1].tick_params("x", rotation=0)
        axs[index, 1].set(xlabel=None)

        sub_axs.append(axs[index, 0])
        min_pvalue = min(min_pvalue, single_plots.get_nth_lowest_pvalue(df[stratify_label], 0))
        if index == len(list(df.columns.levels[0]))-1:
            break
    if same_ylim:
        for axis in sub_axs:
            plt.setp(axis, ylim=(1, min_pvalue))


def plot_forest_plot(df, logscale=False):
    df = move_stratify_label_to_column(df)
    df = df.reset_index()  # move phecode index to a column
    df = df.sort_values(by=[analysis.P_VALUES])
    for variable in (analysis.OR_COEFF, analysis.OR_CI_LOWER, analysis.OR_CI_UPPER):
        df.loc[df[variable] < 1E-3, variable] = 1E-3
        df.loc[df[variable] > 1E3, variable] = 1E3
    ax =fp.forestplot(df,  # the dataframe with results data
                  estimate=analysis.OR_COEFF,  # col containing estimated effect size
                  ll=analysis.OR_CI_LOWER, hl=analysis.OR_CI_UPPER,
                  # columns containing conf. int. lower and higher limits
                  varlabel=stratify_analysis.STRATIFY_GROUP,  # column containing variable label
                  capitalize="capitalize",  # Capitalize labels
                  groupvar="phenotype",  # Add variable groupings
                  # group ordering
                  group_order=file_format.keep_first_element_list(list(df["phenotype"])),
                  logscale=logscale,
                  sort=True,
                  # sort in ascending order (sorts within group if group is specified)
                  pval=analysis.P_VALUES,  # Column of p-value to be reported on right
                  color_alt_rows=True,  # Gray alternate rows
                  xlabel="odds ratios",
                  ylabel="Est.(95% Conf. Int.)",  # ylabel to print
                  figsize = (5, 20),
                  #table=True,
                  **{"ylabel1_size": 14, # control size of printed ylabel
                     }
                  )
    ax.axvline(x=1, color='tab:gray')


def get_n0_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(n_term=df[(STRATIFY_LABELS[0], analysis.N_TOTAL)] - df[(STRATIFY_LABELS[0], analysis.N_PRETERM)])
    df_0 = df.loc[((df[(STRATIFY_LABELS[0], analysis.N_PRETERM)] == 0)
                   | (df[(STRATIFY_LABELS[1], analysis.N_PRETERM)] == 0)
                   | (df[single_plots.N_TERM] == 0))]
    return df_0
    print(df_0.head())
    df_n = df[single_plots.N_TERM]
    print("df_n", df_n)
    for stratify_label in STRATIFY_LABELS:
        df_n[f"n_{stratify_label}"] = df_0[(stratify_label, analysis.N_PRETERM)]
        print(stratify_label, "************************")
        print(df_n)
    return df_n


def get_top_pvalues_multiple_groups(phecodes_pvalues_groups) -> pd.DataFrame:
    top10_pvalues_net_table = None
    for df_label, df in phecodes_pvalues_groups.items():
        if isinstance(top10_pvalues_net_table, pd.DataFrame):
            for label in [analysis.OR_COEFF, analysis.P_VALUES, analysis.P_VALUES_FDR, analysis.N_PRETERM]:
                if label is not analysis.N_PRETERM:
                    top10_pvalues_net_table[f"{label}_{df_label[:3]}"] = \
                        analysis.round_sig_figs_pandas(df[label][
                        top10_pvalue_phecodes], 2)
                else:
                    top10_pvalues_net_table[f"{label}_{df_label[:3]}"] = df[label][
                        top10_pvalue_phecodes]
        else:
            top10_pvalues_net_table = single_plots.get_top_pvalues_table(df)
            top10_pvalue_phecodes = top10_pvalues_net_table.index.values
    return top10_pvalues_net_table


if __name__ == "__main__":
    main()
