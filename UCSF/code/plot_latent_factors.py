#!/usr/bin/python3
"""
Hannah Takasuka, rotation in the Capra Lab
"""
#import sys
#sys.path.append("..")  # Adds higher directory to python modules path.
import analysis_conditions_binary as analysis
import analysis_xgboost as axgb
import file_format
import stratify_analysis

import math
import os
import time
from typing import List, Tuple, Union, Dict

try: from adjustText import adjust_text
except: print("adjusttext not imported")
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import pathlib
import pandas as pd
import seaborn as sns
from scipy import stats

X_LABEL = "Phecode Diagnosis"
NUM_FACS_PLOT = 5

TENSOR_FILENAMES = ["2025-02-28_1_all_preterm", "2025-02-27_1_all_term_preterm", "Vanderbilt_term_preterm",
                    "2025-04-24_1_term", "2025-04-22_1_indicated", "2025-04-22_1_spontaneous", 
                    "2025-02-27_1_tensor_all_term_preterm_within_5yr_term-downsampled_90percent-train_stratified-sample"]
TENSOR_FILENAME = TENSOR_FILENAMES[1]
DIRECTORY = r"O:/projects/ptb_diagnoses_latent-factor-analysis"


def main() -> None:
    """Description"""
    if "Vanderbilt" in TENSOR_FILENAME:
        num_facs_file = 33
    elif "spontaneous" in TENSOR_FILENAME:
        num_facs_file = 3
    else:
        num_facs_file = 26
    factors = obtain_latent_factor_data(TENSOR_FILENAME, num_facs_file)
    plot_factor_weights_heatmaps(num_facs_file)

    #with file_format.HiddenPrints():
    #    plot_first_factors_different_runs()

    plot_manhattan(factors['phecode'], start_factor=7)
    cohort = obtain_cohort_data_and_lf_weights()
    plot_factor_weights_violin(cohort)
    plt.show()


def set_base_directory(directory=None) -> pathlib.Path:
    """returns string or path. can update pathlib path to string type"""
    if directory:
        return pathlib.Path(str(directory))
    if 'O:' in os.getcwd():
        parent_folder = pathlib.Path(os.getcwd()).parent.absolute()
        print(str(parent_folder))
        return parent_folder
    elif 'ubuntu' in os.getcwd():
        dirs = {'s3': pathlib.Path("s3://ic-data-41-4-r-us-west-2.sec.ucsf.edu/home/htakasuka/ptb_diagnoses_latent-factor-analysis/"),
        'parent':  pathlib.Path(os.getcwd()).parent.absolute()
        }
        return pathlib.Path.cwd().parent.absolute()
    else:
        path = DIRECTORY
        print(path)
        return pathlib.Path(path)


def set_directories(directory=None) -> Dict:
    base_dir = set_base_directory(directory)
    directories = {'base': str(base_dir)}
    for folder in ('tensors', 'output', 'code', 'output_logreg', 'data'):
        directories[folder] = str(base_dir / folder)
    return directories


def obtain_latent_factor_data(short_filename=TENSOR_FILENAME, num_factors_file=NUM_FACS_PLOT, phenotype_conversion=True) -> Dict:
    folders = set_directories()
    data = {}
    for axis_label in (('phecode', "phecode"), ("person_id_infs", "individ"), ("binned_years", "time_since_delivery")):
        if "Vanderbilt" in short_filename:
            try:
                axis_values, filename = file_format.find_recent_datetime_file_to_df(
                    f'{axis_label[0]}_axis.pickle',
                    f'{folders["output"]}\\{short_filename}', header=None)
                axis_values = axis_values.round(2)
            except IndexError:
                pass
        else:
            if "within_5yr" in short_filename:
                axis_values = pd.read_csv(
                    f'{folders["tensors"]}/2025-02-27_1_{axis_label[0]}_axis_all_term_preterm'
                    f'_5years_postpreg_within_5yr.csv',
                    index_col=False, header=None).round(2)
            else:
                axis_values = pd.read_csv(
                    f'{folders["tensors"]}/{short_filename[:12]}_{axis_label[0]}_axis{short_filename[12:]}'
                    f'_5years_postpreg_within_5yr.csv',
                    index_col=False, header=None).round(2)

        if "Vanderbilt" in short_filename:
            factors = pd.read_csv(
                f"{folders['output']}\\{short_filename}\\"
                f"rank_{num_factors_file}_{axis_label[1]}_factors_phe_ortho.csv")
            #axis_values_list = [float(i) for i in axis_values_list]
        else:
            if "within_5yr" in short_filename:
                factors = pd.read_csv(
                    f"{folders['output']}/{short_filename}/"
                    f"rank_{num_factors_file}_{axis_label[1]}_factors_phe_ortho.csv")
            else:
                factors = pd.read_csv(
                    f"{folders['output']}/{short_filename[:12]}_tensor{short_filename[12:]}_within_5yr/"
                    f"rank_{num_factors_file}_{axis_label[1]}_factors_phe_ortho.csv")
        try:
            axis_values_list = list(axis_values.iloc[:, 0].values)
            factors.index = axis_values_list
        except ValueError:
            pass
        factors.columns = [int(col[1:]) for col in factors.columns]
        if axis_label[0] == 'phecode':
            factors.index = factors.index.astype(float)
        if axis_label[0] == "phecode" and phenotype_conversion:
            factors = analysis.convert_phecode_to_phenotype(factors)
        data[axis_label[1]] = factors
    return data


def obtain_cohort_data_and_lf_weights(lf_weights_per_individ=None, cohort_demo=None):
    if not lf_weights_per_individ:
        print("2025-02-27_1_all_term_preterm, 26 LFs")
        lf_weights_per_individ = obtain_latent_factor_data("2025-02-27_1_all_term_preterm", 26)['individ']
    if cohort_demo is None:
        cohort_demo, _, _, _ = analysis.obtain_data()
        cohort_demo = stratify_analysis.add_spont_ind_term_column(cohort_demo)
        cohort_demo = analysis.add_maternal_edu_simplified_column(cohort_demo)
    indiv_ids_axis_file = set_directories()[
                              'tensors'] + "/2025-02-27_1_person_id_infs_axis_all_term_preterm_5years_postpreg_within_5yr.csv"
    indiv_ids_axis = pd.read_csv(indiv_ids_axis_file, header=None).squeeze().to_list()
    #cohort_lfs = lf.obtain_latent_factor_data("2025-02-27_1_all_term_preterm", 26)['individ']
    lf_weights_per_individ.index = pd.Index(indiv_ids_axis).astype('int')
    #phecodes = analysis.get_phecode_columns(cohort)
    cohort = axgb.one_hot_demo(cohort_demo)
    cohort = lf_weights_per_individ.merge(cohort, left_index=True, right_on='person_id_inf', )
    return cohort


def obtain_data_all_runs(tensor="2025-02-27_1_tensor_all_term_preterm") -> pd.DataFrame:
    """Aggregate concordia metric files for each run for different numbers of latent factors"""
    folders = set_directories()
    folder_one_tensor = f"{folders['output']}\\{tensor}_within_5yr"
    df_all = pd.read_csv(f"{folder_one_tensor}\\rank_1_corcondia_metrics.csv")
    for i in range(2, 51):
        try:
            df = pd.read_csv(f"{folder_one_tensor}\\rank_{i}_corcondia_metrics.csv")
            df_all = pd.concat([df_all, df])
        except FileNotFoundError:
            epoch = os.path.getmtime(f"{folder_one_tensor}\\rank_{i-1}_corcondia_metrics.csv")
            print(time.strftime('%m-%d %H:%M', time.gmtime(epoch-(60*60*8))), 'last modified file time')
            break
    return df_all[df_all['converge']].round(3)


def plot_factor_weights_violin(cohort, comparison=["term", "indicated"]):
    fig, axs = plt.subplots(3, 3)
    ax_row = 0
    ax_col = 0
    for factor_num in range(1, 10):
        ax = axs[ax_row, ax_col]
        f9_weights_ind_term = cohort[[factor_num, "stratify group"]]
        term_weights_this_factor = f9_weights_ind_term[f9_weights_ind_term["stratify group"] == "term"][factor_num]
        ind_weights_this_factor = f9_weights_ind_term[f9_weights_ind_term["stratify group"] == "indicated"][factor_num]
        term_no_outliers = remove_outliers(term_weights_this_factor)
        indicated_no_outliers = remove_outliers(ind_weights_this_factor)
        ax.violinplot([term_no_outliers, indicated_no_outliers], showextrema=False)
        ax.set_xticks([1, 2], labels=comparison)
        ax.set_ylabel(f"factor {factor_num} weight")
        u, p = stats.mannwhitneyu(term_weights_this_factor, ind_weights_this_factor, alternative='two-sided')
        ax.set_title(f"Mann Whitney U p={analysis.round_sig_figs(p)}")
        if ax_col == 2:
            ax_col = 0
            ax_row += 1
        else:
            ax_col += 1
    fig.suptitle(
        "distribution of factor weights per individual \n factor 9 highest phecode weights are hypertension, diabetes, CKD")


def plot_factor_weights_heatmaps(num_factors_file=26):
    factors = obtain_latent_factor_data(num_factors_file=num_factors_file)

    for axis_label in ("individ", "time_since_delivery"):
        sns.heatmap(factors[axis_label].T, cmap='Blues', cbar_kws={'label': 'latent factor weights'})
        plt.xlabel(axis_label)
        plt.title(TENSOR_FILENAME[13:])
        plt.ylabel('latent factor')
        plt.yticks(rotation=0)
        if axis_label == 'individ':
            plt.tick_params(
                axis='x',  # changes apply to the x-axis
                which='both',  # both major and minor ticks are affected
                bottom=False,  # ticks along the bottom edge are off
                top=False,  # ticks along the top edge are off
                labelbottom=False)
        plt.figure()

    sns.heatmap(factors['phecode'].drop('phecode', axis=1).groupby("phe_category").sum().T, cmap='Blues',
                cbar_kws={'label': 'sum of phecodes latent factor weights per category'})
    plt.title(TENSOR_FILENAME[13:])
    plt.yticks(rotation=0)
    plt.ylabel('latent factors')
    plt.tight_layout()

def plot_first_factors_different_runs(num_first_facs = 10, num_factors_comparisons=None):
    #https://stackoverflow.com/questions/42712304/seaborn-heatmap-subplots-keep-axis-ratio-consistent
    if num_factors_comparisons is None:
        num_factors_comparisons = [(10, 15), (10, 20), (10, 30), (20, 30), (20, 25)]
    f, axs = plt.subplots(2, 3)
    f.suptitle(f"first {num_first_facs} factors: {np.unique(num_factors_comparisons)} factor runs")
    g=[]
    for index, (num_facs_1, num_facs_2) in enumerate(num_factors_comparisons):
        factors_1 = obtain_latent_factor_data(TENSOR_FILENAME, num_factors_file=num_facs_1)['phecode'].iloc[:, :num_first_facs]
        factors_2 = obtain_latent_factor_data(TENSOR_FILENAME, num_factors_file=num_facs_2)['phecode'].iloc[:, :num_first_facs]
        value, counts = np.unique(factors_2.index == factors_1.index, return_counts=True)
        assert value == [True]
        if index<2:
            axis = axs[0,index]
        else:
            axis = axs[1, index-2]
        g.append(sns.heatmap(stats.spearmanr(factors_1, factors_2).statistic[num_first_facs:, :num_first_facs],
                             cmap='Blues', ax=axis, cbar_ax=axs[0,2], cbar_kws={'label': 'spearman correlation'},))
        axis.set_xlabel(f"{num_first_facs}/{num_facs_2} factors")
        axis.set_ylabel(f"{num_first_facs}/{num_facs_1} factors")


def plot_manhattan(df: pd.DataFrame, same_ylim=False, start_factor=0):
    fig = plt.figure(figsize=(14, 8))  # Set the figure size
    fig.suptitle(TENSOR_FILENAME[13:])
    ax_overall = fig.add_subplot(111)

    min_pvalue=100
    sub_axs = []
    for index, lf_label in enumerate(list(df.columns)):
        if index < start_factor:
            continue
        if lf_label == 'phe_category':
            break
        if index == start_factor+NUM_FACS_PLOT:
            break
        print(f'plotting manhattan subplot {index+1} of {NUM_FACS_PLOT+start_factor}')
        position = int(f"{NUM_FACS_PLOT}1{index-start_factor + 1}")
        ax = fig.add_subplot(position, sharex=ax_overall)
        sub_axs.append(ax)
        #min_pvalue = min(min_pvalue, single_plots.get_nth_lowest_pvalue(df[stratify_label], 0))
        ax, x_labels, x_labels_pos = plot_manhattan_one_axis(ax, df[[lf_label, 'phe_category']], labels=False, y=lf_label)
        add_phecode_labels(df, y_col=lf_label)
    ax_overall.set_xticks(x_labels_pos)
    ax_overall.set_xticklabels(x_labels, rotation=90)
    ax_overall.tick_params(labelcolor='k', top=False, bottom=True, left=False, right=False)
    for position in ('left', "top", "right"):
        ax_overall.spines[position].set_color('None')
    #single_plots.remove_axis_lines_ticks(ax_overall, bottom=False)
    #ax_overall.spines['left'].set_visible(False)
    #ax_overall.tick_params(axis='y', colors="None")
    ax_overall.set_yticks([])

    if same_ylim:
        for axis in sub_axs:
            plt.setp(axis, ylim=(1, min_pvalue))
    plt.tight_layout()


def plot_manhattan_x(phenotype_regression: pd.DataFrame, y=analysis.P_VALUES) -> None:
    fig = plt.figure(figsize=(14, 8))  # Set the figure size
    ax = fig.add_subplot(111)
    plot_manhattan_one_axis(ax, phenotype_regression, y=y)
    add_phecode_labels(phenotype_regression, y_col=y)
    plt.title(TENSOR_FILENAME)


def plot_manhattan_one_axis(ax: matplotlib.axes.Axes, df: pd.DataFrame, labels=True, y='V1'):
    df.loc[:, X_LABEL] = range(len(df))
    colors = ['darkred', 'darkgreen', 'darkblue', 'gold']
    x_labels = []
    x_labels_pos = []
    df_grouped = df.groupby(analysis.PHENOTYPE_CATEGORY)

    for num, (name, group) in enumerate(df_grouped):
        splot = sns.scatterplot(data=group, x=X_LABEL, y=y, color=colors[num % len(colors)], ax=ax)

        x_labels.append(name)
        x_labels_pos.append(
            (group[X_LABEL].iloc[-1] - (group[X_LABEL].iloc[-1] - group[X_LABEL].iloc[0]) / 2))
    #ax.invert_yaxis()
    ax.set_ylabel(f"factor {y} weights")
    if labels:
        ax.set_xticks(x_labels_pos)
        ax.set_xticklabels(x_labels, rotation=90)
    else:
        ax.set(xlabel=None)
        for position in ('bottom', 'top', 'right'):
            ax.spines[position].set_color('none')
        ax.tick_params(labelcolor='k', left=True)
        ax.tick_params(axis='x', colors="None")
    return ax, x_labels, x_labels_pos


def remove_axis_lines_ticks(ax: matplotlib.axes.Axes, top=True, bottom=True, left=True, right=True):
    all_positions = ('top', 'bottom', 'left', 'right')
    for index, position_bool in enumerate((top, bottom, left, right)):
        if position_bool:
            ax.spines[all_positions[index]].set_color('none')
    ax.tick_params(labelcolor='None', top=top, bottom=bottom, left=left, right=right)


def add_phecode_labels(phenotype_regression: pd.DataFrame, y_col, y_threshold=None) -> None:
    phenotype_regression[X_LABEL] = range(len(phenotype_regression))
    if not y_threshold:
        y_threshold = get_nth_lowest_pvalue(phenotype_regression, 6, y_col)

    phenotypes = list(phenotype_regression.index)
    texts = []
    for index, (x, y) in enumerate(zip(phenotype_regression[X_LABEL],
                                       phenotype_regression[y_col])):
        if y >= y_threshold:
            label = phenotypes[index]
            label = add_newlines_text(label)
            texts.append(plt.text(x, y, label))
    plot_texts_repel_labels(texts, phenotype_regression[X_LABEL], phenotype_regression[y_col])


def add_newlines_text(text:str, line_len=15) -> str:
    each_line = []
    num_newlines = len(text)//line_len
    for line in range(num_newlines-1):
        spaces_indices = list(find_all_spaces(text))
        close_to_newline = []
        for space_index in spaces_indices:
            if space_index//line_len ==1:
                break
        if space_index >line_len:
            each_line.append(text[:space_index])
            text = text[space_index+1:]
        if line ==1:
            try:
                each_line[-1] = each_line[-1]+"..."
            except IndexError:
                pass
            text =''
            break
    each_line.append(text)
    return "\n".join(each_line)
        

def find_all_spaces(text) -> List:
    '''Yields all the positions of the pattern in the text.'''
    i = text.find(" ")
    while i != -1:
        yield i
        i = text.find(" ", i+1)

def get_nth_lowest_pvalue(df: pd.DataFrame, n: int, y_col) -> float:
    p_values_no_nan_no_zeros = [x for x in df[y_col] if
                                (not math.isnan(x)) and (x != 0)]
    sorted_pvalues = sorted(p_values_no_nan_no_zeros, reverse=True)
    y_threshold = sorted_pvalues[n]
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
    """
    adjust_text(texts, x, y, ax=ax, expand_text=(1.5, 1.5), max_move=(50, 20),
                arrowprops=dict(arrowstyle="-", color='black', lw=0.5,))


def remove_outliers(data):
    if isinstance(data, pd.Series):
        return data[(np.abs(stats.zscore(data)) < 2)]
    elif isinstance(data, pd.DataFrame):
        return data[(np.abs(stats.zscore(data)) < 2).all(axis=1)]
    else:
        raise ValueError("update this function for new datatype")

if __name__ == "__main__":
    main()
