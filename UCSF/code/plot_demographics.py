#!/usr/bin/python3
"""
Hannah Takasuka, rotation in the Capra Lab
January 2023
"""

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

MERGED_RACE = "Race Hispanic Latino Merged"
SF_CENSUS_2019_RACE = {"White NH": 39.82, "Black NH": 5.23, "Native American NH": 0.28,
                       "Asian NH": 34.57, "Pacific Islander NH": 0.40, "Other NH": 0.41,
                       "Two or more races NH": 4.06, "Hispanic/Latino": 15.24}


def main() -> None:
    """Description"""
    directories = analysis.set_directories()
    matplotlib.rcParams['font.sans-serif'] = "Arial"  # set default font
    
    #I am not sure why this line is running when I import this py modeule to another module
    cohort = Cohort(base_directory=analysis.DIRECTORY,
                    births_file=f'{directories["data"]}\\2023-07-18_births.csv',
                    cond_file=f"{directories['data']}\\2023-07-18_conditions_binary.csv")
    
    # cohort.plot_pie_chart(analysis.RACE)
    # cohort.plot_pie_chart(analysis.PRETERM)
    # plt.figure()
    # cohort.plot_histogram(analysis.GEST_WEEKS)
    # plt.figure()
    # cohort.plot_histogram(analysis.AGE)
    # cohort.plot_early_late_preterm_histograms()
    # cohort.plot_spont_ind_preterm_histograms()
    print(list(cohort.cohort.columns)[-20:])
    print(list(cohort.cohort.columns)[:20])
    #plot_percentage_conditions(cohort.cohort, cohort.filename)
    #cohort.plot_spont_ind_box_whisker_violin(analysis.AGE, title="Maternal Age", ylabel="maternal age (years)")
    # cohort.plot_early_late_box_whisker_violin(analysis.AGE, violin=True)
    #plot_diagnosis_frequency_histogram(cohort.cohort)
    #cohort.plot_spont_ind_box_whisker_violin(PHECODES_PER_PATIENT, outliers=False,
    #                                         title="Count of Phenotypes per Patient",
    #                                         ylabel="phenotypes per patient (n)")
    table = cohort.make_table_spont_ind()
    print(table.tabulate(tablefmt="fancy_grid"))
    filename_date_version = file_format.format_filename_with_date("demographics_table.csv", DEBUG)
    table.to_csv(filename_date_version)

    plt.show()


class Cohort:

    def __init__(self, base_directory=analysis.DIRECTORY, cond_file=None, births_file=None):
        self.cohort, _, self.phecodes_key, self.filename = analysis.obtain_data(DEBUG, #base_directory=base_directory,
                                                                                cond_file=cond_file, births_file=births_file,
                                                                                join='outer')

        print(self.cohort.shape, "***cohort shape")
        print(self.cohort.columns)
        self.add_phecodes_per_patient_column()
        self.preterm_cohort = self.cohort[self.cohort[analysis.PRETERM] == True]

        try:
            self.spont_ind_stratified = stratify_analysis.stratify_spont_ind_preterm(self.cohort)
        except ValueError: print('skipped spont ind stratified dict format')
        self.cohort = stratify_analysis.add_spont_ind_term_column(self.cohort)
        self.cohort = analysis.add_maternal_edu_simplified_column(self.cohort)
        self.cohort = analysis_xgboost.one_hot_demo(self.cohort)
        self.term = self.cohort[self.cohort[analysis.PRETERM] == False]

    def plot_pie_chart(self, column_title: str) -> None:
        dist = analysis.obtain_distribution(column_title, self.cohort)
        fig1, ax1 = plt.subplots()
        ax1.pie(dist.values(), labels=dist.keys(), autopct=make_autopct(dist.values()),
                startangle=90)
        ax1.axis('equal')

    def plot_histogram(self, column_title: str) -> None:
        n, bins, patches = plt.hist(list(self.cohort[column_title]))
        plt.title(column_title)
        plt.xlabel(column_title)
        plt.ylabel("count")

    def plot_early_late_preterm_histograms(self) -> None:
        fig, (ax1, ax2) = plt.subplots(2, 1)
        fig.suptitle(
            f'{stratify_analysis.CONDITION_LABEL} pre-term pregnancy risk factors identification')

        ax1.hist(list(self.preterm_stratified["<32 weeks"][analysis.AGE]))
        ax1.set_xlabel(f"{analysis.AGE}, <32 weeks")

        ax2.hist(list(self.preterm_stratified["32-36 weeks"][analysis.AGE]))
        ax2.set_xlabel(f"{analysis.AGE}, 32-36 weeks")

    def plot_spont_ind_preterm_histograms(self) -> None:
        cohort_ages = list(self.cohort[analysis.AGE])
        cohort_ages_no_nan = [item for item in cohort_ages if str(item) != 'nan']
        bins = np.histogram(cohort_ages_no_nan, bins=20)[1]
        fig, axs = plt.subplots(3, 1)
        fig.suptitle(
            f'{stratify_analysis.STRATIFY_DATA_VALUES[0]} pre-term pregnancy risk factors identification')

        group_counts = {}
        for index, ax in enumerate(axs):
            if index < 2:
                key = list(self.spont_ind_stratified.keys())[index]
                data = list(self.spont_ind_stratified[key][analysis.AGE])

            else:
                key = "term"
                data = list(self.term[analysis.AGE])
            counts = ax.hist(data, bins)
            group_counts[key] = list(counts[0])
            ax.set_xlabel(f"{analysis.AGE}, {key}")

        plt.figure()
        term_density = [x / len(self.term) for x in list(self.term[analysis.AGE])]
        fig, axs = plt.subplots(2, 1)
        for index, ax in enumerate(axs):
            key = list(self.spont_ind_stratified.keys())[index]
            preterm_stratify_group_density = [float(x) / len(self.term) for x in group_counts[key]]
            preterm_stratify_group_density = [i if i != 0 else 1E-6 for i in preterm_stratify_group_density]
            preterm_over_term_density = [i / j for i, j in zip(term_density, preterm_stratify_group_density)]
            # preterm_over_term_density = [i if i > 1 else -1/i for i in preterm_over_term_density]
            # ax.stairs(preterm_over_term_density, bins)
            middle_of_bin = []
            bins_list = list(bins)
            for i, bin_edge in enumerate(bins_list):
                if i < len(bins_list) - 1:
                    middle_of_bin.append((bin_edge + bins_list[i + 1]) / 2)
            graph = sns.histplot(x=middle_of_bin, bins=bins, weights=preterm_over_term_density, ax=ax,
                                 log_scale=(False, True), element="step", fill=False)
            graph.axhline(1, alpha=0.5)
            ax.set_xlabel(f"{analysis.AGE}, {key} vs. term")
            ax.set_ylabel(f"({key} density this age)/(term density this age)")

    def plot_spont_ind_box_whisker_violin(self, variable: str, ax=None, outliers=True, title=None, ylabel=None) -> None:
        try:
            data = {"indicated": list(self.spont_ind_stratified["indicated"][variable]),
                    "spontaneous": list(self.spont_ind_stratified["spontaneous"][variable]),
                    "term": list(self.term[variable])}
        except KeyError:
            data = {"indicated": list(self.spont_ind_stratified["not_spontaneous"][variable]),
                    "spontaneous": list(self.spont_ind_stratified["spontaneous"][variable]),
                    "term": list(self.term[variable])}
        if ax:
            plot_box_whisker_violin_ax(data, ax, variable, title, ylabel, outliers)
        else:
            plot_box_whisker_violin(data, variable, title, ylabel, outliers)

    def plot_early_late_box_whisker_violin(self, variable: str, outliers=True, violin=False) -> None:
        plt.figure()
        plot_box_whisker_violin({"<32 weeks": list(self.preterm_stratified["<32 weeks"][
                                                       variable]),
                                 "32-36 weeks": list(self.preterm_stratified["32-36 weeks"][
                                                         variable]),
                                 "term": list(self.term[variable])}, variable, violin, outliers)

    def add_phecodes_per_patient_column(self) -> None:
        phecode_sum_term = self.cohort[analysis.get_phecode_columns(self.cohort)].sum(axis=1)
        self.cohort[PHECODES_PER_PATIENT] = phecode_sum_term

    def make_table_spont_ind(self):
        """"return tableone"""
        df_combined = stratify_analysis.move_dict_group_key_to_column(
            {**self.spont_ind_stratified, **{"term": self.term}})
        print(analysis.obtain_distribution(stratify_analysis.STRATIFY_GROUP, df_combined))
        df_combined = add_columns_all_preterm_and_overall(df_combined)
        print(analysis.obtain_distribution(stratify_analysis.STRATIFY_GROUP, df_combined))

        df_combined_edu = analysis.add_maternal_edu_simplified_column(df_combined)
        median_min_max = [analysis.AGE, PHECODES_PER_PATIENT]
        mean_sd_titles = []
        for column_title in median_min_max:
            mean_sd_title = f"{column_title}_sd"
            df_combined_edu[mean_sd_title] = df_combined_edu[column_title]
            mean_sd_titles.append(mean_sd_title)
        table = TableOne(df_combined_edu, categorical=[analysis.RACE, analysis.INS_PRIVATE, analysis.EDU_SIMP],
                         columns=[analysis.RACE, analysis.AGE, analysis.INS_PRIVATE, analysis.EDU_SIMP,
                                  PHECODES_PER_PATIENT] + mean_sd_titles,
                         groupby=[stratify_analysis.STRATIFY_GROUP], overall=False, nonnormal=median_min_max,
                         min_max=median_min_max)
        return table

def add_columns_all_preterm_and_overall(df_spont_ind: pd.DataFrame) -> pd.DataFrame:
    df = df_spont_ind.copy()
    additional_df_columns = {"all preterm": df_spont_ind[df_spont_ind[analysis.PRETERM] == True],
                             "overall": df_spont_ind}
    for title, sub_df in additional_df_columns.items():
        sub_df[stratify_analysis.STRATIFY_GROUP] = title
        #df = df.append(sub_df, ignore_index=True)
        df = pd.concat([df, sub_df], ignore_index=True)
    return df


def plot_box_whisker_violin(data: Dict, variable="", title=None, ylabel=None, outliers=False, violin=False) -> None:
    plt.figure()
    ax = plt.axes()
    plot_box_whisker_violin_ax(data, ax, variable, title, ylabel, outliers, violin)


def plot_box_whisker_violin_ax(data: Dict, ax: matplotlib.axes.Axes, variable="", title=None, xlabel=None, ylabel=None,
                               outliers=False, violin=False, orientation='vertical') -> None:
    data_no_nan = analysis.remove_na_from_dict(data)

    if not title:
        title = variable
    if not ylabel:
        ylabel = variable
    if violin:
        vp = ax.violinplot(data_no_nan.values(), widths=0.5, 
                           showextrema=outliers, orientation=orientation)
    else:
        try: 
            bp = ax.boxplot(data_no_nan.values(), widths=0.5, patch_artist=True, showfliers=outliers,
                            orientation=orientation)  # sym=outlier_symbol)
        except TypeError:
            bp = ax.boxplot(data_no_nan.values(), widths=0.5, patch_artist=True, showfliers=outliers,
                        )  # sym=outlier_symbol)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    # Label x-axis ticks
    ticklabels = [label.title() for label in list(data_no_nan.keys())]
    ticks = [x + 1 for x in range(len(ticklabels))]
    if orientation == 'vertical': ax.set_xticks(ticks)
    else: ax.set_yticks(ticks)


    if not violin:
        for index, patch in enumerate(bp['boxes']):
            patch.set(facecolor=constants.COLORS[ticklabels[index]])
        for element in ['medians', ]:  # 'whiskers', 'means',  'caps']:
            plt.setp(bp[element], color='black')

    ticklabels = [label.title()[:4]+f" (n={len(data_no_nan[label])})" for label in list(data_no_nan.keys())]
    if orientation == 'vertical': ax.set_xticklabels(ticklabels)
    else: ax.set_yticklabels(ticklabels)

    add_significance_box_whisker(ax, data, orientation=orientation)


def add_significance_box_whisker(ax: matplotlib.axes.Axes, data: Dict, orientation='vertical') -> None:
    if orientation=='vertical':
        bottom, top = ax.get_ylim()
    else:
        bottom, top = ax.get_xlim()
    y_range = top - bottom
    data_no_nan = analysis.remove_na_from_dict(data)
    significant_combinations = calculate_significance(list(data_no_nan.values()))
    for i, significant_combination in enumerate(significant_combinations):
        # Columns corresponding to the datasets of interest
        x1 = significant_combination[0][0]
        x2 = significant_combination[0][1]
        # What level is this bar among the bars above the plot?
        level = len(significant_combinations) - i
        # Plot the bar
        bar_height = (y_range * 0.07 * level) + top
        bar_tips = bar_height - (y_range * 0.02)
        if orientation == 'vertical':
            ax.plot(
                [x1, x1, x2, x2],
                [bar_tips, bar_height, bar_height, bar_tips], lw=1, c='k'
            )
        else:
            print(bar_tips, bar_height, x1, x2)
            ax.plot(
                [bar_tips, bar_height, bar_height, bar_tips],[x1, x1, x2, x2],
                 lw=1, c='k'
            )
        # Significance level
        p = significant_combination[1]
        if p < 0.001:
            sig_symbol = f'***, p={analysis.round_sig_figs(p)}'
            sig_symbol = f'***'
        elif p < 0.01:
            sig_symbol = f'**, p={analysis.round_sig_figs(p)}'
        elif p < 0.05:
            sig_symbol = f'*, p={analysis.round_sig_figs(p)}'
        else:
            sig_symbol = f'ns, p={analysis.round_sig_figs(p)}'
        text_height = bar_height + (y_range * 0.01)
        if orientation == 'vertical':
            ax.text((x1 + x2) * 0.5, text_height, sig_symbol, ha='center', va='bottom', c='k')
        else:
            ax.text(text_height, (x1 + x2) * 0.5, sig_symbol, ha='center', va='bottom', c='k', rotation=90)


def calculate_significance(data: list) -> List:
    # Initialise a list of combinations of groups that are significantly different
    significant_combinations = []
    # Check from the outside pairs of boxes inwards
    ls = list(range(1, len(data) + 1))
    combinations = [(ls[x], ls[x + y]) for y in reversed(ls) for x in range((len(ls) - y))]
    for combination in combinations:
        data1 = data[combination[0] - 1]
        data2 = data[combination[1] - 1]
        # Significance
        U, p = stats.mannwhitneyu(data1, data2, alternative='two-sided')
        # if p < 0.05:
        significant_combinations.append([combination, p])
    return significant_combinations


def plot_diagnosis_frequency_histogram_x(cohort: pd.DataFrame) -> None:
    plt.figure()
    phecode_sum = measure_diagnosis_count(cohort)
    phe_list = list(phecode_sum)
    phe_list.sort()
    n, bins, patches = plt.hist(list(phecode_sum))
    plt.title(f"Diagnosis Frequency Distribution")
    plt.xlabel("# of patients with diagnosis")
    plt.ylabel("# of diagnoses")


def plot_diagnosis_frequency_histogram(cohort: pd.DataFrame, ax=None) -> None:
    if ax:
        ax.set_title("Diagnosis Frequency Distribution")
        ax.set_xlabel("# of patients with diagnosis")
        ax.set_ylabel("# of diagnoses")
    else:
        plt.figure()
        plt.title("Diagnosis Frequency Distribution")
        plt.xlabel("# of patients with diagnosis")
        plt.ylabel("# of diagnoses")

    phecode_sum = measure_diagnosis_count(cohort)
    phe_list = list(phecode_sum)
    phe_list.sort()
    splot = sns.histplot(list(phecode_sum), log_scale=(False, True), binwidth=100, ax=ax)



def measure_diagnosis_count(cohort: pd.DataFrame) -> pd.DataFrame:
    phecode_sum = cohort[analysis.get_phecode_columns(cohort)].sum(axis=0)
    return phecode_sum


def make_autopct(values):
    def my_autopct(pct):
        total = sum(values)
        val = int(round(pct * total / 100.0))
        return '{p:.0f}%  ({v:d})'.format(p=pct, v=val)

    return my_autopct


def plot_conditions_dates_hist(cohort_conditions_dates: pd.DataFrame) -> None:
    raise ValueError("update to plot_conditions_dates.py cd.plot_conditions_dates_hist()")


def plot_percentage_conditions(df, filename: str, vars=["Cervical incompetence",
        "Problems associated with amniotic cavity and membranes",
        "Threatened premature labor",
        "Infertility, female",
        "less_than_12th_grade",
        "Type 2 diabetes"
        ], n_vars=6):
    n_rows = 2
    if n_vars >6: n_rows=3
    n_cols = 3
    fig, axs = plt.subplots(n_rows, n_cols)
    birthtypes = ['indicated', 'spontaneous', 'term']#df["stratify group"].unique()
    for i, var in enumerate(vars):
        col = i % n_cols
        row = i // n_cols
        if i == n_cols * n_rows: break
        ax = axs[row, col]
        data = {}
        for birthtype in birthtypes:
            try:
                float(var)
                col_name = f"P{analysis.convert_phenotype_to_phecode(var)}".replace(".0", "")
            except ValueError:
                col_name = var
            try:
                data[birthtype] = list(df[df["stratify group"] == birthtype][col_name])
            except KeyError:
                data[birthtype] = list(df[df["stratify group"] == birthtype][col_name+".0"])
        y_pos = np.arange(len(birthtypes))
        print(var)
        feature_stats_list = [(birth_type, sum(one_strat_group_values),len(one_strat_group_values)) for birth_type, one_strat_group_values in data.items()]
        feature_stats_df = pd.DataFrame(feature_stats_list, columns=['birthtype', '# of indivs with feature', 'total # of indivs'])
        feature_stats_df.loc[4]= pd.concat([pd.Series(['sum/overall']),feature_stats_df.sum(numeric_only=True)])
        print(feature_stats_df)
        try:
            ax.barh(y_pos, [sum(one_strat_group_values)/len(one_strat_group_values)*100 for one_strat_group_values in data.values()], align='center')
        except ZeroDivisionError:
            print("investigate zero division error")#, data)
            continue
        ticklabels = [label.title()[:4] + f" (n={len(data[label])})" for label in list(data.keys())]
        ax.set_yticks(y_pos, labels=ticklabels)
        ax.invert_yaxis()
        ax.set_xlabel('%')
        ax.set_title(var[:24]+"\n"+var[24:48])
    fig.suptitle(filename[filename.rfind("202"):])
    fig.show()
    plt.show()

if __name__ == "__main__":
    main()
