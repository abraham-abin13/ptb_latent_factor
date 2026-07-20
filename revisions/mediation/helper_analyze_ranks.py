#!/bin/python
# This script will ...
#
#
#
# Abin Abraham
# created on: 2020-11-02 11:21:35


import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from itertools import combinations
from scipy.spatial import distance
import pickle
# import proplot as plot

import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist
import matplotlib.ticker as mticker
mticker.Locator.MAXTICKS = 30470
from mpl_toolkits.axes_grid1 import make_axes_locatable
DATE = datetime.now().strftime("%Y-%m-%d")

import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection


class latentAnalysis():
    """docstring for latentAnalysis."""

    def __init__(self, input_tensor_file, lf_analysis_dir, phe_file, concord_file,trial_file, fig_output_dir,analysis_label):

        lf_analysis_dir = Path(lf_analysis_dir)
        fig_output_dir = Path(fig_output_dir)
        # phe_file = f"multiway_rank_{this_rank}/rank_{this_rank}_phecode_factors_phe_ortho.csv"
        # concord_file = f"multiway_rank_{this_rank}/rank_{this_rank}_corcondia_metrics.csv"

        self.input_tensor = pickle.load(open(input_tensor_file, "rb"))

        self.lf_analysis_dir = lf_analysis_dir
        self.fig_output_dir = fig_output_dir
        self.phe_factor_file = phe_file
        self.concord_file = concord_file
        self.trial_file = trial_file
        self.analysis_label = analysis_label

        # analysis log...

    def calc_jaccard(self, this_rank, top_pheno_n=50):


        phe_rank_basename = self.phe_factor_file.format(this_rank)
        phe_rank_file = self.lf_analysis_dir.joinpath(phe_rank_basename)
        self.check_filepath(phe_rank_file)

        # calculate pairwise jaccard for each topic
        phe_factors = pd.read_csv(phe_rank_file).values
        top_n_phecodes = (np.argsort(phe_factors, axis=0)[-top_pheno_n:, :]).astype(int)
        all_jcds = pd.DataFrame()
        for ax1, ax2 in combinations(np.arange(phe_factors.shape[1]), 2):

            jcd = distance.jaccard(top_n_phecodes[:, ax1], top_n_phecodes[:, ax2])

            all_jcds = all_jcds.append(
                pd.DataFrame({"topic_a": [ax1], "topic_b": [ax2], "Jaccard": [jcd]})
            )

        return all_jcds

    def calc_umass(self,this_rank, top_pheno_n=50):


        phe_rank_basename = self.phe_factor_file.format(this_rank)
        phe_rank_file = self.lf_analysis_dir.joinpath(phe_rank_basename)
        self.check_filepath(phe_rank_file)

        phe_factors = pd.read_csv(phe_rank_file).values
        input_tensor = self.input_tensor

        # top phecodes to consider to decide num clusters
        top_n_phecodes = (np.argsort(phe_factors, axis=0)[-top_pheno_n:, :]).astype(int)

        # flatten the input matrix axis, and binarize
        phe_by_grid_matrix = (input_tensor.sum(1) > 0).astype(int)

        # number of times two phecode coocur
        umass_df = pd.DataFrame()
        for this_topic in range(phe_factors.shape[1]):
            # print("On topic {}".format(this_topic))

            all_scores = []
            for wi, wj in combinations(top_n_phecodes[:, this_topic], 2):

                D_wi_wj = np.sum(phe_by_grid_matrix[(wi, wj), :].sum(0) == 2)
                D_wi = phe_by_grid_matrix[wj, :].sum(0)

                this_score = np.log((D_wi_wj + 10e-12) / D_wi)
                all_scores.append(this_score)

            umass_score = np.sum(all_scores)
            umass_df = umass_df.append(
                pd.DataFrame(
                    {
                        "topic": [this_topic],
                        "umass_score": [umass_score],
                        "top_n_phecodes": [top_n_phecodes.shape[0]],
                    }
                )
            )

        return umass_df

    def calc_jaccard_and_umass(self, ranks):

        all_jaccard_df = pd.DataFrame()
        all_umass_df = pd.DataFrame()
        all_concord_df = pd.DataFrame()
        for this_rank in ranks:
            print(f"Calculating jaccard and umass for lf ranks: {this_rank}.")


            try:
                jaccard_df = self.calc_jaccard(this_rank)
                umass_df = self.calc_umass(this_rank)

            except FileNotFoundError as e:
                print(e)
                print("Skipping ....")
                continue


            # append
            all_jaccard_df = all_jaccard_df.append(
                pd.DataFrame(
                    {
                        "this_rank": [this_rank],
                        "mean_jaccard": [jaccard_df["Jaccard"].mean()],
                    }
                )
            )
            all_umass_df = all_umass_df.append(
                pd.DataFrame(
                    {
                        "this_rank": [this_rank],
                        "mean_umass": [-1 * umass_df["umass_score"].mean()],
                        "std_umass": [umass_df["umass_score"].std()],
                    }
                )
            )

            # append concrodia
            concor_full_path = self.lf_analysis_dir.joinpath(self.concord_file.format(this_rank))
            concor_df = pd.read_csv(concor_full_path)
            this_concor_df = concor_df.loc[concor_df["ortho"] == "ortho"].copy()
            all_concord_df = all_concord_df.append(this_concor_df)


        combined_df = pd.merge(
            all_jaccard_df, all_umass_df, on=["this_rank"]
        )
        combined_df.reset_index(drop=True, inplace=True)
        combined_df["umass_scaled"] = (
            combined_df["mean_umass"] - combined_df["mean_umass"].min()
        ) / (combined_df["mean_umass"].max() - combined_df["mean_umass"].min())
        combined_df["jaccard_umass"] = (
            combined_df["mean_jaccard"] + combined_df["umass_scaled"]
        )
        combined_df.sort_values("this_rank", inplace=True)

        all_concord_df.rename(
            columns={"ortho": "constraint", "NUM_FACS": "num_factors"}, inplace=True
        )
        all_concord_df.sort_values(["constraint", "num_factors"], inplace=True)

        return combined_df, all_concord_df

    def load_trials(self, ranks):

        trials_ortho_df = pd.DataFrame()
        for this_rank in ranks:

            trialsfile_basename = self.trial_file.format(this_rank)
            trials_file = self.lf_analysis_dir.joinpath(trialsfile_basename)
            self.check_filepath(trials_file)


            trial_df = pd.read_csv(trials_file)
            trial_df['num_facs'] = this_rank
            trials_ortho_df = trials_ortho_df.append(trial_df)
        return trials_ortho_df

    def check_filepath(self, path):
        if not path.exists():
            print(f"path does not exist. {path}")

    def plot_fit(self, all_constraint_df, num_lfs, save_figure=False):
        sns.set(style="ticks",  font_scale=1.0, rc={"figure.figsize": (12, 8)})
        fig,axs = plt.subplots(nrows=3, sharex=False)
        plt_df = all_constraint_df[all_constraint_df['constraint']=='ortho'].reset_index(drop=True)


        axs[0].scatter(plt_df.num_factors, plt_df.SSE,  label='')
        axs[0].plot(plt_df.num_factors, plt_df.SSE, '-o',color='orange', label='phe_ortho')
        axs[0].set_title("SSE")

        axs[1].scatter(plt_df.num_factors, plt_df.Rsq,  label='')
        axs[1].plot(plt_df.num_factors, plt_df.Rsq, '-o',color='orange', label='phe_ortho')
        axs[1].set_title("Rsq")

        axs[2].scatter(plt_df.num_factors, plt_df.GCV,  label='')
        axs[2].plot(plt_df.num_factors, plt_df.GCV, '-o',color='orange', label='phe_ortho')
        axs[2].set_title("GCV")
        axs[2].set_xlabel('Number of Latent Factors')

        for this_ax in axs:
            this_ax.set_xticks(num_lfs)
            this_ax.set_xticklabels([f"{int(x)}" for x in num_lfs])
        plt.suptitle(f"{self.analysis_label} ")


        plt.tight_layout()
        if save_figure:
            save_figname= self.fig_output_dir.joinpath(f'{DATE}_fit_{self.analysis_label}.pdf')
            plt.savefig(save_figname)

        return fig

    def plot_jaccard_and_umass(self, combined_df, num_lfs, save_figure=False):
        plt_df =combined_df.copy()

        this_analysis='ortho_df'

        sns.set(style="ticks",  font_scale=1.2, rc={"figure.figsize": (12, 8)})
        fig, axs = plt.subplots(nrows=3, ncols=1, sharex=False)
        fig.subplots_adjust(hspace=0.5)

        axs[0].scatter(plt_df.this_rank, plt_df.mean_jaccard,  label='')
        axs[1].scatter(plt_df.this_rank, plt_df.umass_scaled,  label='')
        axs[2].scatter(plt_df.this_rank, plt_df.jaccard_umass,  label='')

        axs[0].plot(plt_df.this_rank[~plt_df.mean_jaccard.isna()], plt_df.mean_jaccard[~plt_df.mean_jaccard.isna()], '-o',color='orange', label='Jaccard (mean)')
        axs[1].plot(plt_df.this_rank[~plt_df.mean_jaccard.isna()], plt_df.umass_scaled[~plt_df.mean_jaccard.isna()], '-o',color='blue', label='UMASS (mean)')
        axs[2].plot(plt_df.this_rank[~plt_df.jaccard_umass.isna()], plt_df.jaccard_umass[~plt_df.jaccard_umass.isna()], '-o',color='black', label='Jaccard + UMASS')


        axs[0].set_title('Jaccard (Mean)')
        axs[1].set_title('UMASS (Mean)')
        axs[2].set_title('Jaccard + UMASS')

        for this_ax in axs:
            this_ax.set_xticks(num_lfs)
            this_ax.set_xticklabels([f"{int(x)}" for x in num_lfs])
        plt.suptitle(f"{self.analysis_label} ")

        _ = [axs[x].axvline(plt_df.iloc[plt_df.jaccard_umass.idxmax()]['this_rank'], color='red') for x in range(3)]

        plt.tight_layout()
        if save_figure:
            save_figname= self.fig_output_dir.joinpath(f'{DATE}_jaccard_and_umass_{self.analysis_label}.pdf')
            plt.savefig(save_figname)

        return fig

    def plot_fit_over_trials(self, trials_df, num_lfs, save_figure=False):
        comb_plt_df = trials_df
        num_inits= comb_plt_df.groupby('num_facs').size().unique()[0]


        fig, axs =plt.subplots(nrows=3, figsize=(10,6))
        sns.set(style="ticks",  font_scale=1.0, rc={"figure.figsize": (12, 4)})
        sns.lineplot(x="num_facs", y="Rsq", data=comb_plt_df, ci='sd', err_style='bars', ax=axs[0])
        axs[0].set_title(f'Summary over {num_inits} inititalizations for {self.analysis_label}')
        axs[0].set_xticks(num_lfs)
        _ = axs[0].set_xticklabels([f"{int(x)}" for x in num_lfs])
        axs[0].set_xlabel("")


        sns.lineplot(x="num_facs", y="niter", data=comb_plt_df,  ci='sd', err_style='bars', ax=axs[1])
        axs[1].set_xticks(num_lfs)
        _ = axs[1].set_xticklabels([f"{int(x)}" for x in num_lfs])
        axs[1].set_xlabel("")



        sns.lineplot(x="num_facs", y="SSE", data=comb_plt_df, ci='sd', err_style='bars', ax=axs[2])
        axs[2].set_xticks(num_lfs)
        _ = axs[2].set_xticklabels([f"{int(x)}" for x in num_lfs])

        plt.tight_layout()

        if save_figure:
            save_figname= self.fig_output_dir.joinpath(f'{DATE}_fit_over_trials_{self.analysis_label}.pdf')
            plt.savefig(save_figname)

        return fig


class latentWeights():

    def __init__(self, phecode_axis_file, grid_axis_file, binned_years_axis_file,  lf_analysis_dir, rank, fig_output_dir, analysis_label):


        phecodes_label_file = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mult_gestations/data/phecode_descrip.tsv"
        phe_df = pd.read_csv(phecodes_label_file, sep="\t", dtype="str")
        phe_color_dict = dict(zip(phe_df['group'].unique(), sns.color_palette("colorblind", phe_df['group'].nunique())))
        phe_df['color'] = phe_df['group'].map(phe_color_dict)

        phe_df.sort_values(['group','phenotype'], inplace=True)
        phe_df.reset_index(drop=True, inplace=True)
        n_phecodes= len(phe_df.phenotype)
        pheno_to_xind_dict = dict(zip(phe_df.phenotype, np.arange(0, n_phecodes)))
        phe_df['xind']= phe_df['phenotype'].map(pheno_to_xind_dict)
        self.phe_df = phe_df.copy()

        # -----------
        # load tensor decomposition weights
        # -----------
        phe_fmatrix = os.path.join(
            lf_analysis_dir,
            f"multiway_rank_{rank}",
            f"rank_{rank}_phecode_factors_phe_ortho.csv"
        )
        time_fmatrix = os.path.join(
            lf_analysis_dir,
            f"multiway_rank_{rank}",
            f"rank_{rank}_time_since_delivery_factors_phe_ortho.csv",
        )
        individ_fmatrix = os.path.join(
            lf_analysis_dir,
            f"multiway_rank_{rank}",
            f"rank_{rank}_individ_factors_phe_ortho.csv",
        )



        # -----------
        # load input tensor axis labels
        # -----------
        self.phe_labels = pickle.load(open(phecode_axis_file, "rb"))
        self.grid_labels = pickle.load(open(grid_axis_file, "rb"))
        self.binned_years_labels = pickle.load(open(binned_years_axis_file, "rb"))
        self.rank = rank
        self.fig_output_dir = fig_output_dir
        self.analysis_label = analysis_label

        # phenotype weights
        temp_pheno_lf_df = pd.read_csv(phe_fmatrix)
        temp_pheno_lf_df["phecodes"] = self.phe_labels
        self.pheno_lf_df = temp_pheno_lf_df.copy()

        # time weights
        time_lf_df = pd.read_csv(time_fmatrix)
        time_lf_df["time_from_delivery"] = self.binned_years_labels
        self.time_lf_df = time_lf_df

        # individual weights
        self.individ_lf_df = pd.read_csv(individ_fmatrix)

    def get_top_n_phenotypes(self, n_largest=10):

        lf_col_names = [f'V{x}' for x in np.arange(1,(self.rank+1))]


        long_phe_dfs = []
        for lf in lf_col_names:

            temp_top_pheno_df = (
                self.pheno_lf_df.loc[:, ["phecodes", lf]].nlargest(n_largest, lf).copy()
            )
            temp_top_pheno_df.columns = [f"phecodes_{lf}", f"wt_{lf}"]

            temp_top_pheno_df[f"norm_wt_{lf}"] = (
                temp_top_pheno_df[f"wt_{lf}"] - temp_top_pheno_df[f"wt_{lf}"].min()
            ) / (temp_top_pheno_df[f"wt_{lf}"].max() - temp_top_pheno_df[f"wt_{lf}"].min())

            merged_df = pd.merge(
                temp_top_pheno_df,
                self.phe_df,
                left_on=f"phecodes_{lf}",
                right_on="phenotype",
                how="left",
            )

            merged_df.drop(columns=["phenotype"], inplace=True)

            long_merged_df = merged_df.copy()
            long_merged_df["latent_factors"] = lf
            long_merged_df.columns = [
                "phecodes",
                "wt",
                "norm_wt",
                "description",
                "group",
                "color",
                "xind",
                "latent_factor",
            ]
            long_phe_dfs.append(long_merged_df)

        return pd.concat(long_phe_dfs, ignore_index=True)

    def plot_sigantures(self, save_figure=False):

        # prepare variables
        top_phe_df = self.get_top_n_phenotypes()
        individ_lf_df = self.individ_lf_df
        rank = self.rank
        pheno_lf_df = self.pheno_lf_df
        phe_df = self.phe_df
        time_lf_df = self.time_lf_df
        OUTPUT_DIR = self.fig_output_dir
        lf_colors = sns.color_palette("husl", rank)

        # -----------
        # format data for plotting
        # -----------
        # set up hclust
        Y = pdist(individ_lf_df.values)
        Z = hierarchy.linkage(Y, method='average')



        array = [
            [1,2] ,
            [1,3] ,
            [1,3] ,
            [1,3] ,
            [4,4],
            [4,4],
            [4,4],
            [4,4],
        ]

        # plot
        fig, axs = plot.subplots(array, width=6.5 ,height=7,
                                left='5em', right='5em',  top='1.5em',
                                wspace=(0.5), hspace=(0, 0,0,0.5,0,0,0),
                                sharey=0,sharex=0)

        axs.format(suptitle=f'{self.analysis_label} (Rank={self.rank})')


        # -----------
        # time signatures
        # -----------
        tax = axs[0]
        for ind, lf in enumerate(np.arange(1,rank+1)):
            tax.plot(time_lf_df['time_from_delivery'], time_lf_df[f'V{lf}'], 'o-', markersize=3,  linewidth=0.8, color=lf_colors[ind])



        tax.axvline(0, color='black',linewidth=1)
        tmax = int(np.ceil(time_lf_df.loc[:, [f'V{x}' for x in np.arange(1,rank+1)]].max().max()))
        tax.format(ylim=(0, tmax), ylocator=[0, int(np.ceil(tmax/2)),  tmax], yformatter='{x:d}',
                   ytickminor=False, ylabel='', xlabel='',
                   xtickminor=False,xlim=(-4, 4), xlocator=np.arange(-4,5),
                   xticklen=2, yticklen=2)

        # -----------
        # set up dendrogram
        # -----------
        dax = axs[1]
        sns.despine(ax=dax, top=True, left=True, right=True)
        divider_dax = make_axes_locatable(dax)
        dax_div = divider_dax.append_axes("right", size="5%", pad=0.05)
        dax_div.format(yticks=[], xticks=[], xtickminor=False, ytickminor=False, xlabel="", ylabel="")
        sns.despine(ax=dax_div, top=True, bottom=True, left=True, right=True)
        with plt.rc_context({'lines.linewidth': 0.5}):
            dn1 = hierarchy.dendrogram(Z, ax=dax, orientation='top',no_labels=True )
        dendro_row_order = dn1['leaves']
        # dax.format(ytickminor=False, yticks=[], xlabel="", ylabel="")
        dax.format(yticks=[], xticks=[], xtickminor=False, ytickminor=False, xlabel="", ylabel="")


        # -----------
        # heatmap
        # -----------
        hax = axs[2]
        im = hax.imshow(individ_lf_df.iloc[dendro_row_order,:].T, aspect='auto', interpolation='nearest', cmap="Algae")
        divider = make_axes_locatable(hax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        # cax.format(yticks=[], xticks=[], xtickminor=False, ytickminor=False, xlabel="", ylabel="")
        # sns.despine(ax=cax, top=True, bottom=True, left=True, right=True)
        cbar = plt.colorbar(im, drawedges=False,
                     cax=cax, ax=hax, orientation='vertical', label='Weights')
        cbar.solids.set_edgecolor("face")

        xtickloc = np.hstack((np.arange(0, individ_lf_df.T.shape[1], 1000), np.array([individ_lf_df.T.shape[1]])))
        hax.format(ytickminor=False,  ylabel='Latent Factors', xlabel='', ytickloc='left',
                   xlim=(0,individ_lf_df.T.shape[1]), xlocator=xtickloc,
                    xtickminor=False,  xticklen=2, yticklen=2, ygrid=False, xgrid=False)

        _ = hax.set_yticks(np.arange(0,rank))
        _ = hax.set_yticklabels([f'{x}' for x in np.arange(1,rank+1) ])

        # -----------
        # phecodes plot
        # -----------
        pax = axs[3]

        # set up
        phe_merged_df = pd.merge(pheno_lf_df, phe_df, left_on='phecodes', right_on='phenotype')
        phe_df.sort_values('xind', inplace=True)

        cat_list = []
        cat_midpoint = []
        cat_minor = []
        for cat in phe_df['group'].unique():
            vals = phe_df.loc[phe_df['group']==cat, 'xind'].values
            midpoint = (np.min(vals) + np.max(vals))/2
            cat_list.append(cat)
            cat_midpoint.append(midpoint)
            cat_minor.append(np.min(vals))


        for ind, lf in enumerate(np.arange(1,rank+1)):
            all_bool = phe_merged_df[f'V{lf}'] !=0
            pax.scatter(phe_merged_df.loc[all_bool, 'xind'], phe_merged_df.loc[all_bool, f'V{lf}'],  size=3,alpha=0.3, label='', color='lightgray', zorder=0)

            bool = top_phe_df['latent_factor'] == f'V{lf}'
            top_plot_df = top_phe_df.loc[bool,:]


            y = top_plot_df.loc[:, 'wt']
            x = top_plot_df.loc[:, 'xind']
            pax.scatter(x, y,  size=18, alpha=1, label=f'F{lf}', color=np.tile(lf_colors[ind], (len(x),1)), zorder=2)


        axs[0].set_xlabel('Years since delivery')
        axs[0].set_ylabel('Factor Weights')
        axs[2].set_xlabel('Individuals')

        pax.format(xtickminor=False, ytickminor=False)
        pax.set_xticks(cat_midpoint,)
        pax.set_xticklabels(cat_list, rotation=270, ha='center')
        pax.set_ylabel('Factor Weights')
        pax.set_xlim(0, cat_minor[-1])
        pax.legend(ncol=1,loc='center left', bbox_to_anchor=(1, 0.5), borderpad=0.2, labelspacing=0.5,
              handletextpad=0.01, borderaxespad=0.1, columnspacing=0.1)


        patches_1 = []
        patches_2 = []
        for i in np.arange(0, len(cat_minor)):
            if (i != (len(cat_minor)-1)):
                if (i%2==0):
                    rect = mpatches.Rectangle(xy=(cat_minor[i], 0), width=cat_minor[i+1] - cat_minor[i], height=axs[3].get_ylim()[-1])
                    patches_1.append(rect)
                else:
                    rect = mpatches.Rectangle(xy=(cat_minor[i], 0), width=cat_minor[i+1] - cat_minor[i], height=axs[3].get_ylim()[-1])
                    patches_2.append(rect)
        collection1 = PatchCollection(patches_1, color='lightgray', alpha=0.3, zorder=-1)
        collection2 = PatchCollection(patches_2, color='lightgray', alpha=0.1, zorder=-1)
        pax.add_collection(collection1)
        pax.add_collection(collection2)

        if save_figure:
            print(f"Saved to {OUTPUT_DIR}")
            plt.savefig(os.path.join(OUTPUT_DIR, f'{DATE}_time_individual_phecode_factors_{self.analysis_label}_rank_{rank}.pdf'), transparent=True)
        return fig, axs
    #
    # def old_plot_sigantures(self, save_figure=False):
    #
    #     top_phe_df = self.get_top_n_phenotypes()
    #
    #     individ_lf_df = self.individ_lf_df
    #     rank = self.rank
    #     pheno_lf_df = self.pheno_lf_df
    #     phe_df = self.phe_df
    #     time_lf_df = self.time_lf_df
    #     OUTPUT_DIR = self.fig_output_dir
    #
    #
    #     # -----------
    #     # prep data for plotting
    #     # -----------
    #     # calc clustering
    #     cg = sns.clustermap(individ_lf_df, figsize=(1,1))
    #     row_ind = cg.dendrogram_row.reordered_ind
    #     col_ind = cg.dendrogram_col.reordered_ind
    #     plt.close()
    #
    #     phe_merged_df = pd.merge(pheno_lf_df, phe_df, left_on='phecodes', right_on='phenotype')
    #     lf_colors = sns.color_palette("husl", rank)
    #
    #     # categories
    #     phe_df.sort_values('xind', inplace=True)
    #     cat_list = []
    #     cat_midpoint = []
    #     cat_minor = []
    #     for cat in phe_df['group'].unique():
    #         vals = phe_df.loc[phe_df['group']==cat, 'xind'].values
    #         midpoint = (np.min(vals) + np.max(vals))/2
    #         cat_list.append(cat)
    #         cat_midpoint.append(midpoint)
    #         cat_minor.append(np.min(vals))
    #         # cat_minor.append(np.max(vals))
    #
    #
    #     array = [
    #         [1,2] ,
    #         [3,3],
    #     ]
    #
    #     # -----------
    #     # plot
    #     # -----------
    #     figs, axs = plot.subplots(array, width=6.5 ,height=7, left='3em', right='3em',  top='1.5em', sharey=0,sharex=0)
    #     axs.format(suptitle=f'{self.analysis_label} (Rank={self.rank})')
    #
    #     # -----------
    #     # time signatures
    #     # -----------
    #     for ind, lf in enumerate(np.arange(1,rank)):
    #         axs[0].plot(time_lf_df['time_from_delivery'], time_lf_df[f'V{lf}'], 'o-', markersize=3,  linewidth=0.8, color=lf_colors[ind])
    #
    #     axs[0].axvline(0, color='black',linewidth=1)
    #
    #
    #     tmax = int(np.ceil(time_lf_df.loc[:, [f'V{x}' for x in np.arange(1,rank+1)]].max().max()))
    #     axs[0].format( ylocator=[0, int(np.ceil(tmax/2)),  tmax], yformatter='{x:d}',
    #                    ytickminor=False, ylabel='', xlabel='',
    #                    xtickminor=False,xlim=(-4, 4), xlocator=np.arange(-4,5),
    #                    xticklen=2, yticklen=2)
    #
    #
    #     # -----------
    #     # individual signatures
    #     # -----------
    #     im = axs[1].imshow(individ_lf_df.iloc[row_ind,col_ind].T, aspect='auto', interpolation='nearest', cmap='Algae')
    #     cbar = axs[1].figure.colorbar(im, ax=axs[1], )
    #     cbar.ax.set_ylabel('label', rotation=-90, va="bottom")
    #
    #
    #     axs[1].format(ytickminor=False,  ylabel='', xlabel='', ytickloc='left',
    #                 xtickminor=False,  xticklen=2, yticklen=2, ygrid=False, xgrid=False)
    #     _ = axs[1].set_yticks(np.arange(0,rank))
    #     _ = axs[1].set_yticklabels([f'{x}' for x in np.arange(1,rank+1) ])
    #
    #
    #     # -----------
    #     # phecode signatures
    #     # -----------
    #     for ind, lf in enumerate(np.arange(1,rank+1)):
    #         all_bool = phe_merged_df[f'V{lf}'] !=0
    #         axs[2].scatter(phe_merged_df.loc[all_bool, 'xind'], phe_merged_df.loc[all_bool, f'V{lf}'],  size=3,alpha=0.3, label='', color='lightgray')
    #
    #         bool = top_phe_df['latent_factor'] == f'V{lf}'
    #         top_plot_df = top_phe_df.loc[bool,:]
    #
    #
    #         y = top_plot_df.loc[:, 'wt']
    #         x = top_plot_df.loc[:, 'xind']
    #         axs[2].scatter(x, y,  size=18, alpha=1, label=f'F{lf}', color=np.tile(lf_colors[ind], (len(x),1)))
    #
    #
    #     axs[0].set_xlabel('Years since delivery')
    #     axs[0].set_ylabel('Factor Weights')
    #     axs[1].set_xlabel('Individuals')
    #     axs[1].set_ylabel('Factors', )
    #     axs[2].format(xtickminor=False, ytickminor=False)
    #     axs[2].set_xticks(cat_midpoint,)
    #     axs[2].set_xticklabels(cat_list, rotation=270, ha='center')
    #     axs[2].set_ylabel('Factor Weights')
    #     axs[2].legend(ncol=1,loc='center left', bbox_to_anchor=(1, 0.5))
    #
    #     if save_figure:
    #         plt.savefig(os.path.join(OUTPUT_DIR, f'{DATE}_time_individual_phecode_factors_{self.analysis_label}_rank_{rank}.pdf'), transparent=True)
