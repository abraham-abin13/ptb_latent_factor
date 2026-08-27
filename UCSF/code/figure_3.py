#!/usr/bin/python3
"""
Hannah Takasuka, rotation in the Capra Lab
"""
import plot_vand_ucsf as vu

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import six

TENSOR_FILENAMES = ["2025-02-28_1_all_preterm", "2025-02-27_1_all_term_preterm", "Vanderbilt_term_preterm"]
TENSOR_FILENAME = TENSOR_FILENAMES[0]

def main() -> None:
    """Description"""
    phecodes_counts_factors, ucsf_factors, vand_factors = vu.obtain_phenotype_data()

    matplotlib.use('Qt5Agg')
    matplotlib.rcParams['font.sans-serif'] = "Arial"  # set default font

    fig = plt.figure(figsize=(23, 18))
    axs = fig.subplots(2, 2, width_ratios=[0.90, 1], height_ratios=[0.8, 1])
    for row in range(2):
        for col in range(2):
            axs[row, col].axis('off')
    for i, label in enumerate(('A)', 'B)', 'C)', 'D)')):
        ax = fig.add_subplot(2, 2, i + 1)
        ax.text(-0.2, 1.05, label, transform=ax.transAxes,
                fontsize=16, fontweight='bold', va='top', ha='left')
        if 'A' in label:
            df = phecodes_counts_factors[[f"{i+1}_Vand" for i in range(10)]+['phe_category']]
            plot_factor_weights_heatmaps(ax, df, cbar=False)
            ax.set_ylabel('first 10 of 33 factors phecode category weights')
        elif 'B' in label:
            df = phecodes_counts_factors[[f"{i+1}_UCSF" for i in range(10)]+['phe_category']]
            plot_factor_weights_heatmaps(ax, df, cbar_kws={'label': "sum of phecodes' weights per category"})
            ax.set_ylabel('first 10 of 26 factors phecode category weights')
        elif 'C' in label:
            ax.text(1, 1.05, r'* $p_{BH} < 0.05$', transform=ax.transAxes,
                    fontsize=10, va='top', ha='left')
            spearman_2d, pval_2d, sp_pairs = vu.plot_spearman(phecodes_counts_factors, num_first_facs=10, ax=ax)
            ax.tick_params(axis='x', labelrotation=90)
            ax.tick_params(axis='y', labelrotation=0)
        elif 'D' in label:
            df = sp_pairs.round(decimals=2).head(12)
            cols = ['spearman', 'UCSF_factor', 'Vand_factor', "UCSF_phe_cat", "Vand_phe_cat"]
            table = ax.table(cellText=df[cols].values, colLabels=[label.replace("_", " ") for label in cols],
                             bbox=[-0.15, 0,1.05,1], loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            ax.axis('off')
            ax.set_title('Most Correlated Latent Factor Pairs                           ')
            format_table(table)
    #plt.subplots_adjust(wspace=0.35, hspace=0.715)
    plt.tight_layout()
    plt.show()


def plot_factor_weights_heatmaps(axis, factors, cbar_kws=None, cbar=True):
    sns.heatmap(factors.groupby("phe_category").sum().T, cbar=cbar, cmap='Blues',
                cbar_kws=cbar_kws, ax=axis, vmax=130)
    axis.set_xlabel('phecode category')
    axis.tick_params("y", rotation=0)
    ##plt.title(TENSOR_FILENAME[13:])
    #plt.ylabel('latent factors')

def format_table(mpl_table, header_color='#f1f1f2', row_colors=['w', 'w'], edge_color='w',
                     bbox=[0, 0, 1, 1], header_columns=0,):
    for k, cell in six.iteritems(mpl_table._cells):
        cell.set_edgecolor(edge_color)
        cell.set_alpha(1)
        if k[0] == 0 or k[1] < header_columns:
            cell.set_text_props(color='k', horizontalalignment='right')
            cell.set_facecolor(header_color)
        else:
            cell.set_facecolor(row_colors[k[0] % len(row_colors)])
    #return ax


if __name__ == "__main__":
    main()
