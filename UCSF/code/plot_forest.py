import single_plots

import matplotlib.pyplot as plt
import forestplot as fp
import myforestplot as mfp

FILE = r"\\ars-data-01.sde.net.ucsf.edu\MyResearchShared\sirotam1_shared\Birth_IRB1722929\projects\ptb_diagnoses_latent-factor-analysis\latent_factor_analysis\output_logreg\2025-05-20_1_spont_ind_24_weeks__adjusted_phenotypes_pvalues.csv"


def main() -> None:
    fig = plt.figure()
    fig.tight_layout()
    phenotypes_ors = single_plots.import_and_process_data(FILE)
    signifcant_phenos = phenotypes_ors.loc[(phenotypes_ors.pvalues_fdr_corrected > 0) &
                                           (phenotypes_ors.pvalues_fdr_corrected < 0.05)].head()
    print(signifcant_phenos.reset_index().head(20))
    '''fp = mfp.SimpleForestPlot(ratio=(8, 3), dpi=150, figsize=(5, 3),
                              df=signifcant_phenos.reset_index(), vertical_align=True)
    fp.errorbar()
    fp.ax2.set_xlim([0, 1.5])
    fp.ax2.set_xticks([0, 0.5, 1, 1.5])
    fp.ax2.set_xlabel("OR")
    fp.ax2.axvline(x=1, ymin=0, ymax=1.0, color="black", alpha=0.5)

    fp.ax1.set_xlim([0.35, 1])
    method = getattr(fp.ax1, "set_xlim")
    method([0.35, 1])
    fp.embed_strings("phenotype", 0.53, header="", replace={"age": ""})

    fp.horizontal_variable_separators()'''
    fp.forestplot(signifcant_phenos.reset_index(), estimate='or', ll='or_lower', hl='or_upper', varlabel='phenotype',
                  ci_report=False, xlabel="Odds Ratio")
    plt.vlines(1, -0.5, 6, color='0.8')
    plt.savefig("plot_forest_spont_ind.png", bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
