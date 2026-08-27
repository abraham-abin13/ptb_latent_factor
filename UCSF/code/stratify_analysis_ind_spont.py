# -*- coding: utf-8 -*-
"""
Created on Tue May 20 13:09:28 2025

@author: htakasuka
"""

import analysis_conditions_binary as analysis
import plot_latent_factors as lf
import stratify_analysis as sa
import file_format

ADJUSTED_ODDS=True


def main() -> None:
    cohort, birth_column_names, phecodes_key = analysis.obtain_data(debug=False, base_directory=lf.DIRECTORY, 
                                                                    births_file=f"{lf.DIRECTORY}/data/2025-12-01_births.csv", 
                                                                    zipcodes=True)

    cohort = sa.add_spont_ind_term_column(cohort)
    cohort = cohort[cohort["stratify group"] != "term"]
    cohort["spontaneous"] = cohort["stratify group"] == "spontaneous"

    analysis.print_demographics(cohort)
    print(sa.STRATIFY_COLUMN_LABEL)
    print(analysis.obtain_distribution(sa.STRATIFY_COLUMN_LABEL, cohort))
    # print(analysis.obtain_distribution(CONDITION_LABEL, cohort))

    preterm_dist = analysis.obtain_distribution(analysis.PRETERM, cohort)
    fit = analysis.measure_fit(cohort, test="spontaneous")
    phenotype_reg = analysis.convert_phecode_to_phenotype(fit)
    phenotype_reg = phenotype_reg.sort_values(by=[analysis.P_VALUES])
    phenotype_reg.index.name = 'phenotype'
    filename_date_version = file_format.format_filename_with_date(f"{lf.set_directories()['output']}/spont_ind{sa.FILENAME}")
    phenotype_reg.to_csv(filename_date_version, index=True)


if __name__ == "__main__":
    main()