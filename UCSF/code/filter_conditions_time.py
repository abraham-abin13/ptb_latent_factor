import sys
sys.path.append("..") # Adds higher directory to python modules path.
import analysis_conditions_binary as analysis
import analysis_conditions_dates as cd
import plot_latent_factors as lf

import datetime

import matplotlib.pyplot as plt
import pandas as pd

def main() -> None:
    directories = lf.set_directories()

    cohort = cd.get_conds_dates_and_perinataldb_births(birth_file=f"{analysis.DIR_LF}/data/2023-03-26_pdk_from_pdb_and_2025-09-25_pdb_extract.csv", directory=analysis.DIR_LF)
    plt.hist(cohort.condition_date_minus_dob_years, log=True)
    cohort_conds_before_24_weeks = cd.filter_conditions_dates(cohort, weeks_after_pregnancy=24)

    plt.figure()
    plt.hist(cohort_conds_before_24_weeks.time_from_preg_start_years, log=True)

    plt.figure()
    plt.hist(cohort_conds_before_24_weeks.time_from_preg_start_years, log=True, range=(-2,2))

    #cohort_conds_before_24_weeks.to_csv(f"{analysis.DIRECTORY}/data/{datetime.date.today()}_conditions_raw_24weeks_births.csv")

    conds_binary = cd.create_binary_conditions(cohort_conds_before_24_weeks)
    conds_binary.to_csv(f"{directories['data']}/{datetime.date.today()}_conditions_binary_24weeks.csv")

    conds_counts = cd.create_counts_conditions(cohort_conds_before_24_weeks)
    conds_counts.to_csv(f"{directories['data']}/{datetime.date.today()}_conditions_counts_24weeks.csv")

    plt.show()


if __name__ == "__main__":
    main()
