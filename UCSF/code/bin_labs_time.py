import analysis_conditions_binary as analysis
from datetime import date
import file_format

import numpy as np
import pandas as pd

from typing import List

TIME_BINS = ['during_preconception', 'during_trimester1', 'during_trimester2']


def main() -> None:
    directories = analysis.set_directories()
    cohort_labs = pd.read_csv(f"{directories['data']}\\2025-06-23_cohort_Clinical Observation.csv")
    labs_dates = cohort_labs[['measurement_date', 'preg_start', 'trimester1', 'trimester2', "DELDATE"]].apply(pd.to_datetime)
    labs_dates['during_preconception'] = labs_dates['measurement_date'] < labs_dates['preg_start']
    labs_dates['during_trimester1'] = labs_dates['measurement_date'].between(labs_dates['preg_start'], labs_dates['trimester1'], inclusive='left')
    labs_dates['during_trimester2'] = labs_dates['measurement_date'].between(labs_dates['trimester1'], labs_dates['trimester2'], inclusive='left')

    for i in ['during_preconception', 'during_trimester1', 'during_trimester2']:
        print(labs_dates[i].value_counts())
    df = pd.concat([cohort_labs.drop(columns=['measurement_date', 'preg_start', 'trimester1','trimester2', "DELDATE"]), labs_dates], axis=1)
    df['time_bins'] = pd.from_dummies(df[TIME_BINS])
    df['concept_name_time'] = df['concept_name'].astype(str) + df['time_bins'].astype(str)
    '''df['concept_name_time'] = np.NaN
    for i in ['during_preconception', 'during_trimester1', 'during_trimester2']:
        df['concept_name_time'] = df.apply(lambda row: f"{row['concept_name']}_{i}" if row[i] else row['concept_name_time'], axis=1)'''

    labs_by_trimester = (
            df
            #.assign(presence=1)
            .pivot_table(index='person_id_mom', columns=['concept_name_time'], values='value_as_number', fill_value=np.NaN)
            #.reset_index()
        )
    labs_by_trimester.to_csv(f"{directories['data']}\\{date.today()}_cl_obvs_preconception_trimester_binned_24weeks.csv")


def create_label_time_bin_list(label:str) -> List:
    l = []
    for time_bin in TIME_BINS:
        l.append(f"{label}{time_bin}")
    return l


if __name__ == "__main__":
    main()