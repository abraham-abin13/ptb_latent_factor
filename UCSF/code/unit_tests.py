import analysis_conditions_binary as analysis
import analysis_conditions_dates as cd
import pandas as pd

CONDS_SAMPLE = pd.DataFrame({'person_id': [10, 20, 40], 'P1': [0, 1, 1]})
BIRTHS_SAMPLE = pd.DataFrame({'person_id_mom': [10, 20, 30], 'birthday': [0, 1, 2]})
COHORT_OUTPUT = pd.DataFrame({'birthday': [0, 1, 2, None], 'P1': [0, 1, None, 0]},
                             index=[10, 20, 30, 40])
COHORT_COND_DATES = pd.DataFrame({'person_id_inf':[1, 1, 2, 3, 3], 'condition_date_minus_dob_years':[2, 2, 7, 4, 4], 'phecode':[1, 4, 1, 0, 8]})
FEATURE_WEIGHTS = pd.Series({'P636.2':	0.296668, 'P642.1':	0.03285229, 'P665':	0.02522494,})
FEATURE_WEIGHT = pd.Series({"high school": 1234, 'P636.2':	0.296668, 'P642.1':	0.03285229, 'P665':	0.02522494,
'college':	0.019005086, })
print(analysis.convert_phecode_to_phenotype(FEATURE_WEIGHT).head())

#print(cd.reduce_to_one_condition_per_day_per_person(COHORT_COND_DATES))


def test_merge():
    """Merging birth and conditions dataframes"""
    calculated_cohort = analysis.merge_births_conds(BIRTHS_SAMPLE, CONDS_SAMPLE)
    assert calculated_cohort == COHORT_OUTPUT
