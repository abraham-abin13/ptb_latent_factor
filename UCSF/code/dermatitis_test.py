
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import statsmodels.stats.multitest as smm
import math
from patsy import dmatrix
import analysis

def read_file():
    try:
        mydf = pd.read_csv('Z://Birth_IRB1722929/projects/ptb_diagnoses/archive/dermatitis_test.csv')
    except FileNotFoundError:
        mydf = pd.read_csv(r'//ars-data-01.sde.net.ucsf.edu/MyResearchShared/sirotam1_shared/Birth_IRB1722929/projects/ptb_diagnoses/archive/dermatitis_test.csv')
    return(mydf)


def insert_spline_in_df(cohort: pd.DataFrame, column_title: str, df=3) -> pd.DataFrame:
    spline = create_spline(cohort, column_title, df)
    data_with_spline = pd.concat([spline, cohort], axis='columns')
    return data_with_spline.drop(columns=column_title)


def create_spline(cohort: pd.DataFrame, column_title: str, df=3) -> pd.DataFrame:
    print((f"{cohort[column_title].isnull().values.sum()} NA value from the {column_title} "
           f"column removed."))
    cohort = cohort[cohort[column_title].notna()]
    spline_matrix = dmatrix(f"cr(x, df={df}) - 1", {"x": cohort[column_title]},
                            return_type='dataframe')
    for i, column in enumerate(spline_matrix.columns):
        spline_matrix = spline_matrix.rename(columns={column: f"{column_title}_{i}"})
    return spline_matrix

if __name__ == '__main__':
    df = read_file()
    edu = "MATEDUC"
    if 1:
        #df, x, x = analysis.obtain_data(False, analysis.DIRECTORY)
        births_df = pd.read_csv(r"\\ars-data-01.sde.net.ucsf.edu\MyResearchShared\sirotam1_shared\Birth_IRB1722929\projects\ptb_diagnoses\data\2023-07-18_births.csv")
        cond_df = pd.read_csv(r"\\ars-data-01.sde.net.ucsf.edu\MyResearchShared\sirotam1_shared\Birth_IRB1722929\projects\ptb_diagnoses\data\2023-07-18_conditions_binary.csv")
        df = analysis.merge_births_conds(births_df, cond_df)
        df = analysis.define_preterm(df)
        df = analysis.add_maternal_edu_simplified_column(df)
        edu = "MATEDUC_simplified"
        for column in "INSPRIVATE", "MATEDUC_simplified":
            df[column] = df[column].fillna("unknown")
    print(analysis.obtain_distribution(edu, df))
    print("p939", analysis.obtain_distribution("P939", df))

    for col in ['preterm', 'race9c', 'MATEDUC', 'INSPRIVATE']:
        if col != 'MATEDUC':
            print(col, analysis.obtain_distribution(col, df))
        df[col] = df[col].astype('category')

    df = insert_spline_in_df(df, 'MATAGE')



    model = smf.glm(formula=f'preterm ~ P939 + race9c + {edu} + INSPRIVATE + MATAGE_0 + MATAGE_1 + MATAGE_2',
                    data=df,
                    family=sm.families.Binomial())
    result = model.fit()

    coeff_upper_lower = [result.params['P939'],
                         result.conf_int(alpha=0.05, cols=None)[0]['P939'],
                         result.conf_int(alpha=0.05, cols=None)[1]['P939']]

    or_upper_lower = []
    for value in coeff_upper_lower:
        print(value)
        or_upper_lower.append(1/math.exp(value))

    print(or_upper_lower)
    print(result.pvalues['P939'])

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
