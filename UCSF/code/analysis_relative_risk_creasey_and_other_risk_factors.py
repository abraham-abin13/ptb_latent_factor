# -*- coding: utf-8 -*-
"""
Created on Fri Apr 10 16:21:26 2026

@author: htakasuka
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns #pip install --upgrade seaborn to resolve first row
import scipy

import analysis_conditions_binary as analysis
import classify_risk_factors as cr
import file_format
import plot_conditions_dates as cd
import plot_demographics
import plot_latent_factors as lf
import stratify_analysis

import datetime

def main(cohort_with_risk_factors=None, conds_raw_risk_factors=None):
    dir_lf = lf.set_base_directory()
    if not isinstance(cohort_with_risk_factors, pd.DataFrame):
        directory = analysis.set_base_directory()
        cohort, birth_column_names, phecodes_key, filename = analysis.obtain_data(base_directory=dir_lf, #analysis.DIR_LF, 
        births_file=str(dir_lf)+"/data/2023-03-26_pdk_from_pdb_and_2025-09-25_pdb_extract.csv",)
        cohort_cd = cd.get_conds_dates_and_perinataldb_births(birth_file=f"{analysis.DIR_LF}/data/2023-03-26_pdk_from_pdb_and_2025-09-25_pdb_extract.csv", directory=analysis.DIR_LF, conds_file=analysis.DIR_LF+'/data/2025-12-01_conditions_raw.csv')
        cohort = stratify_analysis.add_spont_ind_term_column(cohort)
        cohort_pdb_risk = cr.classify_risk_factors_pdb(cohort)
        print(len(cohort_pdb_risk))
    
        cohort_with_risk_factors, conds_raw_risk_factors = cr.classify_risk_factors_phecodes_merge_cohort(cohort_cd, cohort_pdb_risk)
    
    rrs_df = plot_heatmap_rrs(cohort_with_risk_factors, cr.RISK_FACTOR_NAMES_LIST+["Cervical incompetence"])
    rrs_df.to_csv(file_format.format_filename_with_date(str(dir_lf)+"/output/risk_factors_rrs.csv"))
    
    
    
    return cohort_with_risk_factors, conds_raw_risk_factors

def plot_heatmap_rrs(df, vars=["Cervical incompetence",
        "Problems associated with amniotic cavity and membranes",
        "Threatened premature labor",
        "Infertility, female",
        "less_than_12th_grade",
        "Type 2 diabetes"
        ],filename='unsure_filename'):
    birthtypes = ['indicated', 'spontaneous', 'term']#df["stratify group"].unique()
    rrs_list= []
    for i, var in enumerate(vars):
        data = {}
        for birthtype in birthtypes:
            try:
                #float(var)
                col_name = f"P{analysis.convert_phenotype_to_phecode(var)}".replace(".0", "")
            except (ValueError, KeyError) as e:
                col_name = var
            try:
                data[birthtype] = list(df[df["stratify group"] == birthtype][col_name])
            except KeyError:
                data[birthtype] = list(df[df["stratify group"] == birthtype][col_name+".0"])
        print(var)
        feature_stats_list = [(birth_type, sum(one_strat_group_values),len(one_strat_group_values)) for birth_type, one_strat_group_values in data.items()]
        feature_stats_df = pd.DataFrame(feature_stats_list, columns=['birthtype', '# of indivs with feature', 'total # of indivs'])
        feature_stats_df.loc[4]= pd.concat([pd.Series(['sum/overall']),feature_stats_df.sum(numeric_only=True)])
        feature_stats_df = feature_stats_df.fillna('sum/overall')
        feature_stats_df = feature_stats_df.set_index('birthtype')
        print(feature_stats_df)
        rr_indicated = scipy.stats.contingency.relative_risk(int(feature_stats_df.loc['indicated', '# of indivs with feature']),
                                               int(feature_stats_df.loc['indicated', '# of indivs with feature']+feature_stats_df.loc['term', '# of indivs with feature']),
                                               int(feature_stats_df.loc['indicated', 'total # of indivs']-feature_stats_df.loc['indicated', '# of indivs with feature']),
                                               int(feature_stats_df.loc['indicated', 'total # of indivs']-feature_stats_df.loc['indicated', '# of indivs with feature']+feature_stats_df.loc['term', 'total # of indivs']-feature_stats_df.loc['term', '# of indivs with feature']))
        rr_spont = scipy.stats.contingency.relative_risk(int(feature_stats_df.loc['spontaneous', '# of indivs with feature']),
                                               int(feature_stats_df.loc['spontaneous', '# of indivs with feature']+feature_stats_df.loc['term', '# of indivs with feature']),
                                               int(feature_stats_df.loc['spontaneous', 'total # of indivs']-feature_stats_df.loc['spontaneous', '# of indivs with feature']),
                                               int(feature_stats_df.loc['spontaneous', 'total # of indivs']-feature_stats_df.loc['spontaneous', '# of indivs with feature']+feature_stats_df.loc['term', 'total # of indivs']-feature_stats_df.loc['term', '# of indivs with feature']))
        rrs_this_var = pd.Series({'indicated vs term\nrelative risk': rr_indicated.relative_risk,
                                  'ind 1 not included in 95% CI?': rr_indicated.confidence_interval()[0]>1 or rr_indicated.confidence_interval()[1]<1,
                                  'spontaneous vs term\nrelative risk': rr_spont.relative_risk,
                                  'spont 1 not included in 95% CI?': rr_spont.confidence_interval()[0]>1 or rr_spont.confidence_interval()[1]<1,
                                  'num_feature_occurrences': feature_stats_df.loc['sum/overall', '# of indivs with feature'],
                                  }, name=var)
        rrs_list.append(rrs_this_var)
    rrs_df = pd.concat(rrs_list, axis=1)
    rrs_df.columns = [column+" (n_total="+str(int(rrs_df.loc["num_feature_occurrences", column]))+")" for index, column in enumerate(rrs_df.columns)]
    annotations = rrs_df.T[['ind 1 not included in 95% CI?', 'spont 1 not included in 95% CI?']].map(lambda x: '*' if x else '')
    #print(rrs_df.T[['ind 1 not included in 95% CI?', 'spont 1 not included in 95% CI?']])
    #print(np.array(annotations))
    #sns.heatmap(rrs_df.T['indicated vs term\nrelative risk'], cmap='Blues', norm='log')
    sns.heatmap(rrs_df.T[['indicated vs term\nrelative risk', 'spontaneous vs term\nrelative risk']].astype(float), cmap='Blues', norm='log')# annot=np.array(annotations))
    ticklabels = [label.title()[:4] + f" (n={len(data[label])})" for label in list(data.keys())]
    #fig.suptitle(filename[filename.rfind("202"):])
    #fig.show()
    #plt.show()
    return rrs_df.T

if __name__ == "__main__":
    #cohort_with_risk_factors, conds_raw_risk_factors = main()
    main(cohort_with_risk_factors, conds_raw_risk_factors)