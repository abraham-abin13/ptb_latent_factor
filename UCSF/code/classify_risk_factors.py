# -*- coding: utf-8 -*-
"""
Created on Fri Apr 10 11:47:02 2026

@author: htakasuka
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import analysis_conditions_binary as analysis
import plot_conditions_dates as cd
import plot_demographics
import plot_latent_factors as lf
import stratify_analysis

from typing import Dict, List

DROP_DUPLICATE_PHECODES = True
high_risk_factors_pdb = ['not_singleton', 'PREVPRETERM', ]
medium_risk_factors_pdb = ['less_than_18y', ]
HIGH_RISK_PHECODES = {
    'Other high-risk pregnancy_1': ['Other high-risk pregnancy'], #closer supervision due to higher risk pregnancy
    "life-threatening conditions during pregnancy_1": ["Septicemia", "Gram negative septicemia", "Gram positive septicemia", "Bacteremia", 
                                                       "Sepsis and SIRS", "Systemic inflammatory response syndrome (SIRS)", "Sepsis", "Septic shock", 
                                                       "Asphyxia and hypoxemia", "Respiratory failure, insufficiency, arrest", "Respiratory failure", 
                                                       "Respiratory insufficiency", "Respiratory arrest", "Pulmonary embolism and infarction, acute", 
                                                       "Cardiac arrest and ventricular fibrillation", "Ventricular fibrillation and flutter", 
                                                       "Myocardial infarction", "Shock", "Cardiogenic shock", "Intracranial hemorrhage", 
                                                       "Subarachnoid hemorrhage", "Intracerebral hemorrhage", "Subdural hemorrhage", 
                                                       "Cerebral edema and compression of brain", "Cerebrovascular disease", 
                                                       "Acute, but ill-defined cerebrovascular disease", 
                                                       "Occlusion and stenosis of precerebral arteries", 
                                                       "Occlusion of cerebral arteries, with cerebral infarction", 
                                                       "Cerebral artery occlusion, with cerebral infarction", "Coma", 
                                                       "Spinal cord injury without evidence of spinal bone injury", "Ectopic pregnancy", 
                                                       #"Major puerperal infection", 
                                                       "Anaphylactic shock NOS", 
                                                       "Infusion and transfusion reaction",  "Crushing injury", "Crushing or internal injury to organs", "Toxic effect of carbon monoxide", 
                                                       "Toxic effect of other gases, fumes, or vapors", 
                                                       "Toxic effect of corrosive aromatics, acids, and caustic alkalis", "Poisoning by drugs and other toxic agents", "Poisoning by antibiotics", "Poisoning by antifungal antibiotics", "Poisoning by other anti-infectives", "Poisoning by hormones and synthetic substitutes", "Poisoning by primarily systemic agents", "Poisoning by agents primarily affecting blood constituents", "Poisoning by analgesics, antipyretics, and antirheumatics", "Poisoning by anticonvulsants and anti-Parkinsonism drugs", "Poisoning by psychotropic agents", "Poisoning by agents primarily affecting the cardiovascular system", "Poisoning by agents primarily affecting the gastrointestinal system", "Poisoning by water, mineral, and uric acid metabolism drugs", "Poisoning by agents primarily acting on the smooth and skeletal muscles and respiratory system", "Poisoning by agents primarily affecting skin & mucous membrane, ophthalmological, otorhinolaryngological, & dental drugs"]
}
MEDIUM_RISK_PHECODES = {
    'uterine anomaly_01': ["Polyp of corpus uteri", "Inflammatory diseases of uterus, except cervix", "Uterine/Uterovaginal prolapse", 
                            "Complications of in utero procedures", "Malignant neoplasm of uterus", 
                            "Malignant neoplasm of ovary and other uterine adnexa", "Uterine leiomyoma", "Disorders of uterus, NEC", 
                            "Other benign neoplasm of uterus", "Endometriosis"],
    'hydramnios_1': ['O41.00X9','O41.02X4','O40.2XX3','O40.2XX9','O40.2','O41.01X4','O41.01X5','O40.9XX3','O40.9XX1','O41.03X2','O40.9XX5','O40.2XX2','O41.00X4','O41.01','O41.02X5','O41.00','O41.03X4','O40.9XX9','O40.3XX2','O41.00X0','O40.2XX1','O41.02X2','O41.02X3','O41.0','O40.1XX2','O41.03X0','O41.00X3','O41.02X9','O40.1XX9','O41.00X5','O40.9XX0','O40.1','O41.03X3','O41.02X1','O40.1XX0','O40.3','O41.01X9','O40.1XX3','O40.9XX4','O41.01X1','O40.3XX5','O40','O40.1XX5','O40.2XX4','O41.03X9','O40.9XX2','O41.01X2','O41.00X1','O41.01X3','O40.9','O40.3XX1','O40.1XX4','O41.01X0','O40.2XX0','O40.1XX1','O41.02X0','O41.02','O41.03X5','O41.00X2','O41.03','O41.03X1','O40.3XX9','O40.3XX0','O40.3XX3','O40.3XX4','O40.2XX5'],
    'placenta previa_1': ["Antepartum hemorrhage, abruptio placentae, and placenta previa", "Placenta previa and abruptio placenta"],
    'metrorrhagia after 12 weeks pregnancy_12w': ["Hemorrhage during pregnancy; childbirth and postpartum", "Irregular menstrual cycle/bleeding," 
                                                  "Disorders of menstruation and other abnormal bleeding from female genital tract", 
                                                  "Premenopausal menorrhagia", "Hemorrhage in early pregnancy"], 
    'Pyelonephritis_0': ['Pyelonephritis']
}

LOW_RISK_PHECODES = {
    'abortion_': []
}
RISK_FACTOR_NAMES_LIST = HIGH_RISK_PHECODES|MEDIUM_RISK_PHECODES.keys()
RISK_FACTOR_NAMES_LIST = high_risk_factors_pdb + medium_risk_factors_pdb + list(RISK_FACTOR_NAMES_LIST)
"""Low: abortion, not specified during which trimester (combine phecodes "Complications following abortion or ectopic and molar pregnancies", "Missed abortion/Hydatidiform mole", "Miscarriage; stillbirth", "Ectopic pregnancy"), lighter than 45kg (EHR vital signs), shorter than 150cm (EHR vital signs),, febrile illness during pregnancy ("Fever of unknown origin", "Influenza", "Pneumonia", "Meningitis")

Used exact string match with substrings and Versa (ChatGPT) to filter through the list of 1,300 phecodes and pick out the ones that could be synonyms to risk factors"""

def main(cohort_with_risk_factors=None, conds_raw_risk_factors=None):
    if not isinstance(cohort_with_risk_factors, pd.DataFrame):
        cohort, birth_column_names, phecodes_key, filename = analysis.obtain_data(base_directory=analysis.DIR_LF, births_file=analysis.DIRECTORY+"/data/2023-03-26_pdk_from_pdb_and_2025-09-25_pdb_extract.csv",)
        cohort_cd = cd.get_conds_dates_and_perinataldb_births(birth_file=f"{analysis.DIR_LF}/data/2023-03-26_pdk_from_pdb_and_2025-09-25_pdb_extract.csv", directory=analysis.DIR_LF, conds_file=analysis.DIR_LF+'/data/2025-12-01_conditions_raw.csv')
        cohort = stratify_analysis.add_spont_ind_term_column(cohort)
        cohort_pdb_risk = classify_risk_factors_pdb(cohort)
        print(len(cohort_pdb_risk))
    
        cohort_with_risk_factors, conds_raw_risk_factors = classify_risk_factors_phecodes_merge_cohort(cohort_cd, cohort_pdb_risk)
    
    plot_demographics.plot_percentage_conditions(cohort_with_risk_factors, filename, RISK_FACTOR_NAMES_LIST, n_vars=9)
    plot_creasy_risk_factors_dates(conds_raw_risk_factors, vars=HIGH_RISK_PHECODES|MEDIUM_RISK_PHECODES)
    
    #print(len(find_concept_codes("hydramnios")), "ICD codes with hydramnios")
    
    return cohort_with_risk_factors, conds_raw_risk_factors

def classify_risk_factors_pdb(cohort: pd.DataFrame) -> pd.DataFrame:
    columns_subset = ["MATAGE", "PREVPRETERM", "stratify group", "SINGLETON", "MATEDUC", "VAGDEL"]
    risk_factors = cohort[columns_subset].copy()
    risk_factors['not_singleton'] = np.where(risk_factors['SINGLETON']=="0: No", 1, 0)
    risk_factors['high_risk_sum_pdb'] = np.where(risk_factors['SINGLETON']=="0: No", 1, 0) + np.where(risk_factors['PREVPRETERM']==0, 0, 1)
    print(np.sum(np.where(risk_factors['SINGLETON']=="0: No", 1, 0)))
    print(np.sum(np.where(risk_factors['PREVPRETERM']==0, 0, 1)))
    risk_factors['less_than_18y'] = np.where(risk_factors['MATAGE']<18, 1, 0)
    risk_factors['medium_risk_sum_pdb'] = np.where(risk_factors['MATAGE']<18, 1, 0)
    print(np.sum(np.where(risk_factors['MATAGE']<18, 1, 0)))
    risk_factors = risk_factors.drop(columns=columns_subset)
    return pd.merge(cohort, risk_factors, left_index=True, right_index=True)

def find_concept_codes(substring: str) -> List:
    icd_concepts_key = pd.read_csv(analysis.DIR_LF+'/defs/Phecode_map_v1_2_icd10cm_beta.csv', encoding='latin-1')
    return list(icd_concepts_key[icd_concepts_key["icd10cm_str"].str.contains(substring)].icd10cm)


def classify_risk_factors_phecodes_one_group(cohort_cd: pd.DataFrame, risk_group_phecodes: Dict, group_name='') -> pd.DataFrame:
    conds_raw_risk_factors = []
    multiple_phecodes_df_list = []
    for key, phenotypes in risk_group_phecodes.items():
        risk_factor_time_window = key[key.find("_", -5)+1:]
        risk_factor_name = key[:key.find("_", -5)]
        print(risk_factor_name, risk_factor_time_window)
        if risk_factor_time_window == '0':  # before conception
            print(cohort_cd.shape)
            cohort_cd_one_risk_factor = cohort_cd[cohort_cd.phenotype.isin(phenotypes)].copy()
            print(cohort_cd_one_risk_factor.shape)
            cohort_cd_before_conception = cd.filter_conditions_dates(cohort_cd_one_risk_factor, 0, before=True).copy()
            conds_raw_risk_factors.append(cohort_cd_before_conception)
            cohort_cd_time_filtered = cd.create_binary_conditions(cohort_cd_before_conception)
            print(len(cohort_cd_time_filtered))
        elif risk_factor_time_window == '1':  # during pregnancy
            print(cohort_cd.shape)
            cohort_cd_one_risk_factor = cohort_cd[cohort_cd.phenotype.isin(phenotypes)].copy()  
            if len(cohort_cd_one_risk_factor) == 0:
                cohort_cd_one_risk_factor = cohort_cd[cohort_cd.concept_code.isin(phenotypes)].copy() 
                print('used concept codes')
            print(cohort_cd_one_risk_factor.shape)
            cohort_cd_after_conception = cd.filter_conditions_dates(cohort_cd_one_risk_factor, 0, before=False).copy()
            print(cohort_cd_after_conception.shape)
            cohort_cd_after_conception_before_delivery = cd.filter_conditions_dates_from_deldate(cohort_cd_after_conception, 0).copy()
            conds_raw_risk_factors.append(cohort_cd_after_conception_before_delivery)
            print(cohort_cd_after_conception_before_delivery.shape)
                #print(cohort_cd_after_conception_before_delivery.person_id_mom.nunique())
            cohort_cd_time_filtered = cd.create_binary_conditions(cohort_cd_after_conception_before_delivery)
            print(len(cohort_cd_time_filtered))
        elif risk_factor_time_window == '01':  # before or during pregnancy
            print(cohort_cd.shape)
            cohort_cd_one_risk_factor = cohort_cd[cohort_cd.phenotype.isin(phenotypes)].copy()
            print(cohort_cd_one_risk_factor.shape)
            cohort_cd_before_delivery = cd.filter_conditions_dates_from_deldate(cohort_cd_one_risk_factor, 0).copy()
            print(cohort_cd_before_delivery.shape)
            cohort_cd_time_filtered = cd.create_binary_conditions(cohort_cd_before_delivery)
            conds_raw_risk_factors.append(cohort_cd_before_delivery)
            print(len(cohort_cd_time_filtered))
        elif risk_factor_time_window == '12w': #after 12 weeks pregnancy to birth
            print(cohort_cd.shape)
            cohort_cd_one_risk_factor = cohort_cd[cohort_cd.phenotype.isin(phenotypes)].copy()  
            print(cohort_cd_one_risk_factor.shape)
            cohort_cd_after_12weeks = cd.filter_conditions_dates(cohort_cd_one_risk_factor, 12, before=False).copy()
            #print(len(cohort_cd_one_risk_factor), len(cohort_cd_before_12weeks), len(cohort_cd_after_12weeks))
            cohort_cd_after_12w_before_delivery = cd.filter_conditions_dates_from_deldate(cohort_cd_after_12weeks, 0).copy()
            conds_raw_risk_factors.append(cohort_cd_after_12w_before_delivery)
            print(len(cohort_cd_after_12w_before_delivery))
        else:
            cohort_cd_time_filtered = pd.DataFrame()
        one_risk_factor_multiple_phecodes_per_indiv = cohort_cd_time_filtered.sum(axis=1).rename(key)
        multiple_phecodes_df_list.append(one_risk_factor_multiple_phecodes_per_indiv)
    cohort_risk_factors_binary = pd.concat(multiple_phecodes_df_list, axis=1).fillna(0)
    risk_factor_sum_per_individual = cohort_risk_factors_binary.sum(axis=1)
    risk_factor_sum_per_individual.name = group_name
    return risk_factor_sum_per_individual, cohort_risk_factors_binary, pd.concat(conds_raw_risk_factors)

def classify_risk_factors_phecodes(cohort_cd: pd.DataFrame) -> pd.DataFrame:
    high_risk_factors_sum, high_risk_phecodes_per_indiv, conds_raw_high_risk_factors = classify_risk_factors_phecodes_one_group(cohort_cd, HIGH_RISK_PHECODES, 'high_risk_factors_sum_phecodes')
    medium_risk_factors_sum, med_risk_phecodes_per_indiv, conds_raw_medium_risk_factors = classify_risk_factors_phecodes_one_group(cohort_cd, MEDIUM_RISK_PHECODES, 'medium_risk_factors_sum_phecodes')
    all_risk_factors = pd.concat([high_risk_factors_sum, medium_risk_factors_sum], axis=1).fillna(0)
    all_risk_factors['all_risk_factors_sum_phecodes'] = all_risk_factors.sum(axis=1)
    return all_risk_factors, high_risk_phecodes_per_indiv, med_risk_phecodes_per_indiv, pd.concat([conds_raw_high_risk_factors, conds_raw_medium_risk_factors])
    
def classify_risk_factors_phecodes_merge_cohort(cohort_cd: pd.DataFrame, cohort_pdb_risk: pd.DataFrame):
    risk_factors_phecodes, high_risk_phecodes_per_indiv, med_risk_phecodes_per_indiv, conds_raw_risk_factors = classify_risk_factors_phecodes(cohort_cd)

    cohort_with_risk_factors = pd.merge(cohort_pdb_risk, high_risk_phecodes_per_indiv, how='left', left_index=True, right_index=True)
    for cohort_one_risk_level in (med_risk_phecodes_per_indiv, risk_factors_phecodes):
        cohort_with_risk_factors = pd.merge(cohort_with_risk_factors, cohort_one_risk_level, how='left', left_index=True, right_index=True)
    all_risk_columns = []
    for level in ("medium", "high"):
        this_level_columns = [level+'_risk_factors_sum_phecodes', level+'_risk_sum_pdb']
        cohort_with_risk_factors[level+'_risk_factors_sum'] = cohort_with_risk_factors[this_level_columns].sum(axis=1)
        all_risk_columns+=this_level_columns
    cohort_with_risk_factors['all_risk_factors_sum'] = cohort_with_risk_factors[all_risk_columns].sum(axis=1)
    
    cohort_with_risk_factors[RISK_FACTOR_NAMES_LIST] = cohort_with_risk_factors[RISK_FACTOR_NAMES_LIST].fillna(0)
    print(len(cohort_with_risk_factors))
    return cohort_with_risk_factors, conds_raw_risk_factors
    

def plot_creasy_risk_factors_dates(conds_raw: pd.DataFrame, vars, filename="2025-04-23_conditions_raw?") -> pd.DataFrame:
    n_rows = 2
    n_cols = 3
    fig, axs = plt.subplots(n_rows, n_cols)
    birthtypes = ["spontaneous", "indicated", "term"]
    df=cohort = stratify_analysis.add_spont_ind_term_column(conds_raw)
    if DROP_DUPLICATE_PHECODES:
        df = cd.reduce_to_first_condition_date_per_person(df)
    for i, (risk_factor, ehr_phenotypes_codes) in enumerate(vars.items()):
        col = i % n_cols
        row = i // n_cols
        if i > n_cols * n_rows -1: break
        ax = axs[row, col]
        data = {}
        for birthtype in birthtypes:
            try:
                data_one_birthtype_one_phecode = list(df.loc[(df["stratify group"] == birthtype) & (df.phenotype.isin(ehr_phenotypes_codes))].condition_date_minus_conception_years) 
                if len(data_one_birthtype_one_phecode) == 0:
                    data_one_birthtype_one_phecode = list(df.loc[(df["stratify group"] == birthtype) & (df.concept_code.isin(ehr_phenotypes_codes))].condition_date_minus_conception_years)
                    print('used concept codes')
                if len(data_one_birthtype_one_phecode):
                    data[birthtype] = list(data_one_birthtype_one_phecode)
    
            except KeyError:
                print("keyerror", var)
                continue
        y_pos = np.arange(len(data.keys()))
        ticklabels = [label.title()[:4] + f" (n={len(data[label])})" for label in list(data.keys())]
        try:
            #print(data.values(),y_pos)
            ax.violinplot(data.values(),y_pos, orientation='horizontal', showextrema=False)
            ax.set_yticks(y_pos, labels=ticklabels)
        except TypeError:
            ax.violinplot(data.values(),y_pos, showextrema=False)
            ax.set_xticks(y_pos, labels=ticklabels)
            ax.set_ylabel('condition date minus\nconception date (years)')
        
        #ax.invert_yaxis()
        #
        ax.set_title(risk_factor[:24]+"\n"+risk_factor[24:48])
    fig.suptitle(filename[filename.rfind("202"):-4]+
f""" ({conds_raw.person_id_inf.nunique()} individuals, {conds_raw.phecode.nunique()} unique phecodes, {len(df)} person+phecode entries,
duplicates of same phecode per person on different dates are {['not ', ''][DROP_DUPLICATE_PHECODES]}
dropped)""")
    fig.show()
    plt.show()

#cohort, birth_column_names, phecodes_key, filename = analysis.obtain_data(base_directory=analysis.DIR_LF, births_file=analysis.DIRECTORY+"/data/2023-03-26_pdk_from_pdb_and_2025-09-25_pdb_extract.csv",)
#cohort_cd = cd.get_conds_dates_and_perinataldb_births(birth_file=f"{analysis.DIR_LF}/data/2023-03-26_pdk_from_pdb_and_2025-09-25_pdb_extract.csv", directory=analysis.DIR_LF, conds_file=analysis.DIR_LF+'/data/2025-12-01_conditions_raw.csv')
if __name__ == "__main__":
    cohort_with_risk_factors, conds_raw_risk_factors = main()
    #main(cohort_with_risk_factors, conds_raw_risk_factors)