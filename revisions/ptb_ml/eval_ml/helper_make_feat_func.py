#!/bin/python
# This script will ...
#
#
#
# Abin Abraham
# created on: 2020-06-19 17:02:11

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import StratifiedShuffleSplit

DATE = datetime.now().strftime('%Y-%m-%d')



def create_held_out(X_mat, y_labels, full_df, test_size=0.20):
    '''
    Creates a train-test set for model optimization and held-out set for optimized model validation.

    INPUTS:
        - X_mat: observations x feature matrix
        - y_label: true labels vector
        - full_df: dataframe observation x features matrix

    RETURNS:
        - X_train, y_train: data to be used for model optimization
        - X_test, y_test: held out set
        - full_df: full_df with an added column with two values: 'grid_cv', 'held out'
            - 'grid_cv': train split used for model tuning
            - 'held_out': test/held-out set used for validating optimized model

    '''

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    train_ind, test_ind = next(splitter.split(X_mat, y_labels))


    X_train = X_mat[train_ind]
    X_test = X_mat[test_ind]
    y_train = y_labels[train_ind]
    y_test = y_labels[test_ind]
    annotated_df = full_df.copy()
    annotated_df.loc[train_ind, 'partition'] = 'grid_cv'
    annotated_df.loc[test_ind, 'partition'] = 'held_out'

    return X_train, y_train, X_test, y_test, annotated_df


def clean_big_no_urine24_data():

    data_file="/dors/capra_lab/users/abraha1/prelim_studies/2020_05_urinary_stones/data/raw_data/Data pull for Abin - 7272020.csv"
    df = pd.read_csv(data_file, sep=",")
    print(f"Loading data ({df.shape[0]},{df.shape[1]}) from file: {data_file}.")

    # remove samples (rows) without any data...
    clean_df = df.loc[~df.isna().all(1), :].copy()
    print(f"Removed {df.shape[0]-clean_df.shape[0]} missing rows...")

    clean_df.replace('#NULL!', np.nan, inplace=True)
    print("replacing #NULL! with np.nan")

    # one hot encode race
    clean_df = pd.concat([pd.get_dummies(clean_df.race_recode), clean_df],axis=1)
    print("One hot encoded race columns")

    # adjust BMI
    clean_df.BMI.unique()
    clean_df.BMI.replace(' ', np.nan, inplace=True)
    clean_df.BMI = clean_df.BMI.astype('float')

    # one hot encode sex
    clean_df.Gender.unique()
    clean_df.replace('UNK', np.nan, inplace=True)
    clean_df = pd.concat([pd.get_dummies(clean_df.Gender), clean_df],axis=1)
    clean_df.rename(columns={"M":'is_male', 'F':'is_female'}, inplace=True)
    clean_df.drop(['Gender'], axis=1, inplace=True)
    print("One hot encoded sex")



    #
    # - make lists of variable to use for machine learning
    #

    races=clean_df.race_recode.unique().tolist()
    clean_df.drop('race_recode', axis=1, inplace=True)

    demographics = ['BMI', 'is_male', "is_female",  'age_at_24H_closest'] + races


    ### OTHER FEATURES
    vitals = ['heightinCM_closest','weightinKg_closest']
    pmh = ['Hypertension', 'Gout', 'IBD_Diarrhea', 'T2DM', 'CADMI','Osteo_Imm_Hyperpara',
            'Epilepsy_Migraine',  'CVA', 'GERD']
    meds =[ 'potassium_citrate', 'hydrochlorothiazide','allopurinol']

    not_incl =['DOB',  'HLD', 'Cystinuria', 'Vol24_closest_Binary','Cr24Kg_closest_mod', 'Stone_comp_highest_percent_closest',
                'Stone_comp_highest_type_closest','Closest_match',
                'urinecollectiondate_closest', 'collectiondate_closest_new',
                'Time_between_closest', 'New_Time_between', 'Inclusion_24H',
                'Inclusion_24H_1yr',   'Ca24_closest_Binary', 'Cit24_closest_Binary',
                'pH_closest_Binary_low', 'pH_closest_Binary_high',
                'UA24_closest_Binary', 'Na24_closest_Binary',
                'Vol24_closest',  'PCR_closest', 'Cr24_closest', 'Cr24Kg_closest',
                'Ca24Kg_closest','Source_closest', 'Obtained_closest', 'Need_Cr_correct',    'Stone_comp_highest_type_closest_recode',       'Physician_closest',
                'Collectiondate_closest']

    urine_24h = ['Vol24_closest', 'SSCaOx_closest', 'Ca24_closest', 'Ox24_closest',
                    'Cit24_closest', 'SSCaP_closest', 'pH_closest', 'SSUA_closest',
                    'UA24_closest', 'Na24_closest', 'K24_closest', 'Mg24_closest',
                    'P24_closest', 'Nh424_closest',  'Cl24_closest',  'Sul24_closest',
                    'UUN24_closest', 'Cr24_corrected', 'Cr24kg_corrected','Ca24Cr24_corrected', 'Ca24Cr24_closest']

    stone_comp_type = ['Component_1_type_closest',
                        'Component_2_type_closest',
                        'Component_3_type_closest']

    stone_comp_percent = ['Component_1_percent_closest',
                            'Component_2_percent_closest',
                            'Component_3_percent_closest']

    set(demographics) - set(clean_df.columns)
    updated_demo = list(set(demographics).intersection(set(clean_df.columns)))
    set(vitals) - set(clean_df.columns)
    set(pmh) - set(clean_df.columns)
    set(meds) - set(clean_df.columns)
    set(urine_24h) - set(clean_df.columns)
    set(stone_comp_type) - set(clean_df.columns)
    set(stone_comp_percent) - set(clean_df.columns)


    comp_cols = [x for x in clean_df.columns if (x.find('Component') > -1)]


    clean_df['highest_comp'] = clean_df.loc[:, ['Component_1_percent_closest', 'Component_2_percent_closest', 'Component_3_percent_closest']].idxmax(axis=1)
    clean_df['highest_comp'].unique()
    clean_df['highest_comp_type'] = clean_df.apply(lambda x: x[x['highest_comp'].split("_percent_closest")[0]+"_type_closest"], axis=1)
    clean_df.loc[:, comp_cols+['highest_comp', 'highest_comp_type']]


    stone_map ={
        '0.00':"Calcium Oxalate Monohydrate",
        '1.00':"Calcium Oxalate Dihydrate ",
        '2.00':"Dicalcium phosphate (brushite)",
        '3.00':"Magnesium Ammonium Phosphate (struvite)",
        '4.00':"Ammonium Hydrogen Urate",
        '5.00':"Calcium Carbonate Phosphate (carbonate apatite)",
        '6.00':"Calcium Phosphate (hydroxyapatite)",
        '7.00':"Cystine",
        '8.00':"Uric Acid",
        '9.00':"Other",
        }

    clean_df['highest_stone_label'] = clean_df['highest_comp_type'].map(stone_map)
    clean_df.drop(clean_df[clean_df['highest_stone_label'].isna()].index,axis=0, inplace=True)
    clean_df.reset_index(inplace=True, drop=True)

    # replace nans with 0 since they encode "no"

    feat_df = clean_df.loc[:, ['MRN']+updated_demo+pmh+meds+['highest_stone_label']].copy()
    feat_df.loc[:, pmh+meds] = feat_df.loc[:, pmh+meds].fillna(0)

    return feat_df



def clean_raw_ml_data():

    data_file="/dors/capra_lab/users/abraha1/prelim_studies/2020_05_urinary_stones/data/raw_data/Data for machine learning.csv"
    df = pd.read_csv(data_file, sep=",")
    print(f"Loading data ({df.shape[0]},{df.shape[1]}) from file: {data_file}.")

    # remove samples (rows) without any data...
    clean_df = df.loc[~df.isna().all(1), :].copy()
    print(f"Removed {df.shape[0]-clean_df.shape[0]} missing rows...")

    # adjust race variables..
    clean_df.race_recode.replace(' ','Other',inplace=True)
    clean_df.race_recode.replace(' Other Race','Other',inplace=True)
    clean_df.race_recode.replace(' White','White',inplace=True)
    clean_df.race_recode.replace(' American Indian/Alaska Native','AmericanIndian/AlaskaNative',inplace=True)
    clean_df.race_recode.replace(' Black or African American','Black_or_AfricanAmerican',inplace=True)
    clean_df.race_recode.replace(' Native Hawaiian or Other Paci','NativeHawaiian_or_OtherPaci',inplace=True)

    # one hot encode race
    clean_df = pd.concat([pd.get_dummies(clean_df.race_recode), clean_df],axis=1)
    print("One hot encoded race columns")

    # adjust BMI
    clean_df.BMI.replace(' ', np.nan, inplace=True)
    clean_df.BMI = clean_df.BMI.astype('float')

    # one hot encode sex
    clean_df = pd.concat([pd.get_dummies(clean_df.Gender), clean_df],axis=1)
    clean_df.rename(columns={"M":'is_male', 'F':'is_female'}, inplace=True)
    print("One hot encoded sex")

    # column names
    races=['White', 'AmericanIndian/AlaskaNative', 'Black_or_AfricanAmerican','Other', ' Asian', 'NativeHawaiian_or_OtherPaci']

    demographics = ['BMI', 'is_male', "is_female",  'age_at_24H_closest'] + races



    ### OTHER FEATURES
    vitals = ['heightinCM_closest','weightinKg_closest']
    pmh = ['Hypertension', 'Gout', 'IBD_Diarrhea', 'T2DM', 'CADMI','Osteo_Imm_Hyperpara',
            'Epilepsy_Migraine',  'CVA', 'GERD']
    meds =[ 'potassium_citrate', 'hydrochlorothiazide','allopurinol']

    not_incl =['DOB',  'HLD', 'Cystinuria', 'Vol24_closest_Binary','Cr24Kg_closest_mod', 'Stone_comp_highest_percent_closest',
                'Stone_comp_highest_type_closest','Closest_match',
                'urinecollectiondate_closest', 'collectiondate_closest_new',
                'Time_between_closest', 'New_Time_between', 'Inclusion_24H',
                'Inclusion_24H_1yr',   'Ca24_closest_Binary', 'Cit24_closest_Binary',
                'pH_closest_Binary_low', 'pH_closest_Binary_high',
                'UA24_closest_Binary', 'Na24_closest_Binary',
                'Vol24_closest',  'PCR_closest', 'Cr24_closest', 'Cr24Kg_closest',
                'Ca24Kg_closest','Source_closest', 'Obtained_closest', 'Need_Cr_correct',    'Stone_comp_highest_type_closest_recode',       'Physician_closest',
                'Collectiondate_closest']

    # urine_24h = ['Vol24_closest', 'SSCaOx_closest', 'Ca24_closest', 'Ox24_closest',
    #                 'Cit24_closest', 'SSCaP_closest', 'pH_closest', 'SSUA_closest',
    #                 'UA24_closest', 'Na24_closest', 'K24_closest', 'Mg24_closest',
    #                 'P24_closest', 'Nh424_closest',  'Cl24_closest',  'Sul24_closest',
    #                  'Cr24_corrected', 'Cr24kg_corrected','UUN24_closest','Ca24Cr24_corrected', 'Ca24Cr24_closest']


    urine_24h = ['Vol24_closest', 'SSCaOx_closest', 'Ca24_closest', 'Ox24_closest',
                    'Cit24_closest', 'SSCaP_closest', 'pH_closest', 'SSUA_closest',
                    'UA24_closest', 'Na24_closest', 'K24_closest', 'Mg24_closest',
                    'P24_closest', 'Nh424_closest',  'Cl24_closest',  'Sul24_closest',
                     'Cr24_corrected', 'Cr24kg_corrected']



    # convert ot numeric
    clean_df.Cr24kg_corrected = pd.to_numeric(clean_df.Cr24kg_corrected,  errors='coerce')

    stone_comp_type = ['Component_1_type_closest',
                        'Component_2_type_closest',
                        'Component_3_type_closest']

    stone_comp_percent = ['Component_1_percent_closest',
                            'Component_2_percent_closest',
                            'Component_3_percent_closest']

    # highest_percent_stone_type=['Stone_comp_highest_type_closest_recode'] # remove -99
    clean_df.Stone_comp_highest_type_closest_recode = clean_df.Stone_comp_highest_type_closest_recode.map(int)
    clean_df.drop(clean_df.loc[clean_df['Stone_comp_highest_type_closest_recode']==-99, :].index, axis=0, inplace=True)

    return clean_df, {'races': races, 'demographics': demographics, 'vitals': vitals, 'pmh': pmh, 'meds': meds, 'not_incl': not_incl, 'urine_24h': urine_24h, 'stone_comp_type': stone_comp_type, 'stone_comp_percent': stone_comp_percent}



def cat_ph(x):
    if (x >= 5.8) & (x <= 6.2):
       return 0 # normal
    if (x < 5.8):
        return 1 # low
    elif (x > 6.2):
        return 2 # high
    else:
       return np.nan # missing


def cat_Cr24kgcorrected(x):
    if (x.is_male ==1):
        if ((x.Cr24kg_corrected <18) | (x.Cr24kg_corrected > 24)):
            return 1 # not normal
        elif ((x.Cr24kg_corrected >=18) & (x.Cr24kg_corrected <= 24)):
            return  0 # normal
        else:
            return np.nan # missing
    elif (x.is_female == 1):
        if ((x.Cr24kg_corrected <15) | (x.Cr24kg_corrected > 20)):
            return 1 # not normal
        elif ((x.Cr24kg_corrected >=15) & (x.Cr24kg_corrected <= 20)):
            return  0 # normal
        else:
            return np.nan # missing
    else:
        return np.nan

def label_rect_height(ax):
    rects = ax.patches

    for rect in rects:
        height = rect.get_height()
        label=f"{height:.2f}"
        ax.text(rect.get_x() + rect.get_width() / 2, height + 0.02, label,
                ha='center', va='bottom')


def categorize_ua24h(og_feat_label_df):

    feat_label_df = og_feat_label_df.copy()
    # feat_label_df should have at least the urine 24h columns to be categorized
    # feat_label_df should have a column 'all_label' with strings as the final label for each stone type

    # checks
    assert feat_label_df.is_male.isna().sum() == 0, "is_male has na"
    assert feat_label_df.is_female.isna().sum()==0, "is_female has na"
    assert feat_label_df.loc[( feat_label_df['is_male'] == 0) & ( feat_label_df['is_female'] == 0)].shape[0] ==0, "is_male and is_female is 0"

    # Volume at 24 hours (Vol24_closest) (norm, low) [low: < 0.5 L] [normal otherwise]
    # SSCaOx_closest [Calculated] (higher => precip CaOx) [ high risk: > 10] [normal[6-10]]
    # Ca24_closest (high, norm) [high: >250 (male), > 200 (female)]
    # Ox24_closest (high, norm)   [high > 40]
    # CIt24_closest (low, norm)[low: < 450 (male), < 550 (female)]
    # pH_closest (low, norm, high): [norm: 5.8, 6.2]
    # UA24_closest (high, or norm): [high: > .8 (male), > 0.750 (female)]
    # Na24_closest (high or norm): (high: >150)
    # Cr24kg_corrected: [normal: male (18-24), female(15-20)]


    # 'Vol24_closest_binary':  {1:'low', 0: 'normal}',
    # 'SSCaOx_closest_binary': {1:'high-risk', 0: 'normal'},
    # 'Ox24_closest_binary': {1:'high', 0:'normal'},
    # 'Na24_closest_binary': {1:'high', 0:'normal'},
    # 'pH_closest_cat': {0:'normal', 1:'low', 2:'high'},
    # 'Ca24_closest_binary': {1:'high', 0:'normal'},
    # 'Cit24_closest_binary':{1:'low', 0:'normal'},
    # 'UA24_closest_binary':{1:'high', 0:'normal'},
    # 'Cr24kg_corrected_binary': {0:'normal',1:'not-normal'}

    feat_label_df['Vol24_closest_binary'] = (feat_label_df['Vol24_closest'] < 0.5).map(int)
    feat_label_df['Vol24_closest'].isna().sum()

    # feat_label_df['SSCaOx_closest_binary'] = (feat_label_df['SSCaOx_closest_binary'] > 10).map(int)
    # feat_label_df['SSCaOx_closest_binary'].isna().sum()

    feat_label_df['Ox24_closest_binary'] = (feat_label_df['Ox24_closest'] > 40).map(int)
    feat_label_df['Ox24_closest'].isna().sum()

    feat_label_df['Na24_closest_binary'] = (feat_label_df['Na24_closest'] > 150).map(int)
    feat_label_df['Na24_closest'].isna().sum()


    feat_label_df['pH_closest_cat'] = feat_label_df['pH_closest'].apply(lambda x: cat_ph(x))
    feat_label_df['pH_closest'].isna().sum()

    feat_label_df['Ca24_closest_binary'] = feat_label_df.apply(lambda x: 1 if ((x.Ca24_closest> 250) & (x.is_male ==1) | (x.Ca24_closest> 200) & (x.is_female ==1)) else 0, axis=1)
    feat_label_df['Ca24_closest'].isna().sum()

    feat_label_df['Cit24_closest_binary'] = feat_label_df.apply(lambda x: 1 if ((x.Cit24_closest <450) & (x.is_male ==1) | (x.Cit24_closest <450) & (x.is_female ==1)) else 0, axis=1)
    feat_label_df['Cit24_closest'].isna().sum()

    feat_label_df['UA24_closest_binary'] = feat_label_df.apply(lambda x: 1 if ((x.UA24_closest >0.8) & (x.is_male ==1) | (x.UA24_closest >0.75) & (x.is_female ==1)) else 0, axis=1)
    feat_label_df['UA24_closest'].isna().sum()

    # normal not normal
    feat_label_df['Cr24kg_corrected_binary'] = feat_label_df.apply(lambda x: cat_Cr24kgcorrected(x), axis=1)
    (feat_label_df['Cr24kg_corrected_binary'] == 0).sum()
    feat_label_df['Cr24kg_corrected_binary'].isna().sum()
    feat_label_df['Cr24kg_corrected'].isna().sum()



    ua24h_predict_cols = ['Vol24_closest_binary','Ox24_closest_binary','Na24_closest_binary',
    'pH_closest_cat','Ca24_closest_binary','Cit24_closest_binary','UA24_closest_binary','Cr24kg_corrected_binary']

    return feat_label_df, ua24h_predict_cols