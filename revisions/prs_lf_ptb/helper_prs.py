#!/bin/python
# This script will ...
#
#
#
# Abin Abraham
# created on: 2021-12-09 16:25:30

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

DATE = datetime.now().strftime('%Y-%m-%d')





def load_pgc_prs():
    PRS_DIR = Path("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/data/prs/plink_calculated_prs/")


    all_prs_df = pd.DataFrame()
    for counter, prs_file in enumerate(PRS_DIR.glob("*.profile")):
        print(f"loaded {prs_file.name}")
        df = pd.read_csv( prs_file, sep="\s+", engine='python')
        keep_df = df.loc[:, ['FID','SCORESUM']].copy()
        keep_df.rename(columns={'SCORESUM':prs_file.name.split('.profile')[0]}, inplace=True)

        if counter == 0:
            all_prs_df = keep_df.copy()
            continue

        all_prs_df = pd.merge(all_prs_df, keep_df, on='FID', how='outer')

    return all_prs_df

def load_prs_egg_consortia():

    EGG_CONSORTIA_DIR = Path("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/data/prs/egg_consortia/")
    EGG_PRS_DIR=EGG_CONSORTIA_DIR.joinpath("plink_calculated_prs")


    all_prs_df = pd.DataFrame()
    for counter, prs_file in enumerate(EGG_PRS_DIR.glob("*.profile")):
        print(f"loaded {prs_file.name}")
        prs_name = prs_file.parts[-1].split("_concat.tsv")[0]
        prs_df = pd.read_csv( prs_file, sep="\s+")
        prs_df.rename(columns={'SCORESUM':prs_name}, inplace=True)
        keep_df = prs_df.loc[:, ['FID',prs_name]].copy()

        if counter ==0:
            all_prs_df = keep_df.copy()
            continue

        all_prs_df = pd.merge(all_prs_df, keep_df, on="FID",how="outer")

    return all_prs_df

def load_pgc_meta():

    TRAIT_DETAILS_FILE = Path("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/data/prs/pgs_scores_data.xlsx")
    trait_details_dict = pd.read_excel(TRAIT_DETAILS_FILE, sheet_name=None)
    trait_details_df = trait_details_dict["selected_prs"]

    broad_label_dict = {"coronary artery disease": "heart disease",
                                    "cardiovascular disease": "heart disease",
                                    "type II diabetes mellitus": "diabetes",
                                    "type I diabetes mellitus": "diabetes",
                                    "body mass index": "BMI",
                                    "high density lipoprotein cholesterol measurement": "heart disease",
                                    "low density lipoprotein cholesterol measurement": "heart disease",
                                    "triglyceride measurement": "heart disease",
                                    "bone density": "bone density",
                                    "HbA1c measurement": "diabetes",
                                    "schizophrenia": "mental health",
                                    "major depressive disorder": "mental health",
                                    "major depressive disorder\nrecurrent": "mental health",
                                    "self-reported trait\ndepressive symptom measurement": "mental health",
                                    "high density lipoprotein cholesterol measurement\nlow density lipoprotein cholesterol measurement": "heart disease",
                                    "BMI-adjusted waist-hip ratio": "BMI",
                                    "diastolic blood pressure": "heart disease",
                                    "systolic blood pressure": "heart disease"}
    specific_label_dict = {'BMI-adjusted waist-hip ratio': 'BMI-adjusted',
                    'HbA1c measurement': 'A1c',
                    'blood pressure diastolic': 'BP-diastolic',
                    'blood pressure systolic': 'BP-systolic',
                    'body mass index': 'BMI',
                    'bone density': 'BMD',
                    'cardiovascular disease': 'CVD',
                    'coronary artery disease': 'CAD',
                    'high density lipoprotein cholesterol measurement\nlow density lipoprotein cholesterol measurement': "HDL/LDL",
                    'high density lipoprotein cholesterol measurement': 'HDL',
                    'low density lipoprotein cholesterol measurement': 'LDL',
                    'major depressive disorder\nrecurrent': "Depression",
                    'major depressive disorder': "Depression",
                    'schizophrenia': 'Schizophrenia',
                    'self-reported trait\ndepressive symptom measurement': 'Depression',
                    'triglyceride measurement': 'Triglycerides',
                    'type I diabetes mellitus': 'T1DM',
                    'type II diabetes mellitus': 'T2DM'
    }

    trait_details_df['Trait_ID'] = trait_details_df['Polygenic Score (PGS) ID']
    trait_details_df['Trait_Category'] = trait_details_df['Mapped Trait(s) (Ontology)'].map(broad_label_dict)
    trait_details_df['Specific_Trait_Category'] =  trait_details_df['Mapped Trait(s) (Ontology)'].map(specific_label_dict)
    trait_details_df['Consortia'] = 'PGC'


    return trait_details_df

def load_egg_meta():
    EGG_CONSORTIA_DIR = Path("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/data/prs/egg_consortia/")
    EGG_CONSORTIA_FILE = EGG_CONSORTIA_DIR.joinpath('egg_consortia.xlsx')


    specific_cat_dict = {'Gestational duration (Fetal effect)':'Gest-Duration-Fetal',
                        'Early preterm birth (Fetal effect)': 'Early-Preterm-Fetal',
                        'Preterm birth (Fetal effect)':'Preterm-Fetal',
                        'Postterm birth (Fetal effect)':'Postterm-Fetal',
                        'Head circumference': 'Head-circum',

                        'Birthweight (Fetal effect, 2019, European)':'BirthWt-Fetal',
                        'Birthweight (Fetal effect, 2019, Trans-ancestry)':'BirthWt-Fetal-Trans-ances',
                        'Own Birthweight (Fetal effect, European)': 'BirthWt-Fetal-offspring+own',

                        'Birthweight (Maternal effect, 2018)': 'BirthWt-Maternal-2018',
                        'Own Birthweight (Maternal effect, European)': 'BirthWt-Maternal-offspring+own',
                        'Birthweight (Maternal effect, 2019, European)':'BirthWt-Maternal-2019' ,
                        'Birthweight (Maternal effect, 2019, Trans-ancestry)': 'BirthWt-Maternal-Trans-ances'}

    egg_consort_dict = pd.read_excel(EGG_CONSORTIA_FILE, sheet_name=None)
    egg_trait_details_df = egg_consort_dict["Sheet1"]
    egg_trait_details_df['Trait_ID'] = egg_trait_details_df['Filename'].apply(lambda x: x.split('.txt.gz')[0])
    egg_trait_details_df['Trait_Category'] = egg_trait_details_df['Short_name'].apply(lambda x: x.split("(")[0])
    egg_trait_details_df['Specific_Trait_Category'] = egg_trait_details_df['Short_name'].map(specific_cat_dict)
    egg_trait_details_df['Consortia'] = 'EGG'

    return egg_trait_details_df

def load_all_prs_data():
    prs_df = load_pgc_prs()
    egg_prs_df = load_prs_egg_consortia()
    pgc_meta_df = load_pgc_meta()
    egg_meta_df = load_egg_meta()


    all_prs_df = pd.merge(prs_df, egg_prs_df, on='FID')
    keep_cols = ['Trait_ID','Trait_Category', 'Specific_Trait_Category','Consortia']
    meta_df = pd.concat([egg_meta_df.loc[:, keep_cols], pgc_meta_df.loc[:, keep_cols]], axis=0)

    prs_col_names = all_prs_df.columns.difference(['FID']).values.tolist()

    return all_prs_df, meta_df, prs_col_names