# %%
import os
import sys
import pickle
import numpy as np
import pandas as pd
import importlib
from datetime import datetime


sys.path.append('/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/eval_ml')
from train_test_rf import load_labels

DATE = datetime.now().strftime('%Y-%m-%d')


# %%
# -----------
# PATHS
# -----------

DELIVERY_LABELS_FILE = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/eval_ml/est_delivery_date_at_least_one_icd_cpt_ega.tsv"
ICD9_FILE ="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mult_gestations/data/full_ICD9_cohort.tsv"
CPT_FILE= "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mult_gestations/data/full_CPT_cohort.tsv"


# -----------
# function
# -----------
def get_mult_gest_and_twin_codes():
    # twins, triplets etc. (multiple gestation codes)
    ICD9_MULT_GEST = ['651','651.7','651.70','651.71','651.8','651.81','651.83','651.9','651.91','651.93','652.6','652.60','652.61','652.63','V91','V91.9','V91.90','V91.91','V91.92','V91.99']
    MORE_ICD9_TWINS_CODES=["651","651.0","651.00","651.01","651.03","651.1","651.10","651.11","651.13","651.2","651.20","651.21","651.23","651.3","651.30","651.31","651.33","651.4","651.40","651.41","651.43","651.5","651.50", "651.51", "651.53"]
    COMPLETE_VCODES_TWINS_ICD9 =  ["V91","V91.0","V91.00","V91.01","V91.02","V91.03","V91.09","V91.1","V91.10","V91.11","V91.12","V91.19","V91.2","V91.20","V91.21","V91.22","V91.29","V91.9","V91.90","V91.91","V91.92", "V91.99"]
    CPT_TWINS_CODES = ["74713","76802","76810","76812","76814"]
    ICD10_MULT_GEST = ['BY4BZZZ','BY4DZZZ','BY4GZZZ','O30.801','O30.802','O30.803','O30.809','O30.811','O30.812','O30.813','O30.819','O30.821','O30.822','O30.823','O30.829','O30.891','O30.892','O30.893','O30.899','O30.91','O30.92','O30.93','O31.BX10','O31.BX11','O31.BX12','O31.BX13','O31.BX14','O31.BX15','O31.BX19','O31.BX20','O31.BX21','O31.BX22','O31.BX23','O31.BX24','O31.BX25','O31.BX29','O31.BX30','O31.BX31','O31.BX32','O31.BX33','O31.BX34','O31.BX35','O31.BX39','O31.BX90','O31.BX91','O31.BX92','O31.BX93','O31.BX94','O31.BX95','O31.BX99']

    mult_gest_codes = ICD9_MULT_GEST + MORE_ICD9_TWINS_CODES + COMPLETE_VCODES_TWINS_ICD9 + CPT_TWINS_CODES + ICD10_MULT_GEST
    return mult_gest_codes

def keep_only_singletons(mult_gest_codes, df):
    # df should be a long dataframe. one row per GRID-ICD-DATE comobo
    # return a df excluding GRIDs with ≥ 1 code indicating multiple gestations.
    mult_gest_grids = df.loc[df.ICD.isin(mult_gest_codes), 'GRID'].unique()
    singletons_df = df.loc[~df.GRID.isin(mult_gest_grids)].copy()
    print(f"Removed {len(mult_gest_grids):,} out of {df.GRID.nunique():,} women due to multiple pregnancies.")

    return singletons_df

# -----------
# MAIN
# -----------

# % read in icd-9 and cpt codes
icd9_df = pd.read_csv(ICD9_FILE, sep="\t", usecols=['GRID', 'ICD', 'Date'])
cpt_df = pd.read_csv(CPT_FILE, sep="\t", usecols=['GRID', 'CPT', 'Date'])

# remove identical icd9 and cpt codes & concat into one df
uniq_icd9 = set(icd9_df.ICD.unique())
uniq_cpt = set(cpt_df.CPT.unique())
codes_to_remove = uniq_icd9.intersection(uniq_cpt)

# concat icd9 and cpt codes
n_icd9_df = icd9_df[~icd9_df.ICD.isin(codes_to_remove)]
n_cpt_df = cpt_df[~cpt_df.CPT.isin(codes_to_remove)].rename(columns={'CPT':'ICD'})
concat_df = pd.concat([n_icd9_df, n_cpt_df])


# load delivery labels
final_labels_df = load_labels(DELIVERY_LABELS_FILE)

mult_gest_codes = get_mult_gest_and_twin_codes()
singletons_icd_cpt_df = keep_only_singletons(mult_gest_codes, concat_df)



twins_grids_based_on_icd_cpt = set(concat_df.GRID.unique()) -  set(singletons_icd_cpt_df.GRID.unique())

singleton_grids = set(singletons_icd_cpt_df.GRID.unique()) - twins_grids_based_on_icd_cpt

gestation_df = pd.concat([
    pd.DataFrame({'GRID': list(twins_grids_based_on_icd_cpt), 'gestation': 'multiple'}),
    pd.DataFrame({'GRID': list(singleton_grids), 'gestation': 'singleton'}),
], ignore_index=True)

gestation_df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gestation_grids.tsv'), sep='\t', index=False)