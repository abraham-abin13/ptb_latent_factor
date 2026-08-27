# -*- coding: utf-8 -*-
"""
Created on Fri Oct 24 16:05:30 2025

@author: htakasuka
"""

import analysis_conditions_binary as analysis
import plot_latent_factors as lf
import stratify_analysis

import pyodbc
import pandas as pd
import matplotlib.pyplot as plt

import datetime
import random
import time

RANDOM_PDKS = ['DD32CA4CB8FCFF', 'D8AED2BD93F6A9', 'D68D561868C6FC', 'D5220CD848889D', 'DAEF0738B6C383',
              'DC8FFE9DD53136', 'DEDF46CCDFAEE2', 'DF42FB54EB866D', 'DAE215EC5A643E', 'DE229E15A9F97B'] #spontaneous
RANDOM_PDKS = ['D1EACAAA67DAC0', 'D8C8981D441423', 'DBA1F0C25D2275', 'D84358E1595C4E', 'DF0BB2A5A9188B', 'DABA41F53A7ADE', 
               'D56C4E6143762B', 'DF005DDDF72E4A', 'D5908BC6F01C31', 'DD9AF7C64052B3'] # individuals with life threatening conds
RANDOM_PDKS = ['D9E100998F9904', 'DE8760FCE4C2E4', 'DE63A87C5A4A93', 'DE15F4EB610FB6']+['D3994621D8DFF3', 'D427E52B8EDA2A']+['D9D0476C952353', 'D53E4BD5F004AE']
def main() -> None:
    """Description"""
    #notes = query_notes()
    cohort, birth_column_names, phecodes_key, filename = analysis.obtain_data(base_directory=analysis.DIR_LF, births_file=analysis.DIRECTORY+"/data/2023-03-26_pdk_from_pdb_and_2025-09-25_pdb_extract.csv",)
    cohort = stratify_analysis.add_spont_ind_term_column(cohort)
    notes = query_notes(cohort[cohort.PDK_mom.isin(RANDOM_PDKS)])

    d = lf.set_directories()
    for id in RANDOM_PDKS:
        notes_one_person = notes[notes.PatientDurableKey == id].sort_values('deid_service_date')
        stratify_group =  cohort[cohort.PDK_mom == id]
        stratify_group = stratify_group.loc[:, 'stratify group']
        stratify_group = stratify_group.item()
        notes_one_person[['deid_service_date', 'note_text']].to_csv(
            d['data'] + f"/notes_{id}_{stratify_group}_individual_with_life_threatening_cond.csv")

def query_notes(cohort=None) -> pd.DataFrame:
    """Description
    Args:
    variable_x: X
    Returns:
    variable_y: Y
    """
    if cohort is None:
        cohort, birth_column_names, phecodes_key = analysis.obtain_data()
        cohort = stratify_analysis.add_spont_ind_term_column(cohort)
        cohort = cohort[cohort["stratify group"]=="spontaneous"]
    l = [f"'{item}'" for item in cohort.PDK_mom]
    l_str = ', '.join(l)
    q1= f"""WITH 
    reduced_patdurabledim AS (
        SELECT 
            PatientDurableKey,
            PreferredLanguage
        FROM CDW_NEW.deid_uf.PatDurableDim
        WHERE
            PatientDurableKey IN ({l_str})
    ),
    reduced_encounterfact AS (
        SELECT
            PatientDurableKey,
            EncounterKey
        FROM
            CDW_NEW.deid_uf.EncounterFact
        WHERE 
            DateKey BETWEEN 20000000 AND 20250000
    ),
    reduced_note_metadata AS (
        SELECT
            EncounterKey,
            deid_note_key,
            deid_service_date
        FROM 
            CDW_NEW.deid_uf.note_metadata
    )
    SELECT 
        reduced_patdurabledim.PatientDurableKey,
        reduced_patdurabledim.PreferredLanguage,
        reduced_encounterfact.EncounterKey,
        reduced_note_metadata.deid_note_key,
        reduced_note_metadata.deid_service_date,
        CDW_NEW.deid_uf.note_text.note_text
    FROM 
        reduced_patdurabledim
    INNER JOIN reduced_encounterfact ON reduced_patdurabledim.PatientDurableKey = reduced_encounterfact.PatientDurableKey
    INNER JOIN reduced_note_metadata ON reduced_encounterfact.EncounterKey = reduced_note_metadata.EncounterKey
    INNER JOIN CDW_NEW.deid_uf.note_text ON reduced_note_metadata.deid_note_key = CDW_NEW.deid_uf.note_text.deid_note_key;"""
    
    conn = pyodbc.connect(DRIVER='SQL Server;SERVER=qcdiddwdb001.ucsfmedicalcenter.org;PORT=1433')
    cursor = conn.cursor()
    cursor.execute("USE CDW_NEW;")
    print(f"Query started for {len(cohort.PDK_mom.unique())} individuals. This takes <1 minute on RAE server for 1,000 individuals or ~40 minutes for 20,000 individuals. Started at {datetime.datetime.now().time()}")
    start_time = time.time()
    cursor.execute(q1)
    
    notes = pd.DataFrame.from_records(cursor.fetchall(),
                                           columns = [column[0] for column in cursor.description])
    print(f"Query completed. {(time.time()-start_time)//60} minutes elapsed.")
    return notes

if __name__ == "__main__":
    main()
