import analysis_conditions_binary as analysis

import itertools
import pandas as pd

ICD_DELIVERY_CODES = {'preterm_code': ['O60.1 ', 'O60.10', 'O60.10X0', 'O60.10X1', 'O60.10X2', 'O60.10X3', 'O60.10X4', 'O60.10X5', 'O60.10X9', 'O60.12',   'O60.12X0', 'O60.12X1', 'O60.12X2', 'O60.12X3', 'O60.12X4', 'O60.12X5', 'O60.12X9', 'O60.13', 'O60.13X0',
                      'O60.13X1', 'O60.13X2', 'O60.13X3', 'O60.13X4', 'O60.13X5', 'O60.13X9', 'O60.14', 'O60.14X0', 'O60.14X1', 'O60.14X2', 'O60.14X3', 'O60.14X4', 'O60.14X5', 'O60.14X9', '644.2', '644.20', '644.21'],
                      'term_code': ['O60.20', 'O60.20X0', 'O60.20X1', 'O60.20X2', 'O60.20X3', 'O60.20X4', 'O60.20X5', 'O60.20X9', 'O60.22', 'O60.22X0', 'O60.22X1', 'O60.22X2', 'O60.22X3', 'O60.22X4', 'O60.22X5', 'O60.22X9', 'O60.23', 'O60.23X0', 'O60.23X1',
                      'O60.23X2', 'O60.23X3', 'O60.23X4', 'O60.23X5', 'O60.23X9', 'O80', 'O48.0', '650', '645.1', '645.10', '645.11', '645.13', '649.8', '649.81', '649.82'],
                      'post_term': ['O48.1', '645.2', '645.20', '645.21', '645.23', '645.00', '645.01', '645.03'],
                      'less_20wk_codes': ['Z3A.0', 'Z3A.00', 'Z3A.01', 'Z3A.08', 'Z3A.09', 'Z3A.1', 'Z3A.10', 'Z3A.11', 'Z3A.12', 'Z3A.13', 'Z3A.14', 'Z3A.15', 'Z3A.16', 'Z3A.17', 'Z3A.18', 'Z3A.19'],
                       'bw_20_and_37wk_codes': ['Z3A.2', 'Z3A.20', 'Z3A.21', 'Z3A.22', 'Z3A.23', 'Z3A.24', 'Z3A.25', 'Z3A.26', 'Z3A.27', 'Z3A.28', 'Z3A.29', 'Z3A.3', 'Z3A.30', 'Z3A.31', 'Z3A.32', 'Z3A.33', 'Z3A.34',
                       'Z3A.35', 'Z3A.36', 'Z3A.37'],
                        'bw_37_and_42wk_codes': ['Z3A.38', 'Z3A.39', 'Z3A.4', 'Z3A.40', 'Z3A.41'],
                        "bw_42_and_higher_codes": ['Z3A.42','Z3A.49']}

directories = analysis.set_directories()
phecodes_df = pd.read_csv(f"{directories[analysis.DEF_FOLDER]}/Phecode_map_v1_2_icd10cm_beta.csv", encoding='latin-1')
icd_codes =list(itertools.chain(*ICD_DELIVERY_CODES.values()))
delivery_icd_phecodes = phecodes_df.loc[phecodes_df["icd10cm"].isin(icd_codes)]
print(delivery_icd_phecodes['phecode_str'].unique())
print(len(delivery_icd_phecodes['icd10cm'].unique()), len(delivery_icd_phecodes))