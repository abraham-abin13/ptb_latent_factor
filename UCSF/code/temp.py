import analysis_conditions_binary as analysis
import plot_conditions_dates as cd
import plot_latent_factors as lf
import pandas as pd

directories = analysis.set_directories()

COHORT_LABEL = ['spontaneous', 'indicated', 'term', 'all_preterm', 'all_term_preterm'][0]
weeks = [24, False][1]

directories = analysis.set_directories()
cohort = pd.read_csv(f'{directories["data"]}\\2025-02-03_births.csv',)
#pd.read_csv(f"{directories['data']}\\2025-02-03_conditions_raw.csv")
person_ids_axis_filename = lf.DIRECTORY+"/tensors/2025-02-27_1_person_id_infs_axis_all_term_preterm_5years_postpreg_within_5yr.csv"
person_ids_in_tensor = pd.read_csv(person_ids_axis_filename, header=None)
print(len(cohort), 'pdb len before')
print(cohort.columns)
cohort = cohort.loc[:, ~cohort.columns.duplicated()]

print(len(person_ids_in_tensor[0].to_list()), person_ids_in_tensor[0].to_list()[:5])
print(cohort.columns)
cohort = cohort[cohort["person_id_inf"].isin(person_ids_in_tensor[0].to_list())]
print(len(cohort), 'pdb len after filtering for tensor person ids')
