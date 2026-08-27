### README 

Github repository for project using tensor decomposition to derive latent factors for preterm birth. 

Please see table of contents for description of files provided. This repository contains scripts for data analysis and figure generation in the manuscript. 

Running UCSF analyses (data access probably only available for UCSF affiliates):
1a. Get access to IRB1722929 (email marina.sirota@ucsf.edu and tomiko.oskotsky@ucsf.edu)
1b. Get access to UCSF deidentified EHR (ars.ucsf.edu/information-commons-data)
1c. Once 1a and 1b are completed, you can run UCSF/code/make_ptb_term_tensor.py to get tensor files and then UCSF/code/parafac_v1.R to get latent factor weights, or ask hannah.takasuka@ucsf.edu for the tensor and factor weight files. This can be run on RAE, AWS IC (AWS SEC also works but is more expensive), or CoreHPC.
2. IRB access should give you access to RAE to access the cohort (//ars-data-01.sde.net.ucsf.edu/MyResearchShared/sirotam1_shared/Birth_IRB1722929/projects/ptb_diagnoses/data/2025-02-03_births.csv and //ars-data-01.sde.net.ucsf.edu/MyResearchShared/sirotam1_shared/Birth_IRB1722929/projects/ptb_diagnoses_latent-factor-analysis/tensors/2025-02-27_1_person_id_infs_axis_all_term_preterm_5years_postpreg_within_5yr.csv)
The table of contents outlines the analyses carried out with these cohort and/or tensor files.