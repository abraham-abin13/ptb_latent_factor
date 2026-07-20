###
### PRS -> LF -> PTB mediation analysis: data prep (Python) + CMAverse pipeline (R, see mediation_analysis_mult_gest.R)
###
### Replaces the outcome-stratified PRS x LF analysis (collider bias: conditions
### on PTB by stratifying on preg_type) with causal mediation that never
### conditions on the outcome. This script builds the analysis-ready dataset;
### mediation_analysis_mult_gest.R consumes its CSV output.
###
### Variant of eval_mediation.py: rank fixed at 33 and adds 'multiple_gestation'
### (1 = multiple gestation, 0 = singleton/referent) as an extra measured
### confounder, sourced from mult_gestations/data/gestation_grids.tsv. Output
### lands in results/rank_33_mult_gest/, leaving results/rank_33/ untouched.
###


import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import pickle


sys.path.append('/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb')
from helper_prs import load_all_prs_data

# %%
### PATHS

# This variant is rank-33-only (matches results/rank_33/, plus the
# multiple_gestation covariate) -- not CLI-configurable like eval_mediation.py.
AVAILABLE_RANKS = [5, 10, 15, 20, 25, 30, 35]
NUM_LATENT_FACTORS = 33

DIR="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/tensor_decomp/decomposed_tensors/predelivery" # LF Decomp location (antepartum-only tensor)

_rank_dir = os.path.join(DIR, f"multiway_rank_{NUM_LATENT_FACTORS}")
if not os.path.isdir(_rank_dir):
    sys.exit(f"No decomposition found for rank={NUM_LATENT_FACTORS} at {_rank_dir}.\n"
              f"Available ranks under {DIR}: {AVAILABLE_RANKS}")

OUTPUT_DIR=Path("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mediation/results") / "rank_33_mult_gest"
this_label="preterm_term_all_race_icd9"
this_constraint="phe_ortho"

# input tensor paths (all under "predelivery"/"predelivery_data" -> antepartum-only provenance)
tensor_file = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/predelivery_data/tensor.pickle"
phecode_axis_file = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/full_data/phecode_axis_preterm_term_all_race_icd9_no_preg_within_5yr.pickle"
grid_axis_file = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/predelivery_data/grids_axis.pickle"
binned_years_axis_file = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/predelivery_data/binned_years_axis.pickle"


delivery_file = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/eval_ml/est_delivery_date_at_least_one_icd_cpt_ega.tsv"
COHORT_FILE="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/dependencies/white_cohort_for_ptb_assoc.tsv"
COVAR_FILE="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/dependencies/covar_for_ptb_assoc.tsv"
PCA_FILE = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb/dependencies/15pc_race_white_merged_filt_imp_v1.eigenvec"
MULT_GEST_FILE = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mult_gestations/data/gestation_grids.tsv"

# confounders C: no SES / insurance / formal comorbidity index exists in this project.
# age_at_delivery_years and ehr_length (EHR history length, a rough care-access/
# engagement proxy) are the only measured non-genetic confounders available.
# This is logged explicitly in the provenance file -- the Step 3 E-value is what
# quantifies how strong an unmeasured confounder (e.g. SES) would need to be to
# explain away the NIE.
C_COLS = ['age_at_delivery_years', 'ehr_length']
# Extra confounder for this variant: multiple_gestation (1 = multiple gestation,
# 0 = singleton/referent), derived from gestation_grids.tsv. Kept separate from
# C_COLS since load_confounders() reads C_COLS straight out of COVAR_FILE, which
# does not have this column.
MULT_GEST_COLS = ['multiple_gestation']
N_PCS = 15
NEGCONTROL_SEED = 13470



#  %% 
###
### FUNCTIONS
###
def load_factor_matrix(NUM_LATENT_FACTORS, this_constraint):
    # load factor matrices
    phe_fmatrix = os.path.join(
        DIR,
        f"multiway_rank_{NUM_LATENT_FACTORS}",
        f"rank_{NUM_LATENT_FACTORS}_phecode_factors_{this_constraint}.csv",
    )
    time_fmatrix = os.path.join(
        DIR,    f"multiway_rank_{NUM_LATENT_FACTORS}",
        f"rank_{NUM_LATENT_FACTORS}_time_since_delivery_factors_{this_constraint}.csv",
    )
    # load input tensor axis labels
    phe_labels = pickle.load(open(phecode_axis_file, "rb"))
    grid_labels = pickle.load(open(grid_axis_file, "rb"))
    binned_years_labels = pickle.load(open(binned_years_axis_file, "rb"))
    return phe_labels, grid_labels, binned_years_labels

def load_indivd_lf(NUM_LATENT_FACTORS, this_constraint, grid_labels, ptb_grids):

    individ_fmatrix = os.path.join(
        DIR,
        f"multiway_rank_{NUM_LATENT_FACTORS}",
        f"rank_{NUM_LATENT_FACTORS}_individ_factors_{this_constraint}.csv",
    )

    indivd_lf_df = pd.read_csv(individ_fmatrix)
    indivd_lf_df['GRID']=grid_labels
    indivd_lf_df['preg_type'] = 'not-preterm'
    indivd_lf_df.loc[indivd_lf_df['GRID'].isin(ptb_grids), 'preg_type'] = 'preterm'
    lfs = [f'V{lf}' for lf in np.arange(1,NUM_LATENT_FACTORS+1)]

    return indivd_lf_df, lfs

def load_pcs(PCA_FILE, n_pcs=15):
    pca_df=pd.read_csv(PCA_FILE, sep="\t")
    pca_df.drop(columns={'IID'}, inplace=True)
    pca_col_names = [f'PC{num}' for num in np.arange(1,n_pcs+1)]

    return pca_df, pca_col_names

def load_white_cohort_grids(COHORT_FILE):
    # COHORT_FILE is a phecode incidence matrix for the white-ancestry cohort;
    # only the GRID list is used, to keep the analytic sample ancestry-homogeneous
    # (consistent with the single-ancestry PCA file and the prior PRS/LF analysis).
    white_df = pd.read_csv(COHORT_FILE, sep="\t")
    return white_df['GRID'].unique()

def load_confounders(COVAR_FILE, c_cols):
    covar_df = pd.read_csv(COVAR_FILE, sep="\t")
    return covar_df.loc[:, ['GRID'] + c_cols].copy()

def load_mult_gestation(MULT_GEST_FILE):
    # gestation_grids.tsv: GRID, gestation ('multiple' / 'singleton'). This is a
    # lifetime per-GRID flag (any multi-gestation-associated ICD9/CPT/ICD10 code
    # ever in the patient's record), not necessarily specific to the pregnancy
    # in mediation_input.csv -- see data_prep_provenance.json for this caveat.
    mult_gest_df = pd.read_csv(MULT_GEST_FILE, sep="\t")
    mult_gest_df['multiple_gestation'] = (mult_gest_df['gestation'] == 'multiple').astype(int)
    return mult_gest_df.loc[:, ['GRID', 'multiple_gestation']].copy()

def standardize(s):
    return (s - s.mean()) / s.std()

# %%
###
###    LOAD DATA
###

# tensor decomp and labels
input_tensor = pickle.load(open(tensor_file, 'rb'))
phe_labels, grid_labels, binned_years_labels = load_factor_matrix(NUM_LATENT_FACTORS, this_constraint)
assert 'predelivery' in tensor_file and 'predelivery' in grid_axis_file, \
    "tensor/grid axis files must come from the antepartum-only 'predelivery' decomposition"

# load delivery information
delivery_df = pd.read_csv(delivery_file, sep="\t")
ptb_grids = delivery_df.loc[delivery_df['consensus_label'] == 'preterm', 'GRID'].unique()
term_grids = delivery_df.loc[delivery_df['consensus_label'] == 'term', 'GRID'].unique()

# load latent factor (individ x lf) weight matrix -- antepartum-only by construction
# (all factors come from the same "predelivery" tensor decomposition; there is no
# per-factor antepartum/postpartum split to filter within this decomposition)
individ_lf, lf_cols = load_indivd_lf(NUM_LATENT_FACTORS, this_constraint, grid_labels, ptb_grids)
individ_lf['PTB'] = (individ_lf['preg_type'] == 'preterm').astype(int)

# load prs data
# Keep only PGS Catalog scores (e.g. PGS000014); drop non-PGS EGG-consortia
# summary-stats scores (e.g. EGG_HC_DISCOVERY.v2, Fetal_postterm_birth_NComms2019)
# from this mediation analysis.
all_prs_df, meta_df, prs_col_names = load_all_prs_data()
prs_col_names = [c for c in prs_col_names if c.startswith('PGS')]
all_prs_df = all_prs_df.loc[:, ['FID'] + prs_col_names].copy()
assert len(prs_col_names) == 64, f"expected 64 PGS PRS, found {len(prs_col_names)}"

# load PCS (only PC1-PC5 are used as measured confounders in the mediation models)
pca_df, pca_col_names = load_pcs(PCA_FILE, n_pcs=N_PCS)

# load non-genetic confounders (C): age at delivery, EHR length (care-access proxy).
# No SES/insurance/comorbidity-index data exists for this cohort -- see note above.
confounder_df = load_confounders(COVAR_FILE, C_COLS)

# load multiple-gestation flag (extra confounder for this variant)
mult_gest_df = load_mult_gestation(MULT_GEST_FILE)

# white-ancestry cohort restriction (matches the PCA file's single-ancestry design)
white_grids = load_white_cohort_grids(COHORT_FILE)

# merge: PRS + PCs + antepartum LF + confounders, restricted to white cohort
temp_merge_lf_df = pd.merge(all_prs_df, pca_df, on='FID', how='inner')
prs_covar_lf_df = pd.merge(temp_merge_lf_df, individ_lf, left_on='FID', right_on='GRID', how='inner')
prs_covar_lf_df.drop(columns={'GRID'}, inplace=True)
# NOTE: PGS000116 runs opposite direction to the other PRSs (flagged in the prior
# PRS/LF analysis); kept in the grid rather than silently dropped, since the a-path
# gate + BH-FDR will simply not flag it as a hit if it has no real LF association.

prs_covar_lf_df = prs_covar_lf_df.loc[prs_covar_lf_df['FID'].isin(white_grids)].copy()
prs_covar_lf_df = pd.merge(prs_covar_lf_df, confounder_df, left_on='FID', right_on='GRID', how='inner')
prs_covar_lf_df.drop(columns={'GRID'}, inplace=True)

# merge in multiple_gestation. Left join + explicit assert (rather than a silent
# inner join) since full GRID coverage was verified ahead of time but should fail
# loudly, not silently shrink the sample, if that ever stops holding.
prs_covar_lf_df = pd.merge(prs_covar_lf_df, mult_gest_df, left_on='FID', right_on='GRID', how='left')
prs_covar_lf_df.drop(columns={'GRID'}, inplace=True)
assert prs_covar_lf_df['multiple_gestation'].notna().all(), \
    "multiple_gestation missing for some GRIDs after merge -- gestation_grids.tsv no longer covers the full cohort"

# %%
###
###    NEGATIVE CONTROL (Step 4): permuted LF
###
### Shuffle one real LF's values across individuals (fixed seed) to destroy any
### true PRS/LF or LF/PTB relationship while preserving its marginal distribution.
### If this "factor" still shows mediation after the full Steps 0-3 pipeline, the
### pipeline is manufacturing signal.
NEGCONTROL_SOURCE_LF = lf_cols[0]
rng = np.random.default_rng(NEGCONTROL_SEED)
prs_covar_lf_df['LF_negctrl_permuted'] = rng.permutation(prs_covar_lf_df[NEGCONTROL_SOURCE_LF].values)

# %%
###
###    STANDARDIZE + RENAME FOR R / CMAverse
###
### All PRS and LF (+ negative control) standardized to mean 0, SD 1. C confounders
### (age, ehr_length, multiple_gestation) and PCs are left in their natural units.
analysis_df = prs_covar_lf_df.rename(columns={'FID': 'GRID'}).copy()

lf_rename = {old: f'LF{ind:02d}' for ind, old in enumerate(lf_cols, start=1)}
analysis_df.rename(columns=lf_rename, inplace=True)
lf_analysis_cols = list(lf_rename.values())

prs_rename = {old: f'PRS_{old}' for old in prs_col_names}
analysis_df.rename(columns=prs_rename, inplace=True)
prs_analysis_cols = list(prs_rename.values())

for col in prs_analysis_cols + lf_analysis_cols + ['LF_negctrl_permuted']:
    analysis_df[col] = standardize(analysis_df[col])

keep_cols = (['GRID', 'PTB'] + prs_analysis_cols + lf_analysis_cols + ['LF_negctrl_permuted']
             + pca_col_names + C_COLS + MULT_GEST_COLS)
analysis_df = analysis_df.loc[:, keep_cols].copy()
analysis_df = analysis_df.dropna().reset_index(drop=True)

# %%
###
###    EXPORT + PROVENANCE LOG
###
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
analysis_csv = OUTPUT_DIR.joinpath('mediation_input.csv')
analysis_df.to_csv(analysis_csv, index=False)

n_final = analysis_df.shape[0]
ptb_prevalence = analysis_df['PTB'].mean()
n_postterm_or_unlabeled = int((
    ~analysis_df['GRID'].isin(ptb_grids) & ~analysis_df['GRID'].isin(term_grids)
).sum())

provenance = {
    "generated": datetime.now().isoformat(),
    "n_final": int(n_final),
    "ptb_prevalence": float(ptb_prevalence),
    "ptb_prevalence_note": (
        "Empirical prevalence in this genotyped + antepartum-LF + white-cohort "
        "subsample is ~39%, not the ~10% population rate for PTB. This reflects "
        "incidental sample composition (who has both genotyping and antepartum "
        "EHR data), not a deliberate case-control design -- confirmed with user. "
        "Treated as an ordinary cohort: no case-control correction in cmest; "
        "Step 3 E-values use EValue::evalues.OR(..., rare=FALSE) with this "
        "empirical prevalence rather than treating OR as RR."
    ),
    "n_prs": len(prs_analysis_cols),
    "n_lf": len(lf_analysis_cols),
    "lf_rank": NUM_LATENT_FACTORS,
    "negative_control_source_lf": lf_rename[NEGCONTROL_SOURCE_LF],
    "negative_control_seed": NEGCONTROL_SEED,
    "pcs_used": pca_col_names,
    "confounders_c": C_COLS + MULT_GEST_COLS,
    "confounders_c_note": (
        "No SES, insurance, or formal comorbidity-index data exists for this "
        "cohort (verified: no such fields anywhere in the project). basec is "
        "populated with every measured confounder available (PCs, age at "
        "delivery, EHR length as a care-access proxy, multiple_gestation); "
        "SES/comorbidity are unmeasured confounders whose plausible impact is "
        "probed by the Step 3 E-value, not adjusted for directly."
    ),
    "multiple_gestation_source": MULT_GEST_FILE,
    "multiple_gestation_note": (
        "1 = multiple gestation (twin/triplet+), 0 = singleton (referent). "
        "Derived from gestation_grids.tsv, built by "
        "mult_gestations/data/identify_mult_gest.py from lifetime ICD9/CPT/ICD10 "
        "codes for multi-fetal pregnancy/imaging. This is a per-GRID flag (any "
        "occurrence anywhere in the patient's record), not necessarily specific "
        "to the delivery/pregnancy represented in this row -- the only "
        "multiple-gestation data available for this cohort. All 2275 GRIDs in "
        "the rank_33 cohort had a matching GRID in gestation_grids.tsv (no "
        "sample loss from this merge; enforced by an assert in this script)."
    ),
    "multiple_gestation_prevalence": float(analysis_df['multiple_gestation'].mean()),
    "antepartum_provenance": (
        f"All {NUM_LATENT_FACTORS} LFs come from the same PARAFAC decomposition of the "
        "'predelivery' tensor (tensor_file, grid_axis_file both under "
        ".../predelivery_data/) -- antepartum-only by construction at the "
        "decomposition level. There is no per-LF antepartum/postpartum split "
        "to violate within this decomposition."
    ),
    "standardization": "All PRS_* and LF* (+ LF_negctrl_permuted) standardized to mean 0, SD 1. "
                        "PCs and C confounders left in natural units.",
    "n_postterm_or_unlabeled_in_final_sample": n_postterm_or_unlabeled,
    "n_postterm_or_unlabeled_note": (
        "These GRIDs have no delivery record labeled 'preterm' or 'term' "
        "(postterm or unlabeled only) and are coded PTB=0 by the existing "
        "preg_type convention (preterm if any delivery record is preterm, "
        "not-preterm otherwise)."
    ),
    "output_csv": str(analysis_csv),
}
with open(OUTPUT_DIR.joinpath('data_prep_provenance.json'), 'w') as f:
    json.dump(provenance, f, indent=2)

print(f"Wrote {analysis_csv} : N={n_final}, PTB prevalence={ptb_prevalence:.3f}")
print(f"Wrote provenance log: {OUTPUT_DIR.joinpath('data_prep_provenance.json')}")

