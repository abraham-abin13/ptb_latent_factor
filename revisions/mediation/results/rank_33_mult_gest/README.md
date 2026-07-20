# PRS -> LF -> PTB mediation analysis

Generated: 2026-07-08 20:01:53.849798

## Causal model
PRS (X, germline, fixed at conception) -> LF (M, antepartum-only EHR latent
factor) -> PTB (Y, binary, collider), plus a direct PRS -> PTB arrow. PTB is
never conditioned on / stratified on anywhere in this pipeline -- it appears
only as the outcome-regression LHS.

## Data
- LF rank: 33
- N = 2275, PTB prevalence = 39.1%
- PTB prevalence note: this genotyped + antepartum-LF + white-cohort subsample is enriched to ~39% PTB vs a ~10% real-world rate. Confirmed with the analyst this reflects incidental sample composition (who has both genotyping and antepartum EHR data), not a deliberate case-control design. No case-control correction was applied in cmest; Step 3 uses evalues.OR(rare = FALSE) with this empirical prevalence.
- PRS: 64 scores (standardized, mean 0 SD 1)
- LF: 33 antepartum-only latent factors (standardized, mean 0 SD 1), 
  all from one PARAFAC decomposition of the 'predelivery' tensor -- 
  antepartum-only by construction at the decomposition level (see 
  data_prep_provenance.json in this directory for the path-based verification).
- basec (measured confounders C): PC1, PC2, PC3, PC4, PC5, PC6, PC7, PC8, PC9, PC10, PC11, PC12, PC13, PC14, PC15, age_at_delivery_years, ehr_length, multiple_gestation. No SES/insurance/comorbidity-index data exists for this cohort; these are unmeasured confounders whose plausible impact on the NIE is probed by the Step 3 E-value, not adjusted for directly.

## Pipeline results
- Step 0 (a-path gate): 22 / 2112 PRS x LF pairs pass BH-FDR < 0.05
- Steps 1-2 (cmest): 22 pairs decomposed (NDE/NIE/TE/proportion mediated, bootstrap n=10000)
- NIE survivors after separate BH-FDR < 0.05: 22
- Step 3 (E-value) range across decomposed pairs: 1.11 - 1.19

## Negative control (Step 4)
Permuted one real LF's values across individuals (fixed seed), destroying any true PRS/LF or LF/PTB relationship while preserving its marginal distribution. Full Steps 0-3 rerun on this column vs all PRS, own FDR family.
- a-path gate: 0 / 64 PRS pass BH-FDR < 0.05
- NIE survivors after BH-FDR: 0 (expected: 0)
- Negative control shows no mediation, as expected. No evidence the pipeline manufactures signal.

## Files
- apath_results.csv: Step 0 a-path (LF ~ PRS + basec) for every PRS x LF pair, raw + BH-FDR p-values, gate pass/fail.
- mediation_results.csv: cmest NDE/NIE/TE/proportion mediated (+ 95% CI, p-value) for a-path-gated pairs; NIE_p_fdr and pass_nie_fdr from the separate NIE FDR family.
- evalue_results.csv: E-value (point + CI limit nearest null) on the NIE for every decomposed pair.
- negative_control_results.csv: Steps 0-3 combined, for the permuted LF vs all PRS.

