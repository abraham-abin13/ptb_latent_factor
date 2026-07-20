# PRS → LF → PTB mediation analysis

Replaces an earlier outcome-stratified PRS × latent-factor (LF) analysis
(`prs_lf_ptb/manu_lf_assoc_w_prs.py`, Models 3–5) that stratified on
`preg_type`/PTB status — conditioning on a collider — with causal mediation
that never conditions on the outcome.

## Causal model

```
PRS ──────────────► PTB
  │                   ▲
  └──────► LF ────────┘
```

- **PRS** (exposure, X): germline polygenic risk score, fixed at conception — 64 PGS Catalog scores (EGG-consortium summary-stats scores, e.g. `EGG_HC_DISCOVERY.v2`, are loaded but excluded from analysis).
- **LF** (mediator, M): EHR latent factor from a PARAFAC decomposition, **antepartum-only**.
- **PTB** (outcome, Y): binary preterm-birth status. It's a collider — stratifying on it (as the prior analysis did) opens a spurious PRS↔LF path. PTB appears **only** as the outcome-regression LHS, never as a stratifier or conditioning variable.
- **C**: measured LF–PTB confounders (genetic PCs, age at delivery, EHR length).

Three scripts implement this pipeline: `eval_mediation.py` (Python, data prep) feeds `mediation_analysis.R` (R, CMAverse-based mediation) via a single CSV, and `interpret_mediation_results.py` (Python) post-hoc profiles the significant results. The LF rank is a configurable CLI argument (default 20) across all three — see "Re-running" below.

## `eval_mediation.py` — data prep

Loads and merges four sources into one analysis-ready row-per-patient table:

1. **`individ_lf`** — per-patient LF weights (rank-*N* PARAFAC decomposition of the `predelivery` tensor, *N* configurable via CLI arg/default 20, i.e. antepartum EHR data only — confirmed by asserting `'predelivery'` appears in the tensor/grid-axis file paths, since the whole decomposition is antepartum-restricted at the source, not per-factor).
2. **PRS + PCs** (`helper_prs.load_all_prs_data`, `15pc_race_white_merged_filt_imp_v1.eigenvec`) — 64 standardized PGS Catalog PRS (non-PGS EGG-consortium scores dropped); all 15 genetic PCs (**PC1–PC15**) are kept as confounders.
3. **`delivery_df`** — delivery records; PTB = 1 if any record is labeled `'preterm'` (existing `preg_type` convention), else 0.
4. **Confounders C** — `age_at_delivery_years`, `ehr_length` (a rough care-access proxy) from `covar_for_ptb_assoc.tsv`. **No SES, insurance, or comorbidity-index data exists anywhere in this project** — verified by search. `basec` is populated with everything measured; the absence of SES is exactly what the Step 3 E-value is for (how strong would an unmeasured confounder need to be to explain away the effect).

The merge is also restricted to the **white-ancestry cohort** (`white_cohort_for_ptb_assoc.tsv`), matching the single-ancestry PCA file and the prior analysis's convention.

All PRS and LF columns are standardized (mean 0, SD 1) and renamed to `PRS_*` / `LF01`…`LFNN` (NN = rank, zero-padded). A **negative-control column** (`LF_negctrl_permuted`) is created by shuffling one real LF's values across patients with a fixed seed — same marginal distribution, no true relationship to anything.

Output: `results/rank_<N>/mediation_input.csv` (N=2275 patients at rank 20, after all merges/filters — patient count is rank-independent, only the LF column count changes) + `results/rank_<N>/data_prep_provenance.json` (antepartum provenance, standardization, confounder list, and the caveats below, logged machine-readably).

## `mediation_analysis.R` — mediation pipeline

Config at the top (`PC_COLS`, `C_COLS`, `ALPHA_FDR`, `SEED`); rank, `nboot`, and parallel worker count are overridable via CLI args (`Rscript mediation_analysis.R <rank> <nboot> <n_cores>`; defaults 20 / 1000 / 3). LF columns are discovered dynamically from the input CSV (`grep("^LF[0-9]+$", ...)`), so this script needs no rank-specific code — it just reads/writes `results/rank_<rank>/`. For every (PRS, LF) pair:

- **Step 0 — a-path gate.** `LF ~ PRS + PC1-15 + age + ehr_length` (linear, no PTB). BH-FDR across the full PRS×LF grid (64×20=1,280 pairs at the default rank). Only pairs with FDR-significant α₁ proceed — this is the literal gate, not a raw-p heuristic.
- **Steps 1–2 — decomposition.** `CMAverse::cmest(model="rb", yreg="logistic", mreg=list("linear"), EMint=TRUE, astar=0, a=1, mval=list(0), estimation="imputation", inference="bootstrap")` for every gated-in pair. Reports **NDE** (`Rpnde`, pure natural direct effect), **NIE** (`Rtnie`, total natural indirect effect — includes the PRS:LF interaction), **TE** (`Rte`), and proportion mediated (`pm`), each with bootstrap 95% CI and p-value. NIE p-values get their own, separate BH-FDR family.
- **Step 3 — E-value.** `EValue::evalues.OR(NIE, ci_lo, ci_hi, rare = FALSE)` — point estimate and the CI limit nearest the null (function handles OR<1 and CI-crosses-null automatically).
- **Step 4 — negative control.** Steps 0–3 rerun on `LF_negctrl_permuted` vs. all 64 PRS, independently FDR-corrected, written to its own output file. A positive hit here would mean the pipeline manufactures signal from noise; none is expected.

`cmest`'s bootstrap is ~30s/pair at N=2,275, nboot=1000 (single-threaded) — pairs are parallelized across `n_cores` via `parallel::mclapply` (fork-based; a-path gating itself is a fast OLS pass over the whole grid regardless of `nboot`).

## `interpret_mediation_results.py` — post-hoc interpretation

Takes rank `N`'s `results/rank_<N>/{apath,mediation,evalue}_results.csv`, annotates every a-path-gated pair with PRS trait metadata (`helper_prs.load_all_prs_data`'s `Trait_Category`/`Specific_Trait_Category`/`Consortia`), and profiles the LFs involved along three axes: temporal (loading by year relative to delivery), phecode-chapter (mean loading per the 17 standard phecode categories, via `phecode_definitions1.2.csv`), and individual-level weights (a patient × LF heatmap annotated by PTB status). Writes into `results/rank_<N>/interpretation/`.

## Outputs (`results/rank_<N>/`, one directory per LF rank)

| File | Contents |
|---|---|
| `mediation_input.csv` | Analysis-ready data (Python output) |
| `data_prep_provenance.json` | N, prevalence, antepartum/standardization/confounder provenance, LF rank |
| `apath_results.csv` | Step 0: every PRS×LF pair, raw + BH-FDR p, gate pass/fail |
| `mediation_results.csv` | Steps 1–2: NDE/NIE/TE/prop. mediated + CI/p for gated-in pairs; separate NIE FDR family |
| `evalue_results.csv` | Step 3: E-value (point + CI-limit) per decomposed pair |
| `negative_control_results.csv` | Step 4: Steps 0–3 combined, for the permuted LF |
| `README.md` | Auto-generated **per run**: pass counts, NIE survivors, E-value range, negative-control verdict (this file is a results summary that gets overwritten each run; the top-level `mediation/README.md` you're reading is static docs) |
| `run_log.txt` | Console log of the most recent run (if redirected — see below) |
| `interpretation/` | `interpret_mediation_results.py` output (see above) |

The flat `results/*.csv` (no `rank_<N>/` prefix) and its `results/README.md` are a **frozen pre-refactor snapshot** of the original rank-20 run, including a manually-appended "## Approach" section — left in place deliberately. New runs never write there, so it's never overwritten.

## Re-running

```bash
python3 eval_mediation.py 20                                              # rebuild results/rank_20/mediation_input.csv
Rscript mediation_analysis.R 20 1000 3 > results/rank_20/run_log.txt 2>&1  # full run: nboot=1000, 3 parallel workers
Rscript mediation_analysis.R 20 20 2                                       # fast smoke test before a full run
python3 interpret_mediation_results.py 20                                  # post-hoc interpretation

# a different rank (5/10/15/20/25/30/35 available) -- lands in its own
# results/rank_30/ directory, nothing from rank 20 is touched:
python3 eval_mediation.py 30
Rscript mediation_analysis.R 30 1000 3 > results/rank_30/run_log.txt 2>&1
python3 interpret_mediation_results.py 30
```
