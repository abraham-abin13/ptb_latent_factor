#!/bin/bash
#SBATCH --job-name=mult_gest_mediation
#SBATCH --mail-user=abraham.abin13@gmail.com
#SBATCH --mail-type=END,FAIL
#SBATCH --nodes=1
#SBATCH --time=03:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=3
#SBATCH --chdir=/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mediation/mult_gest_scripts
#SBATCH --output=/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mediation/results/rank_33_mult_gest/run_log.txt

# Full rank-33 + multiple_gestation mediation run (nboot=10000, matching
# results/rank_33's own run, n_cores=3 matching --cpus-per-task above).
# ~53 min wall-clock observed for the equivalent rank_33 run at this nboot.

/cm/shared/apps_chop/R/4.3.0/lib64/R/bin/Rscript \
    /home/abrahama6/Documents/research/latent_topics_ptb/revisions/mediation/mult_gest_scripts/mediation_analysis_mult_gest.R \
    10000 3
