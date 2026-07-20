#!/bin/bash
#SBATCH --mail-user=abraham.abin13@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --nodes=1
#SBATCH --time=20:00:00
#SBATCH --mem=220G
#SBATCH --cpus-per-task=4
#SBATCH --chdir=/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/tensor_decomp
#SBATCH --output=predelivery_%A_%a.out
#SBATCH --array=33 #40-60:5 # up to 35 already run 



# predelivery icd9
NUM_FACS=$SLURM_ARRAY_TASK_ID
OUTPUT_DIR="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/tensor_decomp/decomposed_tensors/predelivery/multiway_rank_${NUM_FACS}"
INPUT_FILE="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/predelivery_data/tensor.pickle"

PHE_CONSTRAINT="ortnon"
TIME_CONSTRAINT="nonneg"

module load foss/2022a
module load R-/4.3.0
module load Python/3.10.4-GCCcore-11.3.0

echo "Rscript parafac_v1.R -n $NUM_FACS -i $INPUT_FILE -p $PHE_CONSTRAINT -t $TIME_CONSTRAINT -o $OUTPUT_DIR"
Rscript parafac_v1.R -n $NUM_FACS -i $INPUT_FILE -p $PHE_CONSTRAINT -t $TIME_CONSTRAINT -o $OUTPUT_DIR


sacct -j 12407104 --format=JobID,JobName,State,Elapsed,MaxRSS,ReqMem