#!/bin/bash
#SBATCH --mail-user=abraham.abin13@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --nodes=1
#SBATCH --time=1-08:00:00
#SBATCH --mem=390G
#SBATCH --cpus-per-task=4
#SBATCH --chdir=/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/tensor_decomp
#SBATCH --output=ptb_term_no_preg_train_%j.out



# term icd9
NUM_FACS=33
OUTPUT_DIR="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/tensor_decomp/decomposed_tensors/singleton_multiway_rank_${NUM_FACS}"
INPUT_FILE="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/singletons_split_data/train_tensor.pickle"

PHE_CONSTRAINT="ortnon"
TIME_CONSTRAINT="nonneg"

module load foss/2022a
module load R-/4.3.0
module load Python/3.10.4-GCCcore-11.3.0

echo "Rscript parafac_v1.R -n $NUM_FACS -i $INPUT_FILE -p $PHE_CONSTRAINT -t $TIME_CONSTRAINT -o $OUTPUT_DIR"
Rscript parafac_v1.R -n $NUM_FACS -i $INPUT_FILE -p $PHE_CONSTRAINT -t $TIME_CONSTRAINT -o $OUTPUT_DIR




