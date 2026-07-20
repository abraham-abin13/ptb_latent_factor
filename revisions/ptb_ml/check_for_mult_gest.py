

import os
import csv
import pickle

# PATHS
INPUT_DATA_DIR = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/split_data"
HELD_OUT_GRIDS = os.path.join(INPUT_DATA_DIR,"held_out_grids_axis.pickle")
TRAIN_GRIDS = os.path.join(INPUT_DATA_DIR,"train_grids_axis.pickle")


MULT_GEST_FILE ="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mult_gestations/data/gestation_grids.tsv"


def load_grids(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_gestation_map(path):
    gestation_map = {}
    with open(path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            gestation_map[row["GRID"]] = row["gestation"]
    return gestation_map


def summarize(name, grids, gestation_map):
    counts = {"singleton": 0, "multiple": 0, "missing": 0}
    for grid in grids:
        gestation = gestation_map.get(grid, "missing")
        counts[gestation] = counts.get(gestation, 0) + 1
    print(f"{name}: n={len(grids)} {counts}")
    return counts


### MAIN
if __name__ == "__main__":
    held_out_grids = load_grids(HELD_OUT_GRIDS)
    train_grids = load_grids(TRAIN_GRIDS)
    gestation_map = load_gestation_map(MULT_GEST_FILE)

    summarize("held_out", held_out_grids, gestation_map)
    summarize("train", train_grids, gestation_map)
