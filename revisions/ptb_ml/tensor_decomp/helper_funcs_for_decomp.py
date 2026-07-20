import pickle
import numpy as np


def read_pickle(file_path):
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    return np.array(data)
