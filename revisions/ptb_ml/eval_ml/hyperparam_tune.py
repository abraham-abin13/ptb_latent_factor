import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from train_test_rf import compute_metrics, metrics_to_df


def initialize():
    pass


def validate_best_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    probas_ = model.predict_proba(X_test)[:, 1]

    metrics_results = compute_metrics(y_test, y_pred, probas_)
    metrics_df = metrics_to_df(0, metrics_results)
    model_params = model.get_params()

    return metrics_results, metrics_df, model_params


def create_held_out(X_mat, y_labels, full_df, test_size=0.20):
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    train_ind, test_ind = next(splitter.split(X_mat, y_labels))

    X_train = X_mat[train_ind]
    X_test = X_mat[test_ind]
    y_train = y_labels[train_ind]
    y_test = y_labels[test_ind]
    annotated_df = full_df.copy()
    annotated_df.loc[train_ind, 'partition'] = 'grid_cv'
    annotated_df.loc[test_ind, 'partition'] = 'held_out'

    return X_train, y_train, X_test, y_test, annotated_df
