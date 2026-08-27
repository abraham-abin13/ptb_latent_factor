"""
Created on Feb 26 2026

@author: htakasuka
"""
import matplotlib.pyplot as plt
import numpy as np

import analysis_conditions_binary as analysis
import analysis_xgboost as axg

import os
import sys

COND_DATA = ["2025-12-11_conditions_binary_24weeks",
             "2025-05-16_conditions_binary_24weeks",#"2025-06-23_cl_obvs_preconception_trimester_binned_24weeks",
             "2025-05-26_1_labs_preconception_trimester_binned_24weeks",
             "2025-04-23_conditions_binary", "2025-05-16_conditions_counts_24weeks",][0]
COMPARISON = [["term", "spontaneous"], ["spontaneous", "term"], ["indicated", "spontaneous"], ["term", "indicated"],
              ["term", "preterm"]][0]
DELIVERY_PHENOTYPES = ['Persons encountering health services in circumstances related to reproduction',
 'Late pregnancy and failed induction', 'Early onset of delivery', 'Normal delivery']
DELIVERY_CODES = ["P636.2", "P650.0", "P645.0"]
NUM_KFOLD = 5
ZIPCODES = False


def main() -> None:
    cohort, birth_column_names, phecodes_key = axg.obtain_data(drop_sparse_data=False, zipcodes=ZIPCODES)
    X_int_categories = axg.get_input_data(cohort, birth_column_names)

    y_int_categories, y_le = axg.preprocess_categorical_column(cohort.loc[X_int_categories.index, :],
                                                           comparison=COMPARISON)  # y.unique())
    y_classes = y_le.classes_

    params = axg.obtain_hyperparams(COND_DATA)
    xg_outputs, models = axg.run_xgb(X_int_categories, y_int_categories, y_classes, params)
    feature_importances = axg.calculate_highest_feature_importances(models[0], X_int_categories.columns)
    print(len(feature_importances))
    print(analysis.convert_phecode_to_phenotype(feature_importances).head(15))
    for num_features in (1, 5, 7, 10, 20, 50, 100, 1243):
        input_features = X_int_categories.loc[:, feature_importances.index[:num_features]]
        with HiddenPrints():
            xg_outputs, models = axg.run_xgb(input_features, y_int_categories, y_classes, params)
        y_prob_kfolds_list = np.array_split(xg_outputs.y_prob, NUM_KFOLD)
        y_actual_kfolds_list = np.array_split(xg_outputs.y_actual, NUM_KFOLD)
        y_real = np.concatenate(y_actual_kfolds_list)
        y_proba = np.concatenate(y_prob_kfolds_list)

        print(f'{num_features} features PR AUC = %0.3f' % (axg.average_precision_score(y_real, y_proba)))
        if num_features == 5:
            axg.plot_precision_recall(xg_outputs.y_prob, xg_outputs.y_actual, param=params, plot_all_kfolds=True)

    plt.show()

def plot_precision_recall(y_prob_kfolds, y_actual_kfolds, param=None, ax=None, comparison=COMPARISON):
    if not ax:
        f, ax = plt.subplots(1, 1)
        f.set_figheight(6)
        f.set_figwidth(6.5)
    y_prob_kfolds_list = np.array_split(y_prob_kfolds, NUM_KFOLD)
    y_actual_kfolds_list = np.array_split(y_actual_kfolds, NUM_KFOLD)
    auc_kfolds = []
    recall_kfolds = []
    precision_kfolds = []
    recall_interpolate = np.linspace(0, 1, 100)
    precision_interpolate_kfolds = []
    for i in range(len(y_actual_kfolds_list)):
        precision, recall, _ = axg.precision_recall_curve(y_actual_kfolds_list[i],
                                                      y_prob_kfolds_list[i])
        auc = axg.average_precision_score(y_actual_kfolds_list[i], y_prob_kfolds_list[i])
        auc_kfolds.append(auc)
        recall_kfolds.append(recall)
        precision_kfolds.append(precision)
        precision_interpolate_kfolds.append(np.interp(recall_interpolate, recall[::-1], precision[::-1]))

    y_real = np.concatenate(y_actual_kfolds_list)
    y_proba = np.concatenate(y_prob_kfolds_list)

    precision, recall, _ = axg.precision_recall_curve(y_real, y_proba)

    ax.plot(recall, precision,  # color='b',
            label=r'Precision-Recall (AUC = %0.3f)' % (axg.average_precision_score(y_real, y_proba)),
            lw=2, alpha=.8)

    mean_precision = np.interp(recall_interpolate, recall[::-1], precision[::-1])#np.mean(precision_interpolate_kfolds, axis=0)
    std_precision = np.std(precision_interpolate_kfolds, axis=0)
    precision_upper = np.minimum(mean_precision + std_precision, 1)
    precision_lower = np.maximum(mean_precision - std_precision, 0)
    ax.fill_between(recall_interpolate, precision_lower, precision_upper, color='grey', alpha=.2,
                     label=r'$\pm$ 1 std. dev.')

    ax.axhline(y=y_actual_kfolds.sum() / len(y_actual_kfolds), color='grey', linestyle='--', label='chance')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.legend(loc='best', fontsize='small')
    ax.set_title(
        f'''Predicting {comparison[1]} from {comparison[0]}, {NUM_KFOLD} kfold splits\n {COND_DATA}{["", " & zipcodes"][ZIPCODES]}{["", ", PCA"][PCA]}\n {param}''')

class HiddenPrints:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout

if __name__ == "__main__":
    main()