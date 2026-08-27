# -*- coding: utf-8 -*-
"""
Created on Wed Apr 30 12:51:47 2025

@author: htakasuka
"""
import analysis_xgboost as a_xg
import analysis_conditions_binary as analysis
import bin_labs_time
import plot_latent_factors as lf
import file_format
import stratify_analysis

from typing import List, Dict
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.impute import IterativeImputer
from sklearn.metrics import confusion_matrix, mean_squared_error, auc, precision_recall_curve, f1_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, RobustScaler, MaxAbsScaler, MinMaxScaler
from sklearn.model_selection import GridSearchCV, KFold, train_test_split, RandomizedSearchCV

COND_DATA = ["2025-05-16_conditions_binary_24weeks",#"2025-06-23_cl_obvs_preconception_trimester_binned_24weeks",
             "2025-05-26_1_labs_preconception_trimester_binned_24weeks",
             "2025-04-23_conditions_binary", "2025-05-16_conditions_counts_24weeks",][0]
COMPARISON = [["term", "spontaneous"], ["indicated", "spontaneous"], ["term", "indicated"]][0]
NUM_KFOLD = 5
NUM_PCA = 8
DEM_COLS_CATEGORIES = ["MATEDUC_simplified", "INSPRIVATE"]


def main() -> None:
    cohort, birth_column_names, phecodes_key = obtain_data(drop_sparse_data=True, zipcodes=True)

    print("processing input data")
    X_int_categories = get_input_data(cohort, birth_column_names)
    print("processed input data")
    print(list(X_int_categories.columns)[:10])
    print(X_int_categories.head())


    y_int_categories, y_le = preprocess_categorical_column(cohort, col="stratify group", le_classes=np.array(COMPARISON))#y.unique())
    y_classes = y_le.classes_

    params = obtain_hyperparams(COND_DATA)
    params={"l1_ratio": 0.5, "C": 0.2}
    xg_outputs, models = run_elasticnet(X_int_categories, y_int_categories, y_classes, params)
    for model in models:
        coefs = pd.Series(model.coef_.squeeze(), index=X_int_categories.columns).sort_values(ascending=False)
        print(analysis.convert_phecode_to_phenotype(coefs)["feature importance"].head(7))
    plot_precision_recall(xg_outputs.y_prob, xg_outputs.y_actual, param=params)

    test_set = cohort.iloc[np.array_split(xg_outputs.y_actual, NUM_KFOLD)[0]].copy()
    test_set['prediction'] = y_le.inverse_transform(list(np.array_split(xg_outputs.y_predict, NUM_KFOLD)[0]))

    test_set_correct_prediction = test_set[(test_set.prediction==COMPARISON[1]) & (test_set["stratify group"]==COMPARISON[1])]
    test_set_correct_prediction_phenotypes = analysis.convert_phecode_to_phenotype(test_set_correct_prediction[analysis.get_phecode_columns(test_set_correct_prediction)].T)
    sum_individuals_phe_counts = analysis.get_df_numeric_cols(test_set_correct_prediction_phenotypes).sum(axis=1)
    #print(sum_individuals_phe_counts.sort_values(ascending=False).head(20))
    #test_set.to_csv("jello.csv")
    #y_le.inversetransform()
    plt.show()
    
    
def obtain_data(omop_file=COND_DATA, drop_sparse_data=False, zipcodes=False):
    #TODO: time this
    if isinstance(omop_file, list):
        omop_data_list = []
        for file in omop_file:
            omop_data_list.append(pd.read_csv(f"{lf.set_base_directory()}/data/{file}.csv"))
        omop_df = omop_data_list[0]
        for i in range(1, len(omop_data_list)):
            omop_df = analysis.merge_births_conds(omop_df, omop_data_list[i], join='outer')
            if "conditions" not in omop_file[i]:
                scaler = sklearn.preprocessing.MinMaxScaler()
                #scaler = sklearn.preprocessing.RobustScaler(quantile_range=(5.0, 95.0), with_centering=False)
                omop_df = pd.DataFrame(scaler.fit_transform(omop_df), columns=omop_df.columns, index=omop_df.index)

        omop_df = omop_df.reset_index(names='person_id')
    else:
        omop_df = pd.read_csv(f"{lf.set_base_directory()}/data/{omop_file}.csv")
    cohort, birth_column_names, phecodes_key = analysis.obtain_data(births_file=f"{lf.DIRECTORY}/data/2025-12-01_births.csv",
                                                                    cond_df=omop_df, zipcodes=zipcodes)
    print("cohort shpae", cohort.shape)
    cohort = stratify_analysis.add_spont_ind_term_column(cohort)
    cohort = analysis.add_maternal_edu_simplified_column(cohort)
    cohort = cohort[(cohort["stratify group"] == COMPARISON[0]) | (cohort["stratify group"] == COMPARISON[1])]
    cohort = analysis.insert_spline_in_df(cohort, "MATAGE")
    if drop_sparse_data:
        cohort = drop_sparse(cohort)
    return cohort, birth_column_names, phecodes_key


def drop_sparse(cohort: pd.DataFrame) -> pd.DataFrame:
    x = get_input_data(cohort, impute=False)
    cohort["num_labs"] = len(x.T) - x.isnull().sum(axis=1)
    less_than_10_labs_in_bin_bool = len(cohort) - x.isnull().sum(axis=0) < 1000
    less_than_10_labs_in_bin_list = less_than_10_labs_in_bin_bool.index[less_than_10_labs_in_bin_bool == True].tolist()
    cohort = cohort.drop(columns=less_than_10_labs_in_bin_list)
    cohort = cohort[cohort.num_labs > 500]
    return cohort.drop(columns=["num_labs"])


def preprocess_categorical_column(df: pd.DataFrame, col, le_classes=None):
    le = sklearn.preprocessing.LabelEncoder()
    cols_dict = {}
    if le_classes is not None:
        le.classes_ = le_classes
    else:
        x_label_object = le.fit(df[col])
    x_int_categories = le.transform(df[col])
    cols_dict[f"{col}_int"] = x_int_categories
    return x_int_categories, le


def get_input_data(cohort: pd.DataFrame, birth_column_names=None, impute=True) -> pd.DataFrame:
    if not birth_column_names:
        with file_format.HiddenPrints():
            _, birth_column_names, _ = obtain_data(COND_DATA, drop_sparse_data=False)
    dummies_cols = []
    for col in DEM_COLS_CATEGORIES:
        #print(type(pd.get_dummies(cohort[col])), type(cohort))
        one_hot = pd.get_dummies(cohort[col])
        cohort = pd.concat([one_hot, cohort], axis=1)
        dummies_cols += list(one_hot.columns)
    #if "P636.2" in cohort.columns:
        #x = cohort[["MATAGE"] + dummies_cols + analysis.get_phecode_columns(cohort)]
        #x = x.drop(columns=["P636.2"]) #early onset of delivery
    birth_column_names.remove("MATAGE")
    x = cohort.drop(columns=birth_column_names+["stratify group", "MATEDUC_simplified"])
    try:
        x = x.drop(columns='person_id.1')
        x = x.drop(columns='Unnamed: 0')
    except:
        pass
    x = x.dropna(axis=1, how='all')
    if impute:
        imp_mean = IterativeImputer(random_state=0, n_nearest_features=50, initial_strategy='median', skip_complete=True)
        x_np = imp_mean.fit_transform(x)
        return pd.DataFrame(x_np, columns=x.columns, index=x.index)
    else:
        return x


def run_PCA(x: pd.DataFrame):
    X = remove_outliers(x)
    X_np = RobustScaler().fit_transform(X)
    pca = PCA(n_components=20)
    pca.fit(np.nan_to_num(X_np))
    X_pca = pca.fit_transform(np.nan_to_num(X_np))
    print("Explained variance:", pca.explained_variance_ratio_)
    cols_components = [f"PCA_{i}" for i in range(1, 20 + 1)]
    components_df = pd.DataFrame(X_pca, columns=cols_components)
    weights = pca.components_

    weights_df = pd.DataFrame(weights, columns=X.columns)
    # weights.shape
    for i in range(3):
        print(f"\n top weights, PC{i + 1}")
        print(weights_df.iloc[i].sort_values(ascending=False, key=abs).head(7))
    return components_df

def remove_outliers(df) -> pd.DataFrame:
    lb = df.quantile(0.01, numeric_only=True)
    ub = df.quantile(0.99, numeric_only=True)
    df_new = df[(df < ub) & (df > lb)]
    return df_new

def obtain_hyperparams(data=COND_DATA) -> Dict:
    if data == ["2025-05-16_conditions_binary_24weeks", "2025-05-26_1_labs_preconception_trimester_binned_24weeks"]:
        #params= {'colsample_bylevel': 0.7355921489977921, 'max_delta_step': 3, 'max_depth': 10, 'objective': 'binary:logistic', 'reg_alpha': 2.7176417771079846, 'reg_lambda': 0.4338608902922598, 'seed': 44, 'subsample': 0.6078952747117806}
        params = {'colsample_bylevel': 0.5361065293305725, 'max_delta_step': 4, 'max_depth': 4, 'objective': 'binary:logistic', 'reg_alpha': 1.5251510871304634, 'reg_lambda': 0.2148176394142236, 'seed': 44, 'subsample': 0.7074192344647419}
        #params = {"objective": "binary:logistic"}
    elif data == ["2025-05-16_conditions_binary_24weeks","2025-06-23_cl_obvs_preconception_trimester_binned_24weeks"]:
        #params = {'colsample_bylevel': 0.588465968770457, 'max_delta_step': 7, 'max_depth': 9, 'objective': 'binary:logistic', 'reg_alpha': 3.396111963327609, 'seed': 44, 'subsample': 0.887551609721025}
        params = {'gamma': 2, 'reg_alpha': 2}
    elif data == "2025-05-16_conditions_binary_24weeks":
        #params = {'gamma': 2, 'reg_alpha': 2}
        params = {"objective": "binary:logistic"}
    else:
        params = {"objective": "binary:logistic"}
    return params

def run_elasticnet(X_int_categories, y_int_categories, y_classes, params=None):
    models = []
    outputs_kfolds = []
    rng = np.random.RandomState(31337)
    kf = KFold(n_splits=NUM_KFOLD, shuffle=True, random_state=rng)
    for kf_index, (train_index, test_index) in enumerate(kf.split(X_int_categories)):
        x_train = X_int_categories.to_numpy()[train_index]
        x_test = X_int_categories.to_numpy()[test_index]
        y_train, y_test = y_int_categories[train_index], y_int_categories[test_index]
        if params:
            en_model = LogisticRegression(penalty='elasticnet', solver='saga', **params).fit(x_train, y_train)
        else:
            if 0:
                param_dist = {
                    #'alpha': np.linspace(0.001, 10, 100),
                    'l1_ratio': np.linspace(0.0, 1.0, 100)
                }
                en_model = RandomizedSearchCV(LogisticRegression(penalty='elasticnet', solver='saga'), param_dist, n_iter=50, cv=5,
                                                   scoring='neg_mean_squared_error', random_state=42)
                en_model.fit(x_train, y_train)
                print("Best parameters from random search:", en_model.best_params_)
        y_predict = en_model.predict(x_test)
        #y_predict = np.where(np.array(y_prob) > 0.5, 1, 0 )

        actuals = y_int_categories[test_index]
        print(pd.DataFrame(confusion_matrix(y_test, y_predict), columns=[f"{group}_predicted" for group in y_classes],
                          index=[f"{group}_actual" for group in y_classes]))
        print("precision", sklearn.metrics.precision_score(y_test, y_predict), "recall", sklearn.metrics.recall_score(y_test, y_predict))

        print(f"average train precision score : {average_precision_score(y_train, en_model.predict(x_train))}")
        print(f"average test precision score : {average_precision_score(y_test, y_predict)}\n")
        this_data = pd.DataFrame({"y_predict": y_predict, "y_actual": actuals,
                             "test_indices": test_index, 
                             "y_prob": en_model.predict_proba(x_test)[:, 1]})
        outputs_kfolds.append(this_data)
        models.append(en_model)
    print("train", len(train_index), "test", len(test_index))
    return pd.concat(outputs_kfolds), models


def plot_precision_recall(y_prob_kfolds, y_actual_kfolds, param=None, ax=None):
    if not ax:
        f, ax = plt.subplots(1, 1)
    y_prob_kfolds_list = np.array_split(y_prob_kfolds, NUM_KFOLD)
    y_actual_kfolds_list = np.array_split(y_actual_kfolds, NUM_KFOLD)
    auc_kfolds = []
    recall_kfolds = []
    precision_kfolds = []
    recall_interpolate = np.linspace(0, 1, 100)
    precision_interpolate_kfolds = []
    for i in range(NUM_KFOLD):
        precision, recall, _ = precision_recall_curve(y_actual_kfolds_list[i],
                                                      y_prob_kfolds_list[i])
        auc = average_precision_score(y_actual_kfolds_list[i], y_prob_kfolds_list[i])
        auc_kfolds.append(auc)
        recall_kfolds.append(recall)
        precision_kfolds.append(precision)
        precision_interpolate_kfolds.append(np.interp(recall_interpolate, recall[::-1], precision[::-1]))
        lab = f'{i+1} fold AUC=%.2f' % (auc)
        alpha = 0.3
        # if label == "median": alpha = 1
        ax.step(recall, precision, label=lab, color='black', alpha=alpha, where='mid', lw=1)

    y_real = np.concatenate(y_actual_kfolds_list)
    y_proba = np.concatenate(y_prob_kfolds_list)

    precision, recall, _ = precision_recall_curve(y_real, y_proba)

    ax.plot(recall, precision,  # color='b',
            label=r'Precision-Recall (AUC = %0.2f)' % (average_precision_score(y_real, y_proba)),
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
    ax.legend(loc='upper right', fontsize='small')
    ax.set_title(
        f'Predicting {COMPARISON[1]} from {COMPARISON[0]}, {NUM_KFOLD} kfold splits\n {COND_DATA}\n {param}')


if __name__ == "__main__":
    main()
