# -*- coding: utf-8 -*-
"""
Created on Wed Apr 30 12:51:47 2025

@author: htakasuka
"""
import analysis_conditions_binary as analysis
import bin_labs_time
import plot_latent_factors as lf
import file_format
import stratify_analysis

import os
import locale
from typing import List, Dict

try:
    # pip install -U git+https://github.com/hyperopt/hyperopt
    from hyperopt import STATUS_OK, Trials, fmin, hp, tpe, space_eval
    from hyperopt.early_stop import no_progress_loss
except ModuleNotFoundError: print("hyperopt module not imported")
try:
    #pip install git+https://github.com/hyperopt/hyperopt-sklearn worked
    #pip install hyperopt-sklearn had error AttributeError: module 'inspect' has no attribute 'getargspec'. Did you mean: 'getargs'?
    from hpsklearn import HyperoptEstimator, any_sparse_classifier, xgboost_classification
except ModuleNotFoundError: print("hpsklearn not imported")
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
try:
    import shap
except ModuleNotFoundError: print("shap not imported")
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, mean_squared_error, auc, precision_recall_curve, f1_score, average_precision_score
from sklearn.preprocessing import StandardScaler, RobustScaler, MaxAbsScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
try: import xgboost as xgb
except ModuleNotFoundError: print("xgboost not imported")

COND_DATA = ["2025-12-11_conditions_binary_24weeks",
             "2025-05-16_conditions_binary_24weeks",#"2025-06-23_cl_obvs_preconception_trimester_binned_24weeks",
             "2025-05-26_1_labs_preconception_trimester_binned_24weeks",
             "2025-04-23_conditions_binary", "2025-05-16_conditions_counts_24weeks",][3]
COMPARISON = [["term", "spontaneous"], ["spontaneous", "term"], ["indicated", "spontaneous"], ["term", "indicated"],
              ["term", "preterm"]][-1]
DELIVERY_PHENOTYPES = ['Persons encountering health services in circumstances related to reproduction',
 'Late pregnancy and failed induction', 'Early onset of delivery', 'Normal delivery']
DELIVERY_CODES = ["P636.2", "P650.0", "P645.0"]
NUM_KFOLD = 5
HYPEROPT = True
GLUCOSE_ONLY = False
PCA = 0
RUN_LF = 1
NUM_PCA = 8
DEM_COLS_CATEGORIES = ["MATEDUC_simplified", "INSPRIVATE"]
ZIPCODES = False
NULLIPAROUS_ONLY = False
DOWNSAMPLE_TERM = True



def main() -> None:
    cohort, birth_column_names, phecodes_key = obtain_data(drop_sparse_data=False, zipcodes=ZIPCODES)
    y_le=None

    if PCA:
        X_int_categories_zip = cohort.drop(columns=birth_column_names + ["stratify group", "MATEDUC_simplified"], errors='ignore')
        X_int_categories_zip = run_PCA(X_int_categories_zip)[[f"PCA_{i}" for i in range(1,NUM_PCA+1)]]
        cohort_no_zip_cols = cohort.drop(analysis.obtain_zipcode_columns(cohort), axis=1, errors='ignore')
        X_int_categories = pd.merge(get_input_data(cohort_no_zip_cols, birth_column_names), X_int_categories_zip, left_index=True, right_index=True)
        print(X_int_categories.shape, X_int_categories.columns, X_int_categories.head())
    elif RUN_LF:

        indiv_ids_axis_file = lf.set_directories()[
                                  'tensors'] + "/2025-02-27_1_person_id_infs_axis_all_term_preterm_5years_postpreg_within_5yr.csv"
        indiv_ids_axis = pd.read_csv(indiv_ids_axis_file, header=None).squeeze().to_list()
        cohort_lfs = lf.obtain_latent_factor_data("2025-02-27_1_all_term_preterm", 26)['individ']
        #cohort_lfs = pd.DataFrame(zscore(cohort_lfs, axis=0))
        cohort_lfs.index = pd.Index(indiv_ids_axis).astype('int')
        phecodes = analysis.get_phecode_columns(cohort)
        cohort = one_hot_demo(cohort)
        cohort = cohort_lfs.merge(cohort, left_index=True, right_on='person_id_inf',)
        birth_column_names.remove("MATAGE")
        if DOWNSAMPLE_TERM:
            cohort, cohort_test = reduce_term_births_to_vanderbilt_percent(cohort)
            print(len(cohort), len(cohort_test), "train test cohort sizes")
            X_int_categories_test = cohort_test.drop(columns=birth_column_names + ["stratify group", "MATEDUC_simplified"]
                                                   + phecodes)
            y_int_categories_test, y_le = preprocess_categorical_column(cohort_test.loc[X_int_categories_test.index, :],
                                                                   comparison=COMPARISON)  # y.unique())
        X_int_categories = cohort.drop(columns=birth_column_names + ["stratify group", "MATEDUC_simplified"]
                                       + phecodes)
        print(X_int_categories.head())#[:40])
        #print(list(X_int_categories.index))
    else:
        if DOWNSAMPLE_TERM:
            cohort, cohort_test = reduce_term_births_to_vanderbilt_percent(cohort)
            print(len(cohort), len(cohort_test), "train test cohort sizes")
            X_int_categories_test = get_input_data(cohort_test, birth_column_names)
            y_int_categories_test, y_le = preprocess_categorical_column(cohort_test.loc[X_int_categories_test.index, :],
                                                                   comparison=COMPARISON)  # y.unique())
        #cohort = cohort.drop(columns=["P636.2"])
        X_int_categories = get_input_data(cohort, birth_column_names)
    print(y_le)
    y_int_categories, y_le = preprocess_categorical_column(cohort.loc[X_int_categories.index, :], comparison=COMPARISON, le=y_le)#y.unique())
    print("***", y_int_categories, np.unique(y_int_categories), y_le.classes_)
    if 'preterm' in COMPARISON:
        y_classes = np.array(['term', 'preterm'])
        #y_int_categories = 1-y_int_categories
    else:
        y_classes = y_le.classes_

    params = obtain_hyperparams(COND_DATA)
    print("heyo", np.unique(y_int_categories), y_classes)
    if DOWNSAMPLE_TERM:
        print("value counts y",np.unique(y_int_categories, return_counts=True),
              np.unique(y_int_categories_test, return_counts=True))
        xg_output, xgb_model = run_xgb_no_folds(X_int_categories, y_int_categories,
                                                X_int_categories_test, y_int_categories_test, y_classes, params)
        print(xgb_model.get_xgb_params())
        plot_roc_no_folds(xg_output['y_prob'], xg_output['y_actual'], param=xgb_model.get_params())
        plot_precision_recall_no_folds(xg_output['y_prob'], xg_output['y_actual'], param=xgb_model.get_params())
    else:
        xg_outputs, models = run_xgb(X_int_categories, y_int_categories, y_classes, params)
        feature_importances = calculate_highest_feature_importances(models[0], X_int_categories.columns)
        print(analysis.convert_phecode_to_phenotype(feature_importances).head(15))

        '''x100 = shap.utils.sample(X_int_categories, 100)
        explainer_xgb = shap.Explainer(models[0], x100)
        shap_values = explainer_xgb(X_int_categories)
        shap.plots.bar(shap_values)'''

        plot_precision_recall(xg_outputs.y_prob, xg_outputs.y_actual, param=params)
        plot_roc(xg_outputs.y_prob, xg_outputs.y_actual, param=params, plot_all_kfolds=True)

        test_set = cohort.iloc[np.array_split(xg_outputs.y_actual, NUM_KFOLD)[0]].copy()
        test_set['prediction'] = y_le.inverse_transform(list(np.array_split(xg_outputs.y_predict, NUM_KFOLD)[0]))

        #test_set_correct_prediction = test_set[(test_set.prediction==COMPARISON[1]) & (test_set["stratify group"]==COMPARISON[1])]
        #test_set_correct_prediction_phenotypes = analysis.convert_phecode_to_phenotype(test_set_correct_prediction[analysis.get_phecode_columns(test_set_correct_prediction)].T)
        #sum_individuals_phe_counts = analysis.get_df_numeric_cols(test_set_correct_prediction_phenotypes).sum(axis=1)
        #print(sum_individuals_phe_counts.sort_values(ascending=False).head(20))
        #test_set.to_csv("jello.csv")
        #y_le.inversetransform()
    plt.show()
    
    
def obtain_data(omop_file=COND_DATA, drop_sparse_data=False, comparison=COMPARISON, zipcodes=False, null_only= NULLIPAROUS_ONLY):
    if isinstance(omop_file, list):
        omop_data_list = []
        for file in omop_file:
            omop_data_list.append(pd.read_csv(f"{lf.set_base_directory()}/data/{file}.csv"))
        omop_df = omop_data_list[0]
        for i in range(1, len(omop_data_list)):
            omop_df = analysis.merge_births_conds(omop_df, omop_data_list[i], join='outer')
            if "conditions" not in omop_file[i]:
                scaler = sklearn.preprocessing.MinMaxScaler()
                # scaler = sklearn.preprocessing.RobustScaler(quantile_range=(5.0, 95.0), with_centering=False)
                omop_df = pd.DataFrame(scaler.fit_transform(omop_df), columns=omop_df.columns, index=omop_df.index)

        omop_df = omop_df.reset_index(names='person_id')
    else:
        omop_df = pd.read_csv(f"{lf.set_base_directory()}/data/{omop_file}.csv")
    cohort, birth_column_names, phecodes_key, filename = analysis.obtain_data(base_directory=lf.set_base_directory(),
        #births_file=f"{analysis.DIRECTORY}/data/2023-04-26_births.csv",
        births_file=f"{lf.set_base_directory()}/data/2023-03-26_pdk_from_pdb_and_2025-09-25_pdb_extract.csv",
        cond_df=omop_df, zipcodes=zipcodes)
    print("cohort shpae", cohort.shape)
    cohort = stratify_analysis.add_spont_ind_term_column(cohort)
    cohort = analysis.add_maternal_edu_simplified_column(cohort)
    cohort = analysis.insert_spline_in_df(cohort, "MATAGE")
    if "preterm" not in comparison:
        cohort = cohort[(cohort["stratify group"] == comparison[0]) | (cohort["stratify group"] == comparison[1])]
    if drop_sparse_data:
        cohort = drop_sparse(cohort)
    if null_only:
        cohort = cohort[cohort.PARA==0]
    return cohort, birth_column_names, phecodes_key


def clean_data_run_xgb(cohort: pd.DataFrame, comparison=COMPARISON):

    _, birth_column_names, phecodes_key = analysis.obtain_data(
        births_file=f"{analysis.DIRECTORY}/data/2023-04-26_births.csv")

    y_int_categories, y_le = preprocess_categorical_column(cohort, col="stratify group",
                                                                le_classes=np.array(comparison))  # y.unique())
    X_int_categories = get_input_data(cohort, birth_column_names,)
    y_classes = y_le.classes_

    params = obtain_hyperparams(COND_DATA)
    xg_outputs, models = run_xgb(X_int_categories, y_int_categories, y_classes, params)
    return xg_outputs, models, params


def drop_sparse(cohort: pd.DataFrame) -> pd.DataFrame:
    x = get_input_data(cohort)
    cohort["num_labs"] = len(x.T) - x.isnull().sum(axis=1)
    less_than_10_labs_in_bin_bool = len(cohort) - x.isnull().sum(axis=0) < 1000
    less_than_10_labs_in_bin_list = less_than_10_labs_in_bin_bool.index[less_than_10_labs_in_bin_bool == True].tolist()
    cohort = cohort.drop(columns=less_than_10_labs_in_bin_list)
    cohort = cohort[cohort.num_labs > 5000]
    return cohort.drop(columns=["num_labs"])


def preprocess_categorical_column(df: pd.DataFrame, col=None, le_classes=None, comparison=COMPARISON, le=None):
    if col is None:
        if "preterm" in comparison:
            col = "preterm"
        else:
            col = "stratify group"
    if comparison is not None:
        if "preterm" in comparison:
            le_classes = np.array([0, 1])
            #le_classes = np.array(df[col].unique())
        else:
            le_classes = np.array(comparison)
    if le_classes is None:
        raise ValueError("*** update this function to put remove le classes variable for comparison")
    if le is None:
        le = sklearn.preprocessing.LabelEncoder()
    cols_dict = {}
    if le_classes is not None:
        le.classes_ = le_classes
    else:
        le = le.fit(df[col])
    x_int_categories = le.transform(df[col])
    cols_dict[f"{col}_int"] = x_int_categories
    return x_int_categories, le


def get_input_data(cohort: pd.DataFrame, birth_column_names=None) -> pd.DataFrame:
    if not birth_column_names:
        with file_format.HiddenPrints():
            _, birth_column_names, _ = obtain_data(COND_DATA, drop_sparse_data=False)
    cohort = one_hot_demo(cohort)
    try:
        birth_column_names.remove("MATAGE")
    except ValueError: pass
    x = cohort.drop(columns=birth_column_names+["stratify group", "MATEDUC_simplified"]+DELIVERY_CODES, errors='ignore')
    try:
        x = x.drop(columns='person_id.1')
        x = x.drop(columns='Unnamed: 0')
    except:
        pass
    return x


def one_hot_demo(cohort: pd.DataFrame) -> pd.DataFrame:
    for col in DEM_COLS_CATEGORIES:
        #print(type(pd.get_dummies(cohort[col])), type(cohort))
        one_hot = pd.get_dummies(cohort[col])
        cohort = pd.concat([one_hot, cohort], axis=1)
    return cohort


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
        print(analysis.convert_phecode_to_phenotype(weights_df).iloc[i].sort_values(ascending=False, key=abs).head(7))
    return components_df


def remove_outliers(df) -> pd.DataFrame:
    lb = df.quantile(0.01, numeric_only=True)
    ub = df.quantile(0.99, numeric_only=True)
    df_new = df[(df < ub) & (df > lb)]
    return df_new


def obtain_hyperparams(data=COND_DATA) -> Dict:
    if data == ["2025-05-16_conditions_binary_24weeks", "2025-05-26_1_labs_preconception_trimester_binned_24weeks"]:
        #params= {'colsample_bylevel': 0.7355921489977921, 'max_delta_step': 3, 'max_depth': 10, 'objective': 'binary:logistic', 'reg_alpha': 2.7176417771079846, 'reg_lambda': 0.4338608902922598, 'seed': 44, 'subsample': 0.6078952747117806}
        params = {'colsample_bylevel': 0.536, 'max_delta_step': 4, 'max_depth': 4, 'objective': 'binary:logistic', 'reg_alpha': 1.5251510871304634, 'reg_lambda': 0.2148176394142236, 'seed': 44, 'subsample': 0.7074192344647419}
        #params = {"objective": "binary:logistic"}
        params = {'colsample_bylevel': 0.956, 'gamma': 5.035, 'max_delta_step': 6, 'objective': 'binary:logistic', 'reg_alpha': 4.435385805371012, 'reg_lambda': 0.5664633947687968, 'seed': 44}
    elif data == ["2025-05-16_conditions_binary_24weeks","2025-06-23_cl_obvs_preconception_trimester_binned_24weeks"]:
        params = {'colsample_bylevel': 0.54, 'gamma': 2.45, 'max_delta_step': 8, 'objective': 'binary:logistic', 'reg_alpha': 6.9, 'reg_lambda': 0.75}
        #params = {'gamma': 2, 'reg_alpha': 3.4}
    elif data == "2025-05-16_conditions_binary_24weeks":
        #params = {'gamma': 2, 'reg_alpha': 2}
        params = {"objective": "binary:logistic"}
        params = {'colsample_bylevel': 0.54, 'gamma': 2.45, 'max_delta_step': 8, 'objective': 'binary:logistic',
                  'reg_alpha': 6.9, 'reg_lambda': 0.75}
        if ZIPCODES:
            params = {"objective": "binary:logistic"}
    elif data == "2025-12-11_conditions_binary_24weeks":
        # this is just copying above which seems to do better than default params, did not actually run hyperopt
        params = {'colsample_bylevel': 0.54, 'gamma': 2.45, 'max_delta_step': 8, 'objective': 'binary:logistic',
                  'reg_alpha': 6.9, 'reg_lambda': 0.75}
        if ZIPCODES:
            params = {"objective": "binary:logistic"}
            params = {'colsample_bylevel': 0.5973978852839881, 'gamma': 4.878582225858507, 'max_delta_step': np.int64(6), 'objective': 'binary:logistic', 'reg_lambda': 0.9527784982328789, 'seed': 44}
        if PCA:
            params = {"objective": "binary:logistic"}
            params = {'colsample_bylevel': 0.54, 'gamma': 2.45, 'max_delta_step': 8, 'objective': 'binary:logistic',
                      'reg_alpha': 6.9, 'reg_lambda': 0.75}
    elif data =="2025-04-23_conditions_binary" and not RUN_LF:
        params={'colsample_bylevel': 0.9565708718973911, 'gamma': 5.224945672730822, 'max_delta_step': 1, 'objective': 'binary:logistic', 'reg_lambda': 0.7785810882304192, 'seed': 44}
    elif RUN_LF:
        # this is just copying above which seems to do better than default params, did not actually run hyperopt
        params = {'colsample_bylevel': 0.9565708718973911, 'gamma': 5.224945672730822, 'max_delta_step': 1,
                  'objective': 'binary:logistic', 'reg_lambda': 0.7785810882304192, 'seed': 44}
        #params = {"objective": "binary:logistic"}
    else:
        params = {"objective": "binary:logistic"}
    return params


def run_xgb(X_int_categories, y_int_categories, y_classes, params=None, hyperopt=HYPEROPT):
    models = []
    outputs_kfolds = []
    rng = np.random.RandomState(31337)
    kf = StratifiedKFold(n_splits=NUM_KFOLD, shuffle=True, random_state=rng)
    for kf_index, (train_index, test_index) in enumerate(kf.split(X_int_categories, y_int_categories)):
        x_train = X_int_categories.to_numpy()[train_index]
        x_test = X_int_categories.to_numpy()[test_index]
        y_train, y_test = y_int_categories[train_index], y_int_categories[test_index]
        if hyperopt:
            print('hello please update')
        else:
            if params:
                print("ytrain", y_train)
                xgb_model = xgb.XGBClassifier(n_jobs=1, **params).fit(x_train, y_train)
            else:
                xgb_model = xgb.XGBClassifier(n_jobs=1).fit(x_train, y_train)
        y_predict = xgb_model.predict(x_test)
        actuals = y_int_categories[test_index]
        print(pd.DataFrame(confusion_matrix(y_test, y_predict), columns=[f"{group}_predicted" for group in y_classes],
                          index=[f"{group}_actual" for group in y_classes]))
        print("precision", sklearn.metrics.precision_score(y_test, y_predict), "recall", sklearn.metrics.recall_score(y_test, y_predict))
        print(f"average train precision score : {average_precision_score(y_train, xgb_model.predict(x_train))}")
        print(f"average test precision score : {average_precision_score(y_test, y_predict)}\n")
        this_data = pd.DataFrame({"y_predict": y_predict, "y_actual": actuals,
                             "test_indices": test_index, 
                             "y_prob": xgb_model.predict_proba(x_test)[:, 1]})
        outputs_kfolds.append(this_data)
        models.append(xgb_model)
    print("train", len(train_index), "test", len(test_index))
    return pd.concat(outputs_kfolds), models

def run_xgb_no_folds(x_train, y_train, x_test, y_test,
            y_classes, params=None, hyperopt=HYPEROPT):
    x_train, x_test, = x_train.to_numpy(), x_test.to_numpy(),
    locale.setlocale(locale.LC_NUMERIC, 'C')
    if hyperopt:
        space = {
            "max_depth": hp.randint('max_depth', 98),
            "min_child_weight": hp.quniform('min_child_weight', 1, 25, 5),
            # min samples*wt require at node for split
            "subsample": hp.uniform('subsample', 0.5, 1),
            "colsample_bytree": hp.uniform('colsample_bytree', 0.5, 1),
            "eta": 2*hp.loguniform('eta', np.log(0.0001), np.log(0.2)),
            "gamma": 2*hp.loguniform('gamma', np.log(0.0001), np.log(0.2)),
            "alpha": 2*hp.loguniform('alpha', np.log(0.00010), np.log(0.4)),
            "lambda": 2*hp.loguniform('lambda', np.log(0.0001), np.log(0.4)),
            'booster': 'gbtree',
            'verbosity': 0,
            'seed': 3257,
            'objective': 'binary:logistic',
            "num_boost_rounds": hp.quniform('n_estimators', 3, 75, 2),
            'scale_pos_weight': np.sum(y_train == 0) / np.sum(y_train == 1),
            'eval_metric': 'aucpr' #mean average precision
        }
        '''estim = HyperoptEstimator(classifier=xgboost_classification('my_clf'), max_evals=15,
                                      algo=tpe.suggest, **space)

        estim.fit(x_train, y_train)
        xgb_model = estim.best_model()['learner']'''
        dtrain_clf = xgb.DMatrix(x_train, label=y_train, enable_categorical=True)
        def xgb_objective(space):
            optim_xgb = xgb.cv(space,
                         dtrain=dtrain_clf,
                         num_boost_round=100,
                         nfold=3,
                         stratified=True,
                         early_stopping_rounds=20,)
            return {'loss': -1*optim_xgb[f'test-aucpr-mean'].values[-1],
            f'test_mean_aucpr': -1*optim_xgb[f'test-aucpr-mean'].values[-1],
            f'test_std_aucpr': -1*optim_xgb[f'test-aucpr-std'].values[-1],
            f'train_mean_aucpr': -1*optim_xgb[f'train-aucpr-mean'].values[-1],
            f'train_std_aucpr': -1*optim_xgb[f'train-aucpr-std'].values[-1], 'status': STATUS_OK,}

        trials = Trials()
    
        best_hyperparams = fmin(fn=xgb_objective, space=space,algo=tpe.suggest,max_evals=500,trials=trials,
                                return_argmin=False, early_stop_fn=no_progress_loss(10))

        xgb_model = xgb.XGBClassifier(n_jobs=1, **best_hyperparams).fit(x_train, y_train)
    else:
        if params is None: params = {}
        params['scale_pos_weight'] = np.sum(y_train == 0)/np.sum(y_train == 1)
        print(params)
        xgb_model = xgb.XGBClassifier(**params).fit(x_train, y_train)
    y_predict = xgb_model.predict(x_test)
    print(pd.DataFrame(confusion_matrix(y_test, y_predict), columns=[f"{group}_predicted" for group in y_classes],
                      index=[f"{group}_actual" for group in y_classes]))
    print("precision", sklearn.metrics.precision_score(y_test, y_predict), "recall", sklearn.metrics.recall_score(y_test, y_predict))
    print(f"average train precision score : {average_precision_score(y_train, xgb_model.predict(x_train))}")
    print(f"average test precision score : {average_precision_score(y_test, y_predict)}\n")
    this_data = pd.DataFrame({"y_predict": y_predict, "y_actual": y_test,
                         "y_prob": xgb_model.predict_proba(x_test)[:, 1]})
    print("train", len(y_train), "test", len(y_test))
    return this_data, xgb_model


def xgb_objective_x(space, dtrain_clf):
    results = xgb.cv(space,
                     dtrain=dtrain_clf,  # DMatrix (xgboost specific)
                     num_boost_round=500,
                     nfold=5,
                     stratified=True,
                     early_stopping_rounds=20,
                     metrics=['logloss', 'auc', 'aucpr', 'error'])

    best_score = results['test-auc-mean'].max()
    return {'loss': -best_score, 'status': STATUS_OK}


def plot_precision_recall(y_prob_kfolds, y_actual_kfolds, param=None, ax=None, comparison=COMPARISON, plot_all_kfolds=False):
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
    for i in range(NUM_KFOLD):
        precision, recall, _ = precision_recall_curve(y_actual_kfolds_list[i],
                                                      y_prob_kfolds_list[i])
        auc = average_precision_score(y_actual_kfolds_list[i], y_prob_kfolds_list[i])
        auc_kfolds.append(auc)
        recall_kfolds.append(recall)
        precision_kfolds.append(precision)
        precision_interpolate_kfolds.append(np.interp(recall_interpolate, recall[::-1], precision[::-1]))
        if plot_all_kfolds:
            lab = f'{i+1} fold AUC=%.2f' % (auc)
            alpha = 0.3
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
    ax.legend(loc='best', fontsize='small')
    ax.set_title(
        f'''Predicting {comparison[1]} from {comparison[0]}, {NUM_KFOLD} kfold splits{["", ", latent factor weights"]
        [RUN_LF]}\n {COND_DATA}{["", " & zipcodes"][ZIPCODES]}{["", ", PCA"][PCA]}{['', ', nulliparous only'][NULLIPAROUS_ONLY]}\n {param}''')

def plot_precision_recall_no_folds(y_proba, y_actual, param=None, ax=None, comparison=COMPARISON):
    if not ax:
        f, ax = plt.subplots(1, 1)
        f.set_figheight(6)
        f.set_figwidth(6.5)
    precision, recall, _ = precision_recall_curve(y_actual, y_proba)
    auc = average_precision_score(y_actual, y_proba)

    ax.plot(recall, precision,  # color='b',
            label=r'Precision-Recall (AUC = %0.2f)' % (average_precision_score(y_actual, y_proba)),
            lw=2, alpha=.8)

    ax.axhline(y=y_actual.sum() / len(y_actual), color='grey', linestyle='--', label='chance')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.legend(loc='best', fontsize='small')
    ax.set_title(
        f'''Predicting {comparison[1]} from {comparison[0]}, {["", ", latent factor weights"]
        [RUN_LF]}\n {COND_DATA}{["", " & zipcodes"][ZIPCODES]}{["", ", PCA"][PCA]}{['', ', nulliparous only'][NULLIPAROUS_ONLY]}\n {param}''')
    plt.savefig(str(lf.set_base_directory())+f"/images/precision_recall{['', '_latent factor weights'][RUN_LF]}.png")

def plot_roc(y_prob_kfolds, y_actual_kfolds, param=None, ax=None, comparison=COMPARISON, plot_all_kfolds=False):
    if not ax:
        f, ax = plt.subplots(1, 1)
        f.set_figheight(6)
        f.set_figwidth(6.5)
    y_prob_kfolds_list = np.array_split(y_prob_kfolds, NUM_KFOLD)
    y_actual_kfolds_list = np.array_split(y_actual_kfolds, NUM_KFOLD)
    auc_kfolds = []
    fpr_kfolds = []
    tpr_kfolds = []
    fpr_interpolate = np.linspace(0, 1, 100)
    tpr_interpolate_kfolds = []
    for i in range(NUM_KFOLD):
        fpr, tpr, _ = sklearn.metrics.roc_curve(y_actual_kfolds_list[i],
                                                      y_prob_kfolds_list[i])
        auc = sklearn.metrics.roc_auc_score(y_actual_kfolds_list[i], y_prob_kfolds_list[i])
        auc_kfolds.append(auc)
        fpr_kfolds.append(fpr)
        tpr_kfolds.append(tpr)
        tpr_interpolate_kfolds.append(np.interp(fpr_interpolate, fpr[::-1], tpr[::-1]))
        if plot_all_kfolds:
            lab = f'{i+1} fold AUC=%.2f' % (auc)
            alpha = 0.3
            ax.step(fpr, tpr, label=lab, color='black', alpha=alpha, where='mid', lw=1)

    y_real = np.concatenate(y_actual_kfolds_list)
    y_proba = np.concatenate(y_prob_kfolds_list)

    fpr, tpr, _ = sklearn.metrics.roc_curve(y_real, y_proba)

    ax.plot(fpr, tpr,  # color='b',
            label=r'AUC = %0.2f' % (sklearn.metrics.roc_auc_score(y_real, y_proba)),
            lw=2, alpha=.8)

    mean_tpr = np.interp(fpr_interpolate, fpr[::-1], tpr[::-1])#np.mean(tpr_interpolate_kfolds, axis=0)
    std_tpr = np.std(tpr_interpolate_kfolds, axis=0)
    tpr_upper = np.minimum(mean_tpr + std_tpr, 1)
    tpr_lower = np.maximum(mean_tpr - std_tpr, 0)
    #ax.fill_between(fpr_interpolate, tpr_lower, tpr_upper, color='grey', alpha=.2, label=r'$\pm$ 1 std. dev.')

    ax.plot([0, 1],[0, 1], color='grey', linestyle='--', label='chance')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='best', fontsize='small')
    ax.set_title(
        f'''Predicting {comparison[1]} from {comparison[0]}, {NUM_KFOLD} kfold splits{["", ", latent factor weights"]
        [RUN_LF]}\n {COND_DATA}{["", " & zipcodes"][ZIPCODES]}{["", ", PCA"][PCA]}{['', ', nulliparous only'][NULLIPAROUS_ONLY]}\n {param}''')

def plot_roc_no_folds(y_prob, y_actual, param=None, ax=None, comparison=COMPARISON):
    if not ax:
        f, ax = plt.subplots(1, 1)
        f.set_figheight(6)
        f.set_figwidth(6.5)
    fpr_interpolate = np.linspace(0, 1, 100)

    fpr, tpr, _ = sklearn.metrics.roc_curve(y_actual, y_prob)

    ax.plot(fpr, tpr,  # color='b',
            label=r'0.1 held out AUC = %0.2f' % (sklearn.metrics.roc_auc_score(y_actual, y_prob)),
            lw=2, alpha=.8)

    ax.plot([0, 1],[0, 1], color='grey', linestyle='--', label='chance')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='best', fontsize='small')
    ax.set_title(
        f'''Predicting {comparison[1]} from {comparison[0]}, {["", ", latent factor weights"]
        [RUN_LF]}\n {COND_DATA}{["", " & zipcodes"][ZIPCODES]}{["", ", PCA"][PCA]}{['', ', nulliparous only'][NULLIPAROUS_ONLY]}\n {param}''')
    plt.savefig(str(lf.set_base_directory())+f"/images/roc{['', '_latent factor weights'][RUN_LF]}.png")


def calculate_average_precision(y_prob_kfolds, y_actual_kfolds,) -> np.array:
    y_prob_kfolds_list = np.array_split(y_prob_kfolds, NUM_KFOLD)
    y_actual_kfolds_list = np.array_split(y_actual_kfolds, NUM_KFOLD)
    y_real = np.concatenate(y_actual_kfolds_list)
    y_proba = np.concatenate(y_prob_kfolds_list)
    recall_interpolate = np.linspace(0, 1, 100)
    precision, recall, _ = precision_recall_curve(y_real, y_proba)
    mean_precision = np.interp(recall_interpolate, recall[::-1],
                               precision[::-1])  # np.mean(precision_interpolate_kfolds, axis=0)
    return precision, recall, mean_precision

def reduce_term_births_to_vanderbilt_percent(cohort_latent_factors):
    train90_ids = pd.read_csv(str(lf.set_base_directory())+"/data/train90percent_downsampled-term_person_ids_inf.csv")
    test10_ids = pd.read_csv(str(lf.set_base_directory())+"/data/test10percent_downsampled-term_person_ids_inf.csv")
    train_df = cohort_latent_factors[cohort_latent_factors.person_id_inf.isin(list(train90_ids.x))]
    test_df = cohort_latent_factors[cohort_latent_factors.person_id_inf.isin(list(test10_ids.x))]
    return train_df, test_df

try: 
    def calculate_highest_feature_importances(model: xgb.XGBClassifier, col_names: List) -> pd.Series:
        return pd.Series(model.feature_importances_, index=col_names).sort_values(ascending=False)
except NameError: pass

if __name__ == "__main__":
    main()
