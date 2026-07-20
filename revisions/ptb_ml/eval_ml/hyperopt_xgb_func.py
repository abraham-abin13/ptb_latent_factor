#!/bin/python
# lite weight script


import os
import sys
import pickle
import time
import xgboost as xgb
import numpy as np
import pandas as pd
import argparse

from functools import partial
from datetime import datetime
from xgboost.sklearn import XGBClassifier
from sklearn.model_selection import cross_val_score
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK, STATUS_FAIL, rand

sys.path.append("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/eval_ml")
from hyperparam_tune import initialize, validate_best_model, create_held_out
from get_feature_importances import get_feature_importance, barplot_feat_importance
from train_test_rf import load_labels, load_X_y, compute_metrics, metrics_to_df


DATE = datetime.now().strftime('%Y-%m-%d')


# -----------
# FUNCTIONS
# -----------


def objective(space, dtrain=None):
    import time
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    from hyperopt import STATUS_OK
    # from hyperopt.pyll.stochastic import sample
    start_o = time.time()


    def format_params(space):

        formated_space = {'booster': {  'max_depth': int(space['max_depth']),  # booster param
                                        'min_child_weight': int(space['min_child_weight']),  # booster param
                                        'subsample': float(space['subsample']),  # booster param
                                        'colsample_bytree': float(space['colsample_bytree']),  # booster param
                                        'eta': float(space['eta']),  # booster param (learning_rate)
                                        'gamma': float(space['gamma']),  # booster pram (alias min_split_loss)
                                        'objective': space['objective'],  # learning task
                                        'alpha': float(space['alpha']),  # booster param (reg_alpha)
                                        "lambda":float(space['lambda']), # booster param
                                    },

                        'other': {  'verbosity': int(space['verbosity']),  # general param
                                    'booster':  space['booster'],  # general param
                                    'seed': int(space['seed']),  # learning task
                                    "num_boost_rounds": int(space['num_boost_rounds']),
                                    "eval_metric": str(space['eval_metric'])  # learning task
                                    }
                        }

        return formated_space

    def fpreproc(dtrain, dtest, param):
        ''' update scale_pos_weight for each fold in cv'''

        label = dtrain.get_label()

        updated_ratio = float(np.sum(label == 0)) / np.sum(label == 1)
        param['scale_pos_weight'] = updated_ratio

        return (dtrain, dtest, param)

    #note:  scale_pos_weight will be updated on the fly with each cv iteration

    # dtrain = xgb.DMatrix(dtrain_file)

    params = format_params(space)
    optim_xgb = xgb.cv(params['booster'], dtrain,
                    num_boost_round=params['other']['num_boost_rounds'],
                    nfold=3, stratified=True,
                    fpreproc=fpreproc,
                    metrics=params['other']['eval_metric'],
                    verbose_eval=params['other']['verbosity'],
                    seed=params['other']['seed'])


    end_o = time.time()
    
    result = {'loss': -1*optim_xgb[f'test-{params["other"]["eval_metric"]}-mean'].values[-1],
            f'test_mean_{params["other"]["eval_metric"]}': -1*optim_xgb[f'test-{params["other"]["eval_metric"]}-mean'].values[-1],
            f'test_std_{params["other"]["eval_metric"]}': -1*optim_xgb[f'test-{params["other"]["eval_metric"]}-std'].values[-1],
            f'train_mean_{params["other"]["eval_metric"]}': -1*optim_xgb[f'train-{params["other"]["eval_metric"]}-mean'].values[-1],
            f'train_std_{params["other"]["eval_metric"]}': -1*optim_xgb[f'train-{params["other"]["eval_metric"]}-std'].values[-1],
            'status': STATUS_OK,
            'params': params,
            'time': round(end_o, 8)} # i switched this from elapsed time to end time on 2019-03-21 12:31:46

    return result


def objective_mult(space, dtrain=None):
    import time
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    from hyperopt import STATUS_OK
    # from hyperopt.pyll.stochastic import sample
    start_o = time.time()


    def format_params(space):

        formated_space = {'booster': {  'max_depth': int(space['max_depth']),  # booster param
                                        'min_child_weight': int(space['min_child_weight']),  # booster param
                                        'subsample': float(space['subsample']),  # booster param
                                        'colsample_bytree': float(space['colsample_bytree']),  # booster param
                                        'eta': float(space['eta']),  # booster param (learning_rate)
                                        'gamma': float(space['gamma']),  # booster pram (alias min_split_loss)
                                        'objective': space['objective'],  # learning task
                                        'alpha': float(space['alpha']),  # booster param (reg_alpha)
                                        "lambda":float(space['lambda']), # booster param
                                        'num_class':int(space['num_class']) # number of classes required for softprob
                                    },

                            'other': {  'verbosity': int(space['verbosity']),  # general param
                                        'booster':  space['booster'],  # general param
                                        'seed': int(space['seed']),  # learning task
                                        "num_boost_rounds": int(space['num_boost_rounds']),
                                        "eval_metric": str(space['eval_metric'])  # learning task
                                        }
                        }

        return formated_space


    #note: multi-label weights are applied when dmatrix is created (i.e. not in this script)


    params = format_params(space)


    optim_xgb = xgb.cv(params['booster'], dtrain,
                    num_boost_round=params['other']['num_boost_rounds'],
                    nfold=3, stratified=True,
                    metrics=params['other']['eval_metric'],
                    verbose_eval=params['other']['verbosity'],
                    seed=params['other']['seed'])


    end_o = time.time()
    result = {'loss': -1*optim_xgb['test-mlogloss-mean'].values[-1],
            'test-mlogloss-mean': -1*optim_xgb['test-mlogloss-mean'].values[-1],
            'test-mlogloss-std': -1*optim_xgb['test-mlogloss-std'].values[-1],
            'train-mlogloss-mean': -1*optim_xgb['train-mlogloss-mean'].values[-1],
            'train-mlogloss-std': -1*optim_xgb['train-mlogloss-std'].values[-1],
            'status': STATUS_OK,
            'params': params,
            'time': round(end_o, 8)} # i switched this from elapsed time to end time on 2019-03-21 12:31:46


    return result
    
def flatten_trials(x, eval_metric):
    ''' flatten the param dictionary and return a flat dictionary'''

    flat_params = dict()

    for key, in_dict in x['params'].items():
        for ik, il in in_dict.items():
            flat_params[ik] = il

    for key in [f'test_mean_{eval_metric}', f'test_std_{eval_metric}', f'train_mean_{eval_metric}', f'train_std_{eval_metric}', 'status', 'loss']:
        flat_params[key] = x[key]


    return flat_params

def flatten_trials_mult(x):
    ''' flatten the param dictionary and return a flat dictionary'''

    flat_params = dict()

    for key, in_dict in x['params'].items():
        for ik, il in in_dict.items():
            flat_params[ik] = il

    for key in ['test-mlogloss-mean', 'test-mlogloss-std', 'train-mlogloss-mean', 'train-mlogloss-std', 'status', 'loss']:
        flat_params[key] = x[key]


    return flat_params


def to_sklearn_params(space):
    ''' pass in parameter dictionary for native python xgboost implementation  and return sklearn compatible parameters'''

    sk_params = {'n_estimators': int(space['num_boost_rounds']),
                     'max_depth': int(space['max_depth']),
                     'min_child_weight': int(space['min_child_weight']),
                     'subsample': float(space['subsample']),
                     'colsample_bytree': float(space['colsample_bytree']),
                     'learning_rate': float(space['eta']),
                     'gamma': float(space['gamma']),
                     'reg_alpha': float(space['alpha']),
                     'reg_lambda': float(space['lambda']),
                     'random_state': int(space['seed']),
                     'objective': space['objective'],
                     'booster':  space['booster'],
                     'scale_pos_weight': space['scale_pos_weight'],
                     'importance_type':'gain',
                     'silent': 1}

    return sk_params

def to_sklearn_params_mult(space):
    ''' pass in parameter dictionary for native python xgboost implementation  and return sklearn compatible parameters'''

    sk_params = {'n_estimators': int(space['num_boost_rounds']),
                     'max_depth': int(space['max_depth']),
                     'min_child_weight': int(space['min_child_weight']),
                     'subsample': float(space['subsample']),
                     'colsample_bytree': float(space['colsample_bytree']),
                     'learning_rate': float(space['eta']),
                     'gamma': float(space['gamma']),
                     'reg_alpha': float(space['alpha']),
                     'reg_lambda': float(space['lambda']),
                     'random_state': int(space['seed']),
                     'objective': space['objective'],
                     'booster':  space['booster'],
                     'importance_type':'gain',
                     'silent': 1}

    return sk_params


def get_wts(train_array):
    temp_label, temp_count =np.unique(train_array, return_counts=True)
    temp_freq = temp_count/len(train_array)
    wt_dict = dict(zip( temp_label,  np.min(temp_freq)/(temp_freq)))
    return wt_dict

def extract_train_df(input_df):

    # create train and test df
    train_df = input_df.loc[input_df['partition']=='grid_cv'].copy()
    train_df_no_labels = train_df.drop(['MRN','label','partition'], axis=1, inplace=False)

    return train_df_no_labels, train_df

def extract_test_df(input_df):

    # create train and test df
    test_df = input_df.loc[input_df['partition']=='held_out'].copy()
    test_df_no_labels = test_df.drop(['MRN','label','partition'], axis=1, inplace=False)

    return test_df_no_labels, test_df


def create_pred_output_df(best_xgb_rf, X_test, X_train, y_train, y_test,train_df_labels, test_df_labels, annotated_df):

    y_test_pred = best_xgb_rf.predict(X_test)
    y_test_proba = best_xgb_rf.predict_proba(X_test)

    y_train_pred = best_xgb_rf.predict(X_train)
    y_train_proba = best_xgb_rf.predict_proba(X_train)

    temp_train_df_dict = {'MRN': train_df_labels.MRN.values,'y_true':y_train, 'y_pred':y_train_pred }
    temp_test_df_dict = {'MRN': test_df_labels.MRN.values, 'y_true':y_test, 'y_pred':y_test_pred}

    for col in np.sort(annotated_df.label.unique()):
        
        temp_train_df_dict['y_proba_{}'.format(int(col))] = y_train_proba[:,int(col)]
        temp_test_df_dict['y_proba_{}'.format(int(col))] = y_test_proba[:,int(col)]

    temp_train_df = pd.DataFrame.from_dict(temp_train_df_dict)
    temp_test_df = pd.DataFrame.from_dict(temp_test_df_dict)
    temp_train_df['parition'] = 'grid_cv'
    temp_test_df['parition'] = 'held_out'

    out_df = pd.concat([temp_train_df, temp_test_df])

    return out_df

def run_xgb(X_train, y_train, X_test, y_test, max_evals, eval_metric):
    start_m = time.time()


    # =============  set up hyperparamters =============
    # REMEMBER TO UPDATE PARAMETERS IN FORMAT FUNCTION
    space = {
        "max_depth": hp.randint('max_depth', 98),
        "min_child_weight": hp.quniform('min_child_weight', 1, 25, 5),  # min samples*wt require at node for split
        "subsample": hp.uniform('subsample', 0.5, 1),
        "colsample_bytree": hp.uniform('colsample_bytree', 0.5, 1),
        "eta": 2*hp.loguniform('eta', np.log(0.0001), np.log(0.2)),
        "gamma": 2*hp.loguniform('gamma', np.log(0.0001), np.log(0.2)),
        "alpha": 2*hp.loguniform('alpha', np.log(0.0001), np.log(0.4)),
        "lambda":2*hp.loguniform('lambda', np.log(0.0001), np.log(0.4)),
        'booster': 'gbtree',
        'verbosity': 0,
        'seed': 32,
        'objective': 'binary:logistic',
        "num_boost_rounds": hp.quniform('n_estimators', 3, 75, 2),
        "eval_metric": eval_metric}

    # ============= hyperparameter optimization =============
    train_map_wt = np.vectorize(lambda x: get_wts(y_train)[x])
    dtrain = xgb.DMatrix(X_train, label=y_train, weight=train_map_wt(y_train))

    seed = 2019
    trials = Trials()
    partial_obj = partial(objective, dtrain=dtrain)
    fmin_settings = {'max_evals':max_evals,
                     'algo':tpe.suggest,
                     'rstate':np.random.default_rng(seed)}

    best_params = fmin(fn=partial_obj, space=space,
                       algo=fmin_settings['algo'],
                       max_evals=fmin_settings['max_evals'],
                       trials=trials, rstate=fmin_settings['rstate'],
                       verbose=0)
    print("Done w/ hyperopt. Took {:,} minutes".format(round( (time.time() - start_m) /60, 2)))


    trial_results = [flatten_trials(x, eval_metric) for x in trials.results]
    trial_df = pd.DataFrame(trial_results)

    # get the best set of hyperparameters
    sorted_df = trial_df.sort_values(by='loss').reset_index(drop=True)
    best_params = sorted_df.loc[0, list(space.keys())].to_dict()

    ###
    #   VALIDATE
    ###

    # fit
    best_params['scale_pos_weight'] =  np.sum(y_test == 0)/np.sum(y_test == 1)
    sk_params = to_sklearn_params(best_params)
    print("Fitting train data with best model...")
    best_xgb_rf = XGBClassifier(**sk_params, base_score=0.5)
    best_xgb_rf.fit(X_train, y_train)

    # predict on  held out
    metrics_results, metrics_df, model_params = validate_best_model(best_xgb_rf, X_test, y_test)
    print("Done {:,} minutes.".format(round( (time.time()-start_m)/60, 2 )))


    return best_xgb_rf, metrics_results, metrics_df, model_params, trial_df



def run_xgb_mult(X_train, y_train, X_test, y_test,annotated_df, max_evals):
    start_m = time.time()

    
    ###
    #   HYPER-PARAMETER TUNING W/ HYPEROPT
    ###
    train_map_wt = np.vectorize(lambda x: get_wts(y_train)[x])
    dtrain = xgb.DMatrix(X_train, label=y_train, weight=train_map_wt(y_train))
    num_classes_train = len(np.unique(y_test))

    # =============  set up hyperparamters =============
    # REMEMBER TO UPDATE PARAMETERS IN FORMAT FUNCTION
    space = {
        "max_depth": hp.randint('max_depth', 98),
        "min_child_weight": hp.quniform('min_child_weight', 1, 25, 5),  # min samples*wt require at node for split
        "subsample": hp.uniform('subsample', 0.5, 1),
        "colsample_bytree": hp.uniform('colsample_bytree', 0.5, 1),
        "eta": 2*hp.loguniform('eta', np.log(0.0001), np.log(0.2)),
        "gamma": 2*hp.loguniform('gamma', np.log(0.0001), np.log(0.2)),
        "alpha": 2*hp.loguniform('alpha', np.log(0.0001), np.log(0.4)),
        "lambda":2*hp.loguniform('lambda', np.log(0.0001), np.log(0.4)),
        'verbosity': 0,
        'seed': 32,
        'booster': 'gbtree',
        'objective': 'multi:softprob',
        'num_class':num_classes_train,
        "num_boost_rounds": hp.quniform('n_estimators', 3, 75, 2),
        "eval_metric": 'mlogloss'}

    # ============= hyperparameter optimization =============

    seed = 2019
    trials = Trials()
    partial_obj = partial(objective_mult, dtrain=dtrain)
    fmin_settings = {'max_evals': max_evals,
                    'algo': tpe.suggest,
                    'rstate': np.random.RandomState(seed)}


    _ = fmin(fn=partial_obj, space=space,
                       algo=fmin_settings['algo'],
                       max_evals=fmin_settings['max_evals'],
                       trials=trials, rstate=fmin_settings['rstate'],
                       verbose=0)

    print("Done w/ hyperopt. Took {:,} minutes".format(round( (time.time() - start_m) /60, 2)))


    trial_results = [flatten_trials_mult(x) for x in trials.results]
    trial_df = pd.DataFrame(trial_results)

    # get the best set of hyperparameters
    sorted_df = trial_df.sort_values(by='loss').reset_index(drop=True)
    best_params = sorted_df.loc[0, list(space.keys())].to_dict()


    # =============  optimize num_rounds  =============

    # rerun xgb.cv to optimize num_rounds
    BOOSTER_PARAMS = ['max_depth', 'min_child_weight', 'subsample', 'colsample_bytree', 'eta', 'gamma', 'objective', 'alpha', 'lambda', 'num_class']
    optim_booster_params = {your_key:best_params[your_key] for your_key in BOOSTER_PARAMS}
    opt_rounds = xgb.cv(optim_booster_params, dtrain,
                        nfold=3, stratified=True,
                        metrics=best_params['eval_metric'],
                        early_stopping_rounds=8, num_boost_round=best_params['num_boost_rounds'],
                        verbose_eval=0,
                        seed=best_params['seed'] )

    # update
    best_params['num_boost_rounds'] = opt_rounds.shape[0]


    ###
    #   VALIDATE ON HELD OUT SET
    ###

    # set up sklearn model
    sk_params = to_sklearn_params_mult(best_params)
    print("Fitting train data with best model...")
    best_xgb_rf = XGBClassifier(**sk_params)

    # add wt
    train_wt_dict = get_wts(y_train)
    map_train_wt_dict = np.vectorize(lambda x: train_wt_dict[x])

    # fit 
    best_xgb_rf.fit(X_train, y_train, sample_weight=map_train_wt_dict(y_train) ) # add weights

    # predict on held out and write predictions
    model_params = best_xgb_rf.get_params()

    train_df, train_df_labels = extract_train_df(annotated_df)
    test_df, test_df_labels = extract_test_df(annotated_df)
    pred_df = create_pred_output_df(best_xgb_rf, X_test, X_train, y_train, y_test,train_df_labels, test_df_labels, annotated_df)

    print("Done {:,} minutes.".format(round( (time.time()-start_m)/60, 2 )))


    return best_xgb_rf, pred_df