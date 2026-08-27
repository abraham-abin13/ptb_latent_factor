import analysis_xgboost as a_xg

from pandas.core.common import random_state

from hyperopt import STATUS_OK, Trials, fmin, hp, tpe, space_eval, rand
from hyperopt.early_stop import no_progress_loss

from sklearn import datasets
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import f1_score, recall_score, confusion_matrix,roc_auc_score, roc_curve, average_precision_score
from sklearn.model_selection import cross_val_score, RepeatedKFold
from tqdm.notebook import tqdm
import xgboost as xgb

from datetime import datetime
from typing import Dict, List

search_space = {
        #'max_depth': hp.choice("max_depth", np.arange(1,10,1,dtype=int)),
        #'eta'      : hp.uniform("eta", 0, 1),
        'gamma'    : hp.uniform("gamma", 1, 20),
        #'reg_alpha': hp.uniform("reg_alpha", 1, 10),
        'reg_lambda' : hp.uniform("reg_lambda", 0,1),
        #'colsample_bytree': hp.uniform("colsample_bytree", 0.5,1),
        #'colsample_bynode': hp.uniform("colsample_bynode", 0.5,1),
        'colsample_bylevel': hp.uniform("colsample_bylevel", 0.5,1),
        #'n_estimators': hp.choice("n_estimators", np.arange(100,1000,10,dtype='int')),
        #'min_child_weight' : hp.choice("min_child_weight", np.arange(1,10,1,dtype='int')),
        'max_delta_step' : hp.choice("max_delta_step", np.arange(1,10,1,dtype='int')),
        #'subsample' : hp.uniform("subsample",0.5,1),
        'objective' : 'binary:logistic',
        'eval_metric' : 'aucpr',
        'seed' : 44
    }
search_space_3 = {

    'eta': hp.uniform("eta", 0, 1),
    'gamma': 0,  # hp.uniform("gamma", 0, 1),
    'reg_lambda': hp.uniform("reg_lambda", 0, 1),
    #'n_estimators': hp.choice("n_estimators", np.arange(100, 1000, 10, dtype='int')),
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'seed': 44
}

def main() -> None:
    cohort, birth_column_names, phecodes_key = a_xg.obtain_data(drop_sparse_data=False, zipcodes=True)

    X_int_categories = a_xg.get_input_data(cohort, birth_column_names)

    y_int_categories, y_le = a_xg.preprocess_categorical_column(cohort, col="stratify group",
                                                           le_classes=np.array(a_xg.COMPARISON))  # y.unique())
    y_classes = y_le.classes_
    X = X_int_categories
    y = pd.DataFrame(y_int_categories)

    ss = StratifiedShuffleSplit(2,test_size=0.2, random_state=44)
    for tr_idx,ts_idx in ss.split(X,y):
        X_train, y_train = X.iloc[tr_idx], y.iloc[tr_idx]
        X_test, y_test = X.iloc[ts_idx], y.iloc[ts_idx]
        X_train_np = np.array(X_train)
        X_test_np = np.array(X_test)

    print(f"\nShape of X_train is {X_train.shape}")
    print(f"Shape of X_test is {X_test.shape}")
    print(f"Length of y_train is {y_train.shape}")
    print(f"Length of y_test is {y_test.shape}")

    params_1 = {"objective": "binary:logistic"}
    print(X_train.columns)
    dtrain_clf = xgb.DMatrix(X_train_np, label=y_train, enable_categorical=True)
    results = xgb.cv(params_1,
                     dtrain_clf,
                     num_boost_round = 1000,
                     nfold=5,
                     metrics = ["logloss","auc","error"],
                     early_stopping_rounds=20
                     )

    clf_1 = xgb.XGBClassifier(**params_1)
    clf_1.fit(np.array(X_train),y_train)
    pred_0 = clf_1.predict(np.array(X_train))
    pred_1 = clf_1.predict(np.array(X_test))

    print(f"average train precision score : {average_precision_score(y_train, pred_0)}\n")
    print(f"average test precision score : {average_precision_score(y_test, pred_1)}\n")
    print(f"confusion Matrix:\n{confusion_matrix(y_test, pred_1)}\n")


    best_params = run_hyperopt(dtrain_clf)
    print(best_params)

    clf_2 = xgb.XGBClassifier(**best_params)
    clf_2.fit(X_train_np, y_train)

    pred_2 = clf_2.predict(X_test_np)
    pred_0 = clf_2.predict(np.array(X_train))

    print(f"average train precision score : {average_precision_score(y_train, pred_0)}\n")
    print(f"average test precision score : {average_precision_score(y_test, pred_2)}\n")
    print("Current Time =", datetime.now().strftime("%H:%M"))
    results_ci = run_confidence_interval(best_params, X_train, X_test, y_train, y_test)
    print('finished CI analysis')
    plot_pr_curve(results_ci)


def run_hyperopt(dtrain_clf):
    def xgb_objective(space):
        results = xgb.cv(space,
                         dtrain=dtrain_clf,  # DMatrix (xgboost specific)
                         num_boost_round=100,
                         nfold=5,
                         stratified=True,
                         early_stopping_rounds=20,
                         metrics=['logloss', 'auc', 'aucpr', 'error'])

        best_score = results['test-auc-mean'].max()
        return {'loss': -best_score, 'status': STATUS_OK}

    trials = Trials()

    best_hyperparams = fmin(fn=xgb_objective, space=search_space,algo=tpe.suggest,max_evals=500,trials=trials,
                            return_argmin=False, early_stop_fn=no_progress_loss(10))

    best_params = best_hyperparams.copy()

    # `eval_metric` is a key that is not a hyperparameter of the classifier
    if 'eval_metric' in best_params:
      best_params = {key: best_params[key] for key in best_params if key!='eval_metric'}
    return best_params


def run_confidence_interval(params: Dict, X_train, X_test, y_train, y_test):
    cv = RepeatedKFold(n_splits=5, n_repeats=100, random_state=101)
    folds = [(train, test) for train, test in cv.split(X_train, y_train)]
    metrics = ['auc', 'fpr', 'tpr', 'thresholds']
    results = {
        'train': {m: [] for m in metrics},
        'val': {m: [] for m in metrics},
        'test': {m: [] for m in metrics}
    }
    dtest = xgb.DMatrix(np.array(X_test), label=y_test)
    for train, test in folds:
        dtrain = xgb.DMatrix(np.array(X_train.iloc[train, :]), label=y_train.iloc[train])
        dval = xgb.DMatrix(np.array(X_train.iloc[test, :]), label=y_train.iloc[test])
        model = xgb.train(
            dtrain=dtrain,
            params=params,
            evals=[(dtrain, 'train'), (dval, 'val')],
            num_boost_round=1000,
            verbose_eval=False,
            early_stopping_rounds=10,
        )
        sets = [dtrain, dval, dtest]
        for i, ds in enumerate(results.keys()):
            y_preds = model.predict(sets[i])
            labels = sets[i].get_label()
            fpr, tpr, thresholds = roc_curve(labels, y_preds)
            results[ds]['fpr'].append(fpr)
            results[ds]['tpr'].append(tpr)
            results[ds]['thresholds'].append(thresholds)
            results[ds]['auc'].append(roc_auc_score(labels, y_preds))

    return results

def plot_pr_curve(results):
    kind = 'val'
    c_fill = 'rgba(52, 152, 219, 0.2)'
    c_line = 'rgba(52, 152, 219, 0.5)'
    c_line_main = 'rgba(41, 128, 185, 1.0)'
    c_grid = 'rgba(189, 195, 199, 0.5)'
    c_annot = 'rgba(149, 165, 166, 0.5)'
    c_highlight = 'rgba(192, 57, 43, 1.0)'
    fpr_mean = np.linspace(0, 1, 100)
    interp_tprs = []
    for i in range(100):
        fpr = results[kind]['fpr'][i]
        tpr = results[kind]['tpr'][i]
        interp_tpr = np.interp(fpr_mean, fpr, tpr)
        interp_tpr[0] = 0.0
        interp_tprs.append(interp_tpr)
    tpr_mean = np.mean(interp_tprs, axis=0)
    tpr_mean[-1] = 1.0
    tpr_std = 2 * np.std(interp_tprs, axis=0)
    tpr_upper = np.clip(tpr_mean + tpr_std, 0, 1)
    tpr_lower = tpr_mean - tpr_std
    auc = np.mean(results[kind]['auc'])
    fig = go.Figure([
        go.Scatter(
            x=fpr_mean,
            y=tpr_upper,
            line=dict(color=c_line, width=1),
            hoverinfo="skip",
            showlegend=False,
            name='upper'),
        go.Scatter(
            x=fpr_mean,
            y=tpr_lower,
            fill='tonexty',
            fillcolor=c_fill,
            line=dict(color=c_line, width=1),
            hoverinfo="skip",
            showlegend=False,
            name='lower'),
        go.Scatter(
            x=fpr_mean,
            y=tpr_mean,
            line=dict(color=c_line_main, width=2),
            hoverinfo="skip",
            showlegend=True,
            name=f'AUC: {auc:.3f}')
    ])
    fig.add_shape(
        type='line',
        line=dict(dash='dash'),
        x0=0, x1=1, y0=0, y1=1
    )
    fig.update_layout(
        template='plotly_white',
        title_x=0.5,
        title={'text':f'Predicting {a_xg.COMPARISON[1]} from {a_xg.COMPARISON[0]}, {a_xg.COND_DATA[13:]}'},
        xaxis_title="Specificity",
        yaxis_title="Sensitivity",
        width=800,
        height=800,
        legend=dict(
            yanchor="bottom",
            xanchor="right",
            x=0.95,
            y=0.01,
        )
    )
    fig.update_yaxes(
        range=[0, 1],
        gridcolor=c_grid,
        scaleanchor="x",
        scaleratio=1,
        linecolor='black')
    fig.update_xaxes(
        range=[0, 1],
        gridcolor=c_grid,
        constrain='domain',
        linecolor='black')
    print("showing figure")
    fig.show()


if __name__ == "__main__":
    main()
