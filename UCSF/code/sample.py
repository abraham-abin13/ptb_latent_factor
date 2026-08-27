import pickle

import numpy as np
from sklearn.datasets import fetch_california_housing, load_digits, load_iris
from sklearn.metrics import confusion_matrix, mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, train_test_split

import xgboost as xgb

rng = np.random.RandomState(31337)


print("Iris: multiclass classification")
iris = load_iris(as_frame=True)
y = iris["target"]
X = iris["data"]
print(iris["data"].head(), iris["target"].value_counts())
print(iris["DESCR"])
kf = KFold(n_splits=2, shuffle=True, random_state=rng)
for train_index, test_index in kf.split(X):
    xgb_model = xgb.XGBClassifier(n_jobs=1).fit(X.to_numpy()[train_index], y.to_numpy()[train_index])
    predictions = xgb_model.predict(X.to_numpy()[test_index])
    actuals = y[test_index]
    print(confusion_matrix(actuals, predictions))

