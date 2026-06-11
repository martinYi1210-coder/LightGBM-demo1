# test_lightgbm.py

import lightgbm as lgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

data = load_breast_cancer()

X_train, X_test, y_train, y_test = train_test_split(
    data.data,
    data.target,
    test_size=0.2,
    random_state=42,
)

train_data = lgb.Dataset(X_train, label=y_train)

params = {
    "objective": "binary",
    "metric": "binary_logloss",
}

model = lgb.train(
    params,
    train_data,
    num_boost_round=100,
)

print("train success")

pred = model.predict(X_test)

print(pred[:5])