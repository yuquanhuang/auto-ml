import joblib
import pandas as pd
import lightgbm as lgb
import toad
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score

from xgboost.sklearn import XGBClassifier
from sklearn.model_selection import train_test_split


def xgb_train(x_train, y_train, x_test, y_test, x_oot, y_oot):
    print('running xgb_train')
    params = {
        'colsample_bytree': 0.8,
        'learning_rate': 0.1,
        'max_depth': 3,
        'subsample': 0.8
    }
    clf = XGBClassifier(**params)
    clf.fit(x_train, y_train)
    # joblib.dump(clf, '../test_model_file/test_xgb_model.pkl')
    print('performance xgb model')
    performance(clf, x_train, y_train, x_test, y_test, x_oot, y_oot)


def lgb_train(x_train, y_train, x_test, y_test, x_oot, y_oot):
    print('running lgb_train')
    train_set = lgb.Dataset(x_train, y_train)
    test_set = lgb.Dataset(x_test, y_test, reference=lgb_train)
    oot_set = lgb.Dataset(x_oot, y_oot, reference=lgb_train)
    # 定义超参数dict
    params = {
        'task': 'train',
        'boosting_type': 'gbdt',
        'objective': 'binary',
        'metric': 'auc',
        'max_depth': 3,
        'num_leaves': 8,
        'learning_rate': 0.015,
        'feature_fraction': 0.7,
        'bagging_fraction': 0.7,
        'bagging_freq': 5,
        'verbose': -1,
        'min_child_samples': 600,
        'n_estimators': 600,
        'lambda_l2': 0.15,
        'early_stopping_round': 100
    }
    # 训练 train
    clf = lgb.train(params, train_set, valid_sets=[train_set, test_set])
    # joblib.dump(clf, '../test_model_file/test_lgb_model.pkl')
    print('performance lgb model')
    performance(clf, x_train, y_train, x_test, y_test, x_oot, y_oot)


def lr_train(x_train, y_train, x_test, y_test, x_oot, y_oot):
    print('running lr_train')
    imputer = SimpleImputer(strategy='mean')
    x_train = imputer.fit_transform(x_train)
    x_test = imputer.fit_transform(x_test)
    x_oot = imputer.fit_transform(x_oot)
    lrm = LogisticRegression(penalty='l1', C=0.5, solver='liblinear', n_jobs=-1)
    lrm.fit(x_train, y_train)
    # joblib.dump(lrm, '../test_model_file/test_lr_model.pkl')
    print('performance lr model')
    performance(lrm, x_train, y_train, x_test, y_test, x_oot, y_oot, lr=True)


def split_data():
    data = pd.read_csv('../test_model_file/test.csv')
    data['sample_time'] = pd.to_datetime(data['sample_time'])
    oot = data[data['sample_time'] > '2023-04-01 00:00:00']
    train_test = data.drop(oot.index)
    oot.drop(labels=['sample_time'], axis=1, inplace=True, errors='ignore')
    train_test.drop(labels=['sample_time'], axis=1, inplace=True, errors='ignore')
    y = train_test.pop('y')
    x_train, x_test, y_train, y_test = train_test_split(train_test, y, test_size=0.2)

    x_oot = oot.loc[:, oot.columns != 'y']
    y_oot = oot['y']
    print(f'train shape: {x_train.shape}')
    print(f'test shape: {x_test.shape}')
    print(f'oot shape: {x_oot.shape}')

    return x_train, y_train, x_test, y_test, x_oot, y_oot


def performance(model, x_train, y_train, x_test, y_test, x_oot, y_oot, lr=False):
    if lr:
        train_pred2 = model.predict_proba(x_train)[:, 1]
        test_pred2 = model.predict_proba(x_test)[:, 1]
        oot_pred2 = model.predict_proba(x_oot)[:, 1]
    else:
        train_pred2 = model.predict(x_train)
        test_pred2 = model.predict(x_test)
        oot_pred2 = model.predict(x_oot)
    # 评估
    to_psi = toad.metrics.PSI(train_pred2, oot_pred2)
    tt_psi = toad.metrics.PSI(train_pred2, test_pred2)
    tso_psi = toad.metrics.PSI(test_pred2, oot_pred2)
    print(f'train oot model psi: {to_psi}')
    print(f'train test model psi: {tt_psi}')
    print(f'test oot model psi: {tso_psi}')
    fpr_train, tpr_train, the_train = roc_curve(y_train, train_pred2)
    fpr_test, tpr_test, the_test = roc_curve(y_test, test_pred2)
    fpr_oot, tpr_oot, the_oot = roc_curve(y_oot, oot_pred2)
    print(f'train2 auc: {roc_auc_score(y_train, train_pred2)}')
    print(f'test2 auc: {roc_auc_score(y_test, test_pred2)}')
    print(f'oot2 auc: {roc_auc_score(y_oot, oot_pred2)}')
    print(f'train2 ks: {max(tpr_train - fpr_train)}')
    print(f'test2 ks: {max(tpr_test - fpr_test)}')
    print(f'oot2 ks: {max(tpr_oot - fpr_oot)}')


def run():
    x_train, y_train, x_test, y_test, x_oot, y_oot = split_data()
    lgb_train(x_train, y_train, x_test, y_test, x_oot, y_oot)
    xgb_train(x_train, y_train, x_test, y_test, x_oot, y_oot)
    lr_train(x_train, y_train, x_test, y_test, x_oot, y_oot)


if __name__ == '__main__':
    run()
