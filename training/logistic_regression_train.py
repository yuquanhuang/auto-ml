import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

import warnings

from sklearn.preprocessing import StandardScaler

from feature.feature_check import check_datetime_cols, category_codes

warnings.filterwarnings('ignore')


# sample = sample[sample.y_fpd7 != 2]


def split_data(split_date_key, split_date):
    sample = pd.read_csv('../feature/output/concat_iv/filter_importance_factor_value.csv')
    dat = sample[sample[split_date_key] < split_date]  # 训练集和测试集
    oot = sample[sample[split_date_key] >= split_date]  # 验证集

    dat = check_datetime_cols(dat)
    oot = check_datetime_cols(oot)

    dat = category_codes(dat)
    oot = category_codes(oot)
    dat = dat.fillna(-1)
    oot = oot.fillna(-1)

    y = dat.pop('y')
    x = dat.iloc[:, 1:]
    # 划分数据集
    x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=1, test_size=0.3)
    sc = StandardScaler()
    x_train = sc.fit_transform(x_train)
    x_test = sc.transform(x_test)

    y_oot = oot.pop('y')
    x_oot = oot.iloc[:, 1:]
    x_oot = sc.transform(x_oot)
    return x_train, y_train, x_test, y_test, x_oot, y_oot


def lr_train_model(x, y, c):
    # imputer = SimpleImputer(strategy='mean')
    # scaler = StandardScaler()
    lrm = LogisticRegression(penalty='l1', C=c, solver='liblinear', n_jobs=20)
    # model = Pipeline([('imputer', imputer), ('scaler', scaler), ('clf', clf)])
    lrm.fit(x, y)
    return lrm


def main():
    x_train, y_train, x_test, y_test, x_oot, y_oot = split_data('row_crt_ts', '2022-12-01 00:00:00')
    lr_model = lr_train_model(x_train, y_train, 0.5)
    pred_train = lr_model.predict_proba(x_train)[:, 1]
    pred_test = lr_model.predict_proba(x_test)[:, 1]
    pred_oot = lr_model.predict_proba(x_oot)[:, 1]

    fpr_train, tpr_train, the_train = roc_curve(y_train, pred_train)
    fpr_test, tpr_test, the_test = roc_curve(y_test, pred_test)
    fpr_oot, tpr_oot, the_oot = roc_curve(y_oot, pred_oot)

    print(f'train auc: {roc_auc_score(y_train, pred_train)}')
    print(f'test auc: {roc_auc_score(y_test, pred_test)}')
    print(f'oot auc: {roc_auc_score(y_oot, pred_oot)}')

    print(f'train ks: {max(tpr_train - fpr_train)}')
    print(f'test ks: {max(tpr_test - fpr_test)}')
    print(f'oot ks: {max(tpr_oot - fpr_oot)}')
    # joblib.dump(lr_model, '../model/lr_model_v1.pkl')


if __name__ == '__main__':
    main()
