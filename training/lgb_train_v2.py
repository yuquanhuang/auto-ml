import math
import time

import joblib
import pandas as pd
import numpy as np
import lightgbm as lgb
import pymysql
import toad
from sklearn.metrics import mean_squared_error, mean_absolute_error, median_absolute_error, \
    mean_absolute_percentage_error, roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split, GridSearchCV

from config import DB
from feature.feature_check import category_codes, check_datetime_cols
from report.gains import gains_report
from report.means import means_report
from train_test.valid_data import get_test_data
from training.factor_category_map import xinyan_79, xinyan_80_81
from training.lgb_train import data_set_dis
from training.plot_auc_ks_lift import PlotKS, PlotAuc, PlotLift

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

read_cols = ['tonglian_51', 'sms_repay_tx_cnt_30d', 'sms_repay_tx_cnt_60d', 'tonglian_50', 'sms_repay_tx_cnt',
             'tonglian_49', 'act_all_activate_rej_cnt', 'act_all_activate_cnt', 'tonglian_48', 'tonglian_173',
             'tonglian_43', 'tonglian_29', 'bairong_als_789', 'tonglian_169', 'tonglian_121', 'tonglian_15',
             'tonglian_44', 'bairong_als_700', 'bairong_als_713', 'bairong_als_485', 'age', 'tonglian_165',
             'bairong_als_624', 'tonglian_75', 'bairong_als_548', 'tonglian_77', 'tonglian_76', 'tonglian_79',
             'bairong_als_433', 'tonglian_78', 'bairong_als_737', 'hujin_credit_40', 'bairong_als_637',
             'bairong_als_471', 'bairong_als_561', 'bairong_als_738', 'tonglian_63', 'tonglian_62', 'bairong_als_818',
             'bairong_als_585', 'bairong_als_661', 'hujin_credit_21', 'hujin_credit_42', 'bairong_als_662',
             'tonglian_64', 'bairong_als_509', 'bairong_als_788', 'bairong_als_802', 'bairong_als_775',
             'bairong_als_699', 'bairong_als_712', 'bairong_als_547', 'bairong_als_815', 'bairong_als_812',
             'bairong_als_718', 'bairong_als_794', 'bairong_als_623', 'bairong_als_496', 'bairong_als_782',
             'bairong_als_434', 'hujin_credit_46', 'bairong_als_484', 'bairong_als_574', 'bairong_als_586',
             'hujin_credit_45', 'bairong_als_510', 'baidu_score_1', 'bairong_als_809', 'bairong_als_490',
             'bairong_als_706', 'bairong_als_725', 'bairong_als_560', 'bairong_als_636', 'hujin_credit_8',
             'bairong_als_645', 'bairong_als_465', 'bairong_als_769', 'bairong_als_429', 'bairong_als_493',
             'bairong_als_569', 'bairong_als_505', 'bairong_als_566', 'bairong_als_693', 'bairong_als_478',
             'hujin_credit_47', 'bairong_als_630', 'bairong_als_642', 'bairong_als_554', 'hujin_credit_48',
             'tongdun2_41', 'hujin_credit_26', 'hujin_credit_25', 'hujin_credit_13', 'hujin_credit_27', 'tongdun2_40',
             'bairong_als_492', 'bairong_als_428', 'bairong_als_644', 'bairong_als_580', 'hujin_credit_24',
             'bairong_als_796', 'bairong_als_568', 'bairong_als_504', 'bairong_als_732', 'bairong_als_720',
             'tianchuang_63', 'tianchuang_62', 'bairong_als_656', 'hujin_credit_3', 'user_id']

drop_list = [
    'is_match_delta_seconds', 'time_length_delta_seconds', 'act_last_reg_time_d2dt', 'act_reg_time_d2dt'
    # 'friend_time_length', 'relative_time_length', 'time_length'
]


def get_all_user():
    con = pymysql.connect(**DB.model_analysis_config)
    df = pd.read_sql("SELECT user_id, created_time FROM model_analysis.mkt_app_user_y_v1;", con)
    return df


def lgb_model_train():
    importance_df = pd.read_csv('../feature/output/concat_iv/t0_app_train_feature_importance.csv')
    # psi_df = pd.read_csv('../feature/output/concat_iv/t0_app_feature_psi_train_all.csv')
    # dat = importance_df.merge(psi_df, on='feature')
    # dat = dat[(dat['importance'] > 8) & (dat['psi_oot'] < 0.5)]
    # feature_list = list(importance_df[importance_df['importance']>10]['feature'])
    # feature_list = list(set(feature_list) - set(drop_list))
    feature_list = list(importance_df['feature'])
    print(len(feature_list))
    data = pd.read_csv('../feature/output/concat_iv/t0_intention_app_lgb_v1.csv', usecols=feature_list + ['y', 'user_id'])
    # data = pd.read_csv('../feature/output/concat_iv/all_factor.csv')
    users = get_all_user()
    oot_user = users[users['created_time']>'2023-02-01 00:00:00']
    test_user = users[(users['created_time']>'2023-01-01 00:00:00') & (users['created_time']<'2023-02-01 00:00:00')]
    train_user = users[users['created_time']<'2023-01-01 00:00:00']
    oot = pd.merge(oot_user, data, on='user_id')
    test = pd.merge(test_user, data, on='user_id')
    train = pd.merge(train_user, data, on='user_id')
    # oot_status = pd.DataFrame({'pass': oot.pop('risk_status'), 'pay': oot.pop('remit_status')})
    # test_status = pd.DataFrame({'pass': test.pop('risk_status'), 'pay': test.pop('remit_status')})
    # train_status = pd.DataFrame({'pass': train.pop('risk_status'), 'pay': train.pop('remit_status')})
    oot.pop('created_time')
    test.pop('created_time')
    train.pop('created_time')
    oot.pop('user_id')
    test.pop('user_id')
    train.pop('user_id')

    # print(f'data shape: {data.shape}')
    # train.drop(labels=drop_list, axis=1, inplace=True)
    # test.drop(labels=drop_list, axis=1, inplace=True)
    # oot.drop(labels=drop_list, axis=1, inplace=True)
    print(f'train shape: {train.shape}')
    print(f'test shape: {test.shape}')
    print(f'oot shape: {oot.shape}')
    # print(f'data shape: {data.shape}')
    # 去掉时间字段
    # train_test = check_datetime_cols(data)
    # oot_dat = check_datetime_cols(oot)
    # 字符数据转化为数字
    # oot = category_codes(oot)
    # test = category_codes(test)
    # train = category_codes(train)

    # x = data.loc[:, data.columns != 'y']
    # y = data['y']
    # x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=1, test_size=0.3)
    x_oot = oot.loc[:, oot.columns != 'y']
    y_oot = oot['y']

    x_train = train.loc[:, train.columns != 'y']
    y_train = train['y']
    x_test = test.loc[:, test.columns != 'y']
    y_test = test['y']

    # # 构建数据分布报告
    # train_count, train_sum, train_rate = data_set_dis(y_train)
    # test_count, test_sum, test_rate = data_set_dis(y_test)
    # oot_count, oot_sum, oot_rate = data_set_dis(y_oot)
    # df = pd.DataFrame([{'count': train_count, 'good': train_sum, 'good_rate': train_rate},
    #                    {'count': test_count, 'good': test_sum, 'good_rate': test_rate},
    #                    {'count': oot_count, 'good': oot_sum, 'good_rate': oot_rate}], index=['Train', 'Test', 'Oot'])
    # df.to_csv('../report/output_files/t0_app_data_set_distribution.csv')

    # # 构建Means报告
    # train_means = means_report(x_train)
    # test_means = means_report(x_test)
    # oot_means = means_report(x_oot)
    # train_means.to_csv('../report/output_files/t0_app_train_means.csv')
    # test_means.to_csv('../report/output_files/t0_app_test_means.csv')
    # oot_means.to_csv('../report/output_files/t0_app_oot_means.csv')

    # 建立LGB的dataset格式数据
    lgb_train = lgb.Dataset(x_train, y_train)
    lgb_test = lgb.Dataset(x_test, y_test, reference=lgb_train)
    lgb_oot = lgb.Dataset(x_oot, y_oot, reference=lgb_train)
    # search_arg(lgb_train, lgb_test, x_test, y_test)
    # 定义超参数dict
    params = {
        'task': 'train',
        'boosting_type': 'gbdt',
        'objective': 'binary',
        'metric': 'auc',
        'max_depth': 3,
        'num_leaves': 7,
        'learning_rate': 0.04,
        'feature_fraction': 0.6,
        'bagging_fraction': 0.6,
        'bagging_freq': 5,
        'verbose': -1,
        'min_child_samples': 700,
        'n_estimators': 300,
        'lambda_l1': 0.25,
        # 'early_stopping_round': 50
    }

    # 训练 train
    clf = lgb.train(params, lgb_train, valid_sets=[lgb_train, lgb_test])
    # feature_names = clf.feature_name()
    # feature_importance = clf.feature_importance(iteration=clf.best_iteration)
    # im_df = pd.DataFrame({'feature': feature_names, 'importance': feature_importance})
    # im_df.sort_values(by='importance', ascending=False, inplace=True)
    # im_df.to_csv('../feature/output/concat_iv/t0_app_train_feature_importance_2.csv', index=False)

    # joblib.dump(clf, '../model/intention_t0_app_lgb_model_v1.pkl')
    train_pred = clf.predict(x_train)
    test_pred = clf.predict(x_test)
    oot_pred = clf.predict(x_oot)
    # # 保存oot pred数据
    # oot_y = y_oot.copy()
    # oot_y = oot_y.to_frame()
    # oot_y['prob'] = oot_pred
    # oot_y.to_csv('../feature/output/concat_iv/oot_pred.csv', index=False)
    psi = toad.metrics.PSI(train_pred, oot_pred)
    print(f'model psi: {psi}')
    fpr_train, tpr_train, the_train = roc_curve(y_train, train_pred)
    fpr_test, tpr_test, the_test = roc_curve(y_test, test_pred)
    fpr_oot, tpr_oot, the_oot = roc_curve(y_oot, oot_pred)
    print(f'train auc: {roc_auc_score(y_train, train_pred)}')
    print(f'test auc: {roc_auc_score(y_test, test_pred)}')
    print(f'oot auc: {roc_auc_score(y_oot, oot_pred)}')
    print(f'train ks: {max(tpr_train - fpr_train)}')
    print(f'test ks: {max(tpr_test - fpr_test)}')
    print(f'oot ks: {max(tpr_oot - fpr_oot)}')

    # # 生成Gains报告
    # train_gains = gains_report(train_pred, y_train, n_bins=10)
    # test_gains = gains_report(test_pred, y_test, n_bins=10)
    # oot_gains = gains_report(oot_pred, y_oot, n_bins=10)
    # train_gains.to_csv('../report/output_files/t0_app_train_gains.csv')
    # test_gains.to_csv('../report/output_files/t0_app_test_gains.csv')
    # oot_gains.to_csv('../report/output_files/t0_app_oot_gains.csv')

    # save_flag = False
    # prefix = 't0_app'
    # PlotKS(train_pred, y_train, 10, 0, save_name=f'{prefix}_train_ks', save=save_flag)
    # PlotAuc(y_train, train_pred, save_name=f'{prefix}_train_auc', save=save_flag)
    # PlotLift(y_train, train_pred, 2, save_name=f'{prefix}_train_lift', save=save_flag)
    #
    # PlotKS(test_pred, y_test, 10, 0, save_name=f'{prefix}_test_ks', save=save_flag)
    # PlotAuc(y_test, test_pred, save_name=f'{prefix}_test_auc', save=save_flag)
    # PlotLift(y_test, test_pred, 2, save_name=f'{prefix}_test_lift', save=save_flag)
    #
    # PlotKS(oot_pred, y_oot, 10, 0, save_name=f'{prefix}_oot_ks', save=save_flag)
    # PlotAuc(y_oot, oot_pred, save_name=f'{prefix}_oot_auc', save=save_flag)
    # PlotLift(y_oot, oot_pred, 2, save_name=f'{prefix}_oot_lift', save=save_flag)


def convert_category(value_map: dict, x):
    if x is np.nan:
        return x
    return value_map.get(x)


def psi():
    # importance_df = pd.read_csv('../feature/output/concat_iv/t0_app_train_feature_importance.csv')
    # feature_list = list(importance_df['feature'])
    data = pd.read_csv('../feature/output/concat_iv/t0_intention_app_lgb_v1.csv')
                       # usecols=feature_list + ['y', 'user_id'])
    users = get_all_user()
    oot_user = users[users['created_time'] > '2023-02-01 00:00:00']
    test_user = users[(users['created_time'] > '2023-01-01 00:00:00') & (users['created_time'] < '2023-02-01 00:00:00')]
    train_user = users[users['created_time'] < '2023-01-01 00:00:00']
    oot = pd.merge(oot_user, data, on='user_id')
    test = pd.merge(test_user, data, on='user_id')
    train = pd.merge(train_user, data, on='user_id')
    oot.drop(labels=['y', 'created_time', 'user_id'], axis=1, inplace=True)
    test.drop(labels=['y', 'created_time', 'user_id'], axis=1, inplace=True)
    train.drop(labels=['y', 'created_time', 'user_id'], axis=1, inplace=True)

    test_psi = toad.metrics.PSI(train, test)
    oot_psi = toad.metrics.PSI(train, oot)
    test_psi_df = pd.DataFrame(test_psi).reset_index()
    test_psi_df.columns = ['feature', 'psi_test']
    oot_psi_df = pd.DataFrame(oot_psi).reset_index()
    oot_psi_df.columns = ['feature', 'psi_oot']
    psi_df = test_psi_df.merge(oot_psi_df, on='feature')
    psi_df.to_csv('../feature/output/concat_iv/t0_app_feature_psi_train_all.csv', index=False)


if __name__ == '__main__':
    lgb_model_train()
    # psi()
    # importance_df = pd.read_csv('../feature/output/concat_iv/t0_app_train_feature_importance.csv')
    # feature_list = list(importance_df['feature'])
    # dat = pd.read_csv('../feature/output/concat_iv/t0_intention_app_lgb_v1.csv', usecols=feature_list+['user_id'])
    # users = get_all_user()
    # data = pd.merge(users, dat, on='user_id')
    # data.to_csv('../feature/output/concat_iv/t0_intention_app_input_data.csv', index=False)
