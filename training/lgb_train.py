import json
import math
import random
import time

import joblib
import pandas as pd
import numpy as np
import lightgbm as lgb
import pymysql
from sklearn.metrics import mean_squared_error, mean_absolute_error, median_absolute_error, \
    mean_absolute_percentage_error, roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split, GridSearchCV

from config import DB
from feature.feature_check import category_codes, check_datetime_cols, convert_category
from report.gains import gains_report
from report.means import means_report
from training.plot_auc_ks_lift import PlotKS, PlotAuc, PlotLift
from training.woe_transfer import woe_api_field_17, woe_app_1, woe_device_app_version
from util.db import get_all_user

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)


read_cols = ['tonglian_51', 'sms_repay_tx_cnt_30d', 'sms_repay_tx_cnt_60d', 'tonglian_50', 'sms_repay_tx_cnt',
             'tonglian_49', 'act_all_activate_rej_cnt', 'act_all_activate_cnt', 'tonglian_48', 'tonglian_173',
             'tonglian_43', 'tonglian_29', 'bairong_als_789', 'tonglian_169', 'tonglian_121', 'tonglian_15',
             'bairong_als_700', 'bairong_als_713', 'bairong_als_485', 'age', 'bairong_als_815', 'bairong_als_496',
             'bairong_als_624', 'tonglian_75', 'bairong_als_548', 'tonglian_77', 'tonglian_76', 'tonglian_79',
             'bairong_als_433', 'tonglian_78', 'bairong_als_737', 'hujin_credit_40', 'bairong_als_637',
             'bairong_als_471', 'bairong_als_561', 'bairong_als_738', 'tonglian_63', 'tonglian_62', 'bairong_als_818',
             'bairong_als_585', 'bairong_als_661', 'hujin_credit_21', 'hujin_credit_42', 'bairong_als_662',
             'tonglian_64', 'bairong_als_509', 'bairong_als_788', 'bairong_als_802', 'bairong_als_775',
             'bairong_als_699', 'bairong_als_712', 'bairong_als_547', 'bairong_als_812', 'tonglian_165',
             'bairong_als_718', 'bairong_als_794', 'bairong_als_623', 'bairong_als_782', 'tonglian_44',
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

drop_list = ['api_field_17', 'app_1', 'device_app_version'
             ]

# [
#             'is_match_delta_seconds',
#              'act_first_reg_time_d2dt',
#             'act_last_reg_time_d2dt',
#              'time_length_delta_seconds',
#             'activate_success_d2dt',
#             'all_activate_succ_rto',
#             'appl_amt',
#             'first_activate_time_d2dt',
#             'reg_time_d2dt',
# ]


# 定义回归模型评估误差指标
def median_absolute_percentage_error(y_true, y_pred):
    return np.median(np.abs((y_pred - y_true) / y_true))


def regression_metrics(true, pred):
    print('回归模型评估指标结果:')
    print('均方误差【MSE】:', mean_squared_error(true, pred))
    print('均方根误差【RMSE】:', np.sqrt(mean_squared_error(true, pred)))
    print('平均绝对误差【MAE】:', mean_absolute_error(true, pred))
    print('绝对误差中位数【MedianAE】:', median_absolute_error(true, pred))
    print('平均绝对百分比误差【MAPE】:', mean_absolute_percentage_error(true, pred))
    print('绝对百分比误差中位数【MedianAPE】:', median_absolute_percentage_error(true, pred))


def lgb_model_train():
    # importance_df = pd.read_csv('../feature/output/concat_iv/t30_app_train_feature_importance.csv')
    # feature_list = list(importance_df['feature'])
    # print(len(feature_list))
    # feature_list = list(set(feature_list) - set(drop_list))
    # data = pd.read_csv('../feature/output/concat_iv/all_factor.csv', usecols=feature_list+['y', 'sample_time'])
    data = pd.read_csv('./test_model_data.csv', usecols=['bairong_als_82', 'bairong_als_158', 'bairong_als_235', 'bairong_als_412', 'model_cache_PERSONALLOAN_SD_3MCENG7_TD12_LGB_V1_v2', 'model_cache_PERSONALLOAN_SD_3MCENG7_XY_LGB_V1_v2', 'y'])
    # data['model_cache_PERSONALLOAN_SD_3MCENG7_TD12_LGB_V1_v2'] = data['model_cache_PERSONALLOAN_SD_3MCENG7_TD12_LGB_V1_v2']/1.1
    # data['model_cache_PERSONALLOAN_SD_3MCENG7_XY_LGB_V1_v2'] = data['model_cache_PERSONALLOAN_SD_3MCENG7_XY_LGB_V1_v2']/1.1
    # data = pd.read_csv('../feature/output/concat_iv/all_factor.csv')
    # print(f'all data shape: {data.shape}')
    # data['random'] = [random.randint(0, 1000) for i in range(data.shape[0])]
    # data['api_field_17'] = data['api_field_17'].apply(lambda x: woe_api_field_17(x))
    # data['app_1'] = data['app_1'].apply(lambda x: woe_app_1(x))
    # data['device_app_version'] = data['device_app_version'].apply(lambda x: woe_device_app_version(x))

    # new_oot = data[data['sample_time'] > '2023-01-01 00:00:00']
    # oot = data[(data['sample_time'] > '2022-12-01 00:00:00') & (data['sample_time'] < '2023-01-01 00:00:00')]
    # test = data[(data['sample_time'] > '2022-11-01 00:00:00') & (data['sample_time'] < '2022-12-01 00:00:00')]
    # train = data[(data['sample_time'] < '2022-11-01 00:00:00') & (data['sample_time'] > '2022-07-01 00:00:00')]
    # old_oot = data[data['sample_time'] < '2022-07-01 00:00:00']
    # train.to_csv('../feature/output/concat_iv/t30_train_set.csv', index=False)
    # test.to_csv('../feature/output/concat_iv/t30_test_set.csv', index=False)
    # oot.to_csv('../feature/output/concat_iv/t30_oot_set.csv', index=False)
    # new_oot.to_csv('../feature/output/concat_iv/t30_new_oot_set.csv', index=False)

    # test
    # oot = data.sample(frac=0.2, random_state=1)
    # train_test = data.drop(oot.index)
    y = data.pop('y')
    x = data
    x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=2, test_size=0.3)

    # new_oot.drop(labels=['sample_time'], axis=1, inplace=True, errors='ignore')
    # oot.drop(labels=['sample_time'], axis=1, inplace=True, errors='ignore')
    # test.drop(labels=['sample_time'], axis=1, inplace=True, errors='ignore')
    # train.drop(labels=['sample_time'], axis=1, inplace=True, errors='ignore')
    # old_oot.drop(labels=['sample_time'], axis=1, inplace=True, errors='ignore')

    # train_vars = train[['api_field_17', 'app_1', 'device_app_version', 'y']]
    # train_bins = sc.woebin(train_vars, y='y', bin_num_limit=10)
    # print(train_bins)
    # with pd.ExcelWriter('../feature/output/concat_iv/var_woe.xlsx', engine="xlsxwriter") as writer:
    #     star_row = 0
    #     for i, item in enumerate(train_bins.items()):
    #         item[1].to_excel(writer, sheet_name='woe', startrow=star_row, startcol=0, index=False)
    #         rows = item[1].shape[0]
    #         star_row = (rows + 2) + star_row
    # return
    # 去掉时间字段
    # train_test = check_datetime_cols(data)
    # oot_dat = check_datetime_cols(oot)
    # 字符数据转化为数字
    # train, object_part, category_part = category_codes(train, rt_obj=True)
    # 获取device_app_version分类后的数据并写文件
    # app_version_dict = dict(zip(object_part['device_app_version'], category_part['device_app_version']))
    # with open('../feature/output/concat_iv/app_version_dict.txt', 'w') as f:
    #     f.write(json.dumps(app_version_dict))

    # train = category_codes(train)
    # test = category_codes(test)
    # oot = category_codes(oot)
    # new_oot = category_codes(new_oot)
    # old_oot = category_codes(old_oot)
    print(f'train shape: {x_train.shape}')
    print(f'test shape: {x_test.shape}')
    # print(f'oot shape: {oot.shape}')
    # print(f'new oot shape: {new_oot.shape}')
    # print(f'old oot shape: {old_oot.shape}')
    # 类别特征转为category类型
    # oot, oot_category_features = convert_category(oot)
    # test, test_category_features = convert_category(test)
    # train, train_category_features = convert_category(train)

    # x_old_oot = old_oot.loc[:, old_oot.columns != 'y']
    # y_old_oot = old_oot['y']
    # x_new_oot = new_oot.loc[:, new_oot.columns != 'y']
    # y_new_oot = new_oot['y']
    # x_oot = oot.loc[:, oot.columns != 'y']
    # y_oot = oot['y']
    # x_train = train.loc[:, train.columns != 'y']
    # y_train = train['y']
    # x_test = test.loc[:, test.columns != 'y']
    # y_test = test['y']

    # # 构建数据分布报告
    # train_count, train_sum, train_rate = data_set_dis(y_train)
    # test_count, test_sum, test_rate = data_set_dis(y_test)
    # oot_count, oot_sum, oot_rate = data_set_dis(y_oot)
    # df = pd.DataFrame([{'count': train_count, 'good': train_sum, 'good_rate': train_rate},
    #                    {'count': test_count, 'good': test_sum, 'good_rate': test_rate},
    #                    {'count': oot_count, 'good': oot_sum, 'good_rate': oot_rate}], index=['Train', 'Test', 'Oot'])
    # df.to_csv('../report/output_files/data_set_distribution.csv')

    # # 构建Means报告
    # train_means = means_report(x_train)
    # test_means = means_report(x_test)
    # oot_means = means_report(x_oot)
    # new_oot_means = means_report(x_new_oot)
    # old_oot_means = means_report(x_old_oot)
    # train_means.to_csv('../report/output_files/t30_app_train_means.csv')
    # test_means.to_csv('../report/output_files/t30_app_test_means.csv')
    # oot_means.to_csv('../report/output_files/t30_app_oot_means.csv')
    # new_oot_means.to_csv('../report/output_files/t30_app_new_oot_means.csv')
    # old_oot_means.to_csv('../report/output_files/t30_app_old_oot_means.csv')

    # 构建LGB的dataset格式数据
    lgb_train = lgb.Dataset(x_train, y_train)
    lgb_test = lgb.Dataset(x_test, y_test, reference=lgb_train)
    # lgb_oot = lgb.Dataset(x_oot, y_oot, reference=lgb_train)
    # search_arg(lgb_train, lgb_test, x_test, y_test)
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
    # 定义callback回调
    # callback = [lgb.early_stopping(stopping_rounds=10, verbose=True),
    #             lgb.log_evaluation(period=10, show_stdv=True)]
    # 训练 train
    clf = lgb.train(params, lgb_train, valid_sets=[lgb_train, lgb_test])
    # # 评估模型
    # regression_metrics(y_test, y_pred)

    # # 获取特征重要性
    # feature_names = clf.feature_name()
    # feature_importance = clf.feature_importance(iteration=clf.best_iteration)
    # im_df = pd.DataFrame({'feature': feature_names, 'importance': feature_importance})
    # im_df.sort_values(by='importance', ascending=False, inplace=True)
    # # print(list(im_df[im_df['importance'] > 10]['feature']))
    # im_df.to_csv('../feature/output/concat_iv/t30_app_train_feature_importance.csv', index=False)

    # y_pred = clf.predict(x_test)
    # print('model auc: {0:0.4f}'.format(accuracy_score(y_test, y_pred)))
    # print(f'model precision: {precision_score(y_test, y_pred)}')
    # print(f'model recall: {recall_score(y_test, y_pred)}')
    # print(f'model f1 score: {f1_score(y_test, y_pred)}')
    # print(f'train score: {clf.score(x_train, y_train)}')
    # print(f'test score: {clf.score(x_test, y_test)}')

    # # 生成Gains报告
    # train_gains = gains_report(clf.predict(x_train), y_train, n_bins=10)
    # test_gains = gains_report(clf.predict(x_test), y_test, n_bins=10)
    # oot_gains = gains_report(clf.predict(x_oot), y_oot, n_bins=10)
    # new_oot_gains = gains_report(clf.predict(x_new_oot), y_new_oot, n_bins=10)
    # train_gains.to_csv('../report/output_files/gt30_train_gains.csv')
    # test_gains.to_csv('../report/output_files/gt30_test_gains.csv')
    # oot_gains.to_csv('../report/output_files/gt30_oot_gains.csv')
    # new_oot_gains.to_csv('../report/output_files/gt30_new_oot_gains.csv')

    # # 保存模型
    joblib.dump(clf, '../test_model_file/test_model_cache_model.pkl')
    # # 预测数据集
    train_pred = clf.predict(x_train)
    test_pred = clf.predict(x_test)
    tdf = pd.DataFrame(train_pred)
    print(tdf.head(10))
    print(type(tdf))
    # oot_pred = clf.predict(x_oot)
    # new_oot_pred = clf.predict(x_new_oot)
    # old_oot_pred = clf.predict(x_old_oot)
    # # 保存oot pred数据
    # oot_y = y_oot.copy()
    # oot_y = oot_y.to_frame()
    # oot_y['prob'] = oot_pred
    # oot_y.to_csv('../feature/output/concat_iv/oot_pred.csv', index=False)
    # psi = toad.metrics.PSI(train_pred, oot_pred)
    # print(f'model psi: {psi}')
    fpr_train, tpr_train, the_train = roc_curve(y_train, train_pred)
    fpr_test, tpr_test, the_test = roc_curve(y_test, test_pred)
    # fpr_oot, tpr_oot, the_oot = roc_curve(y_oot, oot_pred)
    # fpr_new_oot, tpr_new_oot, the_new_oot = roc_curve(y_new_oot, new_oot_pred)
    # fpr_old_oot, tpr_old_oot, the_old_oot = roc_curve(y_old_oot, old_oot_pred)
    print(f'train auc: {roc_auc_score(y_train, train_pred)}')
    print(f'test auc: {roc_auc_score(y_test, test_pred)}')
    # print(f'oot auc: {roc_auc_score(y_oot, oot_pred)}')
    # print(f'new oot auc: {roc_auc_score(y_new_oot, new_oot_pred)}')
    # print(f'old oot auc: {roc_auc_score(y_old_oot, old_oot_pred)}')
    print(f'train ks: {max(tpr_train - fpr_train)}')
    print(f'test ks: {max(tpr_test - fpr_test)}')
    # print(f'oot ks: {max(tpr_oot - fpr_oot)}')
    # print(f'new oot ks: {max(tpr_new_oot - fpr_new_oot)}')
    # print(f'old oot ks: {max(tpr_old_oot - fpr_old_oot)}')

    # save_flag = False
    # is_psi = 'psi'
    # PlotKS(train_pred, y_train, 10, 0, save_name=f'{is_psi}_train_ks', save=save_flag)
    # PlotAuc(y_train, train_pred, save_name=f'{is_psi}_train_auc', save=save_flag)
    # PlotLift(y_train, train_pred, 2, save_name=f'{is_psi}_train_lift', save=save_flag)
    #
    # PlotKS(test_pred, y_test, 10, 0, save_name=f'{is_psi}_test_ks', save=save_flag)
    # PlotAuc(y_test, test_pred, save_name=f'{is_psi}_test_auc', save=save_flag)
    # PlotLift(y_test, test_pred, 2, save_name=f'{is_psi}_test_lift', save=save_flag)
    #
    # PlotKS(oot_pred, y_oot, 10, 0, save_name=f'{is_psi}_oot_ks', save=save_flag)
    # PlotAuc(y_oot, oot_pred, save_name=f'{is_psi}_oot_auc', save=save_flag)
    # PlotLift(y_oot, oot_pred, 2, save_name=f'{is_psi}_oot_lift', save=save_flag)
    #
    # PlotKS(new_oot_pred, y_new_oot, 10, 0, save_name=f'{is_psi}_new_oot_ks', save=save_flag)
    # PlotAuc(y_new_oot, new_oot_pred, save_name=f'{is_psi}_new_oot_auc', save=save_flag)
    # PlotLift(y_new_oot, new_oot_pred, 2, save_name=f'{is_psi}_new_oot_lift', save=save_flag)


def data_set_dis(data):
    d_count = data.count()
    d_sum = data.sum()
    d_rate = d_sum/d_count
    return d_count, d_sum, d_rate


def search_arg(lgb_train, lgb_test, x_test, y_test):
    objective = ['regression_l2', 'regression_l1', 'quantile', 'poisson', 'mape']
    metrics = ['l2', 'mae', 'quantile', 'poisson', 'mape']
    metrics_test_data = pd.DataFrame(columns=['objective', 'metric', 'MAPE', 'Median APE', 'MAE'])
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
          '开始目标函数与评估函数评估')
    for i in objective:
        for k in metrics:
            size = metrics_test_data.size
            params = {
                'task': 'train',
                'boosting_type': 'gbdt',
                'objective': i,
                'metric': k,
                'max_depth': 7,
                'num_leaves': 31,
                'learning_rate': 0.1,
                'feature_fraction': 0.8,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': -1
            }
            callback = lgb.early_stopping(stopping_rounds=10, verbose=False)
            gbm = lgb.train(params, lgb_train, num_boost_round=2000,
                            valid_sets=lgb_test, callbacks=[callback])
            y_pred = gbm.predict(x_test)
            metrics_test_data.loc[size] = [i, k, mean_absolute_percentage_error(y_test, y_pred),
                                           median_absolute_percentage_error(y_test, y_pred),
                                           mean_absolute_error(y_test, y_pred)
                                           ]
            print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), i, '+', k, ' 完成评估',
                  ' best iteration is:', gbm.best_iteration)
    metrics_test_data.to_csv('./m1_objective_metric_test.csv', encoding='gbk')


def search_cv(model, x_train, y_train):
    ## 定义参数取值范围
    learning_rate = [0.01, 0.1, 0.3]
    feature_fraction = [0.5, 0.8, 1]
    num_leaves = [16, 32, 64]
    max_depth = [3, 5, 8, 10]

    parameters = {'learning_rate': learning_rate,
                  'feature_fraction': feature_fraction,
                  'num_leaves': num_leaves,
                  'max_depth': max_depth}

    ## 进行网格搜索
    clf = GridSearchCV(model, parameters, cv=3, scoring='accuracy', verbose=3, n_jobs=-1)
    clf = clf.fit(x_train, y_train)
    print(clf.best_params_)


if __name__ == '__main__':
    # for i in range(5):
    lgb_model_train()
