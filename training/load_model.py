import joblib
import pymysql
import pandas as pd
import numpy as np

from config import DB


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


def load_model():
    model = joblib.load('../model/intention_t0_lgb_model_v1.pkl')
    con = pymysql.connect(**DB.model_analysis_config)
    data_sql = 'SELECT user_id, y FROM model_analysis.mkt_user_y_app_oot;'
    oot_user = pd.read_sql(data_sql, con)
    all_data = pd.read_csv('../feature/output/concat_iv/all_factor.csv', usecols=read_cols)
    oot_data = all_data.merge(oot_user, on='user_id')
    x_oot_user = oot_data[['user_id', 'y']]
    x_oot = oot_data.loc[:, oot_data.columns != 'y']
    x_oot.pop('user_id')
    oot_pred = model.predict(x_oot, num_iteration=model.best_iteration)
    x_oot_user['prob'] = oot_pred
    x_oot_user.to_csv('../feature/output/concat_iv/app_oot_pred.csv', index=False)


def load_model_test():
    model = joblib.load('../model/intention_t0_lgb_model_v1.pkl')
    data = pd.read_csv('../feature/output/concat_iv/oot_set.csv')
    data.pop('y')
    pred = model.predict(data.loc[0])
    print(pred)


if __name__ == '__main__':
    load_model_test()
