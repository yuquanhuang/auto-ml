import os
from multiprocessing import Process

import pandas as pd
import pymysql
import scorecardpy as sc
import time

import toad

from config import DB
from feature.feature_corr.calculate_corr import filter_corr
from feature.feature_importance.lightgbm_interface import LGBImportance
from config.factor_table_list import new_factor_table_list
from util.db import get_all_user
from util.log import logger, configure_logger

INVALID_FACTOR = ['cid', 'id', 'created_time', 'updated_time', 'decision_time', 'id_card_number', 'mobile', 'name',
                  'biz_flow_number', 'data_type', 'related_id', 'flow_number', 'order_number', 'loan_type',
                  'decision_stage', 'mobile_protyle', 'id_card_protyle', 'rank0', '__del_flag_']
feature_output_path = os.path.abspath(__name__).split('feature')[0] + 'feature/output/'
all_factor_file_path = feature_output_path + 'concat_iv/all_factor.csv'


def select_filter(table_name, con):
    sql = f"""
        SELECT
            * 
        FROM
            (
            SELECT
                    act.mobile as s_mobile,
                    act.app,
                    act.y,
                    act.sample_time,
                    ROW_NUMBER() over ( PARTITION BY act.mobile, act.app ORDER BY ft.decision_time DESC ) AS rank0,
                    ft.* 
            FROM
                    model_analysis.act_not_loan_t30_v1 act
                    LEFT JOIN shoufuyou_user_profile.{table_name} ft ON act.mobile = ft.mobile 
                    AND ft.decision_time BETWEEN DATE_SUB(act.sample_time, INTERVAL 180 DAY) AND act.sample_time
                    -- AND act.sample_time >= ft.decision_time AND ft.decision_time>'2022-06-01 00:00:00'
            ) t2 
        WHERE
            t2.rank0 =1
        """
    df = pd.read_sql(sql, con=con)
    if df.empty:
        logger.warning(f'{table_name} select None!')
        return
    df = df.drop(labels=INVALID_FACTOR, axis=1, errors='ignore')
    filter_feature(df, table_name)


def filter_feature(df_data, table_name):
    # 获取数据，也可以通过参数传入，数据包含目标值y和相关特征数据
    # 数据筛选，筛选iv, 集中度(identical), 缺失率(missing)
    filter_dat = sc.var_filter(df_data, y='y', iv_limit=0.02, identical_limit=0.95, missing_limit=0.8,
                               var_kp=['sample_time', 's_mobile', 'app'])
    filter_columns = filter_dat.columns
    if set(filter_columns) == {'y', 'sample_time', 's_mobile', 'app'}:
        logger.info(f'{table_name} scorecard filter removed all factor!')
        # return
    else:
        filter_dat.to_csv(feature_output_path + f'iv_file/{table_name}_iv.csv', index=False)
    # selected_data = toad.selection.select(df_data, target='y', empty=0.8, iv=0.02, corr=0.9)
    # if set(filter_columns) == {'user_id', 'y'}:
    #     logger.info(f'{table_name} toad filter removed all factor!')
    # else:
    #     selected_data.to_csv(feature_output_path + f'toad_iv_file/{table_name}_iv.csv', index=False)


def main():
    """
    1. 先过滤iv, 缺失率missing_limit, 集中度identical_limit
    2. 将第一步过滤之后按因子分类的数据合并
    3. 在计算相关性并根据阈值过滤
    4. 在计算重要性并排序
    :return:
    """
    configure_logger()
    # con = pymysql.connect(**DB.model_analysis_config)
    # con.cursor().execute("SET query_mem_limit = 32*1024*1024*1024;")
    # con.commit()
    p_list = [Process(target=exe_filter, args=(new_factor_table_list[i * 10: (i + 1) * 10],)) for i in
              range(len(new_factor_table_list) // 10)]
    for p in p_list:
        p.start()
    for p in p_list:
        p.join()

    # for table in new_factor_table_list:
    #     logger.info(f'Starting filter {table}!')
    #     start = time.time()
    #     select_filter(table, con)
    #     logger.info(f'{table} cost time: {time.time() - start}')
    # con.close()

    # merge_iv_file()
    # data = pd.read_csv(all_factor_file_path)
    # data.pop('user_id')
    # corr_df = filter_corr(data, threshold=0.7, method='spearman')
    # im_data = pd.read_csv(all_factor_file_path, usecols=corr_df.columns)
    # importance_name_list = filter_importance(im_data)
    # with open('./importance_factor_name_list.txt', 'w') as f:
    #     f.write(str(importance_name_list))


def exe_filter(table_list):
    con = pymysql.connect(**DB.model_analysis_config)
    con.cursor().execute("SET query_mem_limit = 100*1024*1024*1024;")
    con.commit()
    for table in table_list:
        logger.info(f'Starting filter {table}!')
        start = time.time()
        select_filter(table, con)
        logger.info(f'{table} cost time: {time.time() - start}')
    con.close()


def merge_iv_file():
    dir_path = '../output/iv_file/'
    file_name_list = os.listdir(dir_path)
    file_name_set = set(file_name_list)
    if len(file_name_list) == 0:
        return
    con = pymysql.connect(**DB.model_analysis_config)
    df = pd.read_sql("SELECT mobile as s_mobile, app, y, sample_time FROM model_analysis.act_not_loan_t30_v1", con)
    df['s_mobile'] = pd.to_numeric(df['s_mobile'])

    for file in file_name_set:
        file_path = dir_path + file
        try:
            iv_df = pd.read_csv(file_path)
        except Exception as e:
            print(f'read error file name:{file}')
            raise e
        iv_df.drop(labels=['sample_time', 'y'], axis=1, inplace=True, errors='ignore')
        print(file, iv_df.shape)
        iv_df['s_mobile'] = pd.to_numeric(iv_df['s_mobile'])
        iv_df.drop_duplicates(subset=['s_mobile', 'app'], keep='last', inplace=True)
        df = df.merge(iv_df, on=['s_mobile', 'app'], how='left')
        print(f'df shape: {df.shape}')
    df.drop(labels=['s_mobile', 'app'], axis=1, inplace=True, errors='ignore')
    df.to_csv(all_factor_file_path, index=False)


def filter_importance(data):
    # 筛选重要性
    importance_df = LGBImportance(data, y_name='y').lightgbm_importance()
    importance_df.sort_values(by='feature_importance', ascending=False, inplace=True)
    return list(importance_df['feature_name'])


def feature_plt():
    data = pd.read_csv('../feature/output/concat_iv/all_factor.csv')
    oot_dat = data.sample(frac=0.15)
    train_test = data.drop(oot_dat.index)
    train_test = train_test.fillna(-1)
    oot_dat = oot_dat.fillna(-1)
    train, test = sc.split_df(train_test, 'y').values()
    bins = sc.woebin(data, y='y', check_cate_num=False)

    train_woe = sc.woebin_ply(train, bins)
    test_woe = sc.woebin_ply(test, bins)
    oot_woe = sc.woebin_ply(oot_dat, bins)

    train_plt = sc.woebin_plot(bins, train_woe)
    test_plt = sc.woebin_plot(bins, test_woe)
    oot_plt = sc.woebin_plot(bins, oot_woe)

    for k in train_woe.columns:
        train_plt.get(k).show()


def feature_psi():
    importance_df = pd.read_csv('../output/concat_iv/t30_app_train_feature_importance.csv')
    feature_list = list(importance_df[importance_df['importance'] > 10]['feature'])
    print(len(feature_list))
    data = pd.read_csv(all_factor_file_path, usecols=feature_list + ['y', 'sample_time'])

    new_oot = data[data['sample_time'] > '2023-01-01 00:00:00']
    oot = data[(data['sample_time'] > '2022-12-01 00:00:00') & (data['sample_time'] < '2023-01-01 00:00:00')]
    test = data[(data['sample_time'] > '2022-11-01 00:00:00') & (data['sample_time'] < '2022-12-01 00:00:00')]
    train = data[(data['sample_time'] < '2022-11-01 00:00:00') & (data['sample_time'] > '2022-07-01 00:00:00')]

    # 查看变量稳定性PSI
    new_oot_psi = toad.metrics.PSI(train, new_oot)
    oot_psi = toad.metrics.PSI(train, oot)
    test_psi_df = pd.DataFrame(new_oot_psi).reset_index()
    test_psi_df.columns = ['feature', 'psi_new_oot']
    oot_psi_df = pd.DataFrame(oot_psi).reset_index()
    oot_psi_df.columns = ['feature', 'psi_oot']
    psi_df = test_psi_df.merge(oot_psi_df, on='feature')
    psi_df.to_csv(feature_output_path + 'concat_iv/t30_app_feature_psi_train.csv', index=False)


if __name__ == '__main__':
    # merge_iv_file()
    # main()
    feature_psi()
