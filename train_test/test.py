import datetime
import time

import joblib
import pandas as pd
import pymysql

from sqlalchemy import create_engine

from config import DB


default_map = {
    '_cnt_all': -1,
    '_cnt_12m': -1,
    '_cnt_6m': -1,
    '_cnt_3m': -1,
    '_cnt_2m': -1,
    '_cnt_1m': -1,
    '_cnt_1w': -1,
    'interval_days': -1,
}


factor_name_map = {
    '1002083': 'app_open',
    '1003676': 'view_fund_match',
    '1003677': 'click_fund_match',
    '1003696': 'click_fund_match_pay',
    '1003659': 'view_vip_card',
    '1003665': 'click_vip_card',
    '1003692': 'click_vip_card_pay',
    '1003997': 'click_buy_equity',
    '1003848': 'view_increase_limit',
    '1003849': 'click_increase_limit',
    '1003853': 'click_increase_limit_pay',
    '1004127': 'view_increase_limit_page',
    '1004135': 'view_zmf_certify',
    '1004130': 'click_zmf_certify',
    '1004137': 'click_zmf_push',
    '1004138': 'view_car_certify',
    '1004131': 'click_car_certify',
    '1004139': 'click_car_push',
    '1004140': 'view_tiny_firm_certify',
    '1004132': 'click_tiny_firm_certify',
    '1004142': 'click_tiny_firm_certify_push',
    '1004134': 'click_to_withdraw',
    '1002738': 'view_loan_market',
    '1003029': 'click_loan_market_more',
    '1002742': 'click_select_loan_list',
    '1002741': 'click_select_loan_module',
    '1003717': 'click_borrow',
    '1003895': 'click_apply',
    '1003806': 'view_loan_page',
    '1003002': 'signin',
    '1004030': 'view_tiny_loan_licence',
    '1004031': 'click_tiny_loan_licence_push',
    '1004032': 'click_tiny_loan_licence_push_done',
    '1003655': 'view_equity_detail',
    '1003656': 'click_equity_detail',
    '1003894': 'click_amount',
}


def get_event_cnt_data(con):
    sql = """
    SELECT  mus.user_id
            ,mus.mobile
            ,mus.sample_time
            ,ecd.event_id
            ,ecd._cnt_all
            ,ecd._cnt_12m
            ,ecd._cnt_6m
            ,ecd._cnt_3m
            ,ecd._cnt_2m
            ,ecd._cnt_1m
            ,ecd._cnt_1w
            ,ecd.event_latest_time
    FROM    model_analysis.market_user_sample_intention_bi mus
    LEFT JOIN model_analysis.event_cnt_data ecd
    ON      mus.user_id = ecd.user_id;
    """
    data_df = pd.read_sql(sql, con)

    data_df['_1m_all_rate'] = data_df['_cnt_1m'] / data_df['_cnt_all']
    data_df['_1m_12m_rate'] = data_df['_cnt_1m'] / data_df['_cnt_12m']
    data_df['_1m_6m_rate'] = data_df['_cnt_1m'] / data_df['_cnt_6m']
    data_df['_1w_1m_rate'] = data_df['_cnt_1w'] / data_df['_cnt_1m']
    current_time = datetime.datetime.now()
    data_df['_interval_days'] = data_df['event_latest_time'].apply(lambda x: (current_time - x).days)
    return data_df


def extend_user_event(df):
    # 根据user_id和event_id整理数据和默认值
    event_id_list = (
        '1002083', '1003676', '1003677', '1003696', '1003659', '1003665', '1003692', '1003997', '1003848', '1003849',
        '1003853', '1004127', '1004135', '1004130', '1004137', '1004138', '1004131', '1004139', '1004140', '1004132',
        '1004142', '1004134', '1002738', '1003029', '1002742', '1002741', '1003717', '1003895', '1003806', '1003002',
        '1004030', '1004031', '1004032', '1003655', '1003656', '1003894')
    user_id_set = set(df['user_id'].tolist())
    print(f'user len: {len(user_id_set)}')
    print('data columns: {cols}'.format(cols=df.columns.tolist()))
    columns = df.columns.drop(labels=['user_id', 'event_id', 'event_latest_time', 'mobile', 'sample_time']).tolist()
    res_list = []
    for user_id in user_id_set:
        user_data = df[df['user_id'] == user_id]
        extra_data = user_data[['mobile', 'sample_time']]
        extra_data.drop_duplicates(inplace=True)
        extra_dict = extra_data.to_dict(orient='records')[0]
        event_dict = {}
        for event_id in event_id_list:
            event = user_data[user_data['event_id'] == event_id]
            if event.empty:
                # 定义的默认值map中的默认值为-1，其他为空
                temp_dict = {factor_name_map[event_id] + col: default_map.get(col) for col in columns}
                event_dict.update(temp_dict)
                continue
            event.drop(labels=['user_id', 'event_id', 'event_latest_time', 'mobile', 'sample_time'], axis=1, inplace=True)
            event.columns = [factor_name_map[event_id] + col for col in event.columns]
            temp_dict = event.to_dict(orient='records')[0]
            event_dict.update(temp_dict)
        event_dict.update(user_id=user_id)
        event_dict.update(extra_dict)
        res_list.append(event_dict)
    print(len(res_list))
    print(res_list[0])
    return res_list


def run(con):
    start = time.time()
    df = get_event_cnt_data(con)
    res_list = extend_user_event(df)
    res_df = pd.DataFrame(res_list)
    print(f'cal cost: {time.time() - start}')
    res_df.to_csv('./event_factor_data_intention.csv', index=False)
    # con_str = 'mysql+pymysql://{user}:{password}@{host}:{port}/{database}?charset=utf8mb4'.format(
    #     **DB.model_analysis_config)
    # engine = create_engine(con_str)
    # res_df.to_sql('event_factor_ispass', engine)


def describe_event_factor():
    from report.means import means_report
    data = pd.read_csv('./event_factor_data_intention.csv')
    data.pop('user_id')
    desc = means_report(data)
    desc.to_csv('./event_data_intention_describe.csv', index=False)


def select_factor():
    data = pd.read_csv('./event_data_intention_describe.csv')
    feature_list = data[(data['identical_rate'] < 0.95) & (data['MissRate'] < 0.8)]['feature'].tolist()
    data = pd.read_csv('./event_factor_data_intention.csv', usecols=feature_list+['user_id'])
    data.to_csv('./intention_valid_factor.csv', index=False)


def filter_describe():
    data = pd.read_csv('./event_data_intention_describe.csv')
    feature_list = data[(data['identical_rate'] < 0.95) & (data['MissRate'] < 0.8)]['feature'].tolist()
    print(feature_list)
    print(len(feature_list))


if __name__ == '__main__':
    # connect = pymysql.connect(**DB.model_analysis_config)
    # start = time.time()
    # run(connect)
    # print(f'running cost: {time.time() - start}')
    filter_describe()
