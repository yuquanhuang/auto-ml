import json

import pymysql
import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score

from config import DB
from report.gains import gains_report
from training.woe_transfer import woe_api_field_17, woe_device_app_version, woe_app_1

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)


INVALID_FACTOR = ['cid', 'id', 'created_time', 'updated_time', 'decision_time', 'id_card_number', 'mobile', 'name',
                  'biz_flow_number', 'data_type', 'related_id', 'flow_number', 'order_number', 'loan_type',
                  'decision_stage', 'mobile_protyle', 'id_card_protyle', 'rank0', '__del_flag_']

ft_map = {
    "ApiField_v3": [
        "api_field_17",
        "app_1"
    ],
    "BaiRongApplayLoanPart2_v3": [
        "bairong_als_775",
        "bairong_als_737",
        "bairong_als_699",
        "bairong_als_585",
        "bairong_als_703",
        "bairong_als_506",
        "bairong_als_623",
        "bairong_als_471",
        "bairong_als_656",
        "bairong_als_661",
        "bairong_als_779",
        "bairong_als_551"
    ],
    "ContactV2_v3": [
        "contacts_var002"
    ],
    "Contact_v3": [
        "contact_delta_seconds",
        "contact_9",
        "contact_4",
        "contact_6"
    ],
    "DeviceFactor_v3": [
        "device_app_version",
        "device_cnt_l30d"
    ],
    "EssentialInfo_v3": [
        "age",
        "marital_status"
    ],
    "HengPu_v3": [
        "hengpu_1"
    ],
    "ModelFeatureFactorCal_v3": [
        "act_all_activate_rej_cnt",
        "act_last_reg_time_d2dt",
        "act_all_activate_cnt",
        "act_first_reg_time_d2dt"
    ],
    "ModelFeatureFactorClo_v3": [
        "appl_amt",
        "activate_success_d2dt",
        "reg_time_d2dt",
        "all_activate_succ_rto",
        "first_activate_time_d2dt"
    ],
    "SmS_v3": [
        "sms_repay_mount_max",
        "sms_yuqi_mount_avg_30d",
        "sms_yuqi_mount_avg_60d"
    ],
    "TengxunInsuranceRisk_v3": [
        "tengxun_fenceng_score"
    ],
    "TianChuang_v3": [
        "tianchuang_168",
        "tianchuang_329",
        "tianchuang_101",
        "tianchuang_347",
        "tianchuang_343",
        "tianchuang_344",
        "tianchuang_5"
    ],
    "Tongdun2_v3": [
        "tongdun2_53",
        "tongdun2_34",
        "tongdun2_30"
    ],
    "TongdunLog_v3": [
        "tongdun_64",
        "final_score"
    ],
    "XinYanLog_v3": [
        "xinyan_107",
        "xinyan_20",
        "xinyan_21",
        "xinyan_1",
        "xinyan_11",
        "xinyan_22",
        "xinyan_106",
        "xinyan_2"
    ],
    "YinLianZhiHui_v3": [
        "ylzh_1",
        "ylzh_99",
        "ylzh_98",
        "ylzh_115",
        "ylzh_64",
        "ylzh_63"
    ]
}


def valid_data(date_flag='gt_days'):
    con = pymysql.connect(**DB.model_analysis_config)
    sql = """
    SELECT
        mobile,
        app,
        {field1}
    FROM
        (
        SELECT
                act.mobile,
                act.app,
                {field2},
                ROW_NUMBER() over ( PARTITION BY act.mobile, act.app ORDER BY ft.decision_time DESC ) AS rank0
        FROM
                model_analysis.act_not_loan_gt_30 act
                LEFT JOIN shoufuyou_user_profile.{table_name} ft ON act.mobile = ft.mobile 
                AND act.row_crt_ts >= ft.decision_time AND ft.decision_time>DATE_SUB(act.row_crt_ts,INTERVAL 180 DAY)
        ) t2 
    WHERE
        t2.rank0 =1
    """
    user_sql = """
        SELECT mobile, app, user_id, row_crt_ts, y,
        CASE
            WHEN risk_status='pass' THEN 1
            WHEN risk_status='reject' THEN 0
        ELSE null
        END risk_status,
        CASE
            WHEN remit_status='success' THEN 1
            WHEN remit_status='failed' THEN 0
        ELSE null
        END remit_status
        FROM model_analysis.act_not_loan_gt_30;
    """
    user_df = pd.read_sql(user_sql, con)
    for table, factors in ft_map.items():
        print(user_df.shape)
        field = ['ft.'+factor for factor in factors]
        field1 = ','.join(factors)
        field2 = ','.join(field)
        exe_sql = sql.format(field1=field1, field2=field2, table_name=table)
        df = pd.read_sql(exe_sql, con)
        user_df = user_df.merge(df, how='left', on=['mobile', 'app'])
    print(user_df.shape)
    user_df.to_csv(f'./valid_data/act_not_loan_{date_flag}_data.csv', index=False)


def get_test_data():
    con = pymysql.connect(**DB.model_analysis_config)
    sql = """
    SELECT t3.user_id, t3.created_time, t3.risk_status, t3.remit_status FROM (
    SELECT 
    DISTINCT
    t2.user_id,
    t2.created_time,  -- 进电销名单表时间
    CASE 
        WHEN clo.risk_status='pass' THEN 1
        WHEN clo.risk_status='reject' THEN 0
        ELSE null
    END risk_status,
    CASE 
        WHEN clo.remit_status='success' THEN 1
        WHEN clo.remit_status='failed' THEN 0
        ELSE null
    END remit_status,
    ROW_NUMBER() over(PARTITION by t2.user_id ORDER BY clo.created_time desc) as rank0
    FROM
    (SELECT * FROM
    (SELECT mu.*, tnc.start_time,tnc.speaking_time,tnc.platform_name AS cpn, ROW_NUMBER() over(PARTITION by mu.id ORDER BY tnc.start_time) AS rank0 FROM model_analysis.mkt_user_t0_v1 mu INNER JOIN telemarketing.tel_name_call tnc ON mu.id=tnc.name_id WHERE mu.is_connected=1 AND mu.loan_type='首贷' AND mu.name_type='未申请－T0' AND mu.user_utm_source_type!='API' AND tnc.speaking_time>0) t WHERE t.rank0=1) t2
    LEFT JOIN shoufuyou_v2.CashLoanOrder clo ON t2.user_id=clo.user_id AND clo.created_time BETWEEN t2.start_time AND CONCAT(DATE(t2.start_time), ' 23:59:59')) t3 WHERE t3.rank0=1;
    """
    df = pd.read_sql(sql, con)
    return df


def valid_model(date_flag='gt_days'):
    model = joblib.load('../model/intention_gt30_lgb_model_v4.pkl')
    data_set = pd.read_csv(f'./valid_data/act_not_loan_{date_flag}_data.csv')
    y = data_set.pop('y')
    user_part = data_set.iloc[:, :6]
    valid_part = data_set.iloc[:, 6:]
    valid_part['api_field_17'] = valid_part['api_field_17'].apply(lambda x: woe_api_field_17(x))
    valid_part['app_1'] = valid_part['app_1'].apply(lambda x: woe_app_1(x))
    valid_part['device_app_version'] = valid_part['device_app_version'].apply(lambda x: woe_device_app_version(x))
    pred = model.predict(valid_part)
    oot_gains = gains_report(pred, y, n_bins=10)
    print(oot_gains)
    fpr_train, tpr_train, the_train = roc_curve(y, pred)
    print(f'train auc: {roc_auc_score(y, pred)}')
    print(f'train ks: {max(tpr_train - fpr_train)}')
    user_part['prob'] = pred
    user_part.to_csv(f'./valid_data/act_not_loan_{date_flag}_valid.csv', index=False)


def pred_pivot(date_flag='gt_days'):
    import numpy as np
    dat = pd.read_csv(f'./valid_data/act_not_loan_{date_flag}_valid.csv')
    # dat = dat[dat['type']=='对照组']
    dat['cut'] = pd.qcut(dat['prob'], 10, duplicates='drop')
    pivot = dat.pivot_table(index=['cut'], values=['mobile', 'risk_status', 'remit_status'],
                            aggfunc={'mobile': ['count'], 'risk_status': [np.sum, 'count'],
                                     'remit_status': [np.sum, 'count']}).reset_index()
    columns = list(pivot.columns)
    cols = ['_'.join(t) for t in columns]
    pivot.columns = cols
    all_series = pivot.sum()
    all_series[cols[0]] = 'All'
    pivot.loc[len(pivot.index)] = all_series
    print(pivot.shape)
    pivot['cum_risk_status'] = pivot['risk_status_count'][: -1].cumsum()
    pivot['cum_remit_status'] = pivot['remit_status_count'][: -1].cumsum()
    pivot['cum_mobile_count'] = pivot['mobile_count'][: -1].cumsum()

    pivot['apply_rate'] = round(pivot['risk_status_count'] / pivot['mobile_count'], 4)
    pivot['pass_rate'] = round(pivot['risk_status_sum'] / pivot['mobile_count'], 4)
    pivot['pay_rate'] = round(pivot['remit_status_sum'] / pivot['mobile_count'], 4)
    pivot['apply_pass_rate'] = round(pivot['risk_status_sum'] / pivot['risk_status_count'], 4)
    pivot['pass_pay_rate'] = round(pivot['remit_status_sum'] / pivot['remit_status_count'], 4)
    pivot['cum_apply_rate'] = round(pivot['cum_risk_status'] / pivot['cum_mobile_count'], 4)
    pivot['cum_pay_rate'] = round(pivot['cum_remit_status'] / pivot['cum_mobile_count'], 4)

    pivot['apply_rate'] = pivot['apply_rate'].apply(lambda x: format(x, '.2%'))
    pivot['pass_rate'] = pivot['pass_rate'].apply(lambda x: format(x, '.2%'))
    pivot['pay_rate'] = pivot['pay_rate'].apply(lambda x: format(x, '.2%'))
    pivot['apply_pass_rate'] = pivot['apply_pass_rate'].apply(lambda x: format(x, '.2%'))
    pivot['pass_pay_rate'] = pivot['pass_pay_rate'].apply(lambda x: format(x, '.2%'))
    pivot['cum_apply_rate'] = pivot['cum_apply_rate'].apply(lambda x: format(x, '.2%'))
    pivot['cum_pay_rate'] = pivot['cum_pay_rate'].apply(lambda x: format(x, '.2%'))
    pivot.to_csv(f'./valid_data/act_not_loan_{date_flag}_pivot.csv')


def test_excel():
    train_gain = pd.read_csv('../report/output_files/t0_app_train_gains.csv')
    test_gain = pd.read_csv('../report/output_files/t0_app_train_gains.csv')
    oot_gain = pd.read_csv('../report/output_files/t0_app_oot_gains.csv')
    oot_gain.columns.drop()
    # writer = pd.ExcelWriter(f'./report_test.xlsx')
    with pd.ExcelWriter(f'./report_test.xlsx', engine="xlsxwriter") as writer:
        wb = writer.book
        for i, data in enumerate(zip(('TRAIN', 'TEST', 'OOT'), (train_gain, test_gain, oot_gain))):
            start_row = (train_gain.shape[0] + 3) * i + 1
            data[1].to_excel(writer, sheet_name='Gains', startrow=start_row, startcol=0, index=False)
            sheet = writer.sheets['Gains']
            sheet.write_string(start_row - 1, 0, data[0])
            formater = wb.add_format({"border": 1})
            # 获取列宽
            value_width = max_col_len(data[1])
            # 设置列宽
            for i, width in enumerate(value_width):
                sheet.set_column(i, i, width)
            sheet.conditional_format(start_row, 0, start_row + len(data[1].index), len(data[1].columns) - 1,
                                     options={"type": "formula", "criteria": "True", "format": formater})
        wb.add_worksheet('test')
    # writer.save()
    # writer.close()


def max_col_len(data):
    column_width = data.columns.to_series().apply(lambda x: len(x.encode('gbk'))).values
    value_width = data.astype(str).applymap(lambda x: len(x.encode('gbk'))).agg(max).values
    max_width = np.max([column_width, value_width], axis=0)
    return max_width


if __name__ == '__main__':
    date_flag = 'gt_30'
    # valid_data(date_flag)
    # valid_model(date_flag)
    # pred_pivot(date_flag)
    # test_excel()
    # max_col_len()
    import os
    path = os.path.abspath(os.path.dirname(__name__))
    print(path)
