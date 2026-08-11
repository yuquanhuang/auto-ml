import pandas as pd
import numpy as np
import pymysql
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import toad
from toad.plot import bin_plot

from config import DB
from training.factor_category_map import xinyan_79, xinyan_80_81

pd.set_option('expand_frame_repr', False)
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

# 数据集目标值（即y）为Creditability列. 数据集为目标值和特征数据集合
data = pd.read_csv('germancredit.csv')
# print(data.columns)
# data.replace({'good':0,'bad':1},inplace=True)

# print(data.shape) # 1000 data and 20 features
# print(data.head())


def get_data_detect(df):
    """
    返回每个特性的EDA报告，包括数据类型、分布、缺失率和惟一值
    :param df: 数据集dataframe，通常为训练集
    :return: dataframe
                                  type  size missing  unique  mean_or_top1  std_or_top2  min_or_top3  1%_or_top4  10%_or_top5  50%_or_bottom5  75%_or_bottom4  90%_or_bottom3  99%_or_bottom2  max_or_bottom1
    Account Balance              int64   700   0.00%       4      2.607143     1.257290          1.0        1.00          1.0             2.0             4.0             4.0            4.00             4.0
    Duration of Credit (month)   int64   700   0.00%      30     20.711429    12.072605          4.0        6.00          9.0            18.0            24.0            36.0           60.00            72.0
    """
    detect = toad.detector.detect(df)
    print(detect.head(10))
    return detect

def convert_category(value_map: dict, x):
    if x is np.nan:
        return x
    return value_map.get(x)


def get_data_quality():
    """
    返回每个特征的质量，包括iv、基尼系数和熵
    :param df: dataframe
    :param y_name: str, y值列明
    :return: dataframe
                             iv      gini   entropy  unique
    Account Balance    0.666012  0.368037  0.545196     4.0
    Credit Amount      0.366484  0.408912  0.610864   923.0
    """
    import math
    data = pd.read_csv('../feature/output/concat_iv/all_factor.csv')
    # oot = pd.read_csv('../feature/output/concat_iv/oot_data.csv')

    # data['xinyan_79'] = data['xinyan_79'].apply(lambda k: convert_category(xinyan_79, k))
    # data['xinyan_80'] = data['xinyan_80'].apply(lambda k: convert_category(xinyan_80_81, k))
    # data['xinyan_81'] = data['xinyan_81'].apply(lambda k: convert_category(xinyan_80_81, k))
    #
    # oot['xinyan_79'] = oot['xinyan_79'].apply(lambda k: convert_category(xinyan_79, k))
    # oot['xinyan_80'] = oot['xinyan_80'].apply(lambda k: convert_category(xinyan_80_81, k))
    # oot['xinyan_81'] = oot['xinyan_81'].apply(lambda k: convert_category(xinyan_80_81, k))

    # lines = data.shape[0]
    # split_line = math.ceil(lines * 0.7)
    # train = data.iloc[:split_line, ]
    # test = data.iloc[split_line:, ]
    train_quality = toad.quality(data, 'y', iv_only=True)
    print(train_quality.head(10))
    # test_quality = toad.quality(test, 'y', iv_only=True)
    # oot_quality = toad.quality(oot, 'y', iv_only=True)
    # train_quality.to_csv('../feature/output/concat_iv/data_set_iv.csv')
    # test_quality.to_csv('../feature/output/concat_iv/test_iv.csv')
    # oot_quality.to_csv('../feature/output/concat_iv/oot_iv.csv')
    # return quality


def data_combiner():
    pass


def train_test():
    x_train,x_test,y_train,y_test = train_test_split(data.drop('Creditability',axis=1),data['Creditability'],test_size=0.3,random_state=1)
    data_tr = pd.concat([x_train,y_train],axis=1)
    data_ts = pd.concat([x_test,y_test],axis=1)
    # print(get_data_detect(data_tr))

    # 特征选择, 删除缺失率(empty)>0.6, iv<0.1, 相关性(corr)>0.7, exclude参数为不会被删除的列, target为目标值(即y值)
    selected_data, drop_lst = toad.selection.select(data_tr, target='Creditability', empty=0.6, iv=0.1, corr=0.7,
                                                    return_drop=True)
    print(drop_lst)
    print(selected_data.shape)
    # 测试集也根据训练集列名过滤
    selected_test = data_ts[selected_data.columns]
    # quality = get_data_quality(data, 'Creditability')

    # 分箱
    # 初始化一个combiner类
    combiner = toad.transform.Combiner()
    # 训练数据并指定分箱方法，其它参数可选
    combiner.fit(selected_data, y='Creditability', method='chi', min_samples=0.05)
    # 以字典形式保存分箱结果
    bins = combiner.export()
    print(bins)

drop_list = ['hj_1y_xfnl_delta_seconds', 'hj_3y_xfnl_delta_seconds', 'hj_1y_hkxw_delta_seconds',
             'hj_3y_hkxw_delta_seconds', 'blz_1', 'tongdun2_30', 'tongdun2_55', 'tongdun2_56', 'tongdun2_57',
             'tonglian_11', 'tonglian_113', 'tonglian_117', 'tonglian_12', 'tonglian_125', 'tonglian_13', 'tonglian_14',
             'tonglian_157', 'tonglian_16', 'tonglian_161', 'tonglian_25', 'tonglian_251', 'tonglian_252',
             'tonglian_26', 'tonglian_264', 'tonglian_265', 'tonglian_266', 'tonglian_267', 'tonglian_268',
             'tonglian_269', 'tonglian_27', 'tonglian_270', 'tonglian_28', 'tonglian_282', 'tonglian_283',
             'tonglian_284', 'tonglian_285', 'tonglian_286', 'tonglian_287', 'tonglian_288', 'tonglian_296',
             'tonglian_297', 'tonglian_298', 'tonglian_299', 'tonglian_30', 'tonglian_300', 'tonglian_301',
             'tonglian_302', 'tonglian_308', 'tonglian_314', 'tonglian_39', 'tonglian_40', 'tonglian_41', 'tonglian_42',
             'tonglian_45', 'tonglian_46', 'tonglian_47', 'tonglian_59', 'tonglian_60', 'tonglian_61', 'tonglian_65',
             'tonglian_73', 'tonglian_74', 'sms_cnt', 'sms_cnt_30d', 'sms_cnt_60d', 'lianyang_score_1',
             'friend_time_length_delta_seconds', 'friend_time_length_status',
             'relative_time_length_status_delta_seconds', 'time_length_delta_seconds', 'bairong_als_472',
             'bairong_als_477', 'bairong_als_541', 'bairong_als_553', 'bairong_als_617', 'bairong_als_629',
             'bairong_als_653', 'bairong_als_683', 'bairong_als_686', 'bairong_als_687', 'bairong_als_705',
             'bairong_als_721', 'bairong_als_723', 'bairong_als_729', 'bairong_als_759', 'bairong_als_762',
             'bairong_als_763', 'bairong_als_776', 'bairong_als_781', 'bairong_als_799', 'bairong_als_805',
             'bairong_als_806', 'bairong_als_807', 'bairong_als_808', 'bairong_score_1', 'contacts_var001',
             'contacts_var002', 'contacts_var003', 'contacts_var004', 'contacts_var005', 'contacts_var006',
             'contacts_var007', 'hujin_credit_1', 'hujin_credit_4', 'hujin_credit_6', 'hujin_credit_20',
             'hujin_credit_28', 'hujin_credit_29', 'hujin_credit_30', 'hujin_credit_31', 'hujin_credit_41',
             'tianchuang_329', 'tianchuang_343', 'tianchuang_344', 'tianchuang_345', 'tianchuang_346', 'tianchuang_347',
             'tanzhi_130', 'tanzhi_190', 'tanzhi_250', 'tanzhi_301', 'tanzhi_302', 'act_first_reg_time_d2dt',
             'act_last_reg_time_d2dt', 'act_reg_time_d2dt', 'user_id']

def get_all_user():
    con = pymysql.connect(**DB.model_analysis_config)
    df = pd.read_sql("SELECT user_id, created_time FROM model_analysis.mkt_user_y_v1;", con)
    return df

def test():
    data = pd.read_csv('../feature/output/concat_iv/all_factor.csv')
    users = get_all_user()
    test_user = users[(users['created_time'] > '2023-01-01 00:00:00') & (users['created_time'] < '2023-02-01 00:00:00')]
    data_user = users[users['created_time'] < '2023-01-01 00:00:00']
    test = pd.merge(test_user, data, on='user_id')
    data = pd.merge(data_user, data, on='user_id')
    test.pop('created_time')
    data.pop('created_time')
    test.pop('y')
    data.pop('y')

    print(f'data shape: {data.shape}')
    data.drop(labels=drop_list, axis=1, inplace=True)
    test.drop(labels=drop_list, axis=1, inplace=True)
    print(f'data shape: {data.shape}')

    # 查看变量稳定性PSI
    psi_res = toad.metrics.PSI(data, test)
    psi_df = pd.DataFrame(psi_res)
    psi_df.to_csv('../feature/output/concat_iv/feature_psi_train.csv')


def bin_plot_to_img():
    dat = pd.read_csv('../feature/output/iv_file/TianChuang_v3_iv.csv')
    dat.pop('user_id')
    biner = toad.transform.Combiner()
    biner.fit(dat, y='y', method='quantile', empty_separate=True)


def quantile_bin(dat):
    dat = pd.read_csv('../feature/output/concat_iv/all_factor.csv')
    dat.pop('user_id')
    columns = list(dat.columns)
    columns.remove('y')
    oot = pd.read_csv('../feature/output/concat_iv/oot_data.csv')
    print(oot.shape)
    oot.pop('user_id')

    biner = toad.transform.Combiner()
    biner.fit(dat, y='y', method='quantile', empty_separate=True)
    train, test = sc.split_df(dat, 'y').values()
    train_bins = sc.woebin(train, y='y', check_cate_num=False)
    test_bins = sc.woebin(test, y='y', check_cate_num=False)
    oot_bins = sc.woebin(oot, y='y', check_cate_num=False)
    train_keys = train_bins.keys()
    test_keys = test_bins.keys()
    oot_keys = oot_bins.keys()

    wb = xlsxwriter.Workbook('./t0_feature_bin_plot.xlsx')
    sheet = wb.add_worksheet('bin_plot')
    sheet.hide_gridlines(2)  # 隐藏网格线
    for i in range(100000):
        sheet.set_row(i, 10)
    sheet.set_column(0, 1000, 10)

    for i, k in enumerate(columns):
        if not any([k in train_keys, k in test_keys, k in oot_keys]):
            print('\033[all feature bin is null.\033[0m')
            continue
        # 大批量作图导致内存溢出异常，改为分变量作图
        train_plts = sc.woebin_plot(train_bins[k], title='TRAIN') if k in train_keys else {k: ''}
        test_plts = sc.woebin_plot(test_bins[k], title='TEST') if k in test_keys else {k: ''}
        oot_plts = sc.woebin_plot(oot_bins[k], title='OOT') if k in oot_keys else {k: ''}

        row = i * 35
        for j, plts in enumerate([train_plts, test_plts, oot_plts]):
            col = j * 8
            fig = plts.get(k)
            if not fig:
                print(f'\032[index:{j}, feature plot is null.\033[0m')
                continue
            img_data = BytesIO()
            fig.savefig(img_data, bbox_inches='tight')
            sheet.insert_image(row, col, '', {"image_data": img_data})
            plt.close(fig)
    wb.close()


if __name__ == '__main__':
    get_data_quality()
