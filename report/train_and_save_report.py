import datetime
import math
import time
import toad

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

from report.plot_auc_ks_lift import PlotKS, PlotAuc, PlotLift
from training.woe_transfer import woe_api_field_17, woe_device_app_version, woe_app_1

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

DATA_SET_CATEGORY = ('TRAIN', 'TEST', 'OOT', 'NEW_OOT')
DATA_SET_CATEGORY_LOWER = ('train', 'test', 'oot', 'new_oot')


def lgb_model_train(train_sample, test_sample, oot_sample, model_params: dict, new_oot_sample=None, model_name_en='',
                    model_name_cn='', **kwargs):
    train_set_time_range = kwargs.get('train_sample_time', '')
    test_set_time_range = kwargs.get('test_sample_time', '')
    oot_set_time_range = kwargs.get('oot_sample_time', '')
    new_oot_set_time_range = kwargs.get('new_oot_sample_time', '')
    model_name_en = 'model_' + datetime.datetime.today().strftime(
        '%Y%m%d%H%M%S') if not model_name_en else model_name_en
    model_report_file_name = kwargs.get('model_file', 'model_report.xlsx')

    new_oot_sample = new_oot_sample if new_oot_sample is not None else oot_sample
    # 去掉时间字段
    # train_test = check_datetime_cols(data)
    # oot_dat = check_datetime_cols(oot)
    # 字符数据转化为数字
    new_oot = category_codes(new_oot_sample)
    oot = category_codes(oot_sample)
    test = category_codes(test_sample)
    train = category_codes(train_sample)
    print(f'train shape: {train.shape}')
    print(f'test shape: {test.shape}')
    print(f'oot shape: {oot.shape}')
    print(f'new oot shape: {new_oot.shape}')

    x_new_oot = new_oot.loc[:, new_oot.columns != 'y']
    y_new_oot = new_oot['y']
    x_oot = oot.loc[:, oot.columns != 'y']
    y_oot = oot['y']
    x_train = train.loc[:, train.columns != 'y']
    y_train = train['y']
    x_test = test.loc[:, test.columns != 'y']
    y_test = test['y']

    # # 构建Means报告
    train_means = means_report(x_train)
    test_means = means_report(x_test)
    oot_means = means_report(x_oot)
    new_oot_means = means_report(x_new_oot)

    # 构建LGB的dataset格式数据
    lgb_train = lgb.Dataset(x_train, y_train)
    lgb_test = lgb.Dataset(x_test, y_test, reference=lgb_train)
    lgb_oot = lgb.Dataset(x_oot, y_oot, reference=lgb_train)
    # 训练 train
    clf = lgb.train(model_params, lgb_train, valid_sets=[lgb_train, lgb_test])

    # # 获取特征重要性
    feature_names = clf.feature_name()
    feature_importance = clf.feature_importance(iteration=clf.best_iteration)
    im_df = pd.DataFrame({'feature': feature_names, 'importance': feature_importance})
    im_df.sort_values(by='importance', ascending=False, inplace=True)

    # # 生成Gains报告
    train_gains = gains_report(clf.predict(x_train), y_train, n_bins=10)
    test_gains = gains_report(clf.predict(x_test), y_test, n_bins=10)
    oot_gains = gains_report(clf.predict(x_oot), y_oot, n_bins=10)
    new_oot_gains = gains_report(clf.predict(x_new_oot), y_new_oot, n_bins=10)

    # # 保存模型
    joblib.dump(clf, '../model/intention_t0_lgb_model_v4.pkl')
    # # 预测数据集
    train_pred = clf.predict(x_train)
    test_pred = clf.predict(x_test)
    oot_pred = clf.predict(x_oot)
    new_oot_pred = clf.predict(x_new_oot)
    oot_psi = toad.metrics.PSI(train_pred, oot_pred)
    new_oot_psi = toad.metrics.PSI(train_pred, new_oot_pred)
    print(f'model oot new_oot psi: {oot_psi}, {new_oot_psi}')
    fpr_train, tpr_train, the_train = roc_curve(y_train, train_pred)
    fpr_test, tpr_test, the_test = roc_curve(y_test, test_pred)
    fpr_oot, tpr_oot, the_oot = roc_curve(y_oot, oot_pred)
    print(f'train auc: {roc_auc_score(y_train, train_pred)}')
    print(f'test auc: {roc_auc_score(y_test, test_pred)}')
    print(f'oot auc: {roc_auc_score(y_oot, oot_pred)}')
    print(f'train ks: {max(tpr_train - fpr_train)}')
    print(f'test ks: {max(tpr_test - fpr_test)}')
    print(f'oot ks: {max(tpr_oot - fpr_oot)}')

    save_flag = True
    save_name = model_name_en
    image_suffix = 'png'
    PlotKS(train_pred, y_train, 10, 0, save_name=f'{save_name}_train_ks.{image_suffix}', save=save_flag)
    PlotAuc(y_train, train_pred, save_name=f'{save_name}_train_auc.{image_suffix}', save=save_flag)
    PlotLift(y_train, train_pred, 2, save_name=f'{save_name}_train_lift.{image_suffix}', save=save_flag)

    PlotKS(test_pred, y_test, 10, 0, save_name=f'{save_name}_test_ks.{image_suffix}', save=save_flag)
    PlotAuc(y_test, test_pred, save_name=f'{save_name}_test_auc.{image_suffix}', save=save_flag)
    PlotLift(y_test, test_pred, 2, save_name=f'{save_name}_test_lift.{image_suffix}', save=save_flag)

    PlotKS(oot_pred, y_oot, 10, 0, save_name=f'{save_name}_oot_ks.{image_suffix}', save=save_flag)
    PlotAuc(y_oot, oot_pred, save_name=f'{save_name}_oot_auc.{image_suffix}', save=save_flag)
    PlotLift(y_oot, oot_pred, 2, save_name=f'{save_name}_oot_lift.{image_suffix}', save=save_flag)

    PlotKS(new_oot_pred, y_new_oot, 10, 0, save_name=f'{save_name}_new_oot_ks.{image_suffix}', save=save_flag)
    PlotAuc(y_new_oot, new_oot_pred, save_name=f'{save_name}_new_oot_auc.{image_suffix}', save=save_flag)
    PlotLift(y_new_oot, new_oot_pred, 2, save_name=f'{save_name}_new_oot_lift.{image_suffix}', save=save_flag)

    base_df = pd.DataFrame(
        {'name': ['model_name_en', 'model_name_en', 'train_sample', 'test_sample', 'oot_sample', 'new_oot_sample',
                  'model_oot_psi', 'model_new_oot_psi'],
         'value': [model_name_en, model_name_cn, train_set_time_range, test_set_time_range, oot_set_time_range,
                   new_oot_set_time_range, oot_psi, new_oot_psi]})
    params_df = pd.DataFrame({'model_param': list(model_params.keys()), 'value': list(model_params.values())})

    im_factor_name = get_factor_comment(list(im_df['feature']))
    im_df = im_df.merge(im_factor_name, how='left', left_on='feature', right_on='column_name')
    im_df.pop('column_name')

    with pd.ExcelWriter(f'./{model_report_file_name}', engine="xlsxwriter") as writer:
        wb = writer.book
        formate = wb.add_format({"border": 1})
        fmt = writer.book.add_format({"font_name": "Calibri"})
        # wb.formats[0].set_font_name('Calibri')
        # 模型参数写Excel
        # params_df.to_excel(writer, sheet_name='Index', startrow=len(base_df.index) + 3, startcol=0, index=False)
        write_df(params_df, writer, 'Index', formate, font_fmt=fmt)
        # 模型名及样本范围写Excel
        # base_df.to_excel(writer, sheet_name='Index', startrow=1, startcol=0, index=False)
        write_df(base_df, writer, 'Index', formate, 1, start_row=len(params_df.index) + 3, font_fmt=fmt)
        # 入模因子及重要性写Excel
        # im_df.to_excel(writer, sheet_name='Importance', startrow=1, startcol=0, index=False)
        write_df(im_df, writer, 'Importance', formate, font_fmt=fmt)
        # gains写Excel
        for i, data in enumerate(zip(DATA_SET_CATEGORY, (train_gains, test_gains, oot_gains, new_oot_gains))):
            sheet = 'Gains'
            write_df(data, writer, sheet, formate, i, font_fmt=fmt)
        # means写Excel
        for i, data in enumerate(zip(DATA_SET_CATEGORY, (train_means, test_means, oot_means, new_oot_means))):
            sheet = 'Means'
            write_df(data, writer, sheet, formate, i, font_fmt=fmt)
        # 指标图写Excel
        pic_sheet = wb.add_worksheet('Behavior Chart')
        write_pic_to_excel(pic_sheet, model_name_en)


def write_df(data, writer, sheet, formate=None, i=0, start_row=None, font_fmt=None):
    df = data[1] if isinstance(data, tuple) else data
    start_row = (df.shape[0] + 3) * i + 1 if not start_row else start_row
    df.to_excel(writer, sheet_name=sheet, startrow=start_row, startcol=0, index=False)
    sheet = writer.sheets[sheet]
    sheet.hide_gridlines(2)  # 隐藏网格线
    sheet.set_column(0, 100, cell_format=font_fmt)
    for i in range(500):
        sheet.set_row(i, cell_format=font_fmt)
    if isinstance(data, tuple):
        sheet.write_string(start_row - 1, 0, data[0])
    # 获取列宽
    value_width = max_col_len(df)
    # 设置列宽
    for i, width in enumerate(value_width):
        sheet.set_column(i, i, width)
    if formate:
        sheet.conditional_format(start_row, 0, start_row + len(df.index), len(df.columns) - 1,
                                 options={"type": "formula", "criteria": "True", "format": formate})


def max_col_len(data, is_column=False):
    column_width = data.columns.to_series().apply(lambda x: len(x.encode('gbk'))).values
    if is_column:
        return column_width
    value_width = data.astype(str).applymap(lambda x: len(x.encode('gbk'))).agg(max).values
    max_width = np.max([column_width, value_width], axis=0)
    return max_width


def data_set_dis(data):
    d_count = data.count()
    d_sum = data.sum()
    d_rate = d_sum / d_count
    return d_count, d_sum, d_rate


def get_factor_comment(factors):
    # 查询因子中文释义
    con = pymysql.connect(**DB.model_analysis_config)
    sql = f"""
    SELECT column_name, column_comment as comment FROM information_schema.`columns` WHERE table_schema='shoufuyou_user_profile' 
    AND column_name IN {tuple(factors)}
    """
    df = pd.read_sql(sql, con)
    return df


def write_pic_to_excel(sheet, model_name_en):
    sheet.hide_gridlines(2)  # 隐藏网格线
    image_path = './images/'
    pic_list = []
    for target in ('auc', 'ks', 'lift'):
        pic_tuple_list = []
        for classified in DATA_SET_CATEGORY_LOWER:
            name = '_'.join((classified.upper(), target.upper()))
            pic_name = '_'.join((model_name_en, classified, target))
            pic_tuple_list.append((name, image_path + pic_name + '.png'))
        pic_list.append(pic_tuple_list)
    for index, pic_tuple in enumerate(pic_list):
        row = (index * 23) + 1
        for i, pt in enumerate(pic_tuple):
            col = i * 7
            sheet.write_string(row - 1, col, pt[0])
            sheet.insert_image(row, col, pt[1])


if __name__ == '__main__':
    # write_pic_to_excel('gt30_app_intention_lgb_v1')
    importance_df = pd.read_csv('../feature/output/concat_iv/t30_app_train_feature_importance.csv')
    feature_list = list(importance_df['feature'])
    print(len(feature_list))
    data = pd.read_csv('../feature/output/concat_iv/all_factor.csv', usecols=feature_list + ['y', 'sample_time'])
    data['api_field_17'] = data['api_field_17'].apply(lambda x: woe_api_field_17(x))
    data['app_1'] = data['app_1'].apply(lambda x: woe_app_1(x))
    data['device_app_version'] = data['device_app_version'].apply(lambda x: woe_device_app_version(x))

    new_oot = data[data['sample_time'] > '2023-01-01 00:00:00']
    oot = data[(data['sample_time'] > '2022-12-01 00:00:00') & (data['sample_time'] < '2023-01-01 00:00:00')]
    test = data[(data['sample_time'] > '2022-11-01 00:00:00') & (data['sample_time'] < '2022-12-01 00:00:00')]
    train = data[(data['sample_time'] < '2022-11-01 00:00:00') & (data['sample_time'] > '2022-07-01 00:00:00')]
    old_oot = data[data['sample_time'] < '2022-07-01 00:00:00']

    new_oot.drop(labels=['sample_time'], axis=1, inplace=True, errors='ignore')
    oot.drop(labels=['sample_time'], axis=1, inplace=True, errors='ignore')
    test.drop(labels=['sample_time'], axis=1, inplace=True, errors='ignore')
    train.drop(labels=['sample_time'], axis=1, inplace=True, errors='ignore')

    # train.to_csv('../feature/output/concat_iv/t30_train_set.csv', index=False)
    # test.to_csv('../feature/output/concat_iv/t30_test_set.csv', index=False)
    # oot.to_csv('../feature/output/concat_iv/t30_oot_set.csv', index=False)
    # oot.to_csv('../feature/output/concat_iv/t30_new_oot_set.csv', index=False)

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
        # 'early_stopping_round': 80
    }
    lgb_model_train(train, test, oot, params, new_oot_sample=new_oot, model_name_en='gt30_app_intention_lgb_v4',
                    model_name_cn='t30+ APP意向度模型',
                    train_sample_time='202207-202210', test_sample_time='202211', oot_sample_time='202212',
                    new_oot_sample_time='202301',
                    model_file='gt30_app_intention_model_report_v4.xlsx')
