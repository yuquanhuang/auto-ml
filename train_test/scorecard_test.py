from io import BytesIO

import pandas as pd
import numpy as np
import pymysql
import scorecardpy as sc
import xlsxwriter
import matplotlib

from feature.feature_check import category_codes
from training.factor_category_map import xinyan_79, xinyan_80_81
from util.db import get_all_user

matplotlib.use('Agg')  # 在通过matplotlib画图时不显示图片，在画图量大时节省内存避免报错
from matplotlib import pyplot as plt

from config import DB
from feature.feature_importance.lightgbm_interface import LGBImportance
from util.log import logger, configure_logger

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
INVALID_FACTOR = ['cid', 'id', 'created_time', 'updated_time', 'decision_time', 'id_card_number', 'mobile', 'name',
                  'biz_flow_number', 'data_type', 'related_id', 'flow_number', 'order_number', 'loan_type',
                  'decision_stage', 'mobile_protyle', 'id_card_protyle', 'rank0', '__del_flag_']


def bin_plot_to_img():
    # 获取数据，也可以通过参数传入，数据包含目标值y和相关特征数据
    # dat = pd.read_csv('../feature/output/concat_iv/all_factor.csv')
    dat = pd.read_csv('../feature/output/iv_file/.csv')
    dat.pop('user_id')
    # train, test = sc.split_df(filter_dat, 'creditability').values()
    # print(filter_dat.head(5))
    special_dict = {k: ['-1'] for k in dat.columns}
    bins = sc.woebin(dat, y='y', special_values=special_dict, positive="bad|0")
    # bins = sc.woebin(dat, y='y')
    res = sc.woebin_plot(bins, title='train')
    for k, v in res.items():
        v.show()
        # img_data = BytesIO()
        # v.savefig(img_data)
        # img = resize_img(img_data)
        # img.save(f'./{k}.png')
        v.savefig(f'./{k}.png', bbox_inches='tight')


def bin_plot_to_excel():
    # test_cols = ['tonglian_51', 'sms_repay_tx_cnt_30d', 'sms_repay_tx_cnt_60d', 'tonglian_50', 'sms_repay_tx_cnt', 'y', 'user_id']
    importance_df = pd.read_csv('../feature/output/concat_iv/t30_app_train_feature_importance.csv')
    # psi_df = pd.read_csv('../feature/output/concat_iv/t30_app_feature_psi_train.csv')
    # dat = importance_df.merge(psi_df, on='feature')
    # dat = dat[(dat['importance'] > 0) & (dat['psi_oot'] < 0.2)]
    # feature_list = list(dat['feature'])
    feature_list = list(importance_df['feature'])
    data = pd.read_csv('../feature/output/concat_iv/all_factor.csv', usecols=feature_list + ['y', 'sample_time'])
    columns = list(data.columns)
    columns.remove('y')
    columns.remove('sample_time')

    oot = data[data['sample_time'] > '2022-12-01 00:00:00']
    test = data[(data['sample_time'] > '2022-11-01 00:00:00') & (data['sample_time'] < '2022-12-01 00:00:00')]
    train = data[data['sample_time'] < '2022-11-01 00:00:00']
    oot.pop('sample_time')
    test.pop('sample_time')
    train.pop('sample_time')
    # oot.pop('s_mobile')
    # test.pop('s_mobile')
    # train.pop('s_mobile')

    # 字符串因子转换为数值
    oot = category_codes(oot)
    test = category_codes(test)
    train = category_codes(train)

    # train, test = sc.split_df(dat, 'y').values()
    train_bins = sc.woebin(train, y='y', check_cate_num=False)
    test_bins = sc.woebin(test, y='y', check_cate_num=False)
    oot_bins = sc.woebin(oot, y='y', check_cate_num=False)
    train_keys = train_bins.keys()
    test_keys = test_bins.keys()
    oot_keys = oot_bins.keys()

    wb = xlsxwriter.Workbook('./t30_feature_bin_plot_app.xlsx')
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

        # 图片大小500*400, row=28, col=8
        # 640*480, row=40, col=9
        row = i * 31
        sheet.write_string(row, 0, k)
        for j, plts in enumerate([train_plts, test_plts, oot_plts]):
            col = j * 7
            fig = plts.get(k)
            if not fig:
                print(f'\032[index:{j}, feature plot is null.\033[0m')
                continue
            img_data = BytesIO()
            fig.savefig(img_data, bbox_inches='tight')
            sheet.insert_image(row + 1, col, '', {"image_data": img_data})
            # img_data.close()
            plt.close(fig)
    wb.close()


def convert_category(value_map: dict, x):
    if x is np.nan:
        return x
    return value_map.get(x)


def write_pic_excel():
    import xlsxwriter
    wb = xlsxwriter.Workbook('../training/model_auc_ks_lift_v2.xlsx')
    sheet = wb.add_worksheet('target_pic')
    sheet.hide_gridlines(2)  # 隐藏网格线
    str_format = wb.add_format({
        'bold': True,
        'font_size': 18
    })
    pic_list = [
        ['../training/psi_train_auc.png', '../training/psi_test_auc.png', '../training/psi_oot_auc.png'],
        ['../training/psi_train_ks.png', '../training/psi_test_ks.png', '../training/psi_oot_ks.png'],
        ['../training/psi_train_lift.png', '../training/psi_test_lift.png', '../training/psi_oot_lift.png']
                ]
    for index, pl in enumerate(pic_list):
        row = (index * 23) + 1
        for i, p in enumerate(pl):
            col = i * 7
            wst = p.rsplit('.', maxsplit=1)[0].split('/')[-1]
            upper_str = wst.split('_', maxsplit=1)[1].upper()
            sheet.write_string(row-1, col, upper_str, str_format)
            sheet.insert_image(row, col, p)
    wb.close()


def resize_img(img_buffer):
    from PIL import Image
    img = Image.open(img_buffer)
    # img = Image.frombuffer('L', (640, 480), img_buffer)
    img = img.resize((500, 400), Image.ANTIALIAS)
    # img.save('./test.png')
    img_bytes = img.tobytes()
    bo = BytesIO()
    # bo.write(img_bytes)
    img.save(bo, format='L')
    return bo


def merge_feature_name():
    feature_df = pd.read_csv('../feature/output/concat_iv/train_feature_importance.csv')
    data_df = pd.read_excel('../feature/output/concat_iv/数据字典.xlsx', sheet_name='Sheet1')
    merge_df = pd.merge(feature_df, data_df, left_on='feature', right_on='字段名', how='left')
    merge_df = merge_df[['feature', '中文释义', 'importance']]
    # merge_df.to_csv('../feature/output/concat_iv/feature_importance_name.csv', index=False)
    write = pd.ExcelWriter('../feature/output/concat_iv/feature_importance_name.xlsx', engine='xlsxwriter')
    merge_df.to_excel(write)
    write.close()


def pred_pivot():
    dat = pd.read_csv('../feature/output/concat_iv/oot_pred.csv')
    # dat['cut'] = pd.cut(dat['prob'], [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24, 0.27, 0.30])
    # dat['cut'] = pd.cut(dat['prob'], 10)
    dat['cut'] = pd.qcut(dat['prob'], 10, duplicates='drop')
    pivot = dat.pivot_table(index=['cut'], values='y', aggfunc=[np.sum, 'count'], margins=True).reset_index()
    # print(pivot)
    # cols = ['_'.join(ct) for ct in pivot.columns]
    cols = ['prob_cut', 'bad_count', 'total']
    pivot.columns = cols
    pivot['bad_rate'] = pivot['bad_count']/pivot['total']
    pivot['bad_percent'] = pivot['bad_rate'].apply(lambda x: format(x, '.2%'))
    # print(pivot)
    pivot.to_csv('../report/output_files/t0_app_oot_pivot_table_cut.csv')


if __name__ == '__main__':
    # import time
    # start = time.time()
    # write_pic_excel()
    bin_plot_to_excel()
    # bin_plot_to_img()
    # pred_pivot()
    # dat = pd.read_csv('../feature/output/iv_file/EssentialInfo_v3_iv.csv')
    # dat.drop(labels=['company', 'company_address', 'company_address_district', 'telephone'], axis=1, inplace=True)
    # dat.to_csv('../feature/output/iv_file/EssentialInfo_v3_iv.csv', index=False)
