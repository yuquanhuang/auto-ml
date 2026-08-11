import pandas as pd
import scorecardpy as sc
import joblib
import json
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from feature.feature_check import category_codes

# , 'gps_address'
read_cols = ['inner_app', 'hengpu_1', 'voclano_net_score', 'tianchuang_344',
             'sms_yuqi_tx_summount_60d', 'relative_time_length_status_delta_seconds', 'hj_1y_hkxw_delta_seconds',
             'hj_3y_hkxw_delta_seconds', 'hj_3y_xfnl_delta_seconds', 'hj_1y_xfnl_delta_seconds', 'hujin_credit_3',
             'hujin_credit_4', 'hujin_credit_13', 'hujin_credit_24', 'hujin_credit_25', 'hujin_credit_26',
             'hujin_credit_28', 'hujin_credit_29', 'huarong2_361', 'huarong6_507', 'huarong3_14', 'huarong3_29',
             'huarong3_133', 'huarong3_134']
# factor table
# ApiField,HengPu,Zijie,DeviceFactor,GeographyLocationGPS,TianChuang,SmS,MobileCheck,Hangju,NifaCreditReport,Huarong2,Huarong3,Huarong6


def train_and_woebin():
    data = pd.read_csv('../feature/output/concat_iv/all_factor.csv', usecols=read_cols+['y'])
    # data = pd.read_csv('../feature/output/iv_file/NifaCreditReport_v3_iv.csv')
    # data.pop('user_id')
    print(data.shape)
    # 数据预筛，随机选取30%数据作为oot
    oot_dat = data.sample(frac=0.3)
    train_test = data.drop(oot_dat.index)
    # 去掉时间字段
    # train_test = check_datetime_cols(train_test)
    # oot_dat = check_datetime_cols(oot_dat)
    # 字符数据转化为数字
    train_test = category_codes(train_test)
    oot_dat = category_codes(oot_dat)
    data = category_codes(data)
    train_test = train_test.fillna(-1)
    oot_dat = oot_dat.fillna(-1)
    data.to_dict()
    # 数据划分，woe转换
    print('split data and woe bin')
    train, test = sc.split_df(train_test, 'y').values()
    bins = sc.woebin(data, y='y', check_cate_num=False)
    # 保存woebin
    # dict_bins = {k: v.to_dict(orient='records') for k, v in bins.items()}
    # with open('../model/intention_t0_lr_woebin.txt', 'w') as f:
    #     f.write(json.dumps(dict_bins))
    print('apply woe bin')
    train_woe = sc.woebin_ply(train, bins)
    test_woe = sc.woebin_ply(test, bins)
    oot_woe = sc.woebin_ply(oot_dat, bins)
    # 划分x，y
    print('split woe x y')
    x_train = train_woe.loc[:, train_woe.columns != 'y']
    x_test = test_woe.loc[:, train_woe.columns != 'y']
    x_oot = oot_woe.loc[:, oot_woe.columns != 'y']
    y_train = train_woe.loc[:, 'y']
    y_test = test_woe.loc[:, 'y']
    y_oot = oot_woe.loc[:, 'y']
    train_cols = x_train.columns
    # 训练
    imputer = SimpleImputer(strategy='mean')
    x_train = imputer.fit_transform(x_train)
    print('Starting train')
    lrm2 = LogisticRegression(penalty='l1', C=0.5, solver='liblinear', n_jobs=-1)
    lrm2.fit(x_train, y_train)
    # joblib.dump(lrm2, '../model/intention_t0_lr_model_v1.pkl')
    # 预测
    print('predict prob')
    train_pred2 = lrm2.predict_proba(x_train)[:, 1]
    test_pred2 = lrm2.predict_proba(x_test)[:, 1]
    oot_pred2 = lrm2.predict_proba(x_oot)[:, 1]
    # 评估

    fpr_train, tpr_train, the_train = roc_curve(y_train, train_pred2)
    fpr_test, tpr_test, the_test = roc_curve(y_test, test_pred2)
    fpr_oot, tpr_oot, the_oot = roc_curve(y_oot, oot_pred2)
    print(f'train2 auc: {roc_auc_score(y_train, train_pred2)}')
    print(f'test2 auc: {roc_auc_score(y_test, test_pred2)}')
    print(f'oot2 auc: {roc_auc_score(y_oot, oot_pred2)}')
    print(f'train2 ks: {max(tpr_train - fpr_train)}')
    print(f'test2 ks: {max(tpr_test - fpr_test)}')
    print(f'oot2 ks: {max(tpr_oot - fpr_oot)}')
    print('------eva performance------')
    # card = sc.scorecard(bins, lrm2, train_cols)
    # train_score = sc.scorecard_ply(train, card)
    # test_score = sc.scorecard_ply(test, card)
    # oot_score = sc.scorecard_ply(oot_dat, card)
    # psi_test = sc.perf_psi(
    #     score={'train': train_score, 'test': test_score},
    #     label={'train': y_train, 'test': y_test}
    # )
    # psi_oot = sc.perf_psi(
    #     score={'train': train_score, 'oot': oot_score},
    #     label={'train': y_train, 'oot': y_oot}
    # )
    # print(psi_test)
    # print(psi_oot)

    # train_perf = sc.perf_eva(y_train, train_pred2, title="train2")
    # test_perf = sc.perf_eva(y_test, test_pred2, title="test2")
    # oot_perf = sc.perf_eva(y_oot, oot_pred2, title="oot2")


if __name__ == '__main__':
    train_and_woebin()
    # codes_str()
