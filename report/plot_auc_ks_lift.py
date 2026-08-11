# -*- coding: utf-8 -*-

from scipy.stats import scoreatpercentile
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, auc, confusion_matrix

plt.rcParams['font.sans-serif'] = ['SimHei']
save_path = './images/'


def PlotKS(preds_test, labels, n, asc, save_name='ks', save=False):
    # preds is score: asc=1
    # preds is prob: asc=0

    pred = preds_test  # 预测值
    bad = labels  # 取1为bad, 0为good
    ksds = pd.DataFrame({'bad': bad, 'pred': pred})
    ksds['good'] = 1 - ksds.bad

    if asc == 1:
        ksds1 = ksds.sort_values(by=['pred', 'bad'], ascending=[True, True])
    elif asc == 0:
        ksds1 = ksds.sort_values(by=['pred', 'bad'], ascending=[False, True])
    ksds1.index = range(len(ksds1.pred))
    ksds1['cumsum_good1'] = 1.0 * ksds1.good.cumsum() / sum(ksds1.good)
    ksds1['cumsum_bad1'] = 1.0 * ksds1.bad.cumsum() / sum(ksds1.bad)

    if asc == 1:
        ksds2 = ksds.sort_values(by=['pred', 'bad'], ascending=[True, False])
    elif asc == 0:
        ksds2 = ksds.sort_values(by=['pred', 'bad'], ascending=[False, False])
    ksds2.index = range(len(ksds2.pred))
    ksds2['cumsum_good2'] = 1.0 * ksds2.good.cumsum() / sum(ksds2.good)
    ksds2['cumsum_bad2'] = 1.0 * ksds2.bad.cumsum() / sum(ksds2.bad)

    # ksds1 ksds2 -> average
    ksds = ksds1[['cumsum_good1', 'cumsum_bad1']]
    ksds['cumsum_good2'] = ksds2['cumsum_good2']
    ksds['cumsum_bad2'] = ksds2['cumsum_bad2']
    ksds['cumsum_good'] = (ksds['cumsum_good1'] + ksds['cumsum_good2']) / 2
    ksds['cumsum_bad'] = (ksds['cumsum_bad1'] + ksds['cumsum_bad2']) / 2

    # ks
    ksds['ks'] = ksds['cumsum_bad'] - ksds['cumsum_good']
    ksds['tile0'] = range(1, len(ksds.ks) + 1)
    ksds['tile'] = 1.0 * ksds['tile0'] / len(ksds['tile0'])

    qe = list(np.arange(0, 1, 1.0 / n))
    qe.append(1)
    qe = qe[1:]

    ks_index = pd.Series(ksds.index)
    ks_index = ks_index.quantile(q=qe)
    ks_index = np.ceil(ks_index).astype(int)
    ks_index = list(ks_index)

    ksds = ksds.loc[ks_index]
    ksds = ksds[['tile', 'cumsum_good', 'cumsum_bad', 'ks']]

    ksds0 = np.array([[0, 0, 0, 0]])
    ksds = np.concatenate([ksds0, ksds], axis=0)

    ksds = pd.DataFrame(ksds, columns=['tile', 'cumsum_good', 'cumsum_bad', 'ks'])

    ks_value = ksds.ks.max()
    ks_pop = ksds.tile[ksds.ks.idxmax()]
    # print ('ks_value is ' + str(np.round(ks_value, 4)) + ' at pop = ' + str(np.round(ks_pop, 4)))

    # chart
    plt.figure(figsize=(5, 4))
    plt.plot(ksds.tile, ksds.cumsum_good, label='累计好客户', color='blue', linestyle='-', linewidth=2)
    plt.plot(ksds.tile, ksds.cumsum_bad, label='累计坏客户', color='red', linestyle='-', linewidth=2)
    plt.plot(ksds.tile, ksds.ks, label='ks值', color='green', linestyle='-', linewidth=2)

    plt.axvline(ks_pop, color='gray', linestyle='--')
    plt.axhline(ks_value, color='green', linestyle='--')
    plt.axhline(ksds.loc[ksds.ks.idxmax(), 'cumsum_good'], color='blue', linestyle='--')
    plt.axhline(ksds.loc[ksds.ks.idxmax(), 'cumsum_bad'], color='red', linestyle='--')
    plt.title('KS=%s ' % np.round(ks_value, 4) + 'at Pop=%s' % np.round(ks_pop, 4), fontsize=15)
    plt.rcParams.update({'font.size': 12})
    plt.legend()
    if save:
        plt.savefig(f"{save_path}{save_name}")
        plt.close()
    else:
        plt.show()


def PlotAuc(y_test, pred, save_name='auc', save=False):
    result = pd.DataFrame({'target': y_test, 'proba': pred})
    fpr, tpr, threshold = roc_curve(result['target'], result['proba'])  ###计算真正率和假正率  
    roc_auc = auc(fpr, tpr)  ###计算auc的值  
    # plt.figure()
    lw = 2
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, color='darkorange', lw=lw, label='ROC curve (area = %0.4f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Roc Curve')
    plt.rcParams.update({'font.size': 12})
    plt.legend(loc="lower right")
    if save:
        plt.savefig(f"{save_path}{save_name}")
        plt.close()
    else:
        plt.show()


# y_test:类型位数组类型
# pred:类型位数组类型,flag:1累计，其他未非累计
def PlotLift(y_test, pred, flag=1, save_name='lift', save=False):
    result = pd.DataFrame({'target': y_test, 'proba': pred})

    result.sort_values(by=['proba'], ascending=False, inplace=True)
    result.reset_index(drop=True, inplace=True)
    result_ = result.copy()
    proba_copy = result.proba.copy()
    for i in range(10):
        point1 = scoreatpercentile(result_.index, i * (100 / 10))
        point2 = scoreatpercentile(result_.index, (i + 1) * (100 / 10))
        proba_copy[(result_.index >= point1) & (result_.index <= point2)] = ((i + 1))
    result_['grade'] = proba_copy
    df_gain = result_.groupby(by=['grade'], sort=True).sum() / (len(result) / 10) * 100
    df_gain['total_rate'] = result_.groupby(by=['grade'], sort=True)['target'].count() / result_.shape[0]
    df_gain['total_cum'] = df_gain['total_rate'].cumsum()
    df_gain['target_rate'] = result_.groupby(by=['grade'], sort=True)['target'].sum() / result_['target'].sum()
    df_gain['target_cum'] = df_gain['target_rate'].cumsum()
    df_gain['lift_cum'] = df_gain['target_cum'] / df_gain['total_cum']
    df_gain['lift_rate'] = df_gain['target_rate'] / df_gain['total_rate']
    if flag == 1:
        plt.plot(df_gain['lift_cum'], color='red')
        for xy in zip(df_gain['lift_cum'].reset_index().values):
            plt.annotate("%s" % round(xy[0][1], 2), xy=xy[0], xytext=(-20, 10), textcoords='offset points')
        # plt.plot(df_gain.index,[sum(result['target'])*100.0/len(result['target'])]*len(df_gain.index), color='blue')

    else:
        plt.plot(df_gain['lift_rate'], color='red')
        for xy in zip(df_gain['lift_rate'].reset_index().values):
            plt.annotate("%s" % round(xy[0][1], 2), xy=xy[0], xytext=(-20, 10), textcoords='offset points')
        # plt.plot(df_gain.index,[sum(result['target'])*100.0/len(result['target'])]*len(df_gain.index), color='blue')
    plt.title('Lift Curve')
    plt.xlabel('Decile')
    plt.ylabel('Bad Rate (%)')
    plt.xticks([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    fig = plt.gcf()
    fig.set_size_inches(5, 4)
    plt.rcParams.update({'font.size': 12})
    if save:
        plt.savefig(f"{save_path}{save_name}")
        plt.close()
    else:
        plt.show()


# 精准率 召唤率，F1指标， thresholds：阈值列表
def Plot_Pre_recall_f1(y_test, pred, thresholds):
    prcison = []
    recall = []
    F1_score = []
    result = pd.DataFrame({'target': y_test, 'proba': pred})
    for i in thresholds:
        precision_prob = result['proba'] > i
        tn, fp, fn, tp = confusion_matrix(y_test, precision_prob.astype(int)).ravel()
        P = tp / (fp + tp)
        R = tp / (fn + tp)
        F1 = 2 * (P * R) / (P + R)
        prcison.append(P)
        recall.append(R)
        F1_score.append(F1)
    pdata = pd.DataFrame(prcison, columns=['precision'])
    rdata = pd.DataFrame(recall, columns=['recall'])
    thta = pd.DataFrame(thresholds, columns=['shita'])
    f1 = pd.DataFrame(F1_score, columns=['f1_score'])
    prfdata = pd.concat([pdata, rdata, f1, thta], axis=1)
    prfdata.set_index(['shita'], inplace=True)

    plt.figure(figsize=(5, 4))
    plt.plot(prfdata['f1_score'], color='red', label='f1_score')
    plt.plot(prfdata['precision'], color='blue', label='precision')
    plt.plot(prfdata['recall'], color='black', label='recall')
    for xy in zip(prfdata['f1_score'].reset_index().values):
        plt.annotate("%s" % round(xy[0][1], 2), xy=xy[0], xytext=(-20, 10), textcoords='offset points')

    for xy in zip(prfdata['precision'].reset_index().values):
        plt.annotate("%s" % round(xy[0][1], 2), xy=xy[0], xytext=(-20, 10), textcoords='offset points')

    for xy in zip(prfdata['recall'].reset_index().values):
        plt.annotate("%s" % round(xy[0][1], 2), xy=xy[0], xytext=(-20, 10), textcoords='offset points')

    #    plt.plot(prfdata.index,[sum(result['target'])*100.0/len(result['target'])]*len(prfdata.index), color='blue')
    plt.title('precision recall f1_score')
    plt.xlabel('thresholds')
    plt.ylabel('negtive Rate (%)')
    plt.xticks(prfdata.index)
    plt.legend(loc='upper right')
    fig = plt.gcf()
    fig.set_size_inches(5, 4)
    # plt.savefig("./train.png")
    plt.show()


if __name__ == '__main__':
    pass
    # 训练数据的AUC KS LIFT曲线
    # preds_mdl = model_lgb.predict(X_mdl, num_iteration=model_lgb.best_iteration)
    # label_mdl = y_mdl.values.ravel()
    # plt_alk.PlotKS(preds_mdl, label_mdl, 10, 0)
    # plt_alk.PlotAuc(label_mdl, preds_mdl)
    # plt_alk.PlotLift(label_mdl, preds_mdl, 2)
    #
    # # 验证数据的AUC KS LIFT曲线
    # preds_val = model_lgb.predict(X_val, num_iteration=model_lgb.best_iteration)
    # label_val = y_val.values.ravel()
    # plt_alk.PlotKS(preds_val, label_val, 10, 0)
    # plt_alk.PlotAuc(label_val, preds_val)
    # plt_alk.PlotLift(label_val, preds_val, 2)
    #
    # # OOT1测试数据的AUC KS LIFT曲线
    # preds_oot1 = model_lgb.predict(X_oot1, num_iteration=model_lgb.best_iteration)
    # label_val1 = y_oot1.values.ravel()
    # plt_alk.PlotKS(preds_oot1, label_val1, 10, 0)
    # plt_alk.PlotAuc(label_val1, preds_oot1)
    # plt_alk.PlotLift(label_val1, preds_oot1, 2)
