"""
Pearson相关系数：对定距连续变量的数据进行计算。是介于-1和1之间的值，用于描述两组线性的数据一同变化移动的趋势：
当两个变量的线性关系增强时，相关系数趋于1或-1；
当其中一个变量增大时，另一个变量也跟着增大，则两个变量正相关 ，相关系数大于0；
当其中一个变量增大时，另一个变量却跟着减小，则两个变量负相关，则相关系数小于0；
当两个变量的相关系数等于0时，则表明两个变量之间不存在线性相关关系

Spearman秩相关系数：是度量两个变量之间的统计相关性的指标，用来评估当前单调函数来描述俩个变量之间的关系有多好：
在没有重复数据的情况下，如果一个变量是另一个变量的严格单调函数，按摩二者之间的spearman秩相关系数就是1或+1 ，称为完全soearman相关
如果其中一个变量增大时，另一个变量也跟着增大时，则spearman秩相关系数时正的
如果其中一个变量增大时，另一个变量却跟着减少时，则spearman秩相关系数时负的
如果其中一个变量变化时候，另一个变量没有变化，spearman秩相关系为0
随着两个变量越来越接近严格单调函数时，spearman秩相关系数在数值上越来越大。

Kendall（肯德尔等级）相关系数：肯德尔相关系数是一个用来测量两个随机变量相关性的统计值：
一个肯德尔检验是一个无参数假设检验，它使用计算而得的相关系数去检验两个随机变量的统计依赖性。
肯德尔相关系数的取值范围在-1到1之间，
当τ为1时，表示两个随机变量拥有一致的等级相关性；当τ为-1时，表示两个随机变量拥有完全相反的等级相关性；
当τ为0时，表示两个随机变量是相互独立的。
"""

import pandas as pd
import numpy as np
from datetime import datetime


class FeatureCorr:

    def __init__(self, sample_data, method, is_filter=False, threshold=0.7, to_csv=False, file_name=''):
        """
        计算变量相关性
        :param sample_data: 需要计算相关性的数据，类型 dataframe
        :param method: 相关性计算方法 pearson,spearman,kendall
        :param is_filter: 是否过滤，为True时必要传入threshold，否则使用默认值
        :param threshold: 过滤阈值
        :param to_csv: 是否写csv
        :param file_name: 如果to_csv=True，则需要传入文件名，否则使用默认生成文件名
        """
        self.sample_data = sample_data
        self.method = method
        self.filter = is_filter
        self.threshold = threshold
        self.to_csv = to_csv
        self.file_name = file_name if file_name else f"./corr_result_{datetime.now().strftime('%Y%m%d%H%M%S')}.csv"

    def calculate_corr(self):
        corr_res = self.sample_data.corr(method=self.method)
        if self.to_csv:
            corr_res.to_csv(self.file_name)
        if self.filter:
            corr_res = self._filter_corr(corr_res)
        return corr_res

    def _filter_corr(self, corr_res):
        upper = corr_res.where(np.triu(np.ones(corr_res.shape), k=1).astype(np.bool_))
        corr_drop = [column for column in upper.columns if any(upper[column].abs() > self.threshold)]
        corr_df = corr_res.drop(corr_drop, axis=1, errors='ignore')
        return corr_df


# 直接调用方法传入数据计算过滤并返回结果
def filter_corr(data, threshold=0.7, method='spearman'):
    # data = pd.read_csv('../feature/output/concat_iv/all_factor.csv')
    corr_df = data.corr(method=method)
    upper = corr_df.where(np.triu(np.ones(corr_df.shape), k=1).astype(np.bool_))
    corr_drop = [column for column in upper.columns if any(upper[column].abs() > threshold)]
    corr_df = corr_df.drop(corr_drop, axis=1, errors='ignore')
    print(corr_df.shape)
    return corr_df


def calculate_corr():
    sample_data = pd.read_csv('../feature_filter/personal_loan_fpd7_factor.csv', encoding='gbk')
    y_name = 'y_fpd7'
    sample_data.pop('y_fpd30')

    # 过滤y值为0和1
    sample_data = sample_data[sample_data[y_name].isin([0, 1])]
    del sample_data['Unnamed: 0']
    del sample_data['contact_id']
    del sample_data['mobile_check_id_rtl']
    del sample_data['mobile_check_id_ftl']

    del sample_data[y_name]
    del sample_data['order_created_time']
    print('cal pearson')
    pearson_res = sample_data.corr()
    print('cal spearman')
    spearman_res = sample_data.corr(method='spearman')
    print('cal kendall')
    kendall_res = sample_data.corr(method='kendall')
    print(f'write csv')
    pearson_res.to_csv('../feature_filter/pearson_corr.csv')
    spearman_res.to_csv('../feature_filter/spearman_corr.csv')
    kendall_res.to_csv('../feature_filter/kendall_corr.csv')


if __name__ == '__main__':
    calculate_corr()
