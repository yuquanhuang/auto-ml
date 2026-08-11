import pandas as pd
import numpy as np


class InformationValue:

    def __init__(self, feature_data, y_name, feature_names=None, feature_column: str = 'variable', missing_rate=True,
                 identical_rate=True, describe=True, *args, **kwargs):
        """
        计算特征数据iv值, 也可根据参数确定是否计算缺失率，集中度和散列分布
        :param feature_data: 需要计算iv的数据，包含y和特征数据的dataframe
        :param y_name: y值名称: list or str
        :param feature_names: 要计算的特征名称列表: list  default=None
        :param feature_column: 因子名列的列明: str, 如factor, variable  default=variable
        :param missing_rate: 是否计算缺失率: bool  default=True
        :param identical_rate: 是否计算集中度: bool  default=True
        :param describe: 是否计算特征分布: bool  default=True
        :param percentiles: 调用describe时指定的百分位列表: list  default=[.1, .25, .5, .75, .9]

        eg: feature_data
                y_fpd7  xinyan_1  xinyan_2    xinyan_3  xinyan_4  xinyan_5
        0       0       0.1       0.1         0.3       1.0       1.0
        1       0       0.2 -999999.0 -10000000.0       0.0       0.0
        2       0       0.1 -999999.0   -999999.0       0.0       1.0
        3       0       0.2       0.3         0.3       0.0       1.0
        4       0       0.3 -999999.0 -10000000.0       0.0       1.0
        5       0 -999999.0 -999999.0   -999999.0       0.0       0.0
        6       0 -999999.0 -999999.0 -10000000.0       0.0       3.0
        7       0       0.3 -999999.0 -10000000.0       0.0       1.0
        8       0       NaN       NaN         NaN       NaN       NaN
        9       0       0.3       0.6         0.6       0.0       0.0

        eg: usage
        result = InformationValue(feature_data, y_name, percentiles=[.1, .25, .5, .75, .9]).calculate_iv()
        """
        self.feature_data = feature_data
        self.y_name = [y_name] if isinstance(y_name, str) else y_name
        self.feature_names = list(feature_names) if isinstance(feature_names, str) else feature_names
        self.feature_column = feature_column
        self.missing_rate = missing_rate
        self.identical_rate = identical_rate
        self.describe = describe
        self.percentiles = kwargs.get('percentiles')

    def _feature_variable(self):
        # 获取特征（因子）名列表
        if self.feature_names is None:
            feature_name_list = list(set(self.feature_data.columns) - set(self.y_name))
        else:
            feature_name_list = self.feature_names
        return feature_name_list

    def _group_iv(self, feature, y):
        """
        计算单分组iv值
        :param feature: 特征（因子）series
        :param y: y值series
        :return: feature_iv  此处的iv为单个分组的iv值
        """
        feature_df = pd.DataFrame({'feature': feature.astype('str'), 'y': y})
        feature_df.fillna('missing', inplace=True)
        # 按feature分组并统计好坏样本数
        feature_df = feature_df.groupby('feature').apply(self.good_bad)
        # 替换0避免计算报错
        feature_df.replace(0, 0.09, inplace=True)
        # 计算分组好坏样本占比
        feature_df['good_rate'] = feature_df['good'].apply(lambda x: x / sum(feature_df.good))
        feature_df['bad_rate'] = feature_df['bad'].apply(lambda x: x / sum(feature_df.bad))
        # 计算iv
        feature_df['feature_iv'] = feature_df.apply(lambda x: (x.bad_rate - x.good_rate) * np.log(x.bad_rate / x.good_rate),
                                            axis=1)
        iv_total = feature_df['feature_iv'].sum()
        return iv_total

    @staticmethod
    def good_bad(df):
        # 统计样本数据中好坏样本数
        names = {'good': (df['y'] == 0).sum(), 'bad': (df['y'] == 1).sum()}
        return pd.Series(names)

    def calculate_iv(self, order=True):
        """
        计算iv数据，根据参数确定是否计算缺失率，集中度，散列分布
        :param order: 是否排序。True：正序排列
        :return: 指标dataframe，columns = factor_name ,feature_iv

        返回dataframe的columns = factor_name, feature_iv
        可选columns = count, first, last, mean, std, max, min, unique, top, freq, missing_rate, identical_rate
        """
        dt = self.feature_data.copy(deep=True)
        if self.feature_names is not None:
            self.feature_data = dt[self.feature_names + self.y_name]
        feature_name_list = self._feature_variable()

        iv_df = pd.DataFrame({
            self.feature_column: feature_name_list,
            'info_value': [self._group_iv(dt[i], dt[self.y_name[0]]) for i in feature_name_list]
        }, columns=[self.feature_column, 'info_value'])
        # sorting feature_iv
        if order:
            iv_df = iv_df.sort_values(by='info_value', ascending=False)
        result_df = iv_df
        if self.missing_rate:
            missing_rate = self._missing_rate(feature_name_list)
            result_df = result_df.merge(missing_rate, on=self.feature_column)
        if self.identical_rate:
            identical_rate = self._identical_rate(feature_name_list)
            result_df = result_df.merge(identical_rate, on=self.feature_column)
        if self.describe:
            describe_df = self._describe_data()
            result_df = result_df.merge(describe_df, on=self.feature_column)

        return result_df

    def _missing_rate(self, feature_name_list):
        """
        计算缺失率
        :param feature_name_list: 特征（因子）名列表
        :return: 缺失率dataframe
        """
        missing_rate_func = lambda a: a[a.isnull()].size / a.size
        missing_rate = self.feature_data[feature_name_list].apply(missing_rate_func).reset_index(
            name='missing_rate').rename(
            columns={'index': self.feature_column})
        return missing_rate

    def _identical_rate(self, feature_name_list):
        """
        计算集中度
        :param feature_name_list: 特征（因子）名列表
        :return: 集中度dataframe
        """
        identical_rate_func = lambda a: a.value_counts().max() / a.size
        identical_rate = self.feature_data[feature_name_list].apply(identical_rate_func).reset_index(
            name='identical_rate').rename(columns={'index': self.feature_column})
        return identical_rate

    def _describe_data(self):
        # 计算样本分布：均值，方差，最大，最小，百分位值
        percentiles = self.percentiles if self.percentiles is not None else [.1, .25, .5, .75, .9]
        df_desc = self.feature_data.describe(percentiles=percentiles, include='all').T.reset_index()
        df_desc = df_desc.rename(columns={'index': self.feature_column})
        try:
            del df_desc['top']
            del df_desc['unique']
            del df_desc['freq']
        except Exception:
            pass

        df_str = self.feature_data.astype('str')
        df_str_desc = df_str.describe().T.reset_index()
        df_str_desc = df_str_desc.rename(columns={'index': self.feature_column})
        del df_str_desc['count']
        describe_df = df_desc.merge(df_str_desc, on='variable', how='left')
        return describe_df
