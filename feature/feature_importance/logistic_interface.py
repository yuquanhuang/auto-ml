import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from feature.feature_check import check_datetime_cols, category_codes


class LogisticImportance:

    def __init__(self, sample_data, split_date, split_key, y_name, split_rate=0.3, c=1.0):
        """
        通过训练逻辑回归模型获取特征重要性
        :param sample_data: 训练特征样本数据: dataframe
        :param split_date: 训练集，测试集和验证集的切割时间: str
        :param split_key: 训练集，测试集和验证集的切割时间字段: str
        :param y_name: y值名称: str
        :param split_rate: 测试数据切割比例: float  default=0.3
        :param c: 正则化强度: float  default=1.0

        sample_data 包含y_name，time，factors
        """
        self.sample_data = sample_data
        self.split_date = split_date
        self.split_key = split_key
        self.y_name = y_name
        self.split_rate = split_rate
        self.c = c

    def train_model(self):
        train_test_data = self.sample_data[self.sample_data[self.split_key] < self.split_date]  # 训练集和测试集
        # oot = self.sample_data[self.sample_data.order_created_time >= '2022-09-01 00:00:00']  # 验证集

        train_test_data = check_datetime_cols(train_test_data)

        train_test_data = category_codes(train_test_data)
        train_test_data = train_test_data.fillna(-1)

        y = train_test_data.pop(self.y_name)
        x = train_test_data.iloc[:, 1:]
        # 划分数据集
        x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=1, test_size=self.split_rate)
        lrm = LogisticRegression(penalty='l1', C=self.c, solver='liblinear', n_jobs=20)
        lrm.fit(x_train, y_train)

        return lrm

    def logistic_regression_importance(self):
        lr_model = self.train_model()
        feature_names_in = lr_model.feature_names_in_
        importance = lr_model.coef_[0]
        # feature_array = np.vstack((feature_names_in, importance))
        # importance_df = pd.DataFrame(feature_array).T.rename(columns={0: 'feature_name', 1: 'feature_importance'})
        importance_df = pd.DataFrame([feature_names_in, importance]).T.rename(
            columns={0: 'feature_name', 1: 'lr_feature_importance'})
        return importance_df
