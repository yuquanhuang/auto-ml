import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from feature.feature_check import check_datetime_cols, category_codes


class XGBImportance:

    def __init__(self, sample_data, split_date, split_key, y_name, split_rate=0.3):
        """
        通过训练逻辑回归模型获取特征重要性
        :param sample_data: 训练特征样本数据: dataframe
        :param split_date: 训练集，测试集和验证集的切割时间: str
        :param split_key: 训练集，测试集和验证集的切割时间字段: str
        :param y_name: y值名称: str
        :param split_rate: 测试数据切割比例: float  default=0.3

        sample_data 包含y_name，time，factors
        """
        self.sample_data = sample_data
        self.split_date = split_date
        self.split_key = split_key
        self.y_name = y_name
        self.split_rate = split_rate

    def train_model(self):
        train_test_data = self.sample_data[self.sample_data[self.split_key] < self.split_date]  # 训练集和测试集

        train_test_data = check_datetime_cols(train_test_data)
        train_test_data = category_codes(train_test_data)
        train_test_data = train_test_data.fillna(-1)

        y = train_test_data.pop(self.y_name)
        x = train_test_data.iloc[:, 1:]

        x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=1, test_size=self.split_rate)

        model = XGBClassifier()
        model.fit(x_train, y_train)
        return model

    def xgboost_importance(self):
        xgb_model = self.train_model()
        # feature_array = np.vstack((xgb_model.feature_names_in_, xgb_model.feature_importances_))
        # importance_df = pd.DataFrame(feature_array).T.rename(columns={0: 'feature_name', 1: 'feature_importance'})
        importance_df = pd.DataFrame([xgb_model.feature_names_in_, xgb_model.feature_importances_]).T.rename(
            columns={0: 'feature_name', 1: 'xgb_feature_importance'})
        return importance_df
