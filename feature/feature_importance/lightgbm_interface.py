import numpy as np
import pandas as pd
import lightgbm as lgb
from bayes_opt import BayesianOptimization
from sklearn.model_selection import train_test_split

from feature.feature_check import check_datetime_cols, category_codes


class LGBImportance:

    def __init__(self, sample_data, y_name=None, split_date=None, split_key=None, split_rate=0.3):
        """
        通过训练逻辑回归模型获取特征重要性
        :param sample_data: 训练特征样本数据: dataframe
        :param split_date: 训练集，测试集和验证集的切割时间: str
        :param split_key: 训练集，测试集和验证集的切割时间字段: str
        :param y_name: y值名称: str
        :param split_rate: 测试数据切割比例: float  default=0.3

        sample_data 包含y_name，factors
        """
        if not y_name:
            raise AttributeError('Calculate importance need y_name arg. It`s not get now.')
        self.sample_data = sample_data
        self.split_date = split_date
        self.split_key = split_key
        self.y_name = y_name
        self.split_rate = split_rate
        self.global_seed = 7

    def train_model(self):
        # train_test_data = self.sample_data[self.sample_data[self.split_key] < self.split_date]  # 训练集和测试集
        # 目前训练测试集为全部数据，如需要比例划分使用sample
        # eg：train_test_data = self.sample_data.sample(frac=0.8) 取80%数据
        train_test_data = self.sample_data

        train_test_data = check_datetime_cols(train_test_data)
        train_test_data = category_codes(train_test_data)
        train_test_data = train_test_data.fillna(-1)

        y = train_test_data.pop(self.y_name)
        x = train_test_data.iloc[:, 1:]
        x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=1, test_size=self.split_rate)

        lgb_train = lgb.Dataset(x_train, label=y_train,
                                free_raw_data=False)
        lgb_test = lgb.Dataset(x_test, label=y_test,
                               free_raw_data=False,
                               reference=lgb_train)

        boost_round = 50
        new_param = self._get_optimize_params(lgb_train)
        new_gbm = lgb.train(new_param,
                            lgb_train,
                            num_boost_round=boost_round,
                            valid_sets=[lgb_test, lgb_train],
                            valid_names=['test', 'train'],
                            evals_result=new_param,
                            verbose_eval=2
                            )
        return new_gbm

    def _lgb_eval(self, lgb_train, n_estimators, learning_rate, num_leaves, feature_fraction, bagging_fraction,
                  max_depth,
                  lambda_l1, lambda_l2, min_split_gain, min_data_in_leaf, min_child_weight, early_stop_rounds, n_folds):
        params = dict(application='binary',
                      early_stopping_round=early_stop_rounds,
                      metric='auc',
                      n_jobs='10',
                      n_estimators=int(n_estimators),
                      learning_rate=learning_rate,
                      num_leaves=int(round(num_leaves)),
                      feature_fraction=max(min(feature_fraction, 1), 0),
                      bagging_fraction=max(min(bagging_fraction, 1), 0),
                      max_depth=int(round(max_depth)),
                      lambda_l1=max(lambda_l1, 0),
                      lambda_l2=max(lambda_l2, 0),
                      min_split_gain=min_split_gain,
                      min_child_weight=min_child_weight,
                      min_data_in_leaf=int(min_data_in_leaf))

        cv_result = lgb.cv(params, lgb_train, nfold=n_folds,
                           seed=self.global_seed, stratified=True, metrics=['auc']
                           )
        return min(-np.array(cv_result['auc-mean']))

    def _bayes_parameter_opt_lgb(self, lgb_train,
                                 init_round=15, opt_round=25, n_folds=5, early_stop_rounds=50):

        def _lgb_eval(n_estimators, learning_rate, num_leaves, feature_fraction, bagging_fraction,
                      max_depth, lambda_l1, lambda_l2, min_split_gain, min_data_in_leaf, min_child_weight):
            params = dict(application='binary',
                          early_stopping_round=early_stop_rounds,
                          metric='auc',
                          n_jobs='10',
                          n_estimators=int(n_estimators),
                          learning_rate=learning_rate,
                          num_leaves=int(round(num_leaves)),
                          feature_fraction=max(min(feature_fraction, 1), 0),
                          bagging_fraction=max(min(bagging_fraction, 1), 0),
                          max_depth=int(round(max_depth)),
                          lambda_l1=max(lambda_l1, 0),
                          lambda_l2=max(lambda_l2, 0),
                          min_split_gain=min_split_gain,
                          min_child_weight=min_child_weight,
                          min_data_in_leaf=int(min_data_in_leaf))

            cv_result = lgb.cv(params, lgb_train, nfold=n_folds,
                               seed=self.global_seed, stratified=True, metrics=['auc']
                               )
            return min(-np.array(cv_result['auc-mean']))

        # tune range
        """
        BayesianOptimization(f, pbounds).maximize(init_points=init_round, n_iter=opt_round)
        
        f: function
        Function to be maximized.

        pbounds: dict
            Dictionary with parameters names as keys and a tuple with minimum
            and maximum values
        """
        lgb_bayes_optimize = BayesianOptimization(_lgb_eval, {
            'n_estimators': (200, 600),
            'learning_rate': (0.01, 0.05),
            'num_leaves': (24, 64),
            'feature_fraction': (0.6, 0.9),
            'bagging_fraction': (0.6, 0.9),
            'max_depth': (3, 6),
            'lambda_l1': (0, 9),
            'lambda_l2': (0, 9),
            'min_split_gain': (0.01, 1),
            'min_data_in_leaf': (300, 800),
            'min_child_weight': (1, 10)
        }, random_state=self.global_seed)
        # optimize
        lgb_bayes_optimize.maximize(init_points=init_round, n_iter=opt_round)

        # return best parameters
        return lgb_bayes_optimize

    def _get_optimize_params(self, lgb_train):
        new_param = {}
        lgb_bayes_optimize = self._bayes_parameter_opt_lgb(lgb_train, init_round=20, opt_round=30, n_folds=5,
                                                           early_stop_rounds=10)
        for key, value in lgb_bayes_optimize.max['params'].items():
            if key in ['max_depth', 'num_leaves', 'n_estimators', 'min_data_in_leaf']:
                new_value = int(np.ceil(value))
            else:
                new_value = value

            new_param[key] = new_value
        return new_param

    def lightgbm_importance(self):
        lgb_model = self.train_model()
        feature_name = lgb_model.feature_name()
        lgb_importance = lgb_model.feature_importance(importance_type='gain').tolist()
        importance_df = pd.DataFrame([feature_name, lgb_importance]).T.rename(
            columns={0: 'feature_name', 1: 'feature_importance'})
        return importance_df


if __name__ == '__main__':
    # df = pd.read_csv('../output/concat_iv/concat_factor_iv1_factor.csv')
    # df.pop('Unnamed: 0')
    # lgb_obj = LGBImportance(df, '2023-01-15 00:00:00', 'tel_created_time', 'y')
    # importance_df = lgb_obj.lightgbm_importance()
    # importance_df.to_csv('../output/concat_iv/factor_importance.csv')

    im_df = pd.read_csv('../output/concat_iv/factor_importance.csv')
    im_df.sort_values(by='lgb_feature_importance', ascending=False, inplace=True)
    ahead_feature = list(im_df['feature_name'][:200])
    print(ahead_feature)
    # ahead_feature.insert(0, 'y')
    # ahead_feature.insert(1, 'tel_created_time')
    # name_df = pd.read_excel('../output/concat_iv/数据字典.xlsx', sheet_name='Sheet1')
    # df = pd.merge(left=im_df, how='left', right=name_df, left_on='feature_name', right_on='字段名')
    # df = df[['feature_name', 'lgb_feature_importance', '表名']]

    # df.to_csv('../output/concat_iv/filter_importance_info.csv', index=False)
    # filter_feature = pd.read_csv('../output/concat_iv/concat_factor_iv1_factor.csv', usecols=ahead_feature)
    # filter_feature.to_csv('../output/concat_iv/filter_importance_factor.csv', index=False)
