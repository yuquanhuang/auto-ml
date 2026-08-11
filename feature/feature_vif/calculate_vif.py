import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

from feature.feature_check import category_codes


def calculate_vif():
    data = pd.read_csv('../feature/output/concat_iv/all_factor.csv')
    data.drop(['Unnamed: 0', 'y', 'user_id'], axis=1, inplace=True)
    data = category_codes(data)
    data['c'] = 1
    names = data.columns
    x = np.matrix(data)
    vif_list = [variance_inflation_factor(x, i) for i in range(x.shape[1])]
    vif_df = pd.DataFrame({'feature_name': names, 'vif': vif_list})
    return vif_df


if __name__ == '__main__':
    calculate_vif()
