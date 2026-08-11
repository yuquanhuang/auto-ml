import math

import joblib
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer


def test_lr_model(kwargs):
    try:
        bairong_als_425 = kwargs.get('bairong_als_425')
        bairong_als_426 = kwargs.get('bairong_als_426')
        bairong_als_427 = kwargs.get('bairong_als_427')
        bairong_als_428 = kwargs.get('bairong_als_428')

        model = joblib.load('./test_lr_model.pkl')
        factor_map = dict(
            bairong_als_425=bairong_als_425,
            bairong_als_426=bairong_als_426,
            bairong_als_427=bairong_als_427,
            bairong_als_428=bairong_als_428,
            )
        data = pd.DataFrame([factor_map])
        data.fillna(np.nan, inplace=True)
        imputer = SimpleImputer(strategy='constant', fill_value=-1)
        x_valid = imputer.fit_transform(data)
        prob = model.predict_proba(x_valid)[:, 1][0]
        bairong_als_425_lr_lg = math.log(bairong_als_425) if bairong_als_425 else None
        bairong_als_426_lr_lg = math.log(bairong_als_426) if bairong_als_426 else None
        bairong_als_427_lr_lg = math.log(bairong_als_427) if bairong_als_427 else None
        bairong_als_428_lr_lg = math.log(bairong_als_428) if bairong_als_428 else None

        result = {
            'bairong_als_425_lr_lg': bairong_als_425_lr_lg,
            'bairong_als_426_lr_lg': bairong_als_426_lr_lg,
            'bairong_als_427_lr_lg': bairong_als_427_lr_lg,
            'bairong_als_428_lr_lg': bairong_als_428_lr_lg,
            'exception': '',
            'prob': prob
        }
    except Exception as e:
        result = {
            'bairong_als_425_lr_lg': None,
            'bairong_als_426_lr_lg': None,
            'bairong_als_427_lr_lg': None,
            'bairong_als_428_lr_lg': None,
            'exception': e,
            'prob': -9999
        }

    return result


if __name__ == '__main__':
    factor = dict(
        bairong_als_425=1,
        bairong_als_426=3,
        bairong_als_427=4,
        bairong_als_428=None,
    )
    res = test_lr_model(factor)
    print(res)
