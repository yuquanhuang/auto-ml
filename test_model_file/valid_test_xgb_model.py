import math

import joblib
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer


def test_xgb_model(kwargs):
    try:
        bairong_als_425 = kwargs.get('bairong_als_425')
        bairong_als_426 = kwargs.get('bairong_als_426')
        bairong_als_427 = kwargs.get('bairong_als_427')
        bairong_als_428 = kwargs.get('bairong_als_428')

        model = joblib.load('./test_xgb_model.pkl')
        factor_map = dict(
            bairong_als_425=bairong_als_425,
            bairong_als_426=bairong_als_426,
            bairong_als_427=bairong_als_427,
            bairong_als_428=bairong_als_428,
            )
        data = pd.DataFrame([factor_map])
        data.fillna(np.nan, inplace=True)
        prob = model.predict_proba(data)[:, 1][0]
        bairong_als_425_xgb_lg = math.log2(bairong_als_425) if bairong_als_425 else None
        bairong_als_426_xgb_lg = math.log2(bairong_als_426) if bairong_als_426 else None
        bairong_als_427_xgb_lg = math.log2(bairong_als_427) if bairong_als_427 else None
        bairong_als_428_xgb_lg = math.log2(bairong_als_428) if bairong_als_428 else None

        result = {
            'bairong_als_425_xgb_lg': bairong_als_425_xgb_lg,
            'bairong_als_426_xgb_lg': bairong_als_426_xgb_lg,
            'bairong_als_427_xgb_lg': bairong_als_427_xgb_lg,
            'bairong_als_428_xgb_lg': bairong_als_428_xgb_lg,
            'exception': '',
            'prob': prob
        }
    except Exception as e:
        result = {
            'bairong_als_425_xgb_lg': None,
            'bairong_als_426_xgb_lg': None,
            'bairong_als_427_xgb_lg': None,
            'bairong_als_428_xgb_lg': None,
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
    res = test_xgb_model(factor)
    print(res)
