import math

import joblib
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer


def test_lgb_model(
        kwargs,
        bairong_als_82=None,
        bairong_als_158=None,
        bairong_als_235=None,
        bairong_als_412=None,
        model_cache_PERSONALLOAN_SD_3MCENG7_TD12_LGB_V1_v2=0,
        model_cache_PERSONALLOAN_SD_3MCENG7_XY_LGB_V1_v2=0
):
    try:
        bairong_als_82 = bairong_als_82
        bairong_als_158 = bairong_als_158
        bairong_als_235 = bairong_als_235
        bairong_als_412 = bairong_als_412
        model_cache_PERSONALLOAN_SD_3MCENG7_TD12_LGB_V1_v2 = model_cache_PERSONALLOAN_SD_3MCENG7_TD12_LGB_V1_v2
        model_cache_PERSONALLOAN_SD_3MCENG7_XY_LGB_V1_v2 = model_cache_PERSONALLOAN_SD_3MCENG7_XY_LGB_V1_v2

        model = joblib.load('./test_model_cache_model.pkl')
        factor_map = dict(
            bairong_als_82=bairong_als_82,
            bairong_als_158=bairong_als_158,
            bairong_als_235=bairong_als_235,
            bairong_als_412=bairong_als_412,
            model_cache_PERSONALLOAN_SD_3MCENG7_TD12_LGB_V1_v2=model_cache_PERSONALLOAN_SD_3MCENG7_TD12_LGB_V1_v2,
            model_cache_PERSONALLOAN_SD_3MCENG7_XY_LGB_V1_v2=model_cache_PERSONALLOAN_SD_3MCENG7_XY_LGB_V1_v2
        )
        data = pd.DataFrame([factor_map])
        data.fillna(np.nan, inplace=True)
        prob = model.predict(data)[0]
        score = 0
        bairong_als_82_lgb_lg = math.log2(bairong_als_82) if bairong_als_82 else None
        bairong_als_158_lgb_lg = math.log2(bairong_als_158) if bairong_als_158 else None
        bairong_als_235_lgb_lg = math.log2(bairong_als_235) if bairong_als_235 else None
        bairong_als_412_lgb_lg = math.log2(bairong_als_412) if bairong_als_412 else None

        result = {
            'bairong_als_82_lgb_lg': bairong_als_82_lgb_lg,
            'bairong_als_158_lgb_lg': bairong_als_158_lgb_lg,
            'bairong_als_235_lgb_lg': bairong_als_235_lgb_lg,
            'bairong_als_412_lgb_lg': bairong_als_412_lgb_lg,
            'exception': '',
            'test_model_cache_model_prob': prob,
            'test_model_cache_model_score': score
        }
    except Exception as e:
        result = {
            'bairong_als_82_lgb_lg': None,
            'bairong_als_158_lgb_lg': None,
            'bairong_als_235_lgb_lg': None,
            'bairong_als_412_lgb_lg': None,
            'exception': e,
            'test_model_cache_model_prob': -9999,
            'test_model_cache_model_score': -1
        }

    return result


if __name__ == '__main__':
    factor = dict(
        bairong_als_82=6,
        bairong_als_158=7,
        bairong_als_235=0,
        bairong_als_412=3,
        model_cache_PERSONALLOAN_SD_3MCENG7_TD12_LGB_V1_v2=0.06877264,
        model_cache_PERSONALLOAN_SD_3MCENG7_XY_LGB_V1_v2=0.05908378
    )
    res = test_lgb_model(factor)
    print(res)
