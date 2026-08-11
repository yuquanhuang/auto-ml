import pymysql
import pandas as pd

from config import DB


def get_all_user():
    con = pymysql.connect(**DB.model_analysis_config)
    df = pd.read_sql("SELECT user_id, created_time, utm_source_type FROM model_analysis.mkt_app_user_y_v1;", con)
    return df
