import pandas as pd
from pandas.api.types import is_numeric_dtype
import warnings


def check_datetime_cols(data):
    # 删除时间字段
    datetime_cols = data.apply(pd.to_numeric, errors='ignore').select_dtypes(object).apply(pd.to_datetime,
                                                                                          errors='ignore').select_dtypes(
        'datetime64').columns.tolist()
    datetime_cols2 = data.select_dtypes('datetime64').columns.tolist()
    datetime_cols.extend(datetime_cols2)
    if len(datetime_cols) > 0:
        warnings.warn("There are {} date/time type columns are removed from input dataset. \n (ColumnNames: {})".format(
            len(datetime_cols), ', '.join(datetime_cols)))
        data = data.drop(datetime_cols, axis=1)
    return data


def category_codes(df_data, rt_obj=False):
    # 对数据集的类别列进行统计，将类别信息转化成数值信息
    part_object = df_data[[i for i in list(df_data) if not is_numeric_dtype(df_data[i])]]
    part_number = df_data[[i for i in list(df_data) if is_numeric_dtype(df_data[i])]]
    print(f'not numeric features: {part_object.columns}')
    if part_object.empty:
        return df_data
    object_old = part_object
    part_object = part_object.apply(lambda x: pd.Categorical(x).codes)
    data = pd.concat([part_number, part_object], axis=1)
    if rt_obj:
        return data, object_old, part_object
    else:
        return data


def convert_category(df_data):
    """
    将类别特征转换为category类型
    :param df_data: Dataframe
    :return: convert_data, category feature names
    """
    part_object = df_data[[i for i in list(df_data) if not is_numeric_dtype(df_data[i])]]
    category_feature = list(part_object.columns)
    part_category = part_object.apply(lambda x: x.astype('category'))
    part_numeric = df_data.drop(labels=category_feature, axis=1, errors='ignore')
    data = pd.concat([part_numeric, part_category], axis=1)
    print(f'convert data shape: {data.shape}')
    return data, category_feature
