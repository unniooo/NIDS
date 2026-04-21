"""
Copyright (C) 2025, CEA

This program is free software; you can redistribute it and/or modify
it under the terms of the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International License.

You should have received a copy of the license along with this
program. If not, see <https://creativecommons.org/licenses/by-nc-sa/4.0/>.
"""

import numpy as np
import pandas as pd
import os

dataset_name_dict = {
    "nb15": "NB15",
}

def load_dataset(name: str, load_llm_csv: bool = False):
    if name == "nb15":
        return load_nb15(load_llm_csv)
    else:
        raise NotImplementedError

def load_nb15(load_llm_csv=False):
    # 此处路径需与文件导出时的保存位置保持一致
    # 若文件保存在项目根目录，请使用 "./"，若保存在 data 目录请修改为 "data/"
    base_dir = "./"

    # 直接加载预处理好的 1% 子集特征矩阵
    X_train = np.load(os.path.join(base_dir, "X_train.npy"))
    X_test = np.load(os.path.join(base_dir, "X_test.npy"))
    y_train = np.load(os.path.join(base_dir, "y_train.npy"))
    y_test = np.load(os.path.join(base_dir, "y_test.npy"))

    # 根据需求决定是否返回供大语言模型使用的特征表
    if load_llm_csv:
        df_llm_test = pd.read_csv(os.path.join(base_dir, "df_llm_test.csv"))
        return X_train, X_test, y_train, y_test, df_llm_test

    return X_train, X_test, y_train, y_test