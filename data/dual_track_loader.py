import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


def clean_hex_port(port_str):
    """
    数据清洗函数：处理端口列中存在的十六进制字符与异常值
    """
    port_str = str(port_str).strip().lower()
    if port_str == '-' or port_str == '':
        return '0'
    if port_str.startswith('0x'):
        try:
            return str(int(port_str, 16))
        except ValueError:
            return '0'
    return port_str


def load_and_preprocess_data(file_path="UNSW-NB15_1.csv", subset_fraction=0.01):
    """
    执行 UNSW-NB15 数据集的双轨制预处理
    :param file_path: 原始数据集文件路径
    :param subset_fraction: 截取的数据比例（默认 0.01，即前 1%）
    """
    # 1. 特征列名映射 (原始 CSV 无表头)
    columns = ['srcip', 'sport', 'dstip', 'dsport', 'proto', 'state', 'dur', 'sbytes', 'dbytes',
               'sttl', 'dttl', 'sloss', 'dloss', 'service', 'Sload', 'Dload', 'Spkts', 'Dpkts',
               'swin', 'dwin', 'stcpb', 'dtcpb', 'smeansz', 'dmeansz', 'trans_depth', 'res_bdy_len',
               'Sjit', 'Djit', 'Stime', 'Ltime', 'Sintpkt', 'Dintpkt', 'tcprtt', 'synack', 'ackdat',
               'is_sm_ips_ports', 'ct_state_ttl', 'ct_flw_http_mthd', 'is_ftp_login', 'ct_ftp_cmd',
               'ct_srv_src', 'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm',
               'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'attack_cat', 'Label']

    # 读取原始数据
    df = pd.read_csv(file_path, names=columns, low_memory=False)

    # 2. 物理时序对齐 (全局严格按照事件触发时间升序排列)
    df = df.sort_values(by='Stime').reset_index(drop=True)

    # 3. 数据截取 (提取排序后的前 1% 用于高效调试)
    if subset_fraction < 1.0:
        subset_size = int(len(df) * subset_fraction)
        df = df.iloc[:subset_size].copy()

    # 4. 脏数据标准化清洗
    df['sport'] = df['sport'].apply(clean_hex_port)
    df['dsport'] = df['dsport'].apply(clean_hex_port)

    # 5. 特征双轨解耦
    # 轨道 B (LLM专属)：保留大语言模型所需的7个核心路由与交互特征，用于后续IP脱敏与策略生成
    llm_features = ['srcip', 'dstip', 'proto', 'sport', 'dsport', 'Spkts', 'Dpkts']
    df_llm = df[llm_features].copy()

    # 轨道 A (ML专属)：剔除IP、端口、时间戳及具体攻击类别，防范分类器过拟合
    drop_cols_for_ml = ['srcip', 'dstip', 'sport', 'dsport', 'Stime', 'Ltime', 'attack_cat']
    df_ml = df.drop(columns=drop_cols_for_ml).copy()

    # 分离特征矩阵 X 与目标向量 y
    y = df_ml['Label'].values
    X = df_ml.drop(columns=['Label'])

    # 6. 分类特征编码与数值特征标准化
    categorical_cols = X.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 7. 时序验证集切分 (按 30/70 比例切分前 1% 的数据)
    split_index = int(len(df) * 0.3)

    X_train = X_scaled[:split_index]
    y_train = y[:split_index]

    X_test = X_scaled[split_index:]
    y_test = y[split_index:]

    # 确保 LLM 脱敏基座数据的行索引与 X_test 严格对齐
    df_llm_test = df_llm.iloc[split_index:].reset_index(drop=True)

    return X_train, X_test, y_train, y_test, df_llm_test


# if __name__ == "__main__":
#     # 独立运行测试
#     X_train, X_test, y_train, y_test, df_llm_test = load_and_preprocess_data()
#     print("预处理执行完毕。")
#     print(f"ML训练集规模: {X_train.shape[0]} 行")
#     print(f"ML测试集规模: {X_test.shape[0]} 行")
#     print(f"LLM路由特征流规模: {df_llm_test.shape[0]} 行")


# 部分修改为如下内容，将数据分别导出为NumPy矩阵文件和CSV表格文件，，在后续联调大模型时，再把这几行保存代码删掉
if __name__ == "__main__":
    X_train, X_test, y_train, y_test, df_llm_test = load_and_preprocess_data()
    print("预处理执行完毕，准备导出文件...")

    # 1. 导出 ML 轨道的数据 (保存为 .npy 矩阵文件，加载速度极快)
    np.save("X_train.npy", X_train)
    np.save("X_test.npy", X_test)
    np.save("y_train.npy", y_train)
    np.save("y_test.npy", y_test)
    print("ML 轨道特征已保存为 .npy 文件。")

    # 2. 导出 LLM 轨道的数据 (保存为 .csv 文件，可以直接用 Excel 打开看)
    df_llm_test.to_csv("df_llm_test.csv", index=False)
    print("LLM 路由特征流已保存为 df_llm_test.csv。")

    print("所有输出文件已保存在当前文件夹！")