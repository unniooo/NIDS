import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


def clean_hex_port(port_str):
    """
    数据清洗函数：处理端口列中存在的十六进制字符与异常值。

    处理规则：
    - '-' 或空字符串 → '0'
    - '0x...' 十六进制字符串 → 转换为十进制字符串，失败则返回 '0'
    - 其他正常数字字符串 → 原样返回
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
    执行 UNSW-NB15 数据集的双轨制预处理。

    核心目标：
    - ML 轨道：纯数值矩阵，用于机器学习分类器训练与测试
    - LLM 轨道：保留真实拓扑信息的文本表格，用于大模型分析生成封锁规则
    - 两轨道在行索引上严格绑定，保证后续联调时数据对齐

    Args:
        file_path (str): 原始数据集文件路径，默认 UNSW-NB15_1.csv
        subset_fraction (float): 截取比例，默认 0.01（前 1%），调试用

    Returns:
        X_train (np.ndarray): ML 训练集特征矩阵
        X_test  (np.ndarray): ML 测试集特征矩阵
        y_train (np.ndarray): ML 训练集标签向量
        y_test  (np.ndarray): ML 测试集标签向量
        df_llm_test (pd.DataFrame): LLM 轨道测试集，与 X_test 行索引严格对齐
    """

    # ------------------------------------------------------------------ #
    # 步骤 1：特征列名映射（原始 CSV 无表头）
    # ------------------------------------------------------------------ #
    columns = [
        'srcip', 'sport', 'dstip', 'dsport', 'proto', 'state', 'dur',
        'sbytes', 'dbytes', 'sttl', 'dttl', 'sloss', 'dloss', 'service',
        'Sload', 'Dload', 'Spkts', 'Dpkts', 'swin', 'dwin', 'stcpb',
        'dtcpb', 'smeansz', 'dmeansz', 'trans_depth', 'res_bdy_len',
        'Sjit', 'Djit', 'Stime', 'Ltime', 'Sintpkt', 'Dintpkt', 'tcprtt',
        'synack', 'ackdat', 'is_sm_ips_ports', 'ct_state_ttl',
        'ct_flw_http_mthd', 'is_ftp_login', 'ct_ftp_cmd', 'ct_srv_src',
        'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm',
        'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'attack_cat', 'Label',
    ]

    df = pd.read_csv(file_path, names=columns, low_memory=False)

    # ------------------------------------------------------------------ #
    # 步骤 2：全局物理时序对齐（致命细节）
    # 必须在截取子集之前排序，保证截取的是时序上最早的一批数据，
    # 排序后 reset_index 是保证双轨行索引一致的唯一基准。
    # ------------------------------------------------------------------ #
    df = df.sort_values(by='Stime').reset_index(drop=True)

    # ------------------------------------------------------------------ #
    # 步骤 3：数据截取（提取排序后的前 N% 用于高效调试）
    # ------------------------------------------------------------------ #
    if subset_fraction < 1.0:
        subset_size = int(len(df) * subset_fraction)
        df = df.iloc[:subset_size].copy()

    # ------------------------------------------------------------------ #
    # 步骤 4：脏数据清洗
    # 端口列存在十六进制（如 0x2020）和异常符号（-），统一转为十进制字符串
    # ------------------------------------------------------------------ #
    df['sport'] = df['sport'].apply(clean_hex_port)
    df['dsport'] = df['dsport'].apply(clean_hex_port)

    # ------------------------------------------------------------------ #
    # 步骤 5：特征双轨解耦
    # ------------------------------------------------------------------ #

    # LLM 轨道：保留大模型分析所需的核心路由与交互特征，维持原始字符串状态
    # 包含 IP、端口、协议、数据包数，供大模型理解网络拓扑并生成封锁规则
    llm_features = ['srcip', 'dstip', 'proto', 'sport', 'dsport', 'Spkts', 'Dpkts']
    df_llm = df[llm_features].copy()

    # ML 轨道：暴力删除所有 IP、端口、时间戳及攻击类别列，防范分类器过拟合
    # 保留统计特征和行为特征用于二分类（正常/攻击）
    drop_cols_for_ml = ['srcip', 'dstip', 'sport', 'dsport', 'Stime', 'Ltime', 'attack_cat']
    df_ml = df.drop(columns=drop_cols_for_ml).copy()

    # 分离特征矩阵 X 与目标标签 y
    y = df_ml['Label'].values
    X = df_ml.drop(columns=['Label']).copy()   # ✅ 修复：显式 .copy() 避免 SettingWithCopyWarning

    # ------------------------------------------------------------------ #
    # 步骤 6：分类特征编码 + 数值特征标准化
    # 自动检测所有 object 类型列（proto、state、service 等）进行 LabelEncoder 编码
    # ------------------------------------------------------------------ #
    categorical_cols = X.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        le = LabelEncoder()
        X.loc[:, col] = le.fit_transform(X[col].astype(str))  # ✅ 修复：用 .loc[:, col] 赋值，避免链式赋值警告

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ------------------------------------------------------------------ #
    # 步骤 7：时序切分（训练集 30% / 测试集 70%）
    # 严格按时序切分，不做随机打乱，保证 ML 轨道和 LLM 轨道行索引绝对对齐
    # ------------------------------------------------------------------ #
    split_index = int(len(df) * 0.3)

    X_train = X_scaled[:split_index]
    y_train = y[:split_index]

    X_test = X_scaled[split_index:]
    y_test = y[split_index:]

    # LLM 测试集与 X_test 严格对齐：使用相同的 split_index 切分，
    # reset_index 保证 df_llm_test 的行号从 0 开始，与 X_test 一一对应
    df_llm_test = df_llm.iloc[split_index:].reset_index(drop=True)

    return X_train, X_test, y_train, y_test, df_llm_test


if __name__ == "__main__":
    # ------------------------------------------------------------------ #
    # 模式 A（当前激活）：独立验证运行，打印各轨道规模
    # ------------------------------------------------------------------ #
    X_train, X_test, y_train, y_test, df_llm_test = load_and_preprocess_data()
    print("预处理执行完毕。")
    print(f"ML 训练集规模:      {X_train.shape[0]} 行 × {X_train.shape[1]} 列")
    print(f"ML 测试集规模:      {X_test.shape[0]}  行 × {X_test.shape[1]} 列")
    print(f"LLM 路由特征流规模: {df_llm_test.shape[0]} 行")
    print(f"\nLLM 测试集前5行预览：")
    print(df_llm_test.head())

    # ------------------------------------------------------------------ #
    # 模式 B（需要时取消注释）：导出文件供后续模块使用
    # 将数据导出为 .npy 矩阵文件和 .csv 表格文件。
    # 联调大模型阶段完成后可将导出代码删除，改用模式 A 直接返回数据。
    # ------------------------------------------------------------------ #
    # X_train, X_test, y_train, y_test, df_llm_test = load_and_preprocess_data()
    # print("预处理执行完毕，准备导出文件...")
    #
    # # 导出 ML 轨道（.npy 格式，加载速度极快）
    # np.save("X_train.npy", X_train)
    # np.save("X_test.npy", X_test)
    # np.save("y_train.npy", y_train)
    # np.save("y_test.npy", y_test)
    # print("ML 轨道特征已保存为 .npy 文件。")
    #
    # # 导出 LLM 轨道（.csv 格式，可直接用 Excel 打开查看）
    # df_llm_test.to_csv("df_llm_test.csv", index=False)
    # print("LLM 路由特征流已保存为 df_llm_test.csv。")
    #
    # print("所有输出文件已保存在当前文件夹！")