"""
Copyright (C) 2025, CEA

This program is free software; you can redistribute it and/or modify
it under the terms of the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International License.

You should have received a copy of the license along with this
program. If not, see <https://creativecommons.org/licenses/by-nc-sa/4.0/>.

修改说明：
  原代码多处使用 pl.col("inter_subnet") 过滤流量，但 nirs.update() 接收的
  df 切片是从 run_nirs.py 传入的，若 inter_subnet 列不存在会直接抛
  ColumnNotFoundError。

  修复方式：
  1. 在 eval_nirs 函数入口处，如果 df 中没有 inter_subnet 列，
     自动补充一列全为 True（即所有流量都视为跨子网，不做子网过滤），
     保证代码在两种情况下都能正常运行：
       - 有 inter_subnet 列（来自 nirs/datasets.py 的 load_nb15）：按实际值过滤
       - 没有 inter_subnet 列（来自其他数据源）：默认全部参与评估
  2. nirs.update() 传入的 df 切片也确保包含 inter_subnet 列。
"""

import numpy as np
import polars as pl

from nirs import BaseNIRS


def seed_all(seed: int):
    np.random.seed(seed)


def eval_nirs(
    df: pl.DataFrame,
    nirs: BaseNIRS,
    update_time_ms: float = 30_000,
    seed: int | None = None,
) -> pl.DataFrame:
    """
    Evaluates a network intrusion response system (NIRS) on a DataFrame of
    network traffic data containing basic flow information.

    Args:
        df (DataFrame): DataFrame with columns:
            timestamp, src_ip, dst_ip, protocol, src_port, dst_port,
            is_alert, is_blocked, idx.
            inter_subnet 列可选：若不存在，自动补充全 True（所有流量参与评估）。
        nirs (BaseNIRS): An extension of BaseNIRS to be evaluated.
        update_time_ms (float): Time interval in milliseconds between NIRS updates.
        seed (int | None): Seed for random number generator.

    Returns:
        pl.DataFrame: DataFrame with columns: timestamp, is_blocked.
    """

    if seed is not None:
        seed_all(seed)

    # ✅ 修复：若 df 中没有 inter_subnet 列，补充全 True，避免 ColumnNotFoundError。
    # 这种情况发生在数据源不是 nirs/datasets.py 的 load_nb15 时。
    if "inter_subnet" not in df.columns:
        df = df.with_columns(
            pl.lit(True).alias("inter_subnet")
        )

    # 初始化 idx 和 is_blocked 列（若外部已加则覆盖，保证一致性）
    df = df.with_columns(
        pl.Series(values=np.arange(len(df)), name="idx"),
        pl.Series(values=np.zeros(len(df)), name="is_blocked"),
    )

    t_current = df["timestamp"].min()
    t_min = t_current

    # 主评估循环：只要还有未封锁的告警流量就继续
    while (
        len(
            df.filter(pl.col("timestamp") > t_current)
              .filter(pl.col("is_alert") == 1)
        ) > 0
    ):
        """
        每轮循环流程：
        1. 用当前规则集对所有 df 应用封锁
        2. 计算下一个时间窗口 t_next = t_current + update_time_ms
        3. 更新 [t_current, t_next] 窗口内的 is_blocked 状态
        4. 将该窗口内未被封锁的流量喂给 nirs.update() 生成新规则
        5. 推进 t_current 到 t_next
        """

        print("Current time:", (t_current - t_min) / 1000, "seconds")

        # 若当前窗口内没有流量，直接跳到下一个窗口
        if (
            len(
                df.filter(pl.col("timestamp") >= t_current)
                  .filter(pl.col("timestamp") <= t_current + update_time_ms)
            ) == 0
        ):
            t_current += update_time_ms
            continue

        # 应用当前规则集，获取所有被封锁的流量索引
        idx_blocked = nirs.apply_rules(df)

        # 计算下一个时间窗口边界
        t_next = t_current + update_time_ms

        # 更新 is_blocked：只标记 [t_current, t_next] 窗口内、跨子网的、被规则命中的流量
        df = df.with_columns(
            pl.when(
                pl.col("idx").is_in(idx_blocked)
                & (pl.col("timestamp") <= t_next)
                & (pl.col("timestamp") >= t_current)
                & pl.col("inter_subnet")           # 只封锁跨子网流量，不影响内网
            )
            .then(1)
            .otherwise(pl.col("is_blocked"))
            .alias("is_blocked")
        )

        # 找出当前窗口内仍未被封锁的告警流量
        df_alert_not_blocked = df.filter(
            (pl.col("is_alert") == 1)
            & (pl.col("timestamp") <= t_next)
            & (pl.col("timestamp") >= t_current)
            & pl.col("inter_subnet")               # 只关注跨子网告警
            & (pl.col("is_blocked") == 0)
            & ((pl.col("src_data") > 0) | (pl.col("dst_data") > 0))  # 有实际数据传输
        )

        # 若当前窗口内告警已全部封锁，推进时间窗口
        if len(df_alert_not_blocked) == 0:
            t_current += update_time_ms
            continue

        print(df_alert_not_blocked["src_ip", "dst_ip", "src_data", "dst_data"])

        # 将当前窗口内未被封锁的流量喂给 NIRS，触发规则更新
        # ✅ 确保传入的切片包含 inter_subnet 列（nirs/nirs/base.py 的 update 不用它，
        #    但 SiliconFlowNIRS.update 内部的 ingest_* 只用 benign_window.columns，
        #    不会出错；保留该列是为了数据完整性）
        df_window = df.filter(
            ~(pl.col("idx").is_in(idx_blocked))
            & (pl.col("timestamp") <= t_next)
            & (pl.col("timestamp") >= t_current)
            & pl.col("inter_subnet")
            & ((pl.col("src_data") > 0) | (pl.col("dst_data") > 0))
        )

        nirs.update(df_window)

        t_current = t_next

    # 输出最终生成的规则集
    for rule in nirs.ruleset:
        print(str(rule))

    return df[["timestamp", "is_blocked"]]