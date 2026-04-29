"""
Copyright (C) 2025, CEA

This program is free software; you can redistribute it and/or modify
it under the terms of the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International License.

You should have received a copy of the license along with this
program. If not, see <https://creativecommons.org/licenses/by-nc-sa/4.0/>.

修改说明（HeuristicNIRS.__init__ 中的 lambda）：
  原代码 update_ruleset_fn 的 lambda 参数名错误地写成了窗口配置参数名
  （max_alert_window_idle_ms 等），导致 lambda 实际上接收的是
  (ruleset, alert_df, benign_df, max_rules) 这四个参数，但参数名对不上，
  _update_ruleset 函数收到的是错误的值，规则永远不会被正确更新。
  修复方式：将 lambda 参数名改为与 update_ruleset_fn 约定的正确签名一致。
"""

import numpy as np
import polars as pl

from .base import WindowNIRS
from nirs.iptables import IptablesRule


def _update_ruleset(
    ruleset: list,
    alert_df: pl.DataFrame,
    benign_df: pl.DataFrame,
    max_rules: int,
    frac_benign_tolerance: float = 1e-1,
):
    """
    启发式规则生成：统计告警流量中出现频率最高、且在正常流量中
    出现频率低于阈值的 IP，直接生成封锁规则。

    Args:
        ruleset: 当前规则集（原地修改并返回）
        alert_df: 告警流量 DataFrame
        benign_df: 正常流量 DataFrame
        max_rules: 规则集最大长度
        frac_benign_tolerance: 正常流量中该 IP 占比上限，超过则不封锁（防误封）
    """

    # 先应用当前规则集，避免生成重复规则
    alert_df = alert_df.with_columns(
        pl.Series(values=np.arange(len(alert_df)), name="idx")
    )
    benign_df = benign_df.with_columns(
        pl.Series(values=np.arange(len(benign_df)), name="idx")
    )

    for rule in ruleset:
        idx_blocked_alert = rule.match_df(alert_df)
        alert_df = alert_df.filter(~pl.col("idx").is_in(idx_blocked_alert))
        idx_blocked_benign = rule.match_df(benign_df)
        benign_df = benign_df.filter(~pl.col("idx").is_in(idx_blocked_benign))

    # 统计告警流量中各 IP 的出现次数（src + dst 合并计算）
    alert_ip_counts = (
        pl.concat([alert_df["src_ip"].alias("ip"), alert_df["dst_ip"].alias("ip")])
        .to_pandas()
        .value_counts()
        .to_dict()
    )

    # 统计正常流量中各 IP 的出现次数
    benign_ip_counts = (
        pl.concat([benign_df["src_ip"].alias("ip"), benign_df["dst_ip"].alias("ip")])
        .to_pandas()
        .value_counts()
        .to_dict()
    )

    for ip in alert_ip_counts.keys():
        # 如果该 IP 在正常流量中占比过高，跳过（防止误封正常用户）
        if ip in benign_ip_counts.keys():
            if benign_ip_counts[ip] > frac_benign_tolerance * len(benign_df):
                continue

        rule_str = f"-A FORWARD -s {ip} -j DROP"
        rule = IptablesRule(rule_str)

        # 避免生成重复规则
        if str(rule) in [str(r) for r in ruleset]:
            return ruleset

        ruleset.append(rule)
        break  # 每次只添加一条规则

    if len(ruleset) > max_rules:
        return ruleset[-max_rules:]

    return ruleset


class HeuristicNIRS(WindowNIRS):
    """
    基于启发式统计的 NIRS 实现（不使用大模型，作为对照组）。

    策略：找出在告警流量中频繁出现、但在正常流量中较少出现的 IP，
    直接生成封锁规则，无需调用 API。

    Args:
        max_alert_window_idle_ms: 告警窗口最大空闲时间（毫秒）
        max_alert_window_len_ms: 告警窗口最大长度（毫秒）
        benign_traffic_window_len_ms: 正常流量窗口长度（毫秒）
        max_rules: 最大规则数
        frac_benign_tolerance: 正常流量中 IP 占比上限（默认 0.1）
    """

    def __init__(
        self,
        max_alert_window_idle_ms: int,
        max_alert_window_len_ms: int,
        benign_traffic_window_len_ms: int,
        max_rules: int,
        frac_benign_tolerance: float = 1e-1,
    ):
        # ✅ 修复：原代码 lambda 参数名错误，写的是窗口配置参数名，
        # 实际应与 update_ruleset_fn 的调用签名一致：
        # (ruleset, alert_df, benign_df, max_rules)
        super().__init__(
            max_alert_window_idle_ms=max_alert_window_idle_ms,
            max_alert_window_len_ms=max_alert_window_len_ms,
            benign_traffic_window_len_ms=benign_traffic_window_len_ms,
            max_rules=max_rules,
            update_ruleset_fn=lambda ruleset, alert_df, benign_df, max_rules: _update_ruleset(
                ruleset,
                alert_df,
                benign_df,
                max_rules,
                frac_benign_tolerance=frac_benign_tolerance,
            ),
        )