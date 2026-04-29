"""
Copyright (C) 2025, CEA

This program is free software; you can redistribute it and/or modify
it under the terms of the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International License.

You should have received a copy of the license along with this
program. If not, see <https://creativecommons.org/licenses/by-nc-sa/4.0/>.

修改说明（ingest_benign_df）：
  原代码用 isinstance(t_max, (int, float)) 判断 alert_window 是否为空，
  但 polars 在 DataFrame 为空时 .max() 返回 None，isinstance(None, (int, float))
  为 False，导致 t_max 被替换成 float("inf")，benign_window 永远不会被裁剪，
  内存随时间无限增长，长时间运行必然 OOM。
  修复方式：直接判断 alert_window 行数，为空时提前 return，不做任何裁剪。
"""

from typing import Callable

import numpy as np
import polars as pl

from nirs.iptables import IptablesRule


class BaseNIRS:

    def __init__(self) -> None:
        self.ruleset: list[IptablesRule] = []

    def apply_rules(self, X: pl.DataFrame) -> np.ndarray:
        idx_blocked = np.asarray([])
        return idx_blocked

    def update(self, df: pl.DataFrame) -> None:
        return


def update_ruleset_default(
    ruleset: list,
    alert_df: pl.DataFrame,
    benign_df: pl.DataFrame,
    max_rules: int,
):
    if len(ruleset) > max_rules:
        return ruleset[-max_rules:]
    return ruleset


class WindowNIRS(BaseNIRS):

    def __init__(
        self,
        max_alert_window_idle_ms: int,
        max_alert_window_len_ms: int,
        benign_traffic_window_len_ms: int,
        max_rules: int,
        update_ruleset_fn: Callable | None = None,
    ):
        super().__init__()

        self.max_alert_window_idle_ms = max_alert_window_idle_ms
        self.max_alert_window_len_ms = max_alert_window_len_ms
        self.benign_traffic_window_len_ms = benign_traffic_window_len_ms
        self.max_rules = max_rules

        # 公共 schema，benign_window 和 alert_window 共用
        _schema = {
            "timestamp": pl.Int64,
            "src_ip": pl.Utf8,
            "src_port": pl.Int64,
            "dst_ip": pl.Utf8,
            "dst_port": pl.Int64,
            "src_data": pl.Int64,
            "dst_data": pl.Int64,
            "protocol": pl.Utf8,
        }

        self.benign_window = pl.DataFrame(schema=_schema)
        self.alert_window = pl.DataFrame(schema=_schema)

        self.ruleset: list[IptablesRule] = []

        if update_ruleset_fn is None:
            self.update_ruleset = update_ruleset_default
        else:
            self.update_ruleset = update_ruleset_fn

    def apply_rules(self, X: pl.DataFrame) -> np.ndarray:
        idx_blocked = np.asarray([])
        for rule in self.ruleset:
            idx_blocked = np.append(idx_blocked, rule.match_df(X))
        return idx_blocked

    def update(self, df: pl.DataFrame) -> None:
        benign_df = df.filter(pl.col("is_alert") == 0)
        alert_df = df.filter(pl.col("is_alert") == 1)

        self.ingest_benign_df(benign_df)

        if len(alert_df) > 0:
            self.ingest_alert_df(alert_df)
            self.ruleset = self.update_ruleset(
                self.ruleset, self.alert_window, self.benign_window, self.max_rules
            )

        return

    def ingest_benign_df(self, benign_df: pl.DataFrame) -> None:
        self.benign_window = pl.concat(
            [self.benign_window, benign_df[self.benign_window.columns]],
            how="vertical",
        )

        if self.benign_window.shape[0] == 0:
            return

        # ✅ 修复：alert_window 为空时 .max() 返回 None，直接提前 return，不裁剪。
        # 原代码用 isinstance 判断会把 None 误判为 inf，导致 benign_window 永不裁剪。
        if self.alert_window.shape[0] == 0:
            return

        t_max = self.alert_window["timestamp"].max()

        # t_max 此时一定是数值（alert_window 非空），无需 isinstance 判断
        self.max_timestamp = t_max
        self.benign_window = self.benign_window.filter(
            pl.col("timestamp") > self.max_timestamp - self.benign_traffic_window_len_ms
        )

        return

    def ingest_alert_df(self, alert_df: pl.DataFrame) -> None:

        if self.alert_window.shape[0] == 0:
            self.alert_window = alert_df[self.alert_window.columns]
            return

        t_min = alert_df["timestamp"].min()
        t_max = self.alert_window["timestamp"].max()

        # 两个窗口均非空，直接取值，无需 isinstance 判断
        if t_max - t_min > self.max_alert_window_idle_ms:
            # 空闲时间过长，重置告警窗口
            self.alert_window = alert_df[self.alert_window.columns]
        else:
            self.alert_window = pl.concat(
                [self.alert_window, alert_df[self.alert_window.columns]],
                how="vertical",
            )

        self.max_timestamp = t_max
        self.alert_window = self.alert_window.filter(
            pl.col("timestamp") > self.max_timestamp - self.max_alert_window_len_ms
        )

        return