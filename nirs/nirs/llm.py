"""
Copyright (C) 2025, CEA

This program is free software; you can redistribute it and/or modify
it under the terms of the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International License.

You should have received a copy of the license along with this
program. If not, see <http://creativecommons.org/licenses/by-nc-sa/4.0/>.
"""

import numpy as np
import polars as pl

from .base import WindowNIRS

from nirs.iptables import IptablesRule, InvalidIptablesRule
from nirs.siliconflow.query import run_query_siliconflow, extract_rule_from_answer
from nirs.siliconflow.prompt import make_system_prompt, make_user_prompt


def _update_ruleset_siliconflow(
        ruleset: list,
        alert_df: pl.DataFrame,
        benign_df: pl.DataFrame,
        max_rules: int,
        api_key: str,
        model: str,
        base_url: str,
        num_examples: int,
        system_prompt: str,
        iptables_status: str | None = None,
):
    """
    使用硅基流动 DeepSeek API 生成 iptables 规则。

    流程：
    1. 应用当前规则集过滤已处理的流
    2. 取最近的 num_examples 条告警和正常流
    3. 构建提示词并调用硅基流动 API
    4. 从回答中提取 iptables 规则
    5. 验证并添加到规则集
    """

    assert system_prompt is not None

    # 应用当前规则集（避免重复规则）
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

    # 取最近的 num_examples 条流记录用于提示词
    alert_df = (
        alert_df[["src_ip", "dst_ip", "protocol", "src_port", "dst_port", "src_data", "dst_data"]]
        .tail(num_examples)
        .to_pandas()
    )
    benign_df = (
        benign_df[["src_ip", "dst_ip", "protocol", "src_port", "dst_port", "src_data", "dst_data"]]
        .tail(num_examples)
        .to_pandas()
    )

    # 构建用户提示词
    user_prompt = make_user_prompt(alert_df, benign_df, iptables_status)

    # 调用硅基流动 API
    answer = run_query_siliconflow(
        api_key=api_key,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        base_url=base_url,
    )

    # 从回答中提取规则
    try:
        rule_str = extract_rule_from_answer(answer)
    except IndexError:
        print("Failed to extract rule from answer")
        print(f"Raw answer: {answer}")
        return ruleset

    # 验证并添加规则
    try:
        rule = IptablesRule(rule_str)
        print(f"Generated rule: {rule}")

        # 避免重复规则
        if str(rule) in [str(r) for r in ruleset]:
            print("Rule already exists, skipping")
            return ruleset

        ruleset.append(rule)

    except InvalidIptablesRule as e:
        print(f"Failed to add rule to ruleset: {e}")
        pass

    # 规则数量限制：保留最新的 max_rules 条
    if len(ruleset) > max_rules:
        return ruleset[-max_rules:]

    return ruleset


class SiliconFlowNIRS(WindowNIRS):
    """
    基于硅基流动 DeepSeek API 的 NIRS 实现。

    使用大语言模型分析网络流量模式，自动生成 iptables 防火墙规则。

    Args:
        api_key: 硅基流动 API Key (格式: sk-...)
        model: 模型名称，默认 deepseek-ai/DeepSeek-V3
        base_url: API 基础地址，默认 https://api.siliconflow.cn/v1
        num_examples_prompt: 提示词中包含的示例流数量（告警和正常流各取最近 N 条）
        max_alert_window_idle_ms: 告警窗口最大空闲时间（毫秒），超过则重置窗口
        max_alert_window_len_ms: 告警窗口最大长度（毫秒），滑动窗口保留最近的数据
        benign_traffic_window_len_ms: 正常流量窗口长度（毫秒）
        max_rules: 最大规则数，超过则淘汰最旧的规则
    """

    def __init__(
            self,
            api_key: str,
            model: str = "deepseek-ai/DeepSeek-V3",
            base_url: str = "https://api.siliconflow.cn/v1",
            num_examples_prompt: int = 10,
            max_alert_window_idle_ms: int = 60000,
            max_alert_window_len_ms: int = 600000,
            benign_traffic_window_len_ms: int = 600000,
            max_rules: int = 10,
    ):
        # 初始化父类的窗口管理（不传 update_ruleset_fn，完全重写 update 方法）
        super().__init__(
            max_alert_window_idle_ms=max_alert_window_idle_ms,
            max_alert_window_len_ms=max_alert_window_len_ms,
            benign_traffic_window_len_ms=benign_traffic_window_len_ms,
            max_rules=max_rules,
        )

        # 硅基流动 API 配置
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.num_examples_prompt = num_examples_prompt

        # 系统提示词（只需构建一次，复用）
        self.system_prompt = make_system_prompt()

        # iptables 状态跟踪（用于上下文提示）
        self.iptables_status = None

    def update(self, df: pl.DataFrame) -> None:
        """
        重写 update 方法，使用硅基流动 API 生成规则。

        流程：
        1. 分离正常流量和告警流量
        2. 摄入正常流量窗口（用于后续对比）
        3. 如果有告警，摄入告警窗口并调用 LLM 生成规则
        4. 更新 iptables 状态供下次使用
        """
        benign_df = df.filter(pl.col("is_alert") == 0)
        alert_df = df.filter(pl.col("is_alert") == 1)

        # 摄入正常流量（ benign_window 用于 LLM 判断规则是否会误伤正常流量）
        self.ingest_benign_df(benign_df)

        # 如果有告警，摄入告警并生成规则
        if len(alert_df) > 0:
            self.ingest_alert_df(alert_df)

            self.ruleset = _update_ruleset_siliconflow(
                self.ruleset,
                self.alert_window,
                self.benign_window,
                self.max_rules,
                api_key=self.api_key,
                model=self.model,
                base_url=self.base_url,
                num_examples=self.num_examples_prompt,
                system_prompt=self.system_prompt,
                iptables_status=self.iptables_status,
            )

            # 更新 iptables 状态（将当前规则集格式化为字符串，供下次提示使用）
            if len(self.ruleset) > 0:
                self.iptables_status = ""
                for rule in self.ruleset:
                    self.iptables_status += f"{str(rule)}\n"

        return