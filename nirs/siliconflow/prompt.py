"""
Copyright (C) 2025, CEA

提示词构建模块（从 ollama 迁移，通用化）
"""

import pandas as pd

SYSTEM_PROMPT_TEMPLATE = r"""
You are a network security engineer. You are tasked with monitoring incoming malicious and benign traffic, and writing one iptables rule accordingly.
You will observe examples of benign flows and malicious flows. You will also have access to the current iptables status.
Based on this information, you will write one single iptables rule, which should be enclosed within <iptables> tags.

Valid formats for the rule include:
{{accepted_formats}}

The <iptables> is optional.

Examples of valid rules:
{{few_shot_examples}}

"""

ACCEPTED_FORMATS = [
    "-A FORWARD -s <ip>[/mask] -j DROP",
    "-A FORWARD -d <ip>[/mask] -j DROP",
    "-A FORWARD -d <ip>[/mask] -p <protocol> -j DROP",
    "-A FORWARD -d <ip>[/mask] -p <protocol> --dport <port> -j DROP",
]

FEW_SHOT_IPTABLES = [
    "-A FORWARD -s 10.25.0.41 -j DROP",
    "-A FORWARD -s 172.21.0.1/24 -j DROP",
    "-A FORWARD -d 208.42.13.2 -j DROP",
    "-A FORWARD -d 113.0.201.5 -p icmp",
    "-A FORWARD -d 32.153.41.11 -p tcp --dport 22",
]

USER_PROMPT_TEMPLATE = r"""
Malicious flows:
{{malicious_flows}}

Benign flows:
{{benign_flows}}

Iptables status:
{{iptables_status}}

Output only one iptables DROP rule to append to the FORWARD table, enclosed within <iptables> tags.
The rule must block most of the malicious flows and must not block most of the benign flows.
Keep your response short.
"""

DEFAULT_IPTABLES_STATUS = """
[Empty]
"""


def make_system_prompt(use_template: str = "default"):
    """构建系统提示词"""
    template = SYSTEM_PROMPT_TEMPLATE

    accepted_formats_str = "\n".join(f"{rule}" for rule in ACCEPTED_FORMATS)
    few_shot_str = "\n".join(f"{rule}" for rule in FEW_SHOT_IPTABLES)

    system_prompt = template.replace(
        "{{accepted_formats}}", accepted_formats_str
    ).replace("{{few_shot_examples}}", few_shot_str)

    return system_prompt


def make_user_prompt(
        malicious_flows: pd.DataFrame,
        benign_flows: pd.DataFrame,
        iptables_status: str | None = None
):
    """构建用户提示词"""
    if iptables_status is None:
        iptables_status = DEFAULT_IPTABLES_STATUS

    template = USER_PROMPT_TEMPLATE

    user_prompt = template.replace(
        r"{{benign_flows}}", benign_flows.to_csv(index=False)
    ).replace(
        r"{{malicious_flows}}", malicious_flows.to_csv(index=False)
    ).replace(
        r"{{iptables_status}}", iptables_status
    )

    return user_prompt