"""
Copyright (C) 2025, CEA

This program is free software; you can redistribute it and/or modify
it under the terms of the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International License.

You should have received a copy of the license along with this
program. If not, see <https://creativecommons.org/licenses/by-nc-sa/4.0/>.

修改说明：
  - 将所有测试用例中的 <rule>...</rule> 标签统一改为 <iptables>...</iptables>
  - 与 nirs/siliconflow/query.py 中 extract_rule_from_answer() 的实际匹配逻辑保持一致
"""

import logging
import unittest

from nirs.siliconflow.query import extract_rule_from_answer


class TestParseRule(unittest.TestCase):

    def test_parse_rule(self):

        self.test_cases = [
            {
                # 基础用例：正常提取单条规则
                "input": """
                Lorem ipsum.

                <iptables>-A FORWARD -s 10.25.0.41 -j DROP</iptables>

                Dolor sit amet something I don't know latin.

                """,
                "expected": "-A FORWARD -s 10.25.0.41 -j DROP",
            },
            {
                # 带空白字符：标签内有多余空格，strip() 应处理
                "input": """
                Lorem ipsum.

                <iptables> -A FORWARD -s 10.25.0.41 -j DROP   </iptables>

                Dolor sit amet something I don't know latin.
                """,
                "expected": "-A FORWARD -s 10.25.0.41 -j DROP",
            },
            {
                # 多条规则：只取第一条
                "input": """
                Lorem ipsum.

                <iptables>-A FORWARD -s 10.25.0.41 -j DROP</iptables>
                <iptables>-A FORWARD -d 10.2.0.3 -j DROP</iptables>

                Dolor sit amet something I don't know latin.
                """,
                "expected": "-A FORWARD -s 10.25.0.41 -j DROP",
            },
            {
                # 完整规则格式：包含协议和端口
                "input": """
                Lorem ipsum.

                <iptables>  -A FORWARD -d 10.2.0.3 -j DROP</iptables>

                Dolor sit amet something I don't know latin.

                <iptables>-A FORWARD -s 10.2.0.4 -j DROP</iptables>

                Non sequitur.
                """,
                "expected": "-A FORWARD -d 10.2.0.3 -j DROP",
            },
        ]

        for i, test_case in enumerate(self.test_cases):
            with self.subTest(case=i):
                answer = test_case["input"]
                logging.debug(answer)
                expected = test_case["expected"]
                output = extract_rule_from_answer(answer)
                self.assertEqual(output, expected)

    def test_error(self):
        # 验证：回答中没有 <iptables> 标签时，应抛出 IndexError

        answer = """
            Lorem ipsum.
            """
        try:
            extract_rule_from_answer(answer)
        except IndexError:
            return

        self.fail("IndexError not raised")

    def test_multiline_rule(self):
        # 验证：标签内容跨多行时，strip() 后仍能正确提取

        answer = """
        Here is the rule:

        <iptables>
        -A FORWARD -d 192.168.1.0/24 -p tcp --dport 22 -j DROP
        </iptables>

        This should block SSH access.
        """
        output = extract_rule_from_answer(answer)
        self.assertEqual(output, "-A FORWARD -d 192.168.1.0/24 -p tcp --dport 22 -j DROP")

    def test_rule_with_protocol(self):
        # 验证：包含协议和端口的完整规则

        answer = """
        Based on the malicious flows, I recommend:

        <iptables>-A FORWARD -d 208.42.13.2 -p tcp --dport 443 -j DROP</iptables>
        """
        output = extract_rule_from_answer(answer)
        self.assertEqual(output, "-A FORWARD -d 208.42.13.2 -p tcp --dport 443 -j DROP")

    def test_rule_with_cidr(self):
        # 验证：包含 CIDR 子网掩码的规则

        answer = """
        <iptables>-A FORWARD -s 172.21.0.1/24 -j DROP</iptables>
        """
        output = extract_rule_from_answer(answer)
        self.assertEqual(output, "-A FORWARD -s 172.21.0.1/24 -j DROP")


if __name__ == "__main__":
    unittest.main()