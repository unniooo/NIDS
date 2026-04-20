"""
Copyright (C) 2025, CEA

This program is free software; you can redistribute it and/or modify
it under the terms of the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International License.
"""

import json
import logging
import os
import re
import time

import requests



# 硅基流动默认配置
DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V3"


def run_query_siliconflow(
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        base_url: str = DEFAULT_BASE_URL,
        max_tokens: int = 1024,
        temperature: float = 0,
        timeout: int = 60,
) -> str:
    """
    向硅基流动 API 发送请求。

    Args:
        api_key: 硅基流动 API Key (格式: sk-...)
        model: 模型名称，如 deepseek-ai/DeepSeek-V3
        system_prompt: 系统提示词
        user_prompt: 用户提示词
        base_url: API 基础地址，默认硅基流动官方地址
        max_tokens: 最大生成 token 数
        temperature: 采样温度，0 表示确定性输出
        timeout: 请求超时时间（秒）

    Returns:
        LLM 生成的回答文本

    Raises:
        requests.exceptions.HTTPError: API 返回错误状态码
        requests.exceptions.Timeout: 请求超时
    """

    chat_api_address = f"{base_url}/chat/completions"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    try:
        tic = time.perf_counter()
        response = requests.post(
            chat_api_address,
            headers=headers,
            data=json.dumps(payload),
            timeout=timeout,
        )
        response.raise_for_status()  # 检查 HTTP 错误
        toc = time.perf_counter()

        logging.info(f"Query to SiliconFlow took {toc - tic:0.4f} seconds")

        # 解析 OpenAI 格式响应
        answer = decode_response(response)

        logging.debug(f"User prompt length: {len(user_prompt)}")
        logging.debug(f"Answer length: {len(answer)}")

        return answer

    except requests.exceptions.HTTPError as e:
        # 尝试解析错误信息
        try:
            error_detail = response.json()
            logging.error(f"SiliconFlow API error: {error_detail}")
        except:
            logging.error(f"SiliconFlow HTTP error: {e}")
        raise

    except requests.exceptions.Timeout:
        logging.error(f"SiliconFlow API timeout after {timeout}s")
        raise

    except requests.exceptions.ConnectionError as e:
        logging.error(f"Cannot connect to SiliconFlow API: {e}")
        raise


def decode_response(response: requests.Response) -> str:
    """
    解析硅基流动（OpenAI 格式）的响应。

    OpenAI 格式:
    {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "..."
            }
        }]
    }
    """

    res = response.json()

    # 检查 choices 是否存在
    choices = res.get("choices", None)
    if not choices or len(choices) == 0:
        logging.warning("No choices in response")
        return ""

    message = choices[0].get("message", {})

    if message.get("role") != "assistant":
        logging.warning(f"Unexpected role: {message.get('role')}")
        return ""

    content = message.get("content", "")
    return content


def extract_rule_from_answer(answer: str) -> str:
    """
    从 LLM 回答中提取 iptables 规则。
    复用原有的正则提取逻辑。
    """
    matches = re.findall(r"<iptables>(.*?)</iptables>", answer, re.DOTALL)
    if not matches:
        raise IndexError("No <iptables> tags found in answer")
    rule = matches[0].strip()
    return rule