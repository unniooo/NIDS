"""
格式保留映射（Format-Preserving Mapping，FPM）隐私脱敏引擎
data/fpm_anonymizer.py

核心目标：
  隐藏真实公网 IP，同时保留原 IP 之间的子网聚集关系。
  使同一 /24 子网内的 IP 始终映射到同一个虚拟 /24 子网，
  并支持逆向还原——将大模型返回的 iptables 规则中的虚拟 IP
  替换回真实 IP，用于最终防火墙规则的实际部署。

映射规则：
  ┌────────────────────────────────────────────────────────────┐
  │  真实 IP：  175 . 45 . 176 . 1                            │
  │  提取子网： 175.45.176                                    │
  │  分配虚拟子网： 10.0.1  （递增计数器，第1个子网）         │
  │  保留主机位：   .1                                         │
  │  脱敏结果：     10.0.1.1                                  │
  │                                                            │
  │  同子网另一IP：175.45.176.9 → 10.0.1.9  ✅ 子网相同      │
  │  不同子网IP：  59.166.0.5  → 10.0.2.5   ✅ 子网不同      │
  └────────────────────────────────────────────────────────────┘

使用位置：
  1. dual_track_loader.py 步骤5之后、步骤7（切分）之前，
     对 pandas df_llm 的 srcip / dstip 列调用 mask()。
  2. run_nirs.py 加载 polars df 后，调用 mask_polars()
     对 src_ip / dst_ip 列执行脱敏，传给 NIRS 流水线。
  3. llm.py 大模型返回 iptables 规则后，调用 unmask()
     将虚拟 IP 还原为真实 IP，再部署到防火墙。
"""

import json
import re

import pandas as pd
import polars as pl


class IPMasker:
    """
    格式保留映射脱敏器，支持正向脱敏（mask / mask_polars）与逆向还原（unmask），
    以及映射表的持久化保存与恢复（save / load）。

    核心特性：
    - 子网保留：同一 /24 子网的所有 IP 映射到同一个虚拟 /24 子网
    - 主机位保留：IP 最后一段完全保留，不做修改
    - 双向映射：forward_map 正向脱敏，reverse_map 逆向还原
    - 确定性：同一实例内，同一真实 IP 始终映射到同一虚拟 IP
    - 可持久化：save() / load() 保存映射表，防止实验中断后丢失
    """

    def __init__(self):
        # 步骤 2.1：状态管理初始化

        # 正向映射：真实 IP → 虚拟 IP
        # 例：{"175.45.176.1": "10.0.1.1"}
        self.forward_map: dict[str, str] = {}

        # 逆向映射：虚拟 IP → 真实 IP
        # 例：{"10.0.1.1": "175.45.176.1"}
        self.reverse_map: dict[str, str] = {}

        # 子网计数器：每遇到一个新的 /24 真实子网自增 1
        # 从 1 开始，对应虚拟子网 10.0.1, 10.0.2 ...
        self.subnet_counter: int = 1

        # 子网级别映射：真实 /24 前缀 → 虚拟 /24 前缀
        # 例：{"175.45.176": "10.0.1", "59.166.0": "10.0.2"}
        self._subnet_prefix_map: dict[str, str] = {}

    # ------------------------------------------------------------------ #
    # 内部方法
    # ------------------------------------------------------------------ #

    def _get_or_create_virtual_subnet(self, real_subnet: str) -> str:
        """
        查询或创建真实子网对应的虚拟子网前缀。
        若该子网已存在映射则直接返回，否则分配新虚拟子网，计数器自增。

        Args:
            real_subnet: 真实 /24 子网前缀，如 "175.45.176"

        Returns:
            虚拟 /24 子网前缀，如 "10.0.1"
        """
        if real_subnet not in self._subnet_prefix_map:
            # 计数器转为三段式虚拟子网：
            #   1 → "10.0.1"，255 → "10.0.255"，256 → "10.1.0"（自动进位）
            c = self.subnet_counter
            b2 = c // 256
            b3 = c % 256
            self._subnet_prefix_map[real_subnet] = f"10.{b2}.{b3}"
            self.subnet_counter += 1

        return self._subnet_prefix_map[real_subnet]

    def _mask_single_ip(self, ip_str: str) -> str:
        """
        对单个 IP 执行正向脱敏。

        步骤 2.2 子网保留算法：
        1. 提取真实 IP 前三网段（/24 子网前缀）
        2. 查询或分配虚拟子网前缀
        3. 保留真实 IP 的主机位（第4段）
        4. 拼合虚拟子网 + 主机位
        5. 存入 forward_map 和 reverse_map

        Args:
            ip_str: 原始 IP 字符串，如 "175.45.176.1"

        Returns:
            脱敏后 IP，如 "10.0.1.1"；非法 IP 原样返回
        """
        ip_str = str(ip_str).strip()
        parts = ip_str.split(".")

        # 非法 IP 原样返回，保证批处理不中断
        if len(parts) != 4:
            return ip_str

        # 已有映射直接返回，保证确定性
        if ip_str in self.forward_map:
            return self.forward_map[ip_str]

        # 1. 提取真实 /24 子网前缀
        real_subnet = f"{parts[0]}.{parts[1]}.{parts[2]}"

        # 2. 查询或创建虚拟子网前缀
        virtual_subnet = self._get_or_create_virtual_subnet(real_subnet)

        # 3. 保留主机位（第4段完全不变）
        host = parts[3]

        # 4. 拼合脱敏 IP
        virtual_ip = f"{virtual_subnet}.{host}"

        # 5. 双向写入映射表
        self.forward_map[ip_str] = virtual_ip
        self.reverse_map[virtual_ip] = ip_str

        return virtual_ip

    # ------------------------------------------------------------------ #
    # 优先级1：公开脱敏方法（pandas + polars 双版本）
    # ------------------------------------------------------------------ #

    def mask(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        步骤 2.2：正向脱敏（pandas 版本）。
        批量处理 DataFrame 中的 srcip 和 dstip 列。

        用于 dual_track_loader.py 中对离线 LLM 轨道数据脱敏。

        Args:
            df: 包含 srcip、dstip 列的 pandas DataFrame

        Returns:
            IP 已脱敏的新 DataFrame（不修改原始数据）
        """
        df_masked = df.copy()

        if "srcip" in df_masked.columns:
            df_masked["srcip"] = df_masked["srcip"].apply(self._mask_single_ip)

        if "dstip" in df_masked.columns:
            df_masked["dstip"] = df_masked["dstip"].apply(self._mask_single_ip)

        return df_masked

    def mask_polars(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        正向脱敏（polars 版本）。
        批量处理 polars DataFrame 中的 src_ip 和 dst_ip 列。

        用于 run_nirs.py 中对 NIRS 实时评估流水线的数据脱敏。
        注意：polars 列名为 src_ip / dst_ip（下划线），
              pandas 列名为 srcip / dstip（无下划线）。

        Args:
            df: 包含 src_ip、dst_ip 列的 polars DataFrame

        Returns:
            IP 已脱敏的新 polars DataFrame（不修改原始数据）
        """
        result = df

        if "src_ip" in df.columns:
            masked_src = [self._mask_single_ip(ip) for ip in df["src_ip"].to_list()]
            result = result.with_columns(
                pl.Series(name="src_ip", values=masked_src)
            )

        if "dst_ip" in df.columns:
            masked_dst = [self._mask_single_ip(ip) for ip in df["dst_ip"].to_list()]
            result = result.with_columns(
                pl.Series(name="dst_ip", values=masked_dst)
            )

        return result

    # ------------------------------------------------------------------ #
    # 步骤 2.3：逆向还原
    # ------------------------------------------------------------------ #

    def unmask(self, rule_str: str) -> str:
        """
        步骤 2.3：逆向还原，将 iptables 规则中的虚拟 IP 替换回真实 IP。

        使用场景：
          大模型收到脱敏流量数据后生成：
            "-A FORWARD -s 10.0.1.1 -j DROP"
          调用 unmask 后还原为：
            "-A FORWARD -s 175.45.176.1 -j DROP"
          还原后的规则才能实际部署到防火墙。

        实现步骤：
        1. 用正则表达式提取规则字符串中所有 IPv4 地址
        2. 逐一在 reverse_map 中查找对应的真实 IP
        3. 字符串替换将虚拟 IP 改回真实 IP
        4. 未在 reverse_map 中的 IP 原样保留

        Args:
            rule_str: 大模型返回的 iptables 规则字符串（含虚拟 IP）

        Returns:
            还原后的规则字符串（含真实 IP）；未知虚拟 IP 保持原样
        """
        ip_pattern = r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b'
        found_ips = re.findall(ip_pattern, rule_str)

        restored_rule = rule_str
        for virtual_ip in found_ips:
            if virtual_ip in self.reverse_map:
                real_ip = self.reverse_map[virtual_ip]
                restored_rule = restored_rule.replace(virtual_ip, real_ip)

        return restored_rule

    # ------------------------------------------------------------------ #
    # 优先级4：持久化（save / load）
    # ------------------------------------------------------------------ #

    def save(self, path: str) -> None:
        """
        将当前映射表持久化保存到 JSON 文件。

        保存内容：
        - forward_map：真实 IP → 虚拟 IP
        - reverse_map：虚拟 IP → 真实 IP
        - subnet_prefix_map：真实子网前缀 → 虚拟子网前缀
        - subnet_counter：当前计数器值

        用途：防止实验中断后映射关系丢失。
        实验重启后调用 load() 恢复同一套映射，
        保证已生成的规则中的虚拟 IP 仍可被 unmask() 正确还原。

        Args:
            path: 保存路径，如 "results/masker.json"
        """
        state = {
            "forward_map": self.forward_map,
            "reverse_map": self.reverse_map,
            "subnet_prefix_map": self._subnet_prefix_map,
            "subnet_counter": self.subnet_counter,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        print(f"[IPMasker] 映射表已保存到 {path}（共 {len(self.forward_map)} 条IP映射）")

    def load(self, path: str) -> None:
        """
        从 JSON 文件恢复映射表状态。

        调用后，当前实例的所有映射关系与保存时完全一致，
        可继续调用 mask() / unmask() 而不产生新的映射冲突。

        Args:
            path: 保存路径，与 save() 中一致
        """
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)

        self.forward_map = state["forward_map"]
        self.reverse_map = state["reverse_map"]
        self._subnet_prefix_map = state["subnet_prefix_map"]
        self.subnet_counter = state["subnet_counter"]
        print(f"[IPMasker] 映射表已从 {path} 恢复（共 {len(self.forward_map)} 条IP映射）")

    @classmethod
    def from_file(cls, path: str) -> "IPMasker":
        """
        类方法：从文件直接创建并恢复状态的 IPMasker 实例。

        用法：
            masker = IPMasker.from_file("results/masker.json")

        Args:
            path: 保存路径

        Returns:
            已恢复状态的 IPMasker 实例
        """
        instance = cls()
        instance.load(path)
        return instance


# ------------------------------------------------------------------ #
# 独立运行：功能验证（含全部4项优先级的测试）
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    import tempfile
    import os

    masker = IPMasker()

    # ---- 测试 mask() pandas 正向脱敏 ----
    df_pd = pd.DataFrame({
        "srcip": ["175.45.176.1", "175.45.176.9", "59.166.0.5",   "149.171.126.6"],
        "dstip": ["149.171.126.1", "59.166.0.3",  "175.45.176.2", "59.166.0.9"],
        "proto": ["tcp", "udp", "tcp", "tcp"],
    })
    df_masked_pd = masker.mask(df_pd)

    print("=" * 60)
    print("【pandas 正向脱敏】")
    print(f"{'原始 srcip':<22} {'脱敏 srcip':<15} {'主机位保留'}")
    print("-" * 60)
    for orig, anon in zip(df_pd["srcip"], df_masked_pd["srcip"]):
        host_ok = orig.split(".")[-1] == anon.split(".")[-1]
        print(f"{orig:<22} {anon:<15} {'✅' if host_ok else '❌'}")

    # ---- 测试 mask_polars() polars 正向脱敏 ----
    df_pl = pl.DataFrame({
        "src_ip": ["175.45.176.3", "59.166.0.7",   "149.171.126.9"],
        "dst_ip": ["59.166.0.1",   "149.171.126.2", "175.45.176.4"],
        "protocol": ["tcp", "udp", "tcp"],
    })
    df_masked_pl = masker.mask_polars(df_pl)

    print("\n【polars 正向脱敏】")
    print(f"{'原始 src_ip':<22} {'脱敏 src_ip':<15} {'主机位保留'}")
    print("-" * 60)
    for orig, anon in zip(df_pl["src_ip"].to_list(), df_masked_pl["src_ip"].to_list()):
        host_ok = orig.split(".")[-1] == anon.split(".")[-1]
        print(f"{orig:<22} {anon:<15} {'✅' if host_ok else '❌'}")

    print(f"\n共分配 {masker.subnet_counter - 1} 个虚拟 /24 子网")
    print(f"forward_map 条目数：{len(masker.forward_map)}")
    print(f"reverse_map 条目数：{len(masker.reverse_map)}")

    # ---- 测试子网聚集关系 ----
    print("\n【子网聚集关系验证】")
    anon_1 = masker.forward_map.get("175.45.176.1", "")
    anon_9 = masker.forward_map.get("175.45.176.9", "")
    same = ".".join(anon_1.split(".")[:3]) == ".".join(anon_9.split(".")[:3])
    print(f"175.45.176.1 → {anon_1}")
    print(f"175.45.176.9 → {anon_9}")
    print(f"同一虚拟子网：{'✅ 通过' if same else '❌ 失败'}")

    # ---- 测试 unmask() 逆向还原 ----
    print("\n【逆向还原测试】")
    virtual_src = masker.forward_map.get("175.45.176.1", "10.0.1.1")
    fake_rule = f"-A FORWARD -s {virtual_src} -j DROP"
    restored = masker.unmask(fake_rule)
    print(f"大模型返回规则：{fake_rule}")
    print(f"还原后规则：    {restored}")
    print(f"还原结果：{'✅ 通过' if '175.45.176.1' in restored else '❌ 失败'}")

    # 未知虚拟 IP 原样保留
    unknown_rule = "-A FORWARD -s 10.99.99.1 -j DROP"
    unchanged = masker.unmask(unknown_rule)
    print(f"\n未知虚拟 IP 原样返回：{unchanged}")
    print(f"保持不变：{'✅ 通过' if unchanged == unknown_rule else '❌ 失败'}")

    # ---- 测试 save() / load() 持久化 ----
    print("\n【持久化测试】")
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = tmp.name

    masker.save(tmp_path)

    masker2 = IPMasker.from_file(tmp_path)
    os.unlink(tmp_path)

    # 验证恢复后 unmask 仍然正确
    restored2 = masker2.unmask(fake_rule)
    print(f"恢复后 unmask：{restored2}")
    print(f"持久化验证：{'✅ 通过' if restored2 == restored else '❌ 失败'}")

    # 验证恢复后继续 mask 新 IP 不冲突
    new_ip = "200.100.50.3"
    virtual_new = masker2._mask_single_ip(new_ip)
    print(f"\n恢复后继续脱敏新IP：{new_ip} → {virtual_new}")
    print(f"子网计数器继续递增：{masker2.subnet_counter - 1} 个子网")