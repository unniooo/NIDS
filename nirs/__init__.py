"""
NIRS 包初始化
"""

from .nirs.base import BaseNIRS, WindowNIRS
from .nirs.heuristic import HeuristicNIRS
from .nirs.llm import SiliconFlowNIRS

__all__ = [
    "BaseNIRS",
    "WindowNIRS",
    "HeuristicNIRS",
    "SiliconFlowNIRS",
]