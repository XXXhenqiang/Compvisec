"""
engine/base.py
L1 检测器统一抽象基类与全局注册表。
本项目唯一新增的 engine 层文件，扁平放置，不建子目录。
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Type

# 注意：从 engine 导入 PIIEntity 时，若出现循环导入，
# 可改为 from __future__ import annotations + 字符串注解
from engine import PIIEntity


class BaseDetector(ABC):
    """
    ROSIE Pipeline L1 检测器抽象基类。
    所有显式 PII 检测器（ONNX、SpaCy、规则）必须实现此接口。
    """

    @abstractmethod
    def detect(self, text: str) -> List[PIIEntity]:
        """对输入文本执行 PII 检测，返回标准实体列表。"""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """检测器唯一标识名，用于日志与注册表。"""
        ...

    @property
    @abstractmethod
    def latency_profile(self) -> Dict[str, Any]:
        """
        性能画像，至少包含：
        - avg_ms: 平均耗时
        - p95_ms: P95 延迟
        - backend: 后端类型
        """
        ...

    def warmup(self) -> None:
        """冷启动预热，默认空操作。ONNX/Transformer 类建议覆盖。"""
        pass

    def health_check(self) -> bool:
        """健康检查。默认返回 True，建议子类覆盖。"""
        return True


# ─────────────────────────────────────────────
# 全局注册表（模块级私有，通过下方函数访问）
# ─────────────────────────────────────────────
_REGISTRY: Dict[str, Type[BaseDetector]] = {}


def register_detector(name: str, detector_cls: Type[BaseDetector]) -> None:
    """
    注册检测器类。模块导入时自动调用，无需手动执行。
    """
    if not issubclass(detector_cls, BaseDetector):
        raise ValueError(
            f"Detector [{name}] must inherit from BaseDetector, "
            f"got {detector_cls.__name__}"
        )
    if name in _REGISTRY:
        raise ValueError(
            f"Name [{name}] already registered by {_REGISTRY[name].__name__}"
        )
    _REGISTRY[name] = detector_cls


def get_detector(name: str, **init_kwargs) -> BaseDetector:
    """
    工厂函数：按名称实例化检测器。
    """
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise KeyError(
            f"Detector [{name}] not found. Available: [{available}]"
        )
    return _REGISTRY[name](**init_kwargs)


def list_detectors() -> Dict[str, Type[BaseDetector]]:
    """返回已注册检测器的只读视图。"""
    return dict(_REGISTRY)