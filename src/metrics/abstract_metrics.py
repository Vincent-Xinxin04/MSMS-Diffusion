"""评估指标抽象基类。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class AbstractMetric(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        raise NotImplementedError
