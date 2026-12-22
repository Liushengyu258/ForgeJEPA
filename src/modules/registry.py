"""Pluggable Module Registry for Codex Automated Exploration (Phases 2-5)."""

from __future__ import annotations

from typing import Any, Callable


class Registry:
    def __init__(self, category: str) -> None:
        self.category = category
        self._items: dict[str, Callable[..., Any]] = {}

    def register(self, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(cls_or_fn: Callable[..., Any]) -> Callable[..., Any]:
            if name in self._items:
                raise KeyError(f"Duplicate registration '{name}' in {self.category} registry.")
            self._items[name] = cls_or_fn
            return cls_or_fn

        return decorator

    def build(self, name: str, **kwargs: Any) -> Any:
        if name not in self._items:
            avail = sorted(self._items.keys())
            raise KeyError(f"Unknown {self.category} '{name}'. Available: {avail}")
        return self._items[name](**kwargs)

    def available(self) -> list[str]:
        return sorted(self._items.keys())


ENCODERS = Registry("encoder")
PREDICTORS = Registry("predictor")
REGULARIZERS = Registry("regularizer")
MEMORIES = Registry("memory")
STOCHASTIC_MODULES = Registry("stochastic")
AUXILIARIES = Registry("auxiliary")
