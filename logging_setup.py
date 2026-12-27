"""Uygulama geneli yapılandırılmış loglama (stdout uyumlu: başlatıcı günlüğü ve testler için)."""

from __future__ import annotations

import logging
import sys
from typing import IO

_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DATE_FORMAT = "%H:%M:%S"


class _DynamicStdoutHandler(logging.StreamHandler):
    """Her zaman güncel sys.stdout'a yazar (pytest capsys ve dosya yönlendirmesiyle uyumlu)."""

    @property
    def stream(self) -> IO[str]:
        return sys.stdout

    @stream.setter
    def stream(self, _value: IO[str] | None) -> None:
        pass


def configure_logging(level: str | int = "INFO") -> logging.Logger:
    """Kök loglayıcıya stdout işleyicisi ekler (yoksa) ve log seviyesini ayarlar."""
    numeric = getattr(logging, str(level).upper(), logging.INFO) if isinstance(level, str) else level
    root = logging.getLogger()
    if not any(isinstance(h, _DynamicStdoutHandler) for h in root.handlers):
        handler = _DynamicStdoutHandler()
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT))
        root.addHandler(handler)
    root.setLevel(numeric)
    return root
