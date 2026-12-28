"""Load the default FastAPI service only on demand.

Importing an inference worker must not initialize the user's application DB,
model or other connectors as a side effect of loading the scheduler module.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.api.server import WakeSleepService, app, create_app

__all__ = ["WakeSleepService", "app", "create_app"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    return getattr(import_module("src.api.server"), name)
