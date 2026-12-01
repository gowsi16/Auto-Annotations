"""Universal AI model adapter package."""

from app.modules.model_adapters.base import (
    AdapterType,
    BaseModelAdapter,
    ModelCapabilities,
    RawPrediction,
)
from app.modules.model_adapters.factory import ModelAdapterFactory, inspect_weights_file

__all__ = [
    "AdapterType",
    "BaseModelAdapter",
    "ModelAdapterFactory",
    "ModelCapabilities",
    "RawPrediction",
    "inspect_weights_file",
]
