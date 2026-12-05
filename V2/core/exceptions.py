"""Typed exceptions for Auto-Annotations V2."""

from __future__ import annotations


class V2Error(Exception):
    """Base exception for Auto-Annotations V2."""


class ConfigurationError(V2Error):
    """Invalid or corrupt V2 configuration."""


class DatasetError(V2Error):
    """Dataset import, probing, or storage failure."""


class ModelError(V2Error):
    """Missing, incompatible, or unloadable YOLO/SAM checkpoint."""


class InferenceError(V2Error):
    """YOLO or SAM inference failure."""


class ValidationError(V2Error):
    """Dataset, geometry, pipeline, or export validation failure."""


class ExportError(V2Error):
    """Dataset export failure."""


class JobCancelledError(V2Error):
    """Cooperative background worker cancellation."""
