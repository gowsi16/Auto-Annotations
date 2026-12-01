"""Domain-specific exception hierarchy for AUTO-ANNOTATIONS."""


class AutoAnnotationsError(Exception):
    """Base exception for all application errors."""


class ConfigurationError(AutoAnnotationsError):
    """Raised when configuration loading, saving, or validation fails."""


class DatabaseError(AutoAnnotationsError):
    """Raised when a SQLite database operation fails."""


class MigrationError(DatabaseError):
    """Raised when applying a schema migration fails."""


class ProjectError(AutoAnnotationsError):
    """Raised for invalid project operations or missing project entities."""


class DatasetError(AutoAnnotationsError):
    """Raised for dataset import, validation, or storage errors."""


class ModelError(AutoAnnotationsError):
    """Raised for model registration, loading, or adapter errors."""


class ModelCompatibilityError(ModelError):
    """Raised when a model does not support the requested annotation task."""


class InferenceError(ModelError):
    """Raised when model inference fails."""


class ValidationError(AutoAnnotationsError):
    """Raised when annotation, geometry, or configuration validation fails."""


class FormatError(AutoAnnotationsError):
    """Raised when parsing or serializing an annotation dataset format fails."""


class ExportError(AutoAnnotationsError):
    """Raised when dataset export fails."""


class JobCancelledError(AutoAnnotationsError):
    """Raised cooperatively when a background worker job is cancelled."""
