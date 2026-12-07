"""Exceptions raised by Medina. All of them derive from :class:`MedinaError`."""

from __future__ import annotations


class MedinaError(Exception):
    """Base class for every error Medina raises on purpose."""


class CollectionNotFoundError(MedinaError, KeyError):
    """No collection has the requested name."""

    def __str__(self) -> str:  # KeyError would otherwise quote the message
        return str(self.args[0]) if self.args else "collection not found"


class CollectionExistsError(MedinaError):
    """A collection with this name already exists."""


class DocumentNotFoundError(MedinaError, KeyError):
    """No live document has the requested id."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else "document not found"


class InvalidFilterError(MedinaError, ValueError):
    """A metadata filter is malformed or uses an unknown operator."""


class InvalidDocumentError(MedinaError, ValueError):
    """A document is missing its text or carries metadata that cannot be stored."""


class DimensionMismatchError(MedinaError, ValueError):
    """A vector does not have the dimension the collection was created with."""


class NoVectorsError(MedinaError, ValueError):
    """Vector search was requested but the collection holds no vectors or has no embedder."""


class CorruptLogError(MedinaError):
    """A write-ahead log contains a damaged record that is not the last one."""


class DatabaseLockedError(MedinaError):
    """Another process has the database directory open."""
