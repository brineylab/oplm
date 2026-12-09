"""Fold data layer: reference chemistry tables, featurization, shards, and sidecar views."""

from oplm.fold.data.views import (
    VIEW_SCHEMA,
    compute_shards_fingerprint,
    is_view_parquet,
    materialize_view_flat,
    resolve_view_shards,
    write_view,
)

__all__ = [
    "VIEW_SCHEMA",
    "compute_shards_fingerprint",
    "is_view_parquet",
    "materialize_view_flat",
    "resolve_view_shards",
    "write_view",
]
