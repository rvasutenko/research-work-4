"""Датасетный слой: формат хранения, валидация, дедупликация, разбиение, отчёты."""

from nir.data.dedup import assign_dup_groups, compute_image_hashes, near_duplicate_clusters
from nir.data.schema import (
    IMAGES_COLUMNS,
    POSTS_COLUMNS,
    VALID_CONTEXTS,
    VALID_LABELS,
    read_images_manifest,
    read_posts_manifest,
    write_images_manifest,
    write_posts_manifest,
)
from nir.data.split import split_dataset
from nir.data.validate import (
    validate_cross_links,
    validate_image_files,
    validate_images_manifest,
    validate_posts_manifest,
)
from nir.data.version import manifest_sha256

__all__ = [
    "IMAGES_COLUMNS",
    "POSTS_COLUMNS",
    "VALID_CONTEXTS",
    "VALID_LABELS",
    "assign_dup_groups",
    "compute_image_hashes",
    "manifest_sha256",
    "near_duplicate_clusters",
    "read_images_manifest",
    "read_posts_manifest",
    "split_dataset",
    "validate_cross_links",
    "validate_image_files",
    "validate_images_manifest",
    "validate_posts_manifest",
    "write_images_manifest",
    "write_posts_manifest",
]
