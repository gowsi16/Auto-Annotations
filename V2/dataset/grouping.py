"""Image grouping and near-duplicate clustering to prevent train/val split leakage."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from typing import Iterable

from core.types import ImageRecord

_AUG_SUFFIX_RE = re.compile(r"(?:_aug_.+|[-_](?:copy|flip|rot(?:ated)?|resize|crop)(?:[-_]?\d+)?)$")


def related_stem(file_name: str) -> str:
    """Normalize augmented/copied filename stems to their base visual identifier."""
    stem = Path(file_name).stem.casefold()
    return _AUG_SUFFIX_RE.sub("", stem)


def find_near_duplicate_pairs(
    items: Iterable[tuple[str, str]],
    max_hamming: int = 4,
) -> list[tuple[str, str]]:
    """Return pairs of image IDs whose 64-bit dHash values are within `max_hamming` bits."""
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    by_hash: dict[int, list[str]] = defaultdict(list)
    for img_id, dhash_hex in items:
        if not dhash_hex:
            continue
        try:
            fp = int(dhash_hex, 16)
        except ValueError:
            continue
        by_hash[fp].append(img_id)

    pairs: list[tuple[str, str]] = []
    for fp, ids in by_hash.items():
        for other_id in ids[1:]:
            pairs.append((ids[0], other_id))
        candidates: set[int] = set()
        for start, width in ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12)):
            band = (fp >> start) & ((1 << width) - 1)
            bucket = buckets[(start, band)]
            candidates.update(bucket)
            bucket.append(fp)
        for other_fp in candidates:
            if (fp ^ other_fp).bit_count() <= max_hamming:
                pairs.append((ids[0], by_hash[other_fp][0]))
    return pairs


def connected_components(keys: Iterable[str], pairs: Iterable[tuple[str, str]]) -> list[list[str]]:
    """Group keys into connected components via union-find with path compression."""
    parents = {k: k for k in keys}

    def find(k: str) -> str:
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    for left, right in pairs:
        if left in parents and right in parents:
            parents[find(left)] = find(right)

    groups: dict[str, list[str]] = defaultdict(list)
    for key in parents:
        groups[find(key)].append(key)
    return list(groups.values())


def compute_image_groups(images: list[ImageRecord], max_hamming: int = 4) -> list[list[str]]:
    """Cluster exact duplicates, near-duplicates, augmentation stems, and lineage siblings."""
    aliases: dict[tuple[str, str], list[str]] = defaultdict(list)
    for im in images:
        if im.sha256:
            aliases[("sha256", im.sha256)].append(im.id)
        if im.group_id:
            aliases[("group", im.group_id)].append(im.id)
        source_gid = im.provenance.get("source_group_id") or im.provenance.get("original_image_id")
        if source_gid:
            aliases[("lineage", str(source_gid))].append(im.id)
        aliases[("stem", related_stem(im.file_name))].append(im.id)

    pairs: list[tuple[str, str]] = [
        (members[0], member)
        for members in aliases.values()
        for member in members[1:]
    ]
    pairs.extend(find_near_duplicate_pairs(((im.id, im.dhash) for im in images if im.dhash), max_hamming=max_hamming))
    return connected_components((im.id for im in images), pairs)
