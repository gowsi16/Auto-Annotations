"""Group related source images before assigning independent splits."""

from collections import defaultdict
from pathlib import Path
import re


def related_stem(name: str) -> str:
    stem = Path(name).stem.casefold()
    return re.sub(r"(?:_aug_.+|[-_](?:copy|flip|rotated|resize)(?:[-_]?\d+)?)$", "", stem)


def near_pairs(items):
    """Yield every pair within four bits of a 64-bit perceptual hash."""
    buckets = defaultdict(list)
    equal = defaultdict(list)
    for key, fingerprint in items:
        equal[int(fingerprint, 16)].append(key)
    for fingerprint, keys in equal.items():
        yield from zip(keys, keys[1:])
        candidates = set()
        for start, width in ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12)):
            bucket = buckets[start, (fingerprint >> start) & ((1 << width) - 1)]
            candidates.update(bucket)
            bucket.append(fingerprint)
        for other in candidates:
            if (fingerprint ^ other).bit_count() <= 4:
                yield keys[0], equal[other][0]


def components(keys, pairs):
    parents = {key: key for key in keys}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for left, right in pairs:
        parents[root(left)] = root(right)
    groups = defaultdict(list)
    for key in parents:
        groups[root(key)].append(key)
    return list(groups.values())


def image_groups(images):
    aliases = defaultdict(list)
    for image in images:
        if image.sha256:
            aliases["sha", image.sha256].append(image.id)
        source = image.metadata.get("group_id") or image.metadata.get("original_image_id")
        aliases["lineage", str(source or image.id)].append(image.id)
        aliases["name", related_stem(image.file_name)].append(image.id)
    pairs = [
        (members[0], other)
        for members in aliases.values()
        for other in members[1:]
    ]
    pairs.extend(near_pairs((im.id, im.dhash) for im in images if im.dhash))
    return components((im.id for im in images), pairs)
