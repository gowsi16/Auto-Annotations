"""Rank target images for human review using stored prediction evidence."""

from math import log2

from app.utils.geometry import compute_iou


STRATEGIES = ("confidence", "entropy", "disagreement", "mask quality", "class imbalance", "diversity")


def rank_images(images, annotations, strategy, limit, trusted_counts):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown sampling strategy: {strategy}")
    candidates = []
    for image in images:
        if image.is_corrupt or image.is_reference or image.annotation_status in {"approved", "rejected"}:
            continue
        predictions = [ann for ann in annotations(image.id) if ann.review_status in
                       {"ai_generated", "pending_review"}]
        probabilities = [max(0, min(1, ann.confidence)) for ann in predictions if ann.confidence is not None]
        scores = {
            "confidence": 1 - min(probabilities, default=0),
            "entropy": max((-p * log2(p) - (1 - p) * log2(1 - p)
                            for p in probabilities if 0 < p < 1), default=0),
            "mask quality": max((1 - float(ann.metadata.get("sam_score", bool(ann.polygon)))
                                 for ann in predictions), default=1),
            "class imbalance": max((1 / (1 + trusted_counts[ann.class_name])
                                    for ann in predictions), default=0),
            "disagreement": max((compute_iou(a.bbox, b.bbox) for index, a in enumerate(predictions)
                                 for b in predictions[index + 1:]
                                 if a.bbox and b.bbox and a.class_name != b.class_name), default=0),
        }
        candidates.append((image, scores))
    if strategy == "diversity":
        selected = []
        fingerprints = []
        while candidates and len(selected) < limit:
            def diversity(item):
                image, scores = item
                if not image.dhash or not fingerprints:
                    return scores["confidence"]
                key = int(image.dhash, 16)
                return min((key ^ other).bit_count() / 64 for other in fingerprints)

            best = max(candidates, key=diversity)
            candidates.remove(best)
            selected.append((best[0], diversity(best)))
            if best[0].dhash:
                fingerprints.append(int(best[0].dhash, 16))
    else:
        selected = sorted(((image, scores[strategy]) for image, scores in candidates),
                          key=lambda item: (-item[1], item[0].relative_path))[:limit]
    return [{"image_id": image.id, "file_name": image.file_name, "score": score,
             "strategy": strategy} for image, score in selected]
