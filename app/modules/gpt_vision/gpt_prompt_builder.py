"""Prompt builder for GPT Vision structured object detection via OpenAI Responses API."""

from __future__ import annotations


def build_detection_instructions(
    class_names: list[str],
    custom_instructions: str = "",
) -> str:
    """Build system-level instructions constraining GPT Vision to strict project detection rules."""
    cleaned_classes = [c.strip() for c in class_names if c and c.strip()]
    classes_block = ", ".join(f'"{c}"' for c in cleaned_classes) if cleaned_classes else "(NONE PROVIDED)"

    lines = [
        "You are an industrial computer-vision annotation assistant performing object detection.",
        "Return ONLY objects belonging strictly to these allowed project classes:",
        f"  [{classes_block}]",
        "",
        "Strict rules:",
        "1. NEVER invent objects, hallucinate unseen items, or output any class outside the allowed list.",
        "2. If no allowed objects are clearly present, return an empty objects list.",
        "3. Use exact spelling from the allowed class list for `class_name`.",
        "4. Use normalized image coordinates in [0.0, 1.0]:",
        "   - (x_min, y_min) is top-left, (x_max, y_max) is bottom-right.",
        "   - Require x_max > x_min and y_max > y_min, tightened around visible object bounds.",
        "5. Provide `model_estimated_confidence` in [0.0, 1.0] and `uncertainty_level` ('low', 'medium', 'high').",
        "   Remember this score is heuristic/model-estimated, not calibrated statistical confidence.",
        "6. If an object is heavily occluded, blurry, or ambiguous, mark uncertainty_level='high' "
        "or omit it if presence is uncertain.",
        "7. Provide a concise optional `description` for each detected instance.",
    ]
    extra = (custom_instructions or "").strip()
    if extra:
        lines.extend(["", "Project-specific user instructions:", extra])
    return "\n".join(lines)


def build_detection_user_prompt(
    class_names: list[str],
    image_width: int,
    image_height: int,
    custom_instructions: str = "",
) -> str:
    """Build per-image user prompt stating dimensions and allowed classes."""
    cleaned_classes = [c.strip() for c in class_names if c and c.strip()]
    class_text = ", ".join(cleaned_classes) if cleaned_classes else "(none)"
    parts = [
        f"Analyze this {image_width}x{image_height} pixel image and detect instances of: {class_text}.",
        "Return tight normalized bounding boxes [x_min, y_min, x_max, y_max] in [0.0, 1.0].",
    ]
    extra = (custom_instructions or "").strip()
    if extra:
        parts.append(f"Additional guidance: {extra}")
    return " ".join(parts)
