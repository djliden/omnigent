"""Pure content preparation shared by the executor adapter and native reconciliation."""

from typing import Any

_MULTIMODAL_BLOCK_TYPES: frozenset[str] = frozenset({"input_image", "input_file", "input_audio"})


def normalize_message_content(
    content: Any,
    *,
    preserve_content_blocks: bool = False,
) -> str | list[dict[str, Any]]:
    """Keep blocks for opted-in executors and attachments; otherwise join plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    if preserve_content_blocks:
        return content

    has_multimodal = any(
        isinstance(block, dict) and block.get("type") in _MULTIMODAL_BLOCK_TYPES
        for block in content
    )
    if has_multimodal:
        return content
    return join_text_blocks(content)


def join_text_blocks(blocks: list[Any]) -> str:
    """Join the ``text`` of dict content blocks with newlines, skipping non-text blocks."""
    parts: list[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        text_value = block.get("text")
        if isinstance(text_value, str):
            parts.append(text_value)
    return "\n".join(parts)
