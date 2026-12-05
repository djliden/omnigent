"""Pure text preparation shared by Antigravity paste and receipt matching."""

from collections.abc import Sequence
from typing import Any


def assemble_input_text(
    content: str | list[dict[str, Any]], attachment_lines: Sequence[str] = ()
) -> str:
    """Render input after the adapter, keeping its plain-text string intact until trim."""
    if isinstance(content, str):
        return content.strip()
    text_parts = [
        text
        for block in content
        if isinstance(block, dict)
        and block.get("type") in ("input_text", "text")
        and isinstance(text := block.get("text"), str)
        and text
    ]
    return "\n".join([*attachment_lines, *text_parts]).strip()


def normalize_paste_text(text: str) -> str:
    """Keep newlines and tabs; drop control bytes such as the bracketed-paste ESC."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(char for char in normalized if ord(char) >= 0x20 or char in "\n\t")
