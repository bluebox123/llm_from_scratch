"""
Shared prompt formatting for instruction tuning and inference.

The base checkpoint was trained as plain next-token prediction, so this module
defines a stable textual chat format we can learn during supervised
fine-tuning without changing the tokenizer or model architecture.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise assistant. Follow the user's instructions. "
    "If you are unsure, say you do not know instead of making up facts. "
    "Do not invent sources, quotes, statistics, people, or events."
)

ROLE_HEADERS = {
    "system": "### System:\n",
    "user": "### User:\n",
    "assistant": "### Assistant:\n",
}


def clean_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    return str(text).replace("\r\n", "\n").strip()


def ensure_system_prompt(messages: List[Dict[str, str]], default_system: str) -> List[Dict[str, str]]:
    if messages and messages[0]["role"] == "system":
        return messages
    return [{"role": "system", "content": clean_text(default_system)}] + messages


def normalize_record(record: Dict, default_system: str = DEFAULT_SYSTEM_PROMPT) -> List[Dict[str, str]]:
    if "messages" in record:
        messages = []
        for message in record["messages"]:
            role = str(message.get("role", "")).strip().lower()
            if role not in ROLE_HEADERS:
                continue
            content = clean_text(message.get("content", ""))
            if content:
                messages.append({"role": role, "content": content})
        if not messages:
            raise ValueError("record.messages did not contain usable turns")
        return ensure_system_prompt(messages, default_system)

    instruction = clean_text(record.get("instruction") or record.get("prompt") or record.get("question"))
    extra_input = clean_text(record.get("input") or record.get("context"))
    output = clean_text(record.get("output") or record.get("response") or record.get("answer"))
    system = clean_text(record.get("system")) or default_system

    if not instruction:
        raise ValueError("record is missing instruction/prompt/question text")
    if not output:
        raise ValueError("record is missing output/response/answer text")

    user_content = instruction if not extra_input else f"{instruction}\n\nContext:\n{extra_input}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": output},
    ]


def render_messages(messages: Iterable[Dict[str, str]], add_assistant_prefix: bool = False) -> str:
    parts: List[str] = []
    for message in messages:
        role = message["role"]
        header = ROLE_HEADERS[role]
        content = clean_text(message["content"])
        if not content:
            continue
        parts.append(f"{header}{content}\n")
    if add_assistant_prefix:
        parts.append(ROLE_HEADERS["assistant"])
    return "\n".join(parts).strip() + ("\n" if parts else "")


def build_inference_prompt(user_prompt: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    messages = [
        {"role": "system", "content": clean_text(system_prompt) or DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": clean_text(user_prompt)},
    ]
    return render_messages(messages, add_assistant_prefix=True)


def extract_assistant_reply(text: str) -> str:
    marker = ROLE_HEADERS["assistant"]
    if marker in text:
        text = text.split(marker, 1)[1]
    for stop_marker in ("\n### User:", "\n### System:", "\n### Assistant:"):
        if stop_marker in text:
            text = text.split(stop_marker, 1)[0]
    return text.strip()
