"""Helpers for running OpenAI Agents SDK with OpenAI or Gemini-compatible endpoints."""

from __future__ import annotations

import functools
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

import dotenv
from agents import (
    OpenAIChatCompletionsModel,
    RunConfig,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from agents.models.chatcmpl_converter import Converter
from agents.models.chatcmpl_stream_handler import ChatCmplStreamHandler
from openai import AsyncOpenAI

_MAX_CACHED_SIGNATURES = 1024
_THOUGHT_SIGNATURES: OrderedDict[str, Any] = OrderedDict()
_PATCHED = False


def load_project_env() -> None:
    """Load .env from repository root/CWD and strip empty OPENAI_* placeholders."""
    dotenv.load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
    dotenv.load_dotenv(override=False)
    for key in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_DEFAULT_MODEL",
        "EXA_API_KEY",
    ):
        if os.environ.get(key) == "":
            os.environ.pop(key, None)


def _extract_extra_content(obj: Any) -> Any:
    if obj is None:
        return None
    extra = getattr(obj, "extra_content", None)
    if extra is not None:
        return extra
    model_extra = getattr(obj, "model_extra", None)
    if isinstance(model_extra, dict):
        return model_extra.get("extra_content")
    return None


def _store_thought_signature(call_id: str | None, extra_content: Any) -> None:
    if not call_id or not extra_content:
        return
    _THOUGHT_SIGNATURES[call_id] = extra_content
    _THOUGHT_SIGNATURES.move_to_end(call_id)
    while len(_THOUGHT_SIGNATURES) > _MAX_CACHED_SIGNATURES:
        _THOUGHT_SIGNATURES.popitem(last=False)


def _attach_extra_to_item(item: Any, extra_content: Any) -> None:
    if item is None or not extra_content:
        return
    if isinstance(item, dict):
        item["extra_content"] = extra_content
    else:
        setattr(item, "extra_content", extra_content)


def enable_gemini_thought_signatures() -> None:
    """Preserve Gemini `extra_content` (thought_signature) across multi-turn tool calls."""
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    orig_handle_stream = ChatCmplStreamHandler.handle_stream.__func__

    @classmethod  # type: ignore[misc]
    @functools.wraps(orig_handle_stream)
    async def patched_handle_stream(cls: Any, response: Any, stream: Any) -> Any:
        raw_to_effective_idx: dict[int, int] = {}
        id_to_effective_idx: dict[str, int] = {}
        effective_to_call_id: dict[int, str] = {}
        effective_to_extra: dict[int, Any] = {}
        effective_has_name: dict[int, bool] = {}
        effective_has_args: dict[int, bool] = {}
        next_effective_idx = 0

        async def wrapped_stream() -> Any:
            nonlocal next_effective_idx
            async for chunk in stream:
                choices = getattr(chunk, "choices", None)
                if choices:
                    delta = getattr(choices[0], "delta", None)
                    tool_calls = getattr(delta, "tool_calls", None) if delta else None
                    if tool_calls:
                        for tc_delta in tool_calls:
                            raw_idx = tc_delta.index if tc_delta.index is not None else 0
                            tc_id = getattr(tc_delta, "id", None)
                            tc_fn = getattr(tc_delta, "function", None)
                            tc_name = getattr(tc_fn, "name", None) if tc_fn else None
                            tc_args = getattr(tc_fn, "arguments", None) if tc_fn else None

                            if tc_id:
                                if tc_id in id_to_effective_idx:
                                    eff_idx = id_to_effective_idx[tc_id]
                                else:
                                    eff_idx = next_effective_idx
                                    next_effective_idx += 1
                                    id_to_effective_idx[tc_id] = eff_idx
                                raw_to_effective_idx[raw_idx] = eff_idx
                            elif (
                                raw_idx in raw_to_effective_idx
                                and tc_name
                                and effective_has_name.get(raw_to_effective_idx[raw_idx])
                                and effective_has_args.get(raw_to_effective_idx[raw_idx])
                            ):
                                # New parallel tool call reusing raw_idx without a distinct id
                                eff_idx = next_effective_idx
                                next_effective_idx += 1
                                raw_to_effective_idx[raw_idx] = eff_idx
                            elif raw_idx in raw_to_effective_idx:
                                eff_idx = raw_to_effective_idx[raw_idx]
                            else:
                                eff_idx = next_effective_idx
                                next_effective_idx += 1
                                raw_to_effective_idx[raw_idx] = eff_idx

                            tc_delta.index = eff_idx
                            if tc_id:
                                effective_to_call_id[eff_idx] = tc_id
                            if tc_name:
                                effective_has_name[eff_idx] = True
                            if tc_args:
                                effective_has_args[eff_idx] = True

                            extra = _extract_extra_content(tc_delta)
                            if extra is not None:
                                effective_to_extra[eff_idx] = extra

                            if (
                                eff_idx in effective_to_call_id
                                and eff_idx in effective_to_extra
                            ):
                                _store_thought_signature(
                                    effective_to_call_id[eff_idx],
                                    effective_to_extra[eff_idx],
                                )
                yield chunk

        async for event in orig_handle_stream(cls, response, wrapped_stream()):
            item = getattr(event, "item", None)
            if item is not None and getattr(item, "type", None) == "function_call":
                call_id = getattr(item, "call_id", None)
                if call_id in _THOUGHT_SIGNATURES:
                    _attach_extra_to_item(item, _THOUGHT_SIGNATURES[call_id])

            resp_obj = getattr(event, "response", None)
            if resp_obj is not None and getattr(resp_obj, "output", None):
                for out_item in resp_obj.output:
                    if getattr(out_item, "type", None) == "function_call":
                        call_id = getattr(out_item, "call_id", None)
                        if call_id in _THOUGHT_SIGNATURES:
                            _attach_extra_to_item(
                                out_item, _THOUGHT_SIGNATURES[call_id]
                            )
            yield event

    ChatCmplStreamHandler.handle_stream = patched_handle_stream  # type: ignore[assignment]

    orig_msg_to_items = Converter.message_to_output_items.__func__

    @classmethod  # type: ignore[misc]
    @functools.wraps(orig_msg_to_items)
    def patched_msg_to_items(cls: Any, message: Any) -> Any:
        items = orig_msg_to_items(cls, message)
        tool_calls = getattr(message, "tool_calls", None) or []
        tc_extras: dict[str, Any] = {}
        for tc in tool_calls:
            tc_id = getattr(tc, "id", None)
            extra = _extract_extra_content(tc)
            if tc_id and extra is not None:
                tc_extras[tc_id] = extra
                _store_thought_signature(tc_id, extra)

        for item in items:
            if getattr(item, "type", None) == "function_call":
                call_id = getattr(item, "call_id", None)
                if call_id in tc_extras:
                    _attach_extra_to_item(item, tc_extras[call_id])
        return items

    Converter.message_to_output_items = patched_msg_to_items  # type: ignore[assignment]

    orig_items_to_messages = Converter.items_to_messages.__func__

    @classmethod  # type: ignore[misc]
    @functools.wraps(orig_items_to_messages)
    def patched_items_to_messages(cls: Any, items: Any) -> Any:
        item_extras: dict[str, Any] = {}
        if not isinstance(items, str):
            for item in items:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "function_call"
                    and item.get("call_id")
                    and item.get("extra_content") is not None
                ):
                    item_extras[item["call_id"]] = item["extra_content"]

        messages = orig_items_to_messages(cls, items)
        for msg in messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    tc_id = tc.get("id")
                    extra = item_extras.get(tc_id) or _THOUGHT_SIGNATURES.get(tc_id)
                    if extra is not None:
                        tc["extra_content"] = extra
        return messages

    Converter.items_to_messages = patched_items_to_messages  # type: ignore[assignment]


def build_run_config() -> RunConfig | None:
    """Build RunConfig for custom OpenAI-compatible endpoints (e.g. Gemini) or OpenAI."""
    enable_gemini_thought_signatures()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    default_model = os.getenv("OPENAI_DEFAULT_MODEL", "").strip()

    if not base_url and api_key.startswith("AIza"):
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    elif "generativelanguage.googleapis.com" in base_url:
        trimmed = base_url.rstrip("/")
        if trimmed.endswith("/v1beta") or trimmed.endswith("/v1"):
            base_url = f"{trimmed}/openai/"
        else:
            base_url = f"{trimmed}/"

    if base_url and api_key:
        model_name = default_model or "gemini-2.5-flash"
        os.environ["OPENAI_BASE_URL"] = base_url
        os.environ["OPENAI_DEFAULT_MODEL"] = model_name
        set_tracing_disabled(True)
        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        set_default_openai_client(client)
        set_default_openai_api("chat_completions")
        return RunConfig(
            model=OpenAIChatCompletionsModel(
                model=model_name,
                openai_client=client,
            )
        )

    if default_model:
        return RunConfig(model=default_model)

    return None


def format_agent_error(exc: Exception) -> str:
    """Format API/runtime errors with endpoint and model context (no secrets)."""
    resp = getattr(exc, "response", None)
    if resp is not None:
        url = str(getattr(resp, "url", ""))
        status = getattr(resp, "status_code", "")
        model = os.getenv("OPENAI_DEFAULT_MODEL", "default")
        body_text = ""
        try:
            body_text = resp.text.strip()
        except Exception:
            pass
        detail = f" — {body_text}" if body_text else ""
        return (
            f"An error occurred while processing your request: {exc} "
            f"(HTTP {status} at `{url}`, model `{model}`{detail})"
        )
    return f"An error occurred while processing your request: {exc}"
