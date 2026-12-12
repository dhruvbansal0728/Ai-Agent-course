import os
import traceback
from pathlib import Path

import dotenv

dotenv.load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)
dotenv.load_dotenv(override=True)

import chainlit as cl
from agents import (
    OpenAIChatCompletionsModel,
    RunConfig,
    Runner,
    SQLiteSession,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from nutrition_agent import nutrition_agent
from openai import AsyncOpenAI
from openai.types.responses import ResponseTextDeltaEvent


def get_run_config() -> RunConfig | None:
    """Build RunConfig using custom OpenAI-compatible settings (e.g. Gemini) when configured."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    default_model = os.getenv("OPENAI_DEFAULT_MODEL", "").strip()

    if not base_url and api_key.startswith("AIza"):
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    elif "generativelanguage.googleapis.com" in base_url:
        trimmed = base_url.rstrip("/")
        if trimmed.endswith("/v1beta") or trimmed.endswith("/v1"):
            base_url = f"{trimmed}/openai/"
        elif not trimmed.endswith("/openai"):
            base_url = f"{trimmed}/"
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


@cl.on_chat_start
async def on_chat_start():
    session_id = cl.user_session.get("id") or "conversation_history"
    session = SQLiteSession(session_id)
    cl.user_session.set("agent_session", session)


@cl.on_message
async def on_message(message: cl.Message):
    if not os.getenv("OPENAI_API_KEY", "").strip():
        await cl.Message(
            content=(
                "Missing `OPENAI_API_KEY` in `.env`. "
                "Please add your API key to `.env` and restart Chainlit."
            )
        ).send()
        return

    session = cl.user_session.get("agent_session")
    msg = cl.Message(content="")
    streamed = False

    try:
        result = Runner.run_streamed(
            nutrition_agent,
            message.content,
            session=session,
            run_config=get_run_config(),
        )

        async for event in result.stream_events():
            # Stream final message text to screen
            if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent
            ):
                await msg.stream_token(token=event.data.delta)
                streamed = True

            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and hasattr(event.data.item, "type")
                and event.data.item.type == "function_call"
                and len(event.data.item.arguments) > 0
            ):
                async with cl.Step(
                    name=f"{event.data.item.name}", type="tool"
                ) as step:
                    step.input = event.data.item.arguments

        if streamed:
            await msg.update()
        elif result.final_output:
            await cl.Message(content=str(result.final_output)).send()
    except Exception as exc:
        traceback.print_exc()
        await cl.Message(content=format_agent_error(exc)).send()


if (
    os.getenv("CHAINLIT_AUTH_SECRET", "").strip()
    and os.getenv("CHAINLIT_USERNAME", "").strip()
    and os.getenv("CHAINLIT_PASSWORD", "").strip()
):

    @cl.password_auth_callback
    def auth_callback(username: str, password: str):
        if (username, password) == (
            os.getenv("CHAINLIT_USERNAME"),
            os.getenv("CHAINLIT_PASSWORD"),
        ):
            return cl.User(
                identifier="Student",
                metadata={"role": "student", "provider": "credentials"},
            )
        return None