import asyncio
import os
from pathlib import Path

import dotenv

dotenv.load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)
dotenv.load_dotenv(override=True)

import chainlit as cl
from agents import (
    InputGuardrailTripwireTriggered,
    OpenAIChatCompletionsModel,
    RunConfig,
    Runner,
    SQLiteSession,
    set_tracing_disabled,
)
from nutrition_agent import exa_search_mcp, nutrition_agent
from openai import AsyncOpenAI
from openai.types.responses import ResponseTextDeltaEvent

_mcp_lock = asyncio.Lock()
_mcp_connected = False


def get_run_config() -> RunConfig | None:
    """Build RunConfig using custom OpenAI-compatible settings (e.g. Gemini) when configured."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    default_model = os.getenv("OPENAI_DEFAULT_MODEL", "").strip()

    if base_url and api_key:
        set_tracing_disabled(True)
        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        model = OpenAIChatCompletionsModel(
            model=default_model or "gemini-2.5-flash",
            openai_client=client,
        )
        return RunConfig(model=model)

    if default_model:
        return RunConfig(model=default_model)

    return None


@cl.on_chat_start
async def on_chat_start():
    global _mcp_connected

    session_id = cl.user_session.get("id") or "conversation_history"
    session = SQLiteSession(session_id)
    cl.user_session.set("agent_session", session)

    exa_api_key = os.getenv("EXA_API_KEY", "").strip()
    if exa_api_key:
        async with _mcp_lock:
            if not _mcp_connected:
                try:
                    await exa_search_mcp.connect()
                    _mcp_connected = True
                except Exception as exc:
                    print(f"Warning: Failed to connect to Exa Search MCP: {exc}")
                    _mcp_connected = False
        cl.user_session.set("mcp_connected", _mcp_connected)
    else:
        cl.user_session.set("mcp_connected", False)


@cl.on_message
async def on_message(message: cl.Message):
    if not os.getenv("OPENAI_API_KEY", "").strip():
        await cl.Message(
            content=(
                "Missing `OPENAI_API_KEY` in `.env`. "
                "Please add your API key to `.env` in the repository root and restart Chainlit."
            )
        ).send()
        return

    session = cl.user_session.get("agent_session")
    mcp_connected = cl.user_session.get("mcp_connected", False)
    active_agent = (
        nutrition_agent
        if mcp_connected
        else nutrition_agent.clone(mcp_servers=[])
    )
    run_config = get_run_config()

    msg = cl.Message(content="")
    streamed = False

    try:
        result = Runner.run_streamed(
            active_agent,
            message.content,
            session=session,
            run_config=run_config,
        )

        async for event in result.stream_events():
            # Stream final message text to screen
            if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent
            ):
                await msg.stream_token(token=event.data.delta)
                streamed = True
                print(event.data.delta, end="", flush=True)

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
                    print(
                        f"\nTool call: {event.data.item.name}"
                        f" with args: {event.data.item.arguments}"
                    )

        if streamed:
            await msg.update()
        elif result.final_output:
            await cl.Message(content=str(result.final_output)).send()

    except InputGuardrailTripwireTriggered:
        await cl.Message(
            content="I can only help with food and nutrition-related questions. Please ask me about meals, ingredients, or calories!"
        ).send()
    except Exception as exc:
        await cl.Message(
            content=f"An error occurred while processing your request: {exc}"
        ).send()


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
