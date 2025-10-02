from __future__ import annotations

import pytest

from livekit.agents import AgentSession, ChatContext, llm
from livekit.agents.voice.run_result import mock_tools
from livekit.plugins import openai

from main_with_logging import Assistant

from dotenv import load_dotenv
load_dotenv(".env")

def _main_llm() -> llm.LLM | llm.RealtimeModel:
    # use any LLM or realtime model
    return openai.LLM(model="gpt-4o", parallel_tool_calls=False, temperature=0.45)


def _judge_llm() -> llm.LLM:
    # judge must be a text-based LLM
    return openai.LLM(model="gpt-4o", parallel_tool_calls=False, temperature=0.45)


@pytest.mark.asyncio
async def test_assistant_greeting() -> None:
    async with (
        openai.LLM(model="gpt-4o-mini") as llm,
        AgentSession(llm=llm) as session,
    ):
        await session.start(Assistant())

        result = await session.run(user_input="Hello")

        await result.expect.next_event().is_message(role="assistant").judge(
            llm, intent="Makes a friendly introduction and offers assistance."
        )
        
        result.expect.no_more_events()


# Multi turn conversation 
@pytest.mark.asyncio
async def test_translation() -> None:
    async with (
        openai.LLM(model="gpt-4o-mini") as llm,
        AgentSession(llm=llm) as session,
    ):
        await session.start(Assistant())

        # First turn
        result1 = await session.run(user_input="Hello")
        await result1.expect.next_event().is_message(role="assistant").judge(
            llm, intent="Friendly greeting with an intent to help out with translation"
        )

        # Second turn builds on conversation history
        result2 = await session.run(user_input="Could you translate, 'I want to go to the hotel' in Spanish")
        await result2.expect.next_event().is_message(role="assistant").judge(
            llm, intent="Provides the Spanish translation of 'I want to go to the hotel',eg: Quiero ir al hotel")