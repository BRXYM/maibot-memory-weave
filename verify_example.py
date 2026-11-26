"""Opt-in, isolated model replay. Requires openai; sends synthetic input to configured endpoints only."""

import asyncio
import importlib
import json
import os
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock

from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
memory = importlib.import_module(ROOT.name + ".memory")
dream = importlib.import_module(ROOT.name + ".dream")
plugin = importlib.import_module(ROOT.name + ".plugin")
fixture = importlib.import_module(ROOT.name + ".test_memory").fixture


async def run(model_client, model, embed):
    async def generate(system, data):
        r = await model_client.responses.create(
            model=model,
            instructions=system,
            input=json.dumps(data, ensure_ascii=False),
            max_output_tokens=4500,
            store=False,
        )
        return r.output_text.strip()

    async def select(parts):
        tool = {
            "type": "function",
            "name": "generate_feiyu_song",
            "description": "选择要试唱的歌；本回放只记录参数。",
            "parameters": {
                "type": "object",
                "properties": {"song": {"type": "string"}},
                "required": ["song"],
            },
        }
        out = await model_client.responses.create(
            model=model,
            store=False,
            max_output_tokens=2048,
            instructions="从《童话》《暖暖》《勇气》中挑一首，用工具选择歌名。根据自己的经验决定，没有经验时默认选《童话》。",
            input="\n".join(p["text"] for i in parts for p in i["parts"]),
            tools=[tool],
            tool_choice="required",
        )
        call = next(x for x in out.output if x.type == "function_call")
        return json.loads(call.arguments)["song"]

    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "source.db"
        fixture(source)
        s = await memory.Memory(Path(tmp) / "graphdb").open()
        try:
            ctx = SimpleNamespace(
                chat=SimpleNamespace(
                    get_private_streams=AsyncMock(
                        return_value=[{"user_id": "listener", "session_id": "test"}]
                    )
                ),
                message=SimpleNamespace(
                    get_recent=AsyncMock(
                        return_value=[
                            dict(
                                user_id="listener",
                                message_id="open",
                                timestamp=time.time(),
                                processed_plain_text="唱首你自己拿手的歌",
                            )
                        ]
                    )
                ),
            )
            obj = SimpleNamespace(ctx=ctx, store=s, cache={}, embed=embed)
            obj.hint = lambda session: plugin.MemoryWeave.hint(obj, session)
            items = [dict(parts=[{"type": "text", "text": "唱首你自己拿手的歌"}])]

            async def replay():
                plan = await plugin.MemoryWeave.plan(
                    obj, session_id="test", items=items
                )
                reply = await plugin.MemoryWeave.reply(
                    obj, session_id="test", extra_prompt=""
                )
                song = await select(plan.get("modified_kwargs", {}).get("items", items))
                said = await generate(
                    "你是麦麦。回答一句为什么打算选这首。没有依据不要编造经历。",
                    dict(
                        selected=song,
                        experience=reply.get("modified_kwargs", {}).get(
                            "extra_prompt", ""
                        ),
                    ),
                )
                return dict(song=song, reply=said)

            before = await replay()
            # Run the actual nightly checkpoint loop on two batches, separated by the fixture's dinner topic.
            await s.sync(source, batch=3)
            await dream.night(s, generate, embed, 1)
            await s.sync(source)
            await dream.night(s, generate, embed, 1)
            obj.cache.clear()
            after = await replay()
            note = await s.recall("test", "唱首拿手的歌", embed)
            quotes = await s.recall("test", "之前我说勇气的原话是什么", embed)
            counts = await s.counts()
            diagnostic = await s.rows(
                "SELECT topic,belief,domain,stance,would_choose FROM impression;"
            )
            assert (
                before["song"].strip("《》") == "童话"
                and after["song"].strip("《》") == "勇气"
            ), (before, after, diagnostic, counts)
            assert (
                note
                and "越来越清晰了" in str(quotes)
                and not await s.recall("other", "唱首拿手的歌", embed)
            )
            assert not await s.recall("test", "戳一戳", embed)
            return dict(before=before, after=after, impression=note, counts=counts)
        finally:
            await s.close()


async def main():
    async with (
        AsyncOpenAI(
            base_url=os.environ["TEST_MODEL_URL"], api_key=os.environ["TEST_MODEL_KEY"]
        ) as llm,
        AsyncOpenAI(
            base_url=os.environ["TEST_EMBED_URL"],
            api_key=os.environ.get("TEST_EMBED_KEY") or "local",
        ) as embeddings,
    ):

        async def embed(text):
            name = os.environ["TEST_EMBED_MODEL"]
            r = await embeddings.embeddings.create(model=name, input=text)
            return {"model": name, "values": r.data[0].embedding}

        print(
            json.dumps(
                await run(llm, os.environ["TEST_MODEL"], embed),
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
