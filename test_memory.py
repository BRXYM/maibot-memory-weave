import asyncio
import importlib
from pathlib import Path
from contextlib import closing
import sqlite3
import sys
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
memory = importlib.import_module(ROOT.name + ".memory")
dream = importlib.import_module(ROOT.name + ".dream")
plugin = importlib.import_module(ROOT.name + ".plugin")


def fixture(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE mai_messages(id INTEGER PRIMARY KEY,session_id TEXT,message_id TEXT,
          account_id TEXT,user_id TEXT,user_nickname TEXT,platform TEXT,timestamp TEXT,reply_to TEXT,
          is_notify INTEGER,processed_plain_text TEXT,raw_content BLOB)""")
        rows = [
            ("test", "1", "listener", "唱一首《勇气》", None),
            ("test", "2", "bot", "《勇气》第一版", "1"),
            ("test", "3", "listener", "第一版开头有几个字黏在一起", "2"),
            ("test", "4", "listener", "今天吃面条", None),
            ("test", "5", "bot", "《勇气》第二版", "1"),
            ("test", "6", "listener", "这版唱得越来越清晰了", "5"),
            ("other", "1", "listener", "戳一戳", None),
        ]
        db.executemany(
            "INSERT INTO mai_messages VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    i,
                    scope,
                    mid,
                    "bot",
                    uid,
                    uid,
                    "qq",
                    f"2026-01-01 12:00:0{i}",
                    ref,
                    0,
                    body,
                    b"",
                )
                for i, (scope, mid, uid, body, ref) in enumerate(rows, 1)
            ],
        )


class MemoryTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        path = Path(self.tmp.name) / "source.db"
        fixture(path)
        self.store = await memory.Memory(Path(self.tmp.name) / "memory").open()
        self.addAsyncCleanup(self.store.close)
        self.assertEqual(await self.store.sync(path), 7)
        self.assertEqual(await self.store.sync(path), 0)
        self.embed = AsyncMock(return_value=dict(model="test", values=[1.0, 0.0]))

    async def test_evidence_recall_and_isolation(self):
        s = self.store
        rows = await s.window("test", [1, 2, 3, 4, 5, 6])

        def event(kind, indices):
            return dict(
                kind=kind,
                domain="singing",
                topic="勇气",
                summary="第二版吐字更清楚",
                quotes=[
                    dict(seq=i, text=rows[i - 1]["body"], who=rows[i - 1]["who"])
                    for i in indices
                ],
            )

        vec = await self.embed("test")
        first = await s.persist_episode("test", event("event", [2]), [rows[1]], vec, [])
        eid = await s.persist_episode(
            "test",
            event("feedback", [5, 6]),
            rows[4:6],
            vec,
            [
                dict(
                    target=first,
                    kind="continues",
                    reason="第二版",
                    key=memory.key(first, "second"),
                )
            ],
        )
        reflect = AsyncMock(
            return_value=dict(
                belief="这首我越唱越顺了。", stance="confident", evidence=[eid]
            )
        )
        await s.revise_impression("test", "勇气", "singing", reflect)
        await s.revise_impression("test", "勇气", "singing", reflect)
        reflect.assert_awaited_once()
        self.assertEqual(
            (await s.recall("test", "唱首拿手的歌", self.embed))["topic"], "勇气"
        )
        self.assertIsNone(await s.recall("other", "唱首拿手的歌", self.embed))
        self.assertIsNone(await s.recall("test", "戳一戳", self.embed))
        result = await s.recall("test", "上次原话是什么", self.embed)
        self.assertIn("这版唱得越来越清晰了", str(result))
        self.assertEqual((await s.counts())["association"], 1)

    async def test_explicit_quote_skips_embedding(self):
        result = await self.store.recall(
            "test", "之前说的原话是什么", self.embed, quoted_mid="6"
        )
        self.assertEqual(result["originals"][0]["body"], "这版唱得越来越清晰了")
        self.embed.assert_not_awaited()

    async def test_revised_feedback_updates_stance_without_losing_versions(self):
        scope = "test"
        rows = await self.store.window(scope, [3, 6])
        for index, (r, stance) in enumerate(zip(rows, ("uncertain", "confident")), 1):
            event = dict(
                topic="勇气",
                summary=r["body"],
                domain="singing",
                kind="feedback",
                quotes=[dict(seq=r["seq"], who="user", text=r["body"])],
            )
            eid = await self.store.persist_episode(
                scope, event, [r], await self.embed("test"), []
            )
            await self.store.revise_impression(
                scope,
                "勇气",
                "singing",
                AsyncMock(
                    return_value=dict(belief=r["body"], stance=stance, evidence=[eid])
                ),
            )
            hint = await self.store.recall(scope, "唱首你拿手的歌", self.embed)
            self.assertEqual(bool(hint), index == 2)
        versions = await self.store.rows(
            "SELECT count() AS n FROM impression_revision GROUP ALL;"
        )
        self.assertEqual(versions[0]["n"], 2)
