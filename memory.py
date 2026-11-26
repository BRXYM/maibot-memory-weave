"""Local SurrealKV store, read-only history ingestion and evidence-scoped recall."""

import asyncio
from contextlib import closing
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import msgpack
import sqlite3

from surrealdb import AsyncSurreal


def key(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def source_rows(path, after, limit):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            """SELECT id AS seq,session_id AS scope,message_id AS mid,account_id,user_id,
                      user_nickname,platform,timestamp AS at,reply_to,is_notify,
                      processed_plain_text AS body,raw_content AS raw
               FROM mai_messages WHERE id > ? ORDER BY id LIMIT ?""",
            (after, limit),
        )
        result = []
        for r in rows:
            entry = dict(r)
            entry["quote_mid"] = ""
            if isinstance(r["raw"], bytes):
                try:
                    parts = msgpack.unpackb(r["raw"], raw=False, strict_map_key=False)
                except (ValueError, TypeError):
                    parts = []
                for part in parts if isinstance(parts, list) else []:
                    if isinstance(part, dict) and part.get("type") == "reply":
                        ref = part.get("data")
                        if isinstance(ref, dict):
                            ref = ref.get("target_message_id") or ref.get("id")
                        if isinstance(ref, (str, int)):
                            entry["quote_mid"] = str(ref)
                        break
            result.append(entry)
        return result


def deliveries(folder):
    """Read bounded receipt fields; ignore pending jobs and files without a gateway message ID."""
    items = []
    for path in Path(folder).glob("*/delivery.json"):
        try:
            request = json.loads(
                (path.parent / "request.json").read_text(encoding="utf-8-sig")
            )
            receipt = json.loads(path.read_text(encoding="utf-8-sig"))
            route = request["route"]
            if (
                receipt.get("sent") is not True
                or not receipt.get("message_id")
                or not route.get("session_id")
                or str(receipt.get("target")) != str(route["target"])
                or not request.get("song")
            ):
                continue
            items.append(
                dict(
                    scope=route["session_id"],
                    mid=str(receipt["message_id"]),
                    title=request["song"][:80],
                    job=path.parent.name,
                    at=request.get("created_at"),
                )
            )
        except (KeyError, OSError, ValueError, TypeError):
            continue
    return items


def intent(text):
    text = text.strip()
    if not text or "发起了戳一戳" in text:
        return ""
    if re.search(r"(拿手|有把握|擅长|最会|自己挑|你挑|随便|自选)", text) and re.search(
        r"歌|唱|曲", text
    ):
        return "choose"
    if re.search(r"原话|原文|我说过什么|我当时怎么说", text):
        return "quote"
    if re.search(
        r"上次|以前|之前|那[一二三]?版|记得|你为什么|你觉得自己|自我评价", text
    ):
        return "recall"
    return ""


class Memory:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.db = None
        self.lock = asyncio.Lock()

    async def open(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = AsyncSurreal(
            "surrealkv://" + (self.folder / "graph").resolve().as_posix()
        )
        await self.db.connect()
        await self.db.use("maibot", "memory")
        for table in (
            "checkpoint",
            "utterance",
            "episode",
            "topic",
            "impression",
            "impression_revision",
            "dream_batch",
        ):
            await self.db.query(f"DEFINE TABLE IF NOT EXISTS {table} SCHEMALESS;")
        for edge in ("contains", "evidence", "association", "grounded_in"):
            await self.db.query(
                f"DEFINE TABLE IF NOT EXISTS {edge} TYPE RELATION SCHEMALESS;"
            )
        await self.db.query("""
            DEFINE INDEX IF NOT EXISTS by_scope_time ON utterance FIELDS scope,seq;
            DEFINE INDEX IF NOT EXISTS by_scope_mid ON utterance FIELDS scope,mid;
            DEFINE INDEX IF NOT EXISTS by_event_scope ON episode FIELDS scope,seq;
            DEFINE INDEX IF NOT EXISTS by_impression_scope ON impression FIELDS scope,domain;
        """)
        return self

    async def close(self):
        if self.db:
            await self.db.close()

    async def rows(self, query, **params):
        return (await self.db.query(query, params))[-1]

    async def cursor(self, name):
        values = await self.rows(
            'SELECT VALUE seq FROM type::record("checkpoint",$name);', name=name
        )
        return int(values[0]) if values else 0

    async def sync(self, source, batch=100):
        async with self.lock:
            at = await self.cursor("archive")
            rows = await asyncio.to_thread(source_rows, Path(source), at, batch)
            if not rows:
                return 0
            for row in rows:
                row["uid"] = key(row["scope"], row["mid"], row["seq"])
                row["who"] = (
                    "bot"
                    if row["account_id"] and row["user_id"] == row["account_id"]
                    else "user"
                )
                row["body"] = row["body"] or ""
                row["is_notify"] = bool(row["is_notify"])
            await self.db.query(
                """
                BEGIN TRANSACTION;
                FOR $r IN $rows {
                    UPSERT type::record('utterance',$r.uid) CONTENT $r;
                };
                UPSERT checkpoint:archive SET seq=$last;
                COMMIT TRANSACTION;
            """,
                {"rows": rows, "last": rows[-1]["seq"]},
            )
            return len(rows)

    async def latest(self, scope):
        rows = await self.rows(
            "SELECT mid,body,is_notify,seq FROM utterance WHERE scope=$scope AND who='user' ORDER BY seq DESC LIMIT 1;",
            scope=scope,
        )
        return rows[0] if rows else {}

    async def night_batch(self, size=24):
        after = await self.cursor("dream")
        rows = await self.rows(
            "SELECT seq,scope FROM utterance WHERE seq>$after ORDER BY seq LIMIT $size;",
            after=after,
            size=size,
        )
        if not rows:
            return []
        groups = {}
        for row in rows:
            groups.setdefault(row["scope"], []).append(row["seq"])
        return list(groups.items())

    async def sync_deliveries(self, folder):
        items = await asyncio.to_thread(deliveries, folder)
        for d in items:
            eid = key("delivery", d["scope"], d["mid"])
            tid = key(d["scope"], d["title"])
            await self.db.query(
                """
                BEGIN TRANSACTION;
                UPSERT type::record('topic',$tid) SET scope=$d.scope,label=$d.title;
                UPSERT type::record('episode',$eid) SET eid=$eid, scope=$d.scope, seq=0,
                    delivery_mid=$d.mid, receipt=$d, topic=$d.title,domain='singing',kind='delivery',
                    summary='《'+$d.title+'》有发送回执，不能据此判断听感。',quotes=[];
                LET $t=type::record('topic',$tid); LET $e=type::record('episode',$eid);
                RELATE $t->contains->$e SET id=type::record('contains',$eid);
                COMMIT TRANSACTION;
            """,
                dict(d=d, eid=eid, tid=tid),
            )
        return len(items)

    async def window(self, scope, seqs):
        return await self.rows(
            "SELECT seq,at,mid,reply_to,quote_mid,who,body,is_notify FROM utterance WHERE scope=$scope AND seq IN $seqs ORDER BY seq;",
            scope=scope,
            seqs=seqs,
        )

    async def candidates(self, scope, vec, limit=6):
        if not vec:
            return []
        return await self.rows(
            """
            SELECT eid,seq,topic,summary,quotes, vector::similarity::cosine(embedding,$vec) AS score
            FROM episode WHERE scope=$scope AND model=$model AND array::len(embedding)=$dim
            ORDER BY score DESC LIMIT $limit;
        """,
            scope=scope,
            vec=vec["values"],
            model=vec["model"],
            dim=len(vec["values"]),
            limit=limit,
        )

    async def persist_episode(self, scope, event, evidence, vec, links):
        seq = max(r["seq"] for r in evidence)
        eid = key(scope, event["topic"], sorted(r["seq"] for r in evidence))
        topic_id = key(scope, event["topic"])
        payload = dict(
            scope=scope,
            seq=seq,
            eid=eid,
            at=evidence[-1].get("at"),
            topic=event["topic"],
            summary=event["summary"],
            kind=event["kind"],
            domain=event["domain"],
            quotes=event["quotes"],
            embedding=vec.get("values", []),
            model=vec.get("model", ""),
        )
        nodes = [
            dict(uid=key(scope, r["mid"], r["seq"]), edge=key(eid, r["seq"]))
            for r in evidence
        ]
        await self.db.query(
            """
            BEGIN TRANSACTION;
            UPSERT type::record('episode',$eid) CONTENT $payload;
            UPSERT type::record('topic',$tid) SET scope=$scope,label=$payload.topic;
            LET $e = type::record('episode',$eid);
            LET $t = type::record('topic',$tid);
            RELATE $t->contains->$e SET id=type::record('contains',$eid);
            FOR $n IN $nodes {
                LET $u=type::record('utterance',$n.uid);
                RELATE $e->evidence->$u SET id=type::record('evidence',$n.edge);
            };
            FOR $l IN $links {
                LET $target=type::record('episode',$l.target);
                RELATE $e->association->$target SET id=type::record('association',$l.key),
                    key=$l.key, kind=$l.kind, reason=$l.reason, active=true;
            };
            COMMIT TRANSACTION;
        """,
            dict(
                eid=eid,
                payload=payload,
                tid=topic_id,
                scope=scope,
                nodes=nodes,
                links=links,
            ),
        )
        return eid

    async def revise_impression(self, scope, topic, domain, reflect):
        series = await self.rows(
            """
            SELECT eid,seq,kind,summary,quotes FROM episode
            WHERE scope=$scope AND topic=$topic AND domain=$domain AND kind IN ['feedback','correction']
            ORDER BY seq DESC LIMIT 12;
        """,
            scope=scope,
            topic=topic,
            domain=domain,
        )
        if not series:
            return
        iid = key(scope, domain, topic)
        signature = key(series)
        old = await self.rows('SELECT * FROM type::record("impression",$iid);', iid=iid)
        if old and old[0]["signature"] == signature:
            return
        reflection = await reflect(series)
        wanted = set(reflection["evidence"])
        if not wanted or not wanted.issubset({e["eid"] for e in series}):
            raise ValueError("Reflection has no traceable evidence")
        support = sorted(wanted)
        payload = dict(
            scope=scope,
            topic=topic,
            domain=domain,
            belief=reflection["belief"],
            stance=reflection["stance"],
            would_choose=(
                reflection.get("would_choose", reflection["stance"] == "confident")
                is True
                and reflection["stance"] != "uncertain"
            ),
            seq=series[0]["seq"],
            signature=signature,
            support=support,
        )
        await self.db.query(
            """
            BEGIN TRANSACTION;
            UPSERT type::record('impression_revision',$version) CONTENT $payload;
            UPSERT type::record('impression',$iid) CONTENT $payload;
            LET $v=type::record('impression_revision',$version);
            FOR $n IN $nodes {
                LET $e=type::record('episode',$n.eid);
                RELATE $v->grounded_in->$e SET id=type::record('grounded_in',$n.edge);
            };
            COMMIT TRANSACTION;
        """,
            dict(
                iid=iid,
                version=key(iid, signature),
                payload=payload,
                nodes=[dict(eid=eid, edge=key(iid, signature, eid)) for eid in support],
            ),
        )

    async def recall(self, scope, text, embed, quoted_mid=""):
        mode = intent(text)
        if not mode:
            return None
        if quoted_mid and mode in ("recall", "quote"):
            explicit = await self.rows(
                """SELECT mid,who,body FROM utterance WHERE scope=$scope AND mid=$mid LIMIT 1;""",
                scope=scope,
                mid=quoted_mid,
            )
            related = await self.rows(
                """SELECT topic,summary FROM episode WHERE scope=$scope AND delivery_mid=$mid LIMIT 1;""",
                scope=scope,
                mid=quoted_mid,
            )
            if explicit or related:
                for row in explicit:
                    row["body"] = row["body"][:600]
                return dict(intent=mode, originals=explicit, delivery=related)
        if mode == "choose":
            rows = await self.rows(
                """
                SELECT topic,belief,seq FROM impression WHERE scope=$scope AND domain='singing' AND would_choose=true
                ORDER BY seq DESC LIMIT 1;
            """,
                scope=scope,
            )
            return dict(intent=mode, **rows[0]) if rows else None
        named = await self.rows(
            """SELECT eid,seq FROM episode WHERE scope=$scope
            AND string::contains($text,topic) ORDER BY seq DESC LIMIT 3;""",
            scope=scope,
            text=text,
        )
        seeds = [r["eid"] for r in named]
        if not seeds:
            matches = await self.candidates(scope, await embed(text), 4)
            seeds = [r["eid"] for r in matches if r["score"] >= 0.45]
        if not seeds:
            return None
        records = await self.rows(
            """
            SELECT topic,summary,seq, quotes, ->evidence->utterance.{mid,who,body} AS originals,
                ->association[WHERE active=true]->episode.{topic,summary} AS related
            FROM episode WHERE scope=$scope AND eid IN $seeds ORDER BY seq DESC LIMIT 3;
        """,
            scope=scope,
            seeds=seeds,
        )
        for row in records:
            row["originals"] = (
                [
                    dict(who=x["who"], mid=x["mid"], body=x["body"][:240])
                    for x in row["originals"][:3]
                ]
                if mode == "quote"
                else []
            )
            row["related"] = row["related"][:3]
        beliefs = await self.rows(
            """SELECT topic,belief FROM impression WHERE scope=$scope AND topic IN $topics LIMIT 2;""",
            scope=scope,
            topics=[r["topic"] for r in records],
        )
        return dict(intent=mode, events=records, impressions=beliefs)

    async def counts(self):
        return {
            table: (
                await self.rows(f"SELECT count() AS n FROM {table} GROUP ALL;")
                or [{"n": 0}]
            )[0]["n"]
            for table in ("utterance", "topic", "episode", "association", "impression")
        }
