import re
import sqlite3
import struct
from contextlib import contextmanager
from heapq import nlargest
from pathlib import Path
from uuid import uuid4

from .board import Board, BoardAction


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS session (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, board TEXT NOT NULL,
                    created TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS cue (
                    session_id TEXT REFERENCES session(id) ON DELETE CASCADE,
                    id TEXT, PRIMARY KEY (session_id, id)
                );
                CREATE TABLE IF NOT EXISTS board_page (
                    session_id TEXT REFERENCES session(id) ON DELETE CASCADE,
                    page INTEGER NOT NULL, board TEXT NOT NULL, PRIMARY KEY (session_id, page)
                );
                CREATE TABLE IF NOT EXISTS document (
                    id TEXT PRIMARY KEY, session_id TEXT REFERENCES session(id) ON DELETE CASCADE,
                    title TEXT NOT NULL, chunks INTEGER NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
                    doc_id UNINDEXED, page UNINDEXED, text, tokenize='unicode61'
                );
                CREATE TABLE IF NOT EXISTS vectors (
                    passage_id INTEGER PRIMARY KEY, doc_id TEXT REFERENCES document(id) ON DELETE CASCADE,
                    vector BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS knowledge (
                    session_id TEXT REFERENCES session(id) ON DELETE CASCADE,
                    concept TEXT, score REAL, feedback TEXT, evidence TEXT, updated TEXT,
                    PRIMARY KEY (session_id, concept)
                );
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self, title: str) -> dict:
        sid = uuid4().hex
        with self.connect() as db:
            db.execute(
                "INSERT INTO session(id,title,board) VALUES (?,?,?)", (sid, title, Board().model_dump_json())
            )
        return {"id": sid, "title": title}

    def sessions(self) -> list[dict]:
        with self.connect() as db:
            return [
                dict(row) for row in db.execute("SELECT id,title,created FROM session ORDER BY rowid DESC")
            ]

    def rename(self, sid: str, title: str) -> None:
        with self.connect() as db:
            if db.execute("UPDATE session SET title=? WHERE id=?", (title, sid)).rowcount != 1:
                raise KeyError(sid)

    def board(self, sid: str, page: int | None = None) -> Board:
        with self.connect() as db:
            row = db.execute("SELECT board FROM session WHERE id=?", (sid,)).fetchone()
            if row is None:
                raise KeyError(sid)
            board = Board.model_validate_json(row["board"])
            if page is None or page == board.page:
                return board
            archived = db.execute(
                "SELECT board FROM board_page WHERE session_id=? AND page=?", (sid, page)
            ).fetchone()
            if archived is None:
                raise KeyError(page)
            return Board.model_validate_json(archived["board"])

    def board_action(self, sid: str, action: BoardAction, cue: str) -> Board:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT board FROM session WHERE id=?", (sid,)).fetchone()
            if row is None:
                raise KeyError(sid)
            board = Board.model_validate_json(row["board"])
            if db.execute("SELECT 1 FROM cue WHERE session_id=? AND id=?", (sid, cue)).fetchone():
                return board
            updated = board.apply(action)
            if updated.page != board.page:
                db.execute("INSERT INTO board_page VALUES (?,?,?)", (sid, board.page, board.model_dump_json()))
            db.execute("UPDATE session SET board=? WHERE id=?", (updated.model_dump_json(), sid))
            db.execute("INSERT INTO cue VALUES (?,?)", (sid, cue))
            return updated

    def delete(self, sid: str) -> None:
        with self.connect() as db:
            db.execute(
                "DELETE FROM passages WHERE doc_id IN (SELECT id FROM document WHERE session_id=?)", (sid,)
            )
            if db.execute("DELETE FROM session WHERE id=?", (sid,)).rowcount != 1:
                raise KeyError(sid)

    def add_document(
        self,
        sid: str,
        title: str,
        passages: list[tuple[str, int]],
        vectors: list[list[float]] | None = None,
    ) -> str:
        doc = uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO document VALUES (?,?,?,?)", (doc, sid, title, len(passages)))
            for (text, page), vector in zip(passages, vectors or [None] * len(passages), strict=True):
                passage = db.execute("INSERT INTO passages VALUES (?,?,?)", (doc, page, text))
                if vector is not None:
                    db.execute(
                        "INSERT INTO vectors VALUES (?,?,?)",
                        (passage.lastrowid, doc, struct.pack(f"<{len(vector)}f", *vector)),
                    )
        return doc

    def documents(self, sid: str) -> list[dict]:
        with self.connect() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT id,title,chunks FROM document WHERE session_id=? ORDER BY rowid DESC",
                    (sid,),
                )
            ]

    def search(self, sid: str, query: str, limit: int = 5) -> list[dict]:
        words = list(dict.fromkeys(re.findall(r"[^\W_]{2,32}", query.lower())))[:18]
        if not words:
            return []
        expression = " OR ".join(f'"{word}"*' for word in words)
        with self.connect() as db:
            rows = db.execute(
                """
                SELECT document.id AS doc_id, document.title, passages.page, passages.text
                FROM passages JOIN document ON document.id=passages.doc_id
                WHERE document.session_id=? AND passages MATCH ?
                ORDER BY bm25(passages) LIMIT ?
            """,
                (sid, expression, limit),
            )
            return [dict(row) for row in rows]

    def semantic_search(self, sid: str, query: list[float], limit: int = 5) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                """
                SELECT document.id AS doc_id, document.title, passages.page, passages.text, vectors.vector
                FROM vectors JOIN passages ON passages.rowid=vectors.passage_id
                JOIN document ON document.id=vectors.doc_id WHERE document.session_id=?
            """,
                (sid,),
            )

            def score(row):
                vector = struct.unpack(f"<{len(query)}f", row["vector"])
                return sum(a * b for a, b in zip(query, vector, strict=True))

            best = nlargest(limit, (row for row in rows if len(row["vector"]) == 4 * len(query)), key=score)
        return [{key: row[key] for key in ("doc_id", "title", "page", "text")} for row in best]

    def delete_document(self, sid: str, doc: str) -> None:
        with self.connect() as db:
            if db.execute("DELETE FROM document WHERE session_id=? AND id=?", (sid, doc)).rowcount != 1:
                raise KeyError(doc)
            db.execute("DELETE FROM passages WHERE doc_id=?", (doc,))

    def knowledge(self, sid: str) -> list[dict]:
        with self.connect() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT concept,score,feedback,evidence,updated FROM knowledge WHERE session_id=? ORDER BY updated DESC",
                    (sid,),
                )
            ]

    def assess(self, sid: str, concept: str, score: float, feedback: str, evidence: str) -> None:
        with self.connect() as db:
            db.execute(
                """
                INSERT INTO knowledge VALUES (?,?,?,?,?,CURRENT_TIMESTAMP)
                ON CONFLICT (session_id,concept) DO UPDATE SET score=excluded.score,
                  feedback=excluded.feedback, evidence=excluded.evidence, updated=excluded.updated
            """,
                (sid, concept, score, feedback, evidence),
            )

    def remove_knowledge(self, sid: str, concept: str) -> None:
        with self.connect() as db:
            if (
                db.execute("DELETE FROM knowledge WHERE session_id=? AND concept=?", (sid, concept)).rowcount
                != 1
            ):
                raise KeyError(concept)
