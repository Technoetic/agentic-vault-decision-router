"""User-selected tool descriptions and an incremental embedding cache."""

import hashlib
import json
import math
import os
import re
import sqlite3
from pathlib import Path

from .host import state_db_path
from .inputs import PRIVATE


BUILTIN = [
    {"name": "vault-recall", "description": "Search vault notes and identify source paths and evidence."},
    {"name": "vault-ingest", "description": "Integrate one source into permanent knowledge notes."},
    {"name": "vault-process-inbox", "description": "Process the inbox queue into permanent knowledge notes."},
    {"name": "vault-trace", "description": "Trace a topic over time in the vault."},
]
IDENTIFIER = re.compile(r"^[A-Za-z0-9가-힣][A-Za-z0-9가-힣_.:/-]{0,63}$")


def config():
    path = Path(os.environ.get("AVPR_CONFIG") or Path.home() / ".agentic-vault-prompt-router" / "config.json").expanduser()
    if not path.is_absolute():
        raise ValueError("configuration must have an absolute path")
    if not path.is_file():
        return {}
    with path.open("rb") as fp:
        data = fp.read(131073)
    if len(data) > 131072:
        raise ValueError("oversize configuration")
    settings = json.loads(data.decode("utf-8-sig"))
    if not isinstance(settings, dict):
        raise ValueError("invalid configuration")
    return settings


def entries(settings):
    raw = settings.get("catalog", BUILTIN)
    if not isinstance(raw, list) or len(raw) > 128:
        raise ValueError("invalid catalog")
    records = {}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("invalid catalog entry")
        name, description = item.get("name"), item.get("description")
        if (not isinstance(name, str) or not IDENTIFIER.fullmatch(name) or PRIVATE.search(name)
                or not isinstance(description, str) or not 0 < len(description.strip()) <= 500
                or PRIVATE.search(description) or name in records):
            raise ValueError("invalid catalog entry")
        records[name] = json.dumps({"name": name, "description": description}, ensure_ascii=False)
    return records


def _key(doc):
    return hashlib.sha256(("bizrouter/opentoolsearch-embed-0.6b\0" + doc).encode()).hexdigest()


def _open_cache():
    connection = sqlite3.connect(state_db_path("vectors.sqlite3"), timeout=.15)
    try:
        connection.execute("CREATE TABLE IF NOT EXISTS vectors (digest TEXT PRIMARY KEY, value TEXT NOT NULL)")
    except sqlite3.Error:
        connection.close()
        raise
    return connection


def _valid_vector(vector, size):
    return (isinstance(vector, list) and len(vector) == size
            and any(vector) and all(type(x) in (int, float) and -1e12 <= x <= 1e12 for x in vector))


def document_vectors(client, catalog, size):
    docs = list(catalog.values())
    digests = [_key(doc) for doc in docs]
    cached = {}
    connection = None
    try:
        try:
            connection = _open_cache()
            for digest in digests:
                row = connection.execute("SELECT value FROM vectors WHERE digest=?", (digest,)).fetchone()
                if row and len(row[0]) < 100000:
                    vector = json.loads(row[0])
                    if _valid_vector(vector, size):
                        cached[digest] = vector
        except (sqlite3.Error, OSError, ValueError, TypeError):
            cached.clear()
        missing = [(key, doc) for key, doc in zip(digests, docs) if key not in cached]
        for start in range(0, len(missing), 16):
            batch = missing[start:start + 16]
            vectors = client.embed([doc for _, doc in batch])
            additions = {key: vector for (key, _), vector in zip(batch, vectors)}
            cached.update(additions)
            if connection is not None:
                try:
                    with connection:
                        connection.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)",
                                               [(key, json.dumps(v)) for key, v in additions.items()])
                except sqlite3.Error:
                    pass
    finally:
        if connection is not None:
            connection.close()
    return [cached[digest] for digest in digests]


def candidates(client, query, catalog):
    query_vector = client.embed([query], query=True)[0]
    vectors = document_vectors(client, catalog, len(query_vector))
    query_length = math.sqrt(sum(x*x for x in query_vector)) or 1.0
    def similarity(vector):
        length = math.sqrt(sum(x*x for x in vector)) or 1.0
        return sum(x*y for x, y in zip(query_vector, vector)) / (query_length * length)
    ranked = sorted(zip(catalog, vectors), key=lambda pair: similarity(pair[1]), reverse=True)
    return [name for name, _ in ranked[:25]]
