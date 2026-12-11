"""User-selected tool descriptions, hybrid BM25+dense RRF retrieval, TDWA embeddings, and float32 BLOB cache."""

from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import time

from .host import RETENTION_SECONDS, state_db_path
from .inputs import contains_private, normalize_for_scan


BUILTIN = [
    {"name": "vault-recall", "description": "Search vault notes and identify source paths and evidence."},
    {"name": "vault-ingest", "description": "Integrate one source into permanent knowledge notes."},
    {"name": "vault-process-inbox", "description": "Process the inbox queue into permanent knowledge notes."},
    {"name": "vault-trace", "description": "Trace a topic over time in the vault."},
]
IDENTIFIER = re.compile(r"^[A-Za-z0-9가-힣][A-Za-z0-9가-힣_.:/-]{0,63}$")
MAX_EXAMPLES = 8
MAX_EXAMPLE_LEN = 160
_TDWA_WEIGHTS = (0.25, 0.55, 0.20)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._:/-][a-z0-9]+)*|[가-힣]+", re.I)


def _path_exists_lstat(path):
    try:
        path.lstat()
        return True
    except (FileNotFoundError, NotADirectoryError):
        return False


def _resolve_config_path():
    env_path = os.environ.get("AVDR_CONFIG") or os.environ.get("AVPR_CONFIG")
    if env_path:
        return Path(env_path).expanduser()
    primary = (Path.home() / ".agentic-vault-decision-router" / "config.json").expanduser()
    if _path_exists_lstat(primary):
        return primary
    legacy = (Path.home() / ".agentic-vault-prompt-router" / "config.json").expanduser()
    if legacy.is_file():
        return legacy
    return primary


def config():
    path = _resolve_config_path()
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


def _parse_examples(item):
    examples = item.get("examples")
    if examples is None:
        return ()
    if not isinstance(examples, list) or len(examples) > MAX_EXAMPLES:
        raise ValueError("invalid catalog examples")
    cleaned = []
    for ex in examples:
        if (not isinstance(ex, str) or not 0 < len(ex.strip()) <= MAX_EXAMPLE_LEN
                or contains_private(ex)):
            raise ValueError("invalid catalog example")
        cleaned.append(ex.strip())
    return tuple(cleaned)


def entries_with_examples(settings):
    """Validate catalog entries and return (canonical_records, examples_by_name)."""
    raw = settings.get("catalog", BUILTIN)
    if not isinstance(raw, list) or len(raw) > 128:
        raise ValueError("invalid catalog")
    records = {}
    examples = {}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("invalid catalog entry")
        name, description = item.get("name"), item.get("description")
        if (not isinstance(name, str) or not IDENTIFIER.fullmatch(name) or contains_private(name)
                or not isinstance(description, str) or not 0 < len(description.strip()) <= 500
                or contains_private(description) or name in records):
            raise ValueError("invalid catalog entry")
        parsed_ex = _parse_examples(item)
        records[name] = json.dumps({"name": name, "description": description}, ensure_ascii=False)
        if parsed_ex:
            examples[name] = parsed_ex
    return records, examples


def entries(settings):
    records, _ = entries_with_examples(settings)
    return records


def _key(doc):
    return hashlib.sha256(("bizrouter/opentoolsearch-embed-0.6b\0" + doc).encode("utf-8")).hexdigest()


def _tdwa_key(name, description, ex_tuple):
    payload = json.dumps(["tdwa-v1", name, description, list(ex_tuple)], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(("bizrouter/opentoolsearch-embed-0.6b\0" + payload).encode("utf-8")).hexdigest()


def _encode_vector(vector):
    arr = array("f", vector)
    if sys.byteorder == "big":
        arr.byteswap()
    return arr.tobytes()


def _decode_vector(raw, size):
    if isinstance(raw, (bytes, bytearray, memoryview)):
        buf = bytes(raw)
        if len(buf) != size * 4:
            return None
        arr = array("f")
        arr.frombytes(buf)
        if sys.byteorder == "big":
            arr.byteswap()
        vector = [float(x) for x in arr]
    elif isinstance(raw, str) and len(raw) < 100000:
        vector = json.loads(raw)
    else:
        return None
    return vector if _valid_vector(vector, size) else None


def _open_cache():
    connection = sqlite3.connect(state_db_path("vectors.sqlite3"), timeout=0.15)
    try:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS vectors (digest TEXT PRIMARY KEY, value BLOB NOT NULL, touched INTEGER)"
        )
        cols = {row[1] for row in connection.execute("PRAGMA table_info(vectors)").fetchall()}
        if "touched" not in cols:
            connection.execute("ALTER TABLE vectors ADD COLUMN touched INTEGER")
    except sqlite3.Error:
        connection.close()
        raise
    return connection


def _valid_vector(vector, size):
    return (isinstance(vector, list) and len(vector) == size
            and any(vector) and all(type(x) in (int, float) and math.isfinite(x) and -1e12 <= x <= 1e12 for x in vector))


def _normalize(vector):
    length = math.sqrt(math.fsum(x * x for x in vector)) or 1.0
    return [x / length for x in vector]


def _embed_batched(client, docs):
    vectors = []
    for start in range(0, len(docs), 16):
        batch = docs[start:start + 16]
        vectors.extend(client.embed(batch))
    return vectors


def document_vectors(client, catalog, size, *, examples=None):
    """Return document vectors with incremental float32 BLOB cache and optional ScaleMCP TDWA weighting."""
    examples = examples or {}
    names = list(catalog.keys())
    docs = list(catalog.values())
    digests = []
    for name, doc in zip(names, docs):
        ex = examples.get(name)
        if ex:
            parsed = json.loads(doc)
            digests.append(_tdwa_key(parsed["name"], parsed["description"], ex))
        else:
            digests.append(_key(doc))
    cached = {}
    stale_touch = []
    connection = None
    now = int(time.time())
    try:
        try:
            connection = _open_cache()
            for digest in digests:
                row = connection.execute("SELECT value, touched FROM vectors WHERE digest=?", (digest,)).fetchone()
                if row:
                    vector = _decode_vector(row[0], size)
                    if vector is not None:
                        cached[digest] = vector
                        if row[1] is None or now - int(row[1]) > 86400:
                            stale_touch.append((now, digest))
        except (sqlite3.Error, OSError, ValueError, TypeError):
            cached.clear()
            stale_touch.clear()

        missing_plain = [(key, doc) for name, key, doc in zip(names, digests, docs)
                         if key not in cached and name not in examples]
        missing_tdwa = [(name, key, doc) for name, key, doc in zip(names, digests, docs)
                        if key not in cached and name in examples]
        additions = {}

        if missing_plain:
            vecs = _embed_batched(client, [doc for _, doc in missing_plain])
            for (key, _), vec in zip(missing_plain, vecs):
                additions[key] = vec
                cached[key] = vec

        if missing_tdwa:
            # ScaleMCP Tool Document Weighted Average: embed name, description, and example queries separately.
            parts = []
            for name, _, doc in missing_tdwa:
                parsed = json.loads(doc)
                parts.extend([parsed["name"], parsed["description"], " | ".join(examples[name])])
            part_vecs = _embed_batched(client, parts)
            w_name, w_desc, w_ex = _TDWA_WEIGHTS
            for idx, (_, key, _) in enumerate(missing_tdwa):
                v_name = _normalize(part_vecs[idx * 3])
                v_desc = _normalize(part_vecs[idx * 3 + 1])
                v_ex = _normalize(part_vecs[idx * 3 + 2])
                combined = _normalize([
                    w_name * a + w_desc * b + w_ex * c
                    for a, b, c in zip(v_name, v_desc, v_ex)
                ])
                additions[key] = combined
                cached[key] = combined

        if (additions or stale_touch) and connection is not None:
            try:
                with connection:
                    if stale_touch:
                        connection.executemany(
                            "UPDATE vectors SET touched=? WHERE digest=?",
                            stale_touch,
                        )
                    if additions:
                        connection.execute(
                            "DELETE FROM vectors WHERE touched IS NOT NULL AND touched < ?",
                            (now - RETENTION_SECONDS,),
                        )
                        connection.executemany(
                            "INSERT OR REPLACE INTO vectors(digest, value, touched) VALUES (?, ?, ?)",
                            [(key, _encode_vector(vec), now) for key, vec in additions.items()],
                        )
            except sqlite3.Error:
                pass
    finally:
        if connection is not None:
            connection.close()
    return [cached[digest] for digest in digests]


def _tokenize(text: str) -> list[str]:
    norm = normalize_for_scan(text).casefold()
    tokens = []
    for match in _TOKEN_RE.finditer(norm):
        tok = match.group(0)
        tokens.append(tok)
        if any(sep in tok for sep in "._:/-"):
            for piece in re.split(r"[._:/-]+", tok):
                if piece:
                    tokens.append(piece)
        elif "\uac00" <= tok[0] <= "\ud7a3" and len(tok) >= 3:
            for i in range(len(tok) - 1):
                tokens.append(tok[i:i + 2])
    return tokens


def bm25_scores(query: str, catalog: dict, *, examples=None, k1: float = 1.5, b: float = 0.75) -> dict[str, float]:
    """Pure-stdlib Okapi BM25 lexical relevance over tool names, descriptions, and optional examples."""
    examples = examples or {}
    q_tokens = set(_tokenize(query))
    if not q_tokens or not catalog:
        return {name: 0.0 for name in catalog}
    doc_tokens = {}
    doc_freq = {}
    total_len = 0
    for name, raw in catalog.items():
        parsed = json.loads(raw)
        # Repeat name twice to boost exact tool slug/identifier matches.
        text = f"{parsed['name']} {parsed['name']} {parsed['description']}"
        if name in examples:
            text += " " + " ".join(examples[name])
        toks = _tokenize(text)
        doc_tokens[name] = toks
        total_len += len(toks)
        for t in set(toks):
            doc_freq[t] = doc_freq.get(t, 0) + 1
    n_docs = len(catalog)
    avgdl = (total_len / n_docs) or 1.0
    scores = {}
    for name, toks in doc_tokens.items():
        dl = len(toks) or 1
        tf_map = {}
        for t in toks:
            if t in q_tokens:
                tf_map[t] = tf_map.get(t, 0) + 1
        score = 0.0
        for term, tf in tf_map.items():
            df = doc_freq.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (tf * (k1 + 1.0)) / denom
        scores[name] = score
    return scores


def reciprocal_rank_fusion(dense_order: list[str], lexical_scores: dict[str, float], *, rrf_k: int = 60) -> list[str]:
    """Fuse dense and BM25 rankings using Cormack et al. (SIGIR 2009) Reciprocal Rank Fusion."""
    positive_lex = [name for name, sc in sorted(lexical_scores.items(), key=lambda p: p[1], reverse=True) if sc > 0.0]
    if not positive_lex:
        return list(dense_order)
    fused = {name: 1.0 / (rrf_k + rank) for rank, name in enumerate(dense_order, start=1)}
    for rank, name in enumerate(positive_lex, start=1):
        fused[name] = fused.get(name, 0.0) + 1.0 / (rrf_k + rank)
    dense_pos = {name: idx for idx, name in enumerate(dense_order)}
    return sorted(dense_order, key=lambda name: (-fused[name], dense_pos[name]))


def candidates(client, query, catalog, *, hybrid: bool = True, rrf_k: int = 60, examples=None):
    """Retrieve up to 25 candidate tools via dense cosine similarity, fused with BM25 RRF when enabled."""
    query_vector = client.embed([query], query=True)[0]
    vectors = document_vectors(client, catalog, len(query_vector), examples=examples)
    query_length = math.sqrt(math.fsum(x * x for x in query_vector)) or 1.0

    def similarity(vector):
        length = math.sqrt(math.fsum(x * x for x in vector)) or 1.0
        return math.fsum(x * y for x, y in zip(query_vector, vector)) / (query_length * length)

    ranked = sorted(zip(catalog, vectors), key=lambda pair: similarity(pair[1]), reverse=True)
    dense_order = [name for name, _ in ranked]
    if hybrid:
        lex = bm25_scores(query, catalog, examples=examples)
        dense_order = reciprocal_rank_fusion(dense_order, lex, rrf_k=rrf_k)
    return dense_order[:25]


def filter_reranked(names: list[str], scored: list[tuple[int, float | None]], *,
                    min_score: float | None = None, min_gap_ratio: float | None = None,
                    max_results: int = 5) -> tuple[list[tuple[str, float | None]], bool]:
    """Apply black-box reranker abstention (arXiv:2402.12997) and dynamic top-k gap pruning."""
    ordered = [(names[idx], score) for idx, score in scored]
    if not ordered:
        return [], True
    has_scores = all(score is not None for _, score in ordered)
    if min_score is not None and has_scores:
        ordered = [(n, s) for n, s in ordered if s >= min_score]
        if not ordered:
            return [], True
    if min_gap_ratio is not None and has_scores and ordered and ordered[0][1] > 0.0:
        cutoff = ordered[0][1] * min_gap_ratio
        ordered = [(n, s) for n, s in ordered if s >= cutoff]
    return ordered[:max_results], False
