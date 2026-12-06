"""Shared tokenization, synonym expansion, chunking, citation, and faithfulness helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

from packages.contracts.schemas import (
    Chunk,
    Document,
    EngineId,
    RankedHit,
    TextSpanCitation,
)

# ---------------------------------------------------------------------------
# Engineering symbol & token patterns
# ---------------------------------------------------------------------------

_ERR_CODE_RE = re.compile(r"\bERR_[A-Z0-9_]+\b")
_HEADER_RE = re.compile(r"\bX-[A-Za-z0-9-]+\b")
_DOTTED_KEY_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9_-]*(?:\.[a-zA-Z0-9_-]+)+\b")
_SNAKE_KEY_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_CAMEL_RE = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b")
_ENDPOINT_RE = re.compile(r"(?<!\w)/[a-zA-Z0-9_./:{}-]{2,}")
_SERVICE_RE = re.compile(
    r"\b[a-z][a-z0-9-]*(?:-(?:api|service|gateway|worker|cache|db|proxy|router|scheduler|"
    r"broker|store|engine|ledger|auth|pay|core|hub|sentinel|dispatcher|trail|registry|"
    r"ingress|collector|coordinator|limiter|waf|pipeline))\b"
)
_DOC_REF_RE = re.compile(r"\bdoc-\d{3}\b", re.IGNORECASE)
_VERSION_RE = re.compile(r"\bv\d+(?:\.\d+)?\b", re.IGNORECASE)
_NUMBER_UNIT_RE = re.compile(r"\b\d+(?:\.\d+)?(?:ms|s|m|h|kb|mb|gb|tb|%|x)?\b", re.IGNORECASE)
_TOKEN_RE = re.compile(
    r"ERR_[A-Z0-9_]+|X-[A-Za-z0-9-]+|[a-zA-Z0-9_]+(?:[./:-][a-zA-Z0-9_]+)+"
    r"|[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+|[A-Za-z0-9]+"
)
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}[A-Z0-9]*\b")

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "more",
        "most",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "out",
        "over",
        "per",
        "should",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "this",
        "those",
        "to",
        "under",
        "up",
        "use",
        "used",
        "using",
        "via",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "within",
        "would",
    }
)

GENERIC_QUERY_VERBS = frozenset(
    {
        "according",
        "active",
        "attribute",
        "behavior",
        "cause",
        "causes",
        "causing",
        "change",
        "changed",
        "check",
        "command",
        "config",
        "configuration",
        "configure",
        "configured",
        "current",
        "currently",
        "default",
        "describe",
        "documented",
        "emits",
        "emitted",
        "enable",
        "enabled",
        "error",
        "exact",
        "explain",
        "feature",
        "find",
        "format",
        "give",
        "handle",
        "handles",
        "handling",
        "happens",
        "header",
        "incident",
        "indicate",
        "indicates",
        "issue",
        "latest",
        "limit",
        "limits",
        "list",
        "mean",
        "means",
        "metric",
        "mitigate",
        "mitigates",
        "mitigation",
        "mode",
        "need",
        "needs",
        "number",
        "occur",
        "occurs",
        "parameter",
        "parameters",
        "policy",
        "prevent",
        "prevents",
        "protocol",
        "recommended",
        "related",
        "remediate",
        "remediation",
        "require",
        "required",
        "requires",
        "resolve",
        "resolves",
        "resolving",
        "return",
        "returned",
        "returns",
        "rule",
        "rules",
        "runbook",
        "section",
        "service",
        "setting",
        "settings",
        "should",
        "spec",
        "specification",
        "status",
        "step",
        "steps",
        "support",
        "supported",
        "supports",
        "system",
        "table",
        "threshold",
        "thresholds",
        "trigger",
        "triggered",
        "triggers",
        "value",
        "values",
        "version",
    }
)

# ---------------------------------------------------------------------------
# Conceptual synonym & acronym mappings (used strictly in semantic/rewrite paths)
# ---------------------------------------------------------------------------

CONCEPT_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    (
        "thundering herd",
        "retry storm",
        "exponential backoff",
        "jitter",
        "backoff",
        "circuit breaker",
    ),
    ("brownout", "degradation", "partial failure", "load shedding", "circuit breaker", "fallback"),
    ("credential swap", "key rotation", "jwks", "jwt", "signing key", "rotate"),
    ("memory exhaustion", "oom", "oomkilled", "exit code 137", "137", "memory limit"),
    ("graceful shutdown", "sigterm", "exit code 143", "143", "drain", "termination"),
    (
        "connection starvation",
        "pool exhaustion",
        "connection pool",
        "max_idle_conns",
        "idle timeout",
    ),
    ("mutual tls", "mtls", "client certificate", "cert expiry", "tls handshake"),
    ("duplicate payment", "double charge", "idempotency", "idempotency key", "deduplication"),
    ("cascading failure", "slow downstream", "timeout", "bulkhead", "circuit breaker"),
    ("metadata service", "ssrf", "egress block", "allowlist", "egress"),
    ("token theft", "authorization code", "pkce", "oauth2", "code_verifier"),
    ("throttling", "rate limit", "429", "token bucket", "quota", "burst"),
    ("stale read", "replication lag", "read replica", "quorum", "consistency"),
    ("cache stampede", "cold start", "singleflight", "cache warming", "ttl jitter"),
    ("strict transport", "hsts", "tls enforcement", "https redirect"),
    ("access control", "rbac", "role binding", "least privilege", "permission"),
    ("poison-pill", "poison pill", "malformed", "dead-letter", "dlq", "quarantine"),
    (
        "leadership",
        "network partition",
        "competing workers",
        "fencing token",
        "distributed lock",
        "lease",
    ),
    ("cold-start", "cold start", "autoscaling", "pre-warming", "readiness", "cache warming"),
    ("request deadlines", "deadline propagation", "timeout budget", "multi-service rpc"),
    ("clock drift", "clock jumps", "monotonic", "clock_monotonic", "ntp"),
    ("risky routing", "canary", "shadow traffic", "feature flag", "progressive delivery"),
    ("schema refreshes", "blue-green", "dual-write", "alias swap", "zero-downtime"),
    ("storage bills", "metric explosions", "cardinality", "downsampling", "sampling"),
    ("late-arriving", "invoice window", "watermark", "grace-window", "carryover"),
    ("split shipments", "orphaned fulfillment", "transactional outbox", "outbox", "cdc"),
    ("wildcard queries", "worker threads", "ast", "dfa", "cancellation"),
    ("email bounces", "invalid addresses", "suppression", "bloom", "hard-bounce"),
    ("schema evolution", "rolling upgrades", "backward compatibility", "compatible", "dual-read"),
    ("backfill", "starving", "interactive traffic", "priority queue", "throttling", "bulkhead"),
    ("viral hot key", "hot key", "redis shard", "local cache", "key salting", "sharding"),
    ("cascading queue stalls", "closing tcp sockets", "read timeout", "socket timeout", "timeout"),
)

ACRONYM_EXPANSIONS: dict[str, str] = {
    "oom": "oomkilled memory exhaustion exit code 137",
    "mtls": "mutual tls client certificate handshake",
    "jwks": "json web key set key rotation jwt signing",
    "jwt": "json web token bearer auth jwks",
    "ssrf": "server side request forgery egress allowlist metadata",
    "pkce": "proof key code exchange oauth2 authorization",
    "rbac": "role based access control permission",
    "hsts": "http strict transport security tls",
    "sla": "service level agreement latency availability",
    "rrf": "reciprocal rank fusion",
    "ttl": "time to live expiration cache",
    "rps": "requests per second rate limit",
    "qps": "queries per second rate limit",
    "grpc": "grpc rpc streaming protobuf",
    "sigterm": "graceful shutdown exit code 143 drain",
}

_CONCEPT_ALL_TERMS: frozenset[str] = frozenset(
    tok
    for group in CONCEPT_SYNONYM_GROUPS
    for phrase in group
    for tok in re.findall(r"[a-z0-9]+", phrase.lower())
)

_FILLER_PREFIX_RE = re.compile(
    r"^(?:what is the|what are the|how do we|how does|how can we|can you explain|"
    r"please explain|why does|why do|when does|which|where is|according to)\s+",
    re.IGNORECASE,
)


def tokenize_text(text: str, include_subtokens: bool = True) -> list[str]:
    """Symbol-preserving tokenizer emitting exact tokens plus lowercased sub-tokens."""
    if not text:
        return []
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        raw = match.group(0)
        low = raw.lower()
        tokens.append(low)
        if include_subtokens and any(sep in raw for sep in ("_", "-", ".", "/", ":")):
            for part in re.split(r"[_\-./:]+", raw):
                p_low = part.lower()
                if p_low and p_low != low:
                    tokens.append(p_low)
    return tokens


def extract_symbols(text: str) -> list[str]:
    """Extract exact engineering symbols (error codes, keys, headers, endpoints, services)."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for pattern in (
        _ERR_CODE_RE,
        _HEADER_RE,
        _DOTTED_KEY_RE,
        _SNAKE_KEY_RE,
        _CAMEL_RE,
        _ENDPOINT_RE,
        _SERVICE_RE,
        _DOC_REF_RE,
    ):
        for m in pattern.finditer(text):
            val = m.group(0)
            if val not in seen:
                seen.add(val)
                found.append(val)
    return found


def extract_hard_anchors(query: str) -> dict[str, list[str]]:
    """Extract hard entity anchors from a query for verification and grounding."""
    err_codes = list(dict.fromkeys(_ERR_CODE_RE.findall(query)))
    headers = list(dict.fromkeys(_HEADER_RE.findall(query)))
    dotted = list(dict.fromkeys(_DOTTED_KEY_RE.findall(query)))
    snake = list(dict.fromkeys(_SNAKE_KEY_RE.findall(query)))
    services = list(dict.fromkeys(_SERVICE_RE.findall(query)))
    endpoints = list(dict.fromkeys(_ENDPOINT_RE.findall(query)))
    versions = list(dict.fromkeys(v.lower() for v in _VERSION_RE.findall(query)))
    doc_refs = list(dict.fromkeys(d.lower() for d in _DOC_REF_RE.findall(query)))

    acronyms: list[str] = []
    for acr in _ACRONYM_RE.findall(query):
        if (
            acr
            not in {
                "THE",
                "AND",
                "FOR",
                "WITH",
                "FROM",
                "WHAT",
                "HOW",
                "WHY",
                "WHEN",
                "WHICH",
                "WHERE",
                "DOES",
                "HTTP",
                "CLI",
                "RPC",
                "API",
                "SLA",
                "MB",
                "KB",
                "GB",
                "MS",
                "TCP",
                "UDP",
                "CPU",
                "VM",
                "OS",
                "IO",
                "IP",
                "URL",
                "URI",
                "DB",
                "ID",
            }
            and not acr.startswith("ERR")
            and acr not in acronyms
        ):
            acronyms.append(acr)

    camel_terms = [
        c
        for c in _CAMEL_RE.findall(query)
        if c not in acronyms and c.lower() not in STOPWORDS
    ]

    # Numeric literals >= 2 digits or with units (excluding bare v1/v2 already tracked)
    numbers: list[str] = []
    for num in _NUMBER_UNIT_RE.findall(query):
        if len(num) >= 2 and num.lower() not in {"v1", "v2"} and num not in numbers:
            numbers.append(num)

    # Distinctive non-generic technical words (len >= 5) that are not stopwords/generic verbs
    raw_words = re.findall(r"\b[a-zA-Z]{5,}\b", query)
    distinctive_words: list[str] = []
    anchor_joined = " ".join(
        err_codes + headers + dotted + snake + services + endpoints + doc_refs
    ).lower()
    for w in raw_words:
        wl = w.lower()
        if (
            wl not in STOPWORDS
            and wl not in GENERIC_QUERY_VERBS
            and wl not in anchor_joined
            and wl not in distinctive_words
        ):
            distinctive_words.append(wl)

    return {
        "err_codes": err_codes,
        "headers": headers,
        "dotted_keys": dotted,
        "snake_keys": snake,
        "services": services,
        "endpoints": endpoints,
        "versions": versions,
        "doc_refs": doc_refs,
        "acronyms": acronyms,
        "camel_terms": camel_terms,
        "numbers": numbers,
        "distinctive_words": distinctive_words,
    }


def stem_token(word: str) -> str:
    """Lightweight morphological normalizer for plural/verb inflections."""
    w = word.lower()
    if len(w) <= 4 or re.match(r"^\d+ms$", w):
        return w
    if w.endswith("ies") and len(w) > 5:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "sses", "xes", "zes")) and len(w) > 5:
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    if w.endswith("ing") and len(w) > 6:
        return w[:-3]
    if w.endswith("ed") and len(w) > 5:
        return w[:-2]
    return w


def expand_conceptual_text(text: str) -> str:
    """Append lightweight conceptual synonyms for semantic projection only."""
    low = text.lower()
    stemmed_low = " ".join(stem_token(t) for t in re.findall(r"[a-z0-9]+", low))
    additions: list[str] = []
    for group in CONCEPT_SYNONYM_GROUPS:
        if any(phrase in low or phrase in stemmed_low for phrase in group):
            for phrase in group:
                if phrase not in low:
                    additions.append(phrase)
    for acr, expansion in ACRONYM_EXPANSIONS.items():
        if re.search(rf"\b{re.escape(acr)}\b", low):
            additions.append(expansion)
    if not additions:
        return text
    return f"{text} {' '.join(additions)}"


def rewrite_query_deterministic(query: str) -> str:
    """Deterministic CRAG query rewrite: strip filler, expand acronyms & concepts."""
    cleaned = _FILLER_PREFIX_RE.sub("", query.strip()).rstrip("?.! ")
    expanded = expand_conceptual_text(cleaned if cleaned else query)
    symbols = extract_symbols(query)
    if symbols:
        expanded = f"{expanded} {' '.join(symbols)}"
    return re.sub(r"\s+", " ", expanded).strip()


def conceptual_term_coverage(query: str, candidate_texts: Iterable[str]) -> float:
    """Compute fraction of query conceptual terms matched directly or via synonyms."""
    q_tokens = [
        t
        for t in tokenize_text(query, include_subtokens=False)
        if t not in STOPWORDS and t not in GENERIC_QUERY_VERBS and len(t) >= 3
    ]
    if not q_tokens:
        q_tokens = [
            t
            for t in tokenize_text(query, include_subtokens=False)
            if t not in STOPWORDS and len(t) >= 2
        ]
    if not q_tokens:
        return 0.0
    combined_text = " ".join(candidate_texts)
    cand_tokens = set(tokenize_text(combined_text, include_subtokens=True))
    cand_stems = {stem_token(t) for t in cand_tokens}

    q_low = query.lower()
    q_stemmed = " ".join(stem_token(t) for t in re.findall(r"[a-z0-9]+", q_low))
    synonym_pool: set[str] = set()
    for group in CONCEPT_SYNONYM_GROUPS:
        if any(phrase in q_low or phrase in q_stemmed for phrase in group):
            for phrase in group:
                synonym_pool.update(tokenize_text(phrase, include_subtokens=True))
    for acr, exp in ACRONYM_EXPANSIONS.items():
        if re.search(rf"\b{re.escape(acr)}\b", q_low):
            synonym_pool.update(tokenize_text(exp, include_subtokens=True))
    synonym_stems = {stem_token(s) for s in synonym_pool}

    matched = 0
    for tok in q_tokens:
        t_stem = stem_token(tok)
        if tok in cand_tokens or t_stem in cand_stems or (
            (tok in _CONCEPT_ALL_TERMS or t_stem in _CONCEPT_ALL_TERMS)
            and any(s in cand_stems for s in synonym_stems)
        ):
            matched += 1
    return matched / len(q_tokens)


# ---------------------------------------------------------------------------
# Overlap Mapping & Chunkers
# ---------------------------------------------------------------------------


def compute_source_passage_ids(doc: Document, start_char: int, end_char: int) -> list[str]:
    """Map chunk span [start_char, end_char) to overlapping Document.passages."""
    matched: list[str] = []
    for p in doc.passages:
        overlap = max(0, min(end_char, p.end_char) - max(start_char, p.start_char))
        p_len = max(1, p.end_char - p.start_char)
        if overlap >= 0.45 * p_len or overlap >= 120:
            matched.append(p.passage_id)
    return matched


def build_contextual_header(doc: Document, section_title: str) -> str:
    """Anthropic-style contextual preamble for chunk contextual_text."""
    return (
        f"[Doc: {doc.title} | Format: {doc.doc_format.value} | "
        f"Service: {doc.service} | Version: {doc.version} | "
        f"Status: {doc.status.value} | Section: {section_title}]"
    )


def _nearest_heading(content: str, pos: int, fallback: str) -> str:
    heading = fallback
    for line in content[:pos].splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip() or heading
    return heading


def chunk_document_fixed_window(
    doc: Document,
    engine_id: EngineId,
    chunk_chars: int = 360,
    overlap_chars: int = 40,
) -> list[Chunk]:
    """Fixed-size character sliding-window chunker ignoring Markdown structure."""
    content = doc.content
    n = len(content)
    if n == 0:
        return []
    step = max(1, chunk_chars - min(overlap_chars, max(0, chunk_chars - 1)))
    chunks: list[Chunk] = []
    idx = 0
    pos = 0
    while pos < n:
        end = min(n, pos + chunk_chars)
        raw_text = content[pos:end]
        if raw_text.strip():
            section_title = _nearest_heading(content, pos, doc.title)
            source_ids = compute_source_passage_ids(doc, pos, end)
            chunks.append(
                Chunk(
                    chunk_id=f"{engine_id.value}::{doc.doc_id}::c{idx:02d}",
                    doc_id=doc.doc_id,
                    engine_id=engine_id,
                    section_title=section_title,
                    version=doc.version,
                    status=doc.status,
                    service=doc.service,
                    start_char=pos,
                    end_char=end,
                    text=raw_text,
                    contextual_text=raw_text,
                    source_passage_ids=source_ids,
                    token_count=len(tokenize_text(raw_text, include_subtokens=False)),
                )
            )
            idx += 1
        if end >= n:
            break
        pos += step
    return chunks


def _split_lines_with_offsets(content: str) -> list[tuple[str, int, int]]:
    lines: list[tuple[str, int, int]] = []
    offset = 0
    for line in content.splitlines(keepends=True):
        end = offset + len(line)
        lines.append((line, offset, end))
        offset = end
    return lines


def _is_table_line(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.count("|") >= 2


def chunk_document_structure_aware(
    doc: Document,
    engine_id: EngineId,
    max_chunk_chars: int = 700,
    include_contextual_header: bool = False,
) -> list[Chunk]:
    """Structure-aware Markdown, table, and fenced-code chunker."""
    content = doc.content
    if not content.strip():
        return []

    line_records = _split_lines_with_offsets(content)
    blocks: list[tuple[str, str, int, int, str]] = []
    # Each block: (kind, section_title, start_char, end_char, text)
    # kind in {"heading", "code", "table", "prose"}

    current_heading = doc.title
    i = 0
    n_lines = len(line_records)

    while i < n_lines:
        line, start, end = line_records[i]
        stripped = line.strip()

        # Heading
        if stripped.startswith("#"):
            current_heading = stripped.lstrip("#").strip() or current_heading
            blocks.append(("heading", current_heading, start, end, line))
            i += 1
            continue

        # Fenced code block: keep completely intact
        if stripped.startswith("```"):
            code_start = start
            code_lines = [line]
            i += 1
            while i < n_lines:
                c_line, _, c_end = line_records[i]
                code_lines.append(c_line)
                end = c_end
                i += 1
                if c_line.strip().startswith("```"):
                    break
            blocks.append(("code", current_heading, code_start, end, "".join(code_lines)))
            continue

        # Markdown table block
        if _is_table_line(line):
            tbl_start = start
            tbl_lines: list[tuple[str, int, int]] = []
            while i < n_lines and _is_table_line(line_records[i][0]):
                tbl_lines.append(line_records[i])
                i += 1
            tbl_end = tbl_lines[-1][2]
            # Split large tables cleanly on row boundaries, repeating 2-line header
            if len(tbl_lines) >= 3 and sum(len(x[0]) for x in tbl_lines) > max_chunk_chars:
                hdr_lines = [tbl_lines[0][0], tbl_lines[1][0]]
                hdr_text = "".join(hdr_lines)
                row_idx = 2
                first_part = True
                while row_idx < len(tbl_lines):
                    part_start = tbl_lines[0][1] if first_part else tbl_lines[row_idx][1]
                    part_rows: list[str] = []
                    cur_len = len(hdr_text)
                    part_end = tbl_lines[row_idx][2]
                    while row_idx < len(tbl_lines):
                        r_line, _, r_end = tbl_lines[row_idx]
                        if part_rows and cur_len + len(r_line) > max_chunk_chars:
                            break
                        part_rows.append(r_line)
                        cur_len += len(r_line)
                        part_end = r_end
                        row_idx += 1
                    full_part_text = hdr_text + "".join(part_rows)
                    blocks.append(
                        ("table", current_heading, part_start, part_end, full_part_text)
                    )
                    first_part = False
            else:
                blocks.append(
                    (
                        "table",
                        current_heading,
                        tbl_start,
                        tbl_end,
                        "".join(x[0] for x in tbl_lines),
                    )
                )
            continue

        # Blank line separator
        if not stripped:
            i += 1
            continue

        # Prose paragraph
        p_start = start
        p_lines = [line]
        p_end = end
        i += 1
        while i < n_lines:
            n_line, _, n_end = line_records[i]
            n_strip = n_line.strip()
            if (
                not n_strip
                or n_strip.startswith("#")
                or n_strip.startswith("```")
                or _is_table_line(n_line)
            ):
                break
            p_lines.append(n_line)
            p_end = n_end
            i += 1
        blocks.append(("prose", current_heading, p_start, p_end, "".join(p_lines)))

    # Group blocks into chunks respecting section boundaries and max_chunk_chars
    chunks: list[Chunk] = []
    buf_text: list[str] = []
    buf_start: int | None = None
    buf_end: int = 0
    buf_section: str = doc.title

    def flush_buffer() -> None:
        nonlocal buf_text, buf_start, buf_end, buf_section
        if buf_start is None or not buf_text:
            buf_text = []
            buf_start = None
            return
        raw_text = "".join(buf_text).strip()
        if not raw_text:
            buf_text = []
            buf_start = None
            return
        end_c = max(buf_start + 1, buf_end)
        ctx_text = (
            f"{build_contextual_header(doc, buf_section)}\n{raw_text}"
            if include_contextual_header
            else raw_text
        )
        chunks.append(
            Chunk(
                chunk_id=f"{engine_id.value}::{doc.doc_id}::c{len(chunks):02d}",
                doc_id=doc.doc_id,
                engine_id=engine_id,
                section_title=buf_section,
                version=doc.version,
                status=doc.status,
                service=doc.service,
                start_char=buf_start,
                end_char=end_c,
                text=raw_text,
                contextual_text=ctx_text,
                source_passage_ids=compute_source_passage_ids(doc, buf_start, end_c),
                token_count=len(tokenize_text(raw_text, include_subtokens=False)),
            )
        )
        buf_text = []
        buf_start = None

    for kind, sec, b_start, b_end, b_text in blocks:
        if kind == "heading":
            # Flush previous section if it already has non-heading content
            if buf_text:
                flush_buffer()
            buf_section = sec
            buf_start = b_start
            buf_end = b_end
            buf_text = [b_text]
            continue

        cur_len = sum(len(x) for x in buf_text)
        # If code block or table would push buffer well over max_chunk_chars (and buffer has body)
        has_body = any(not x.lstrip().startswith("#") for x in buf_text)
        if has_body and (sec != buf_section or cur_len + len(b_text) > max_chunk_chars):
            flush_buffer()

        if buf_start is None:
            buf_start = b_start
            buf_section = sec
        if buf_text and not buf_text[-1].endswith("\n"):
            buf_text.append("\n")
        buf_text.append(b_text)
        buf_end = b_end

        if kind in ("code", "table") and sum(len(x) for x in buf_text) >= max_chunk_chars:
            flush_buffer()

    flush_buffer()
    return chunks


# ---------------------------------------------------------------------------
# Extractive Citations, Summary & Runtime Faithfulness
# ---------------------------------------------------------------------------


def extract_citations_for_hit(
    query: str,
    hit_text: str,
    graph_entities: Iterable[str] | None = None,
    max_citations: int = 5,
) -> list[TextSpanCitation]:
    """Locate exact character-offset citations in hit_text matching query facts/symbols."""
    if not hit_text:
        return []

    candidates: list[tuple[int, int, str, str]] = []  # (start, end, matched, reason)
    q_symbols = extract_symbols(query)
    anchors = extract_hard_anchors(query)

    # 1. Exact symbol matches
    for sym in q_symbols:
        for m in re.finditer(re.escape(sym), hit_text):
            candidates.append((m.start(), m.end(), m.group(0), "exact_symbol"))

    # 2. Numeric / acronym fact matches
    for num in anchors["numbers"]:
        for m in re.finditer(rf"(?<!\w){re.escape(num)}(?!\w)", hit_text):
            candidates.append((m.start(), m.end(), m.group(0), "fact_match"))

    # 3. Graph entities if provided
    if graph_entities:
        for ent in graph_entities:
            clean = ent.split(":", 1)[-1]
            if len(clean) >= 3:
                for m in re.finditer(re.escape(clean), hit_text, re.IGNORECASE):
                    candidates.append((m.start(), m.end(), m.group(0), "graph_entity"))

    # 4. Significant lexical overlap tokens
    q_words = [
        t
        for t in tokenize_text(query, include_subtokens=False)
        if t not in STOPWORDS and len(t) >= 4
    ]
    for word in q_words:
        for m in re.finditer(rf"\b{re.escape(word)}\w*\b", hit_text, re.IGNORECASE):
            candidates.append((m.start(), m.end(), m.group(0), "lexical_overlap"))
            break

    # Deduplicate overlapping spans (prefer earlier priority reasons)
    priority = {"exact_symbol": 0, "fact_match": 1, "graph_entity": 2, "lexical_overlap": 3}
    candidates.sort(key=lambda item: (priority.get(item[3], 9), item[0], -(item[1] - item[0])))

    selected: list[TextSpanCitation] = []
    occupied: list[tuple[int, int]] = []
    for start, end, matched, reason in candidates:
        if end <= start or not matched:
            continue
        if any(not (end <= o_start or start >= o_end) for o_start, o_end in occupied):
            continue
        occupied.append((start, end))
        selected.append(
            TextSpanCitation(
                start_char=start,
                end_char=end,
                matched_text=matched,
                match_reason=reason,
            )
        )
        if len(selected) >= max_citations:
            break

    selected.sort(key=lambda c: c.start_char)
    return selected


def compute_anchor_grounding_factor(
    query: str,
    hits: list[RankedHit],
    corpus_vocab: set[str] | None = None,
) -> float:
    """Measure how well hard query anchors are grounded in the top retrieved hits."""
    if not hits:
        return 0.0
    anchors = extract_hard_anchors(query)
    hard_items: list[tuple[str, bool]] = []  # (anchor, must_be_in_body)
    for item in anchors["err_codes"]:
        hard_items.append((item, True))
    for item in anchors["headers"]:
        hard_items.append((item, True))
    for item in anchors["dotted_keys"]:
        hard_items.append((item, True))
    for item in anchors["snake_keys"]:
        hard_items.append((item, True))
    for item in anchors["endpoints"]:
        hard_items.append((item, True))
    for item in anchors["doc_refs"]:
        hard_items.append((item, False))
    for item in anchors["services"]:
        hard_items.append((item, False))
    for item in anchors["versions"]:
        hard_items.append((item, False))
    for item in anchors["numbers"]:
        hard_items.append((item, True))

    top_hits = hits[:3]
    combined_body = " ".join(h.text for h in top_hits).lower()
    combined_meta = " ".join(
        f"{h.doc_id} {h.doc_title} {h.service} {h.version} {h.section_title} {h.text}"
        for h in top_hits
    ).lower()

    if not hard_items:
        # Check if distinctive non-synonym words exist in corpus or hits
        dist_words = [
            w
            for w in anchors["distinctive_words"]
            if w not in _CONCEPT_ALL_TERMS and stem_token(w) not in _CONCEPT_ALL_TERMS
        ]
        if not dist_words:
            return 1.0
        meta_stems = {stem_token(t) for t in tokenize_text(combined_meta, include_subtokens=True)}
        corpus_stems = {stem_token(t) for t in corpus_vocab} if corpus_vocab is not None else None
        matched_w = sum(
            1 for w in dist_words if w in combined_meta or stem_token(w) in meta_stems
        )
        if corpus_vocab is not None and corpus_stems is not None:
            oov = sum(
                1
                for w in dist_words
                if w not in corpus_vocab and stem_token(w) not in corpus_stems
            )
            if oov > 0:
                return max(0.15, (matched_w / len(dist_words)) * (0.4 ** oov))
        return max(0.35, min(1.0, (matched_w + 0.5) / (len(dist_words) + 0.5)))

    matched_count = 0
    for item, body_only in hard_items:
        haystack = combined_body if body_only else combined_meta
        if item.lower() in haystack:
            matched_count += 1

    # Also check joint co-occurrence within at least one hit when multiple anchors exist
    anchor_ratio = matched_count / len(hard_items)
    if len(hard_items) >= 2:
        best_single = 0.0
        for h in top_hits:
            h_body = h.text.lower()
            h_meta = f"{h.doc_id} {h.doc_title} {h.service} {h.version} {h.text}".lower()
            cnt = sum(
                1
                for item, body_only in hard_items
                if item.lower() in (h_body if body_only else h_meta)
            )
            best_single = max(best_single, cnt / len(hard_items))
        anchor_ratio = 0.65 * anchor_ratio + 0.35 * best_single

    return max(0.05, min(1.0, anchor_ratio))


def build_extractive_answer_and_faithfulness(
    query: str,
    hits: list[RankedHit],
    abstained: bool,
    abstention_reason: str | None = None,
    corpus_vocab: set[str] | None = None,
) -> tuple[str, float, int, int]:
    """Generate extractive grounded summary and compute runtime faithfulness_score."""
    if abstained:
        reason = abstention_reason or "Abstained: insufficient grounded evidence in corpus."
        return reason, 1.0, 0, 0

    if not hits:
        return "No relevant passages retrieved from the corpus.", 0.0, 0, 1

    q_tokens = set(
        t
        for t in tokenize_text(query, include_subtokens=True)
        if t not in STOPWORDS and len(t) >= 2
    )
    q_symbols = [s.lower() for s in extract_symbols(query)]

    scored_lines: list[tuple[float, str, str]] = []
    for hit in hits[:3]:
        raw_lines = [ln.strip() for ln in re.split(r"(?<=[.!?])\s+|\n+", hit.text) if ln.strip()]
        for ln in raw_lines:
            if ln.startswith("#") or set(ln) <= set("|-: "):
                continue
            ln_low = ln.lower()
            ln_tokens = set(tokenize_text(ln, include_subtokens=True))
            overlap = len(q_tokens & ln_tokens)
            sub_hits = sum(1 for qt in q_tokens if len(qt) >= 3 and qt in ln_low)
            sym_hits = sum(1 for s in q_symbols if s in ln_low)
            score = sym_hits * 3.0 + overlap + 0.5 * sub_hits
            if score > 0:
                scored_lines.append((score, ln, hit.doc_id))

    scored_lines.sort(key=lambda x: x[0], reverse=True)
    chosen_claims: list[str] = []
    seen_text: set[str] = set()
    for _, ln, doc_id in scored_lines:
        clean_ln = ln[:220]
        if clean_ln not in seen_text:
            seen_text.add(clean_ln)
            chosen_claims.append(f"[{doc_id}] {clean_ln}")
        if len(chosen_claims) >= 3:
            break

    if not chosen_claims:
        top = hits[0]
        first_line = top.text.strip().splitlines()[0][:180]
        summary = f"[{top.doc_id}] {first_line}"
        return summary, 0.25, 0, 1

    total_claims = len(chosen_claims)
    supported_claims = total_claims  # All extracted verbatim from retrieved hits
    grounding = compute_anchor_grounding_factor(query, hits, corpus_vocab=corpus_vocab)
    faithfulness = round(
        min(1.0, max(0.0, (supported_claims / max(1, total_claims)) * grounding)),
        4,
    )
    summary = " ".join(chosen_claims)
    return summary, faithfulness, supported_claims, total_claims


def l2_normalize_rows(matrix):
    """L2-normalize a 2D float32 numpy array row-wise."""
    import numpy as np

    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else (arr / norm).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (arr / norms).astype(np.float32)


def min_token_proximity(query_terms: list[str], doc_tokens: list[str]) -> float:
    """Compute normalized proximity score in [0, 1] for query terms in doc_tokens."""
    unique_terms = list(dict.fromkeys(t for t in query_terms if t not in STOPWORDS and len(t) >= 2))
    if not unique_terms or not doc_tokens:
        return 0.0

    term_positions: dict[str, list[int]] = {}
    target_set = set(unique_terms)
    for idx, tok in enumerate(doc_tokens):
        if tok in target_set:
            term_positions.setdefault(tok, []).append(idx)

    matched_terms = list(term_positions.keys())
    if len(matched_terms) == 0:
        return 0.0
    if len(matched_terms) == 1:
        return 0.2

    # Sliding window over sorted positions of matched terms
    pairs: list[tuple[int, str]] = []
    for term, positions in term_positions.items():
        for pos in positions:
            pairs.append((pos, term))
    pairs.sort(key=lambda x: x[0])

    needed = min(len(matched_terms), 4)
    counts: dict[str, int] = {}
    left = 0
    best_span = math.inf
    for right_pos, right_term in pairs:
        counts[right_term] = counts.get(right_term, 0) + 1
        while len(counts) >= needed:
            span = right_pos - pairs[left][0] + 1
            if span < best_span:
                best_span = span
            left_term = pairs[left][1]
            counts[left_term] -= 1
            if counts[left_term] == 0:
                del counts[left_term]
            left += 1

    if math.isinf(best_span):
        return 0.2
    coverage_ratio = len(matched_terms) / len(unique_terms)
    window_score = 1.0 / (1.0 + max(0.0, best_span - needed) / 14.0)
    return min(1.0, 0.55 * window_score + 0.45 * coverage_ratio)
