"""Extraction de caractéristiques dédiées aux requêtes HTTP (indépendante du CNN-LSTM réseau)."""

from __future__ import annotations

import html
import re
from typing import Any
from urllib.parse import unquote_plus

from .parser import HttpEvent

SQLI_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("union_select", re.compile(r"\bunion(?:\s+|/\*.*?\*/)+(?:all(?:\s+|/\*.*?\*/)+)?select\b", re.IGNORECASE)),
    ("tautology_num", re.compile(r"(?:(?:'|\")\s*(?:or|and)\s+['\"]?\d+['\"]?\s*=\s*['\"]?\d+|\b(?:or|and)\s+\d+\s*=\s*\d+\s*(?:--|#|/\*|;|'|$))", re.IGNORECASE)),
    ("tautology_str", re.compile(r"'\s*(?:or|and)\s+'[^']+'\s*=\s*'[^']+'", re.IGNORECASE)),
    ("stacked_ddl_dml", re.compile(r";\s*(?:drop|delete|insert|update|alter|exec|execute)\b", re.IGNORECASE)),
    ("time_delay", re.compile(r"\b(?:sleep|benchmark)\s*\(|\bwaitfor\s+delay\b", re.IGNORECASE)),
    ("schema_probe", re.compile(r"\binformation_schema\b|\bsqlite_master\b|\bpg_catalog\b", re.IGNORECASE)),
    ("sql_comment_break", re.compile(r"(?:'|\")\s*(?:--|#|/\*)", re.IGNORECASE)),
)

XSS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("script_tag", re.compile(r"<\s*/?\s*script\b", re.IGNORECASE)),
    ("event_handler", re.compile(r"\bon(?:error|load|click|mouseover|focus|mouseenter)\s*=", re.IGNORECASE)),
    ("js_uri", re.compile(r"javascript\s*:", re.IGNORECASE)),
    ("dangerous_tag", re.compile(r"<\s*(?:svg|iframe|object|embed)\b", re.IGNORECASE)),
    ("dom_sink", re.compile(r"\b(?:document\.cookie|document\.location|window\.location|eval\s*\(|alert\s*\()", re.IGNORECASE)),
)

TRAVERSAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dotdot_slash", re.compile(r"(?:\.\./|\.\.\\)")),
    ("unix_sensitive", re.compile(r"/(?:etc/passwd|etc/shadow|etc/hosts|proc/self/environ)", re.IGNORECASE)),
    ("win_sensitive", re.compile(r"(?:windows[/\\]win\.ini|boot\.ini|system32)", re.IGNORECASE)),
)

SCANNER_UA_KEYWORDS: tuple[str, ...] = (
    "sqlmap",
    "nikto",
    "gobuster",
    "dirbuster",
    "dirb",
    "wfuzz",
    "hydra",
    "nuclei",
    "zaproxy",
    "owasp zap",
    "acunetix",
    "masscan",
)

AUTH_ENDPOINT_KEYWORDS: tuple[str, ...] = (
    "/login",
    "/signin",
    "/wp-login",
    "/admin",
    "/auth",
    "/token",
    "/session",
)

UNUSUAL_METHODS: frozenset[str] = frozenset({"TRACE", "TRACK", "CONNECT", "DEBUG"})


def normalize_http_payload(raw_text: str) -> str:
    """Décode URL (double passe) et entités HTML pour révéler les charges utiles obfusquées."""
    once = unquote_plus(raw_text or "")
    twice = unquote_plus(once)
    return html.unescape(twice)


def extract_web_features(event: HttpEvent) -> dict[str, Any]:
    """Extrait un vecteur de caractéristiques propre au trafic HTTP (sans mélange avec les flux réseau)."""
    raw_payload = event.combined_payload
    decoded = normalize_http_payload(raw_payload)

    sqli_hits = [name for name, pat in SQLI_PATTERNS if pat.search(decoded)]
    xss_hits = [name for name, pat in XSS_PATTERNS if pat.search(decoded)]
    trav_hits = [name for name, pat in TRAVERSAL_PATTERNS if pat.search(decoded)]

    ua_lower = (event.user_agent or "").lower()
    scanner_ua = next((kw for kw in SCANNER_UA_KEYWORDS if kw in ua_lower), None)
    path_lower = (event.path or "").lower()
    is_auth = any(k in path_lower for k in AUTH_ENDPOINT_KEYWORDS)

    special_chars = sum(1 for ch in decoded if ch in "'\"<>;()=\\`")
    encoded_pct_count = raw_payload.count("%")

    return {
        "src_ip": event.src_ip,
        "endpoint": event.endpoint,
        "method": event.method,
        "status_code": event.status_code,
        "url_length": len(event.path) + len(event.query),
        "query_length": len(event.query),
        "body_length": len(event.body),
        "encoded_pct_count": encoded_pct_count,
        "special_chars_count": special_chars,
        "sqli_hits": sqli_hits,
        "xss_hits": xss_hits,
        "traversal_hits": trav_hits,
        "is_auth_endpoint": is_auth,
        "scanner_agent": scanner_ua,
        "unusual_method": event.method in UNUSUAL_METHODS,
        "decoded_preview": decoded[:200],
    }
