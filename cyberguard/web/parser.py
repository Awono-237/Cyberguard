"""Parseur d'événements et journaux HTTP (Apache/Nginx, JSON, CSV, dictionnaires)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pandas as pd

_APACHE_LOG_RE = re.compile(
    r'^(?P<src_ip>\S+)\s+\S+\s+\S+\s+\[(?P<timestamp>[^\]]+)\]\s+'
    r'"(?P<method>[A-Z]+)\s+(?P<target>\S+)(?:\s+HTTP/[0-9.]+)?"\s+'
    r'(?P<status_code>\d{3})\s+\S+(?:\s+"[^"]*"\s+"(?P<user_agent>[^"]*)")?'
)


@dataclass
class HttpEvent:
    """Représentation normalisée d'une requête HTTP pour la surveillance web."""

    src_ip: str
    method: str
    path: str
    query: str = ""
    body: str = ""
    user_agent: str = ""
    status_code: int = 200
    timestamp: str = ""
    headers: dict[str, str] | None = None

    @property
    def endpoint(self) -> str:
        return self.path or "/"

    @property
    def combined_payload(self) -> str:
        parts = [self.path, self.query, self.body]
        return " ".join(p for p in parts if p)


def _from_dict(rec: dict[str, Any]) -> HttpEvent:
    raw_target = str(rec.get("url") or rec.get("path") or "/")
    parsed = urlsplit(raw_target)
    path = parsed.path or "/"
    query = str(rec.get("query") if rec.get("query") is not None else parsed.query)
    return HttpEvent(
        src_ip=str(rec.get("src_ip") or rec.get("ip") or "unknown"),
        method=str(rec.get("method") or "GET").upper(),
        path=path,
        query=query,
        body=str(rec.get("body") or ""),
        user_agent=str(rec.get("user_agent") or ""),
        status_code=int(rec.get("status_code") or rec.get("status") or 200),
        timestamp=str(rec.get("timestamp") or ""),
        headers=rec.get("headers") if isinstance(rec.get("headers"), dict) else None,
    )


def parse_http_line(line: str) -> HttpEvent | None:
    """Parse une ligne de log HTTP Apache/Nginx ou JSON."""
    text = line.strip()
    if not text:
        return None
    if text.startswith("{"):
        return _from_dict(json.loads(text))
    m = _APACHE_LOG_RE.match(text)
    if not m:
        return None
    parsed = urlsplit(m.group("target"))
    return HttpEvent(
        src_ip=m.group("src_ip"),
        method=m.group("method").upper(),
        path=parsed.path or "/",
        query=parsed.query,
        body="",
        user_agent=m.group("user_agent") or "",
        status_code=int(m.group("status_code")),
        timestamp=m.group("timestamp"),
    )


def parse_http_events(
    source: str | Path | pd.DataFrame | list[dict[str, Any]] | list[HttpEvent],
) -> list[HttpEvent]:
    """Convertit diverses sources (logs Apache/Nginx, JSONL, CSV, DataFrame, dicts) en HttpEvent."""
    if isinstance(source, pd.DataFrame):
        return [_from_dict(r) for r in source.to_dict(orient="records")]
    if isinstance(source, list):
        out: list[HttpEvent] = []
        for item in source:
            if isinstance(item, HttpEvent):
                out.append(item)
            elif isinstance(item, dict):
                out.append(_from_dict(item))
            elif isinstance(item, str):
                ev = parse_http_line(item)
                if ev is not None:
                    out.append(ev)
        return out
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"Source de journaux HTTP introuvable : {source}")
        if p.suffix.lower() == ".csv":
            df = pd.read_csv(p, low_memory=False)
            return [_from_dict(r) for r in df.to_dict(orient="records")]
        events: list[HttpEvent] = []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            ev = parse_http_line(line)
            if ev is not None:
                events.append(ev)
        return events
    raise TypeError(f"Type de source HTTP non supporté : {type(source).__name__}")
