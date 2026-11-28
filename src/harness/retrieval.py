import asyncio
import base64
import html
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx
import pymupdf
from pydantic import BaseModel

from harness.config import Settings
from harness.decisions import DecisionEngine, NoulQ
from harness.lane_scheduler import LanePriority
from harness.upstream import IgnisClient
from harness.workspace import RunWorkspace


class EvidenceItem(BaseModel):
    id: str
    source: str
    url: str = ""
    excerpt: str
    verified_by_script: bool = False


class CandidatePassage(BaseModel):
    source: str
    url: str = ""
    text: str


class RetrievalEngine:
    """Zero-key academic search (arXiv/Crossref/Semantic Scholar), PDF+vision fetch, and compaction."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient,
        decision_engine: DecisionEngine,
        upstream: IgnisClient | None = None,
    ) -> None:
        self._settings = settings
        self._client = http_client
        self._decisions = decision_engine
        self._upstream = upstream

    async def search_academic(self, query: str, *, max_results: int = 4) -> list[CandidatePassage]:
        arxiv_res, crossref_res, s2_res = await asyncio.gather(
            self._search_arxiv(query, max_results=max_results),
            self._search_crossref(query, max_results=max_results),
            self._search_semantic_scholar(query, max_results=max_results),
        )
        # Interleave sources so Semantic Scholar is not crowded out by arXiv+Crossref,
        # and stably prioritize records that actually include abstracts/findings over title-only stubs.
        interleaved: list[CandidatePassage] = []
        for idx in range(max_results):
            for bucket in (arxiv_res, s2_res, crossref_res):
                if idx < len(bucket):
                    interleaved.append(bucket[idx])
        if self._settings.web_search_provider != "none":
            interleaved.extend(await self._search_web_pluggable(query, max_results=max_results))
        interleaved.sort(key=lambda c: len(c.text) < 260)
        return interleaved[: max_results * 2]

    async def _search_arxiv(self, query: str, *, max_results: int = 4) -> list[CandidatePassage]:
        try:
            resp = await self._client.get(
                "https://export.arxiv.org/api/query",
                params={"search_query": f"all:{query}", "start": 0, "max_results": max_results},
                timeout=8.0,
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
        except (httpx.HTTPError, ET.ParseError):
            return []

        ns = {"atom": "http://www.w3.org/2005/Atom"}
        out: list[CandidatePassage] = []
        for entry in root.findall("atom:entry", ns):
            title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
            summary = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip()
            url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
            published = (entry.findtext("atom:published", default="", namespaces=ns) or "")[:10]
            arxiv_id = url.rsplit("/", 1)[-1] if url else "arxiv"
            authors = [
                (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
                for a in entry.findall("atom:author", ns)[:3]
            ]
            auth_str = f"Authors: {', '.join(a for a in authors if a)}. " if any(authors) else ""
            if title or summary:
                out.append(
                    CandidatePassage(
                        source=f"arxiv:{arxiv_id} ({published})",
                        url=url,
                        text=f"{auth_str}{re.sub(r'\\s+', ' ', title)} — {re.sub(r'\\s+', ' ', summary)[:1100]}",
                    )
                )
        return out

    async def _search_crossref(self, query: str, *, max_results: int = 4) -> list[CandidatePassage]:
        try:
            resp = await self._client.get(
                "https://api.crossref.org/works",
                params={"query": query, "rows": max_results},
                headers={"User-Agent": "local-harness-api/0.1 (mailto:local@localhost)"},
                timeout=8.0,
            )
            resp.raise_for_status()
            items = resp.json().get("message", {}).get("items", [])
        except (httpx.HTTPError, ValueError):
            return []

        with_abs: list[CandidatePassage] = []
        stubs: list[CandidatePassage] = []
        for item in items:
            doi = item.get("DOI", "")
            titles = item.get("title") or [""]
            title_clean = html.unescape(html.unescape(titles[0] or "")).strip()
            raw_abs = re.sub(r"<[^>]+>", "", item.get("abstract") or "")
            abstract = re.sub(r"\s+", " ", html.unescape(html.unescape(raw_abs))).strip()
            year = ""
            parts = (item.get("issued") or {}).get("date-parts") or [[]]
            if parts and parts[0]:
                year = str(parts[0][0])
            authors = [
                " ".join(p for p in (a.get("given", ""), a.get("family", "")) if p)
                for a in (item.get("author") or [])[:3]
            ]
            auth_str = f"Authors: {', '.join(a for a in authors if a)}. " if any(authors) else ""
            venue = html.unescape((item.get("container-title") or [""])[0] or "").strip()
            venue_str = f" [{venue}]" if venue else ""
            text = f"{auth_str}{title_clean} ({year}){venue_str}. {abstract[:900]}".strip()
            cand = CandidatePassage(
                source=f"doi:{doi}" if doi else f"crossref:{title_clean[:40]}",
                url=item.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
                text=text,
            )
            (with_abs if abstract else stubs).append(cand)
        return [*with_abs, *stubs]

    async def _search_semantic_scholar(
        self, query: str, *, max_results: int = 4
    ) -> list[CandidatePassage]:
        try:
            resp = await self._client.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                params={
                    "query": query,
                    "limit": max_results,
                    "fields": "title,year,abstract,url,externalIds",
                },
                timeout=8.0,
            )
            resp.raise_for_status()
            papers = resp.json().get("data") or []
        except (httpx.HTTPError, ValueError):
            return []

        out: list[CandidatePassage] = []
        for p in papers:
            title = p.get("title") or ""
            abstract = (p.get("abstract") or "")[:1000]
            year = p.get("year") or ""
            ext = p.get("externalIds") or {}
            src = f"arxiv:{ext['ArXiv']}" if ext.get("ArXiv") else f"s2:{title[:40]} ({year})"
            out.append(
                CandidatePassage(
                    source=src,
                    url=p.get("url") or "",
                    text=f"{title} ({year}). {abstract}".strip(),
                )
            )
        return out

    async def _search_web_pluggable(
        self, query: str, *, max_results: int = 4
    ) -> list[CandidatePassage]:
        """Optional web search backend configured via WEB_SEARCH_PROVIDER in .env."""
        provider = self._settings.web_search_provider
        api_key = (
            self._settings.web_search_api_key.get_secret_value()
            if self._settings.web_search_api_key
            else ""
        )
        try:
            if provider == "searxng" and self._settings.searxng_url:
                resp = await self._client.get(
                    f"{self._settings.searxng_url.rstrip('/')}/search",
                    params={"q": query, "format": "json"},
                    timeout=10.0,
                )
                resp.raise_for_status()
                return [
                    CandidatePassage(
                        source=f"web:{r.get('title', 'result')[:50]}",
                        url=r.get("url", ""),
                        text=f"{r.get('title', '')}: {r.get('content', '')[:800]}",
                    )
                    for r in (resp.json().get("results") or [])[:max_results]
                ]
            if provider == "tavily" and api_key:
                resp = await self._client.post(
                    "https://api.tavily.com/search",
                    json={"api_key": api_key, "query": query, "max_results": max_results},
                    timeout=12.0,
                )
                resp.raise_for_status()
                return [
                    CandidatePassage(
                        source=f"web:{r.get('title', 'result')[:50]}",
                        url=r.get("url", ""),
                        text=f"{r.get('title', '')}: {r.get('content', '')[:1000]}",
                    )
                    for r in (resp.json().get("results") or [])[:max_results]
                ]
        except (httpx.HTTPError, ValueError):
            return []
        return []

    async def fetch_document(
        self,
        source: str,
        *,
        max_pages: int = 8,
    ) -> list[CandidatePassage]:
        """Fetch an HTTP(S) URL/PDF or read a local PDF/text document cleanly."""
        if source.startswith(("http://", "https://")):
            try:
                resp = await self._client.get(source, follow_redirects=True, timeout=20.0)
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                return [CandidatePassage(source=source, url=source, text=f"Fetch error: {exc}")]

            ctype = resp.headers.get("content-type", "").lower()
            if "pdf" in ctype or source.lower().endswith(".pdf"):
                return await self._extract_pdf_bytes(resp.content, source, max_pages=max_pages)

            text = re.sub(
                r"<script[^>]*>.*?</script>", " ", resp.text, flags=re.DOTALL | re.IGNORECASE
            )
            text = re.sub(
                r"<style[^>]*>.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE
            )
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
            chunks = [text[i : i + 1800] for i in range(0, min(len(text), 9000), 1800)]
            return [
                CandidatePassage(source=f"{source} (chunk {idx + 1})", url=source, text=chunk)
                for idx, chunk in enumerate(chunks)
                if chunk
            ]

        path = Path(source).expanduser().resolve()
        if not path.is_file():
            return []
        if path.suffix.lower() == ".pdf":
            return await self._extract_pdf_bytes(path.read_bytes(), str(path), max_pages=max_pages)

        raw = path.read_text(encoding="utf-8", errors="replace")[:9000]
        chunks = [raw[i : i + 1800] for i in range(0, len(raw), 1800)]
        return [
            CandidatePassage(source=f"{path.name} (part {idx + 1})", text=chunk)
            for idx, chunk in enumerate(chunks)
            if chunk.strip()
        ]

    async def _extract_pdf_bytes(
        self, data: bytes, label: str, *, max_pages: int = 8
    ) -> list[CandidatePassage]:
        passages: list[CandidatePassage] = []
        vision_pages_used = 0
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            for idx in range(min(len(doc), max_pages)):
                page = doc[idx]
                text = page.get_text("text").strip()
                # Optional Ignis host-vision fallback for scanned/equation-heavy low-text pages
                if (
                    len(text) < 120
                    and self._settings.vision_pdf_fallback
                    and self._upstream is not None
                    and vision_pages_used < 4
                ):
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
                    png_b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
                    transcribed = await self._transcribe_page_with_vision(png_b64)
                    if transcribed:
                        text = f"{text}\n[Vision extract]\n{transcribed}".strip()
                        vision_pages_used += 1
                if text:
                    passages.append(
                        CandidatePassage(
                            source=f"{label} (p. {idx + 1})",
                            url=label if label.startswith("http") else "",
                            text=text[:2000],
                        )
                    )
        return passages

    async def _transcribe_page_with_vision(self, png_b64: str) -> str:
        if self._upstream is None:
            return ""
        try:
            res = await self._upstream.complete_chat(
                {
                    "enable_thinking": False,
                    "max_tokens": 800,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": (
                                        "Transcribe all equations, tables, and key technical text "
                                        "from this page verbatim in Markdown/LaTeX."
                                    ),
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{png_b64}"},
                                },
                            ],
                        }
                    ],
                },
                priority=LanePriority.INTERACTIVE,
                preserve_thinking=False,
            )
            return res.content.strip()
        except (httpx.HTTPError, RuntimeError, ValueError):
            return ""

    async def filter_and_store(
        self,
        ws: RunWorkspace,
        query: str,
        candidates: list[CandidatePassage],
        *,
        task_id: str | None = None,
        max_keep: int = 6,
    ) -> list[EvidenceItem]:
        """Filter candidate passages via one batched DecisionEngine call and append to evidence_store.json."""
        existing_raw: list[dict[str, Any]] = ws.read_json(ws.evidence_path, default=[]) or []
        existing = [EvidenceItem.model_validate(item) for item in existing_raw]
        seen_sources = {item.source for item in existing}
        candidates = [c for c in candidates if c.source not in seen_sources]
        if not candidates:
            return existing

        trimmed = candidates[:6]
        state_blocks = [
            f"[{i}] SOURCE: {c.source}\nEXCERPT: {c.text[:700]}" for i, c in enumerate(trimmed)
        ]
        state = f"QUERY: {query}\n\nCANDIDATES:\n" + "\n\n".join(state_blocks)
        questions: dict[str, Any] = {
            f"keep_{i}": NoulQ(
                instructions=(
                    f"Is candidate [{i}] directly relevant and factually useful for answering QUERY?"
                )
            )
            for i in range(len(trimmed))
        }

        res = await self._decisions.decide(
            state,
            questions,
            task_id=task_id,
            stage="retrieval_filter",
            escalate_dead_band=False,
        )

        scored: list[tuple[float, CandidatePassage]] = []
        for i, cand in enumerate(trimmed):
            keep_p = res.answers[f"keep_{i}"].noul or 0.0
            if keep_p >= 0.45:
                scored.append((keep_p, cand))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        next_num = len(existing) + 1
        added: list[EvidenceItem] = []
        for _, cand in scored[:max_keep]:
            item = EvidenceItem(
                id=f"E{next_num}",
                source=cand.source,
                url=cand.url,
                excerpt=cand.text[:1400],
            )
            existing.append(item)
            added.append(item)
            next_num += 1

        ws.write_json(ws.evidence_path, [e.model_dump() for e in existing])
        return added
