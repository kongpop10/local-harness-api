from pathlib import Path

import httpx
import pymupdf
import respx

from harness.config import Settings
from harness.decisions import CascadeDecisionBackend
from harness.lane_scheduler import LaneScheduler
from harness.retrieval import RetrievalEngine
from harness.workspace import RunWorkspace

_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.99999v1</id>
    <published>2024-01-15T00:00:00Z</published>
    <title>Torsional Alfven Waves in Conducting Outer Cores</title>
    <summary>We derive omega^2 = k^2 v_A^2 - i omega eta k^2 for finite conductivity sigma.</summary>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2402.11111v1</id>
    <published>2024-02-01T00:00:00Z</published>
    <title>Unrelated Cooking Recipes</title>
    <summary>How to bake sourdough bread in 4 steps.</summary>
  </entry>
</feed>
"""


@respx.mock
async def test_arxiv_search_and_decision_plane_compaction(tmp_path: Path) -> None:
    respx.get("https://export.arxiv.org/api/query").mock(
        return_value=httpx.Response(200, text=_ARXIV_XML)
    )
    respx.get("https://api.crossref.org/works").mock(
        return_value=httpx.Response(200, json={"message": {"items": []}})
    )
    respx.get("https://api.semanticscholar.org/graph/v1/paper/search").mock(
        return_value=httpx.Response(200, json={"data": []})
    )
    respx.post("http://127.0.0.1:8080/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={
                "answers": {
                    "keep_0": {"type": "noul", "noul": 0.94},
                    "rel_0": {"type": "score", "score": 2.9, "confidence": 0.92},
                    "keep_1": {"type": "noul", "noul": 0.05},
                    "rel_1": {"type": "score", "score": 0.1, "confidence": 0.95},
                }
            },
        )
    )

    cfg = Settings(data_dir=tmp_path, jev_api_token=None, jev_env_file=None, privacy_local_only=True)
    sched = LaneScheduler(cfg)
    ws = RunWorkspace(tmp_path, task_id="ret_test").ensure()

    async with httpx.AsyncClient() as client:
        engine = CascadeDecisionBackend(cfg, client, sched)
        ret = RetrievalEngine(cfg, client, engine)
        cands = await ret.search_academic("torsional Alfven waves", max_results=2)
        assert len(cands) == 2
        kept = await ret.filter_and_store(ws, "torsional Alfven waves", cands, task_id=ws.task_id)

    assert len(kept) == 1
    assert kept[0].id == "E1"
    assert "2401.99999v1" in kept[0].source
    stored = ws.read_json(ws.evidence_path)
    assert len(stored) == 1


async def test_local_pdf_extraction(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Equation 12: v_A = B0 / sqrt(mu0 * rho) for torsional Alfven waves.")
    doc.save(pdf_path)
    doc.close()

    cfg = Settings(data_dir=tmp_path, jev_api_token=None, jev_env_file=None, vision_pdf_fallback=False)
    sched = LaneScheduler(cfg)
    async with httpx.AsyncClient() as client:
        engine = CascadeDecisionBackend(cfg, client, sched)
        ret = RetrievalEngine(cfg, client, engine)
        cands = await ret.fetch_document(str(pdf_path))

    assert len(cands) == 1
    assert "Equation 12" in cands[0].text


@respx.mock
async def test_search_academic_prioritizes_abstracts_and_unescapes_html(tmp_path: Path) -> None:
    respx.get("https://export.arxiv.org/api/query").mock(
        return_value=httpx.Response(200, text="<feed xmlns='http://www.w3.org/2005/Atom'/>")
    )
    respx.get("https://api.crossref.org/works").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "DOI": "10.1000/stub-only",
                            "title": ["Title-Only Stub Without Abstract"],
                            "issued": {"date-parts": [[2016]]},
                        },
                        {
                            "DOI": "10.1000/full-abs",
                            "title": ["Torsional Alfv&#233;n Waves"],
                            "abstract": "<p>We model Alfv&amp;#233;n eigenmodes in Earth's outer core "
                            "with viscosity, inner core coupling, and mantle conductivity. "
                            "Our 3D simulations quantify angular momentum transfer and decay rates "
                            "across a wide range of magnetic diffusivity and viscosity parameters.</p>",
                            "issued": {"date-parts": [[2025]]},
                        },
                    ]
                }
            },
        )
    )
    respx.get("https://api.semanticscholar.org/graph/v1/paper/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "title": "Semantic Scholar Core Waves",
                        "year": 2023,
                        "abstract": "Detailed observational analysis of 6-year torsional oscillations "
                        "in Earth's fluid outer core inferred from satellite geomagnetic field models "
                        "showing outward propagation from the tangent cylinder to the equator.",
                        "url": "https://semanticscholar.org/paper/1",
                        "externalIds": {"ArXiv": "2301.12345"},
                    }
                ]
            },
        )
    )

    cfg = Settings(data_dir=tmp_path, jev_api_token=None, jev_env_file=None, privacy_local_only=True)
    sched = LaneScheduler(cfg)
    async with httpx.AsyncClient() as client:
        engine = CascadeDecisionBackend(cfg, client, sched)
        ret = RetrievalEngine(cfg, client, engine)
        cands = await ret.search_academic("torsional Alfven waves", max_results=2)

    assert len(cands) == 3
    # Both substantive abstract records must rank ahead of the title-only Crossref stub
    assert cands[-1].source == "doi:10.1000/stub-only"
    full_crossref = next(c for c in cands if c.source == "doi:10.1000/full-abs")
    assert "Alfvén" in full_crossref.text
    assert "&#233;" not in full_crossref.text


@respx.mock
async def test_citation_only_verifier_passes_full_excerpt_and_skips_exec_check(
    tmp_path: Path,
) -> None:
    import json

    from harness.constraint_compiler import ConstraintContract, SoftConstraint
    from harness.sandbox import BwrapSandbox
    from harness.upstream import IgnisClient
    from harness.verifier import DualVerifier

    seen_payloads: list[dict] = []

    def _sysone(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={"answers": {k: {"type": "noul", "noul": 0.96} for k in body["questions"]}},
        )

    respx.post("http://127.0.0.1:8080/v1/systemone").mock(side_effect=_sysone)

    cfg = Settings(data_dir=tmp_path, jev_api_token=None, jev_env_file=None, privacy_local_only=True)
    sched = LaneScheduler(cfg)
    ws = RunWorkspace(tmp_path, task_id="cite_ver_test").ensure()
    long_excerpt = ("A" * 650) + " Achieves 5x speedup over beam search."
    ws.write_json(
        ws.evidence_path,
        [{"id": "E1", "source": "arxiv:2203.16487", "url": "https://arxiv.org/abs/2203.16487", "excerpt": long_excerpt}],
    )
    ws.write_artifact("SpecDec achieves 5x speedup over beam search [E1].")

    contract = ConstraintContract(
        soft_constraints=[SoftConstraint(id="summarize", rule="Summarize speedup")],
        requires_citations=True,
        requires_science_script=False,
    )

    async with httpx.AsyncClient() as client:
        engine = CascadeDecisionBackend(cfg, client, sched)
        upstream = IgnisClient(cfg, client, sched)
        verifier = DualVerifier(BwrapSandbox(cfg), engine, upstream, sched)
        report = await verifier.verify(
            ws,
            "Summarize speculative decoding papers.",
            contract,
            raw_tool_logs=["TOOL search_academic (err=False):\n{}"],
            task_id=ws.task_id,
        )

    assert report.allow_exit is True
    assert len(seen_payloads) == 1
    body = seen_payloads[0]
    assert "task_actually_finished" not in body["questions"]
    assert "cite_E1" in body["questions"]
    # Full excerpt past char 500 must be present in Gate 2 state
    assert "Achieves 5x speedup over beam search." in body["state"]
