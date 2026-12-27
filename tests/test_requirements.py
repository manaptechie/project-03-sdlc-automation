"""Requirements-first workflow tests, including preservation of the Step 1 contract."""
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from sdlc.agents.base import LLMResponseError
from sdlc.agents.refinement import RefinementAgent
from sdlc.agents.requirements import requirement_context, requirement_id
from sdlc.agents.user_story import UserStoryAgent
from sdlc.agents.test_case import TestCaseAgent
from sdlc.models import UserStory
from sdlc.coverage import compute_coverage, compute_requirement_coverage
from sdlc.llm import MockLLM
from sdlc.memory import ShortTermMemory

ROOT = Path(__file__).resolve().parents[1]


class ScriptedLLM:
    def __init__(self, response):
        self.response, self.calls = response, 0

    def complete(self, *args, **kwargs):
        self.calls += 1
        return json.dumps(self.response)


def ingest_review(coord):
    coord.ingest_file("sample_docs/requirements_review.md", "PRD")
    return coord.extract_requirements(filters={"doc": "requirements_review.md"})


def test_extracts_four_categories_with_original_evidence(coord):
    report = ingest_review(coord)
    assert len(report.requirements) == 13
    assert {r.category for r in report.requirements} == {"functional", "non_functional", "business_rule", "constraint"}
    chunks = {c.id: c for c in coord.store.chunks}
    assert report.scope.all_selected_chunks_processed
    for requirement in report.requirements:
        assert requirement.id.startswith("REQ-") and len(requirement.id) == 68
        for source in requirement.sources:
            chunk = chunks[source.chunk_id]
            assert source.doc == "requirements_review.md" and source.doc_type == "PRD"
            assert source.doc_id == chunk.metadata["doc_id"]
            assert source.section and source.page is None
            assert requirement.text in source.evidence in chunk.text
            assert source.chunk_id in report.citations
    text = {r.text for r in report.requirements}
    assert "FR-105: The system shall." in text
    assert "FR-103: The system must allow guest checkout." in text
    assert "FR-104: The system must not allow guest checkout." in text


def test_analysis_reports_all_issue_types_without_rewriting(coord):
    report = ingest_review(coord)
    before = [r.model_dump() for r in report.requirements]
    assert {f.kind for f in report.findings} == {"ambiguous", "incomplete", "conflicting", "duplicate"}
    assert all(f.status == "needs_review" for f in report.findings)
    ids = {r.id for r in report.requirements}
    assert all(set(f.requirement_ids).issubset(ids) for f in report.findings)
    analyzed = coord.analyze_requirements(report.requirements)
    assert before == [r.model_dump() for r in analyzed["requirements"]]
    assert before == [r.model_dump() for r in report.requirements]


def test_requirement_ids_stable_across_reextraction_reingestion_and_query(coord):
    first = coord.extract_requirements(analyze=False)
    ids = {r.id for r in first.requirements}
    old_chunks = {source.chunk_id for r in first.requirements for source in r.sources}
    assert ids == {r.id for r in coord.extract_requirements(analyze=False).requirements}
    coord.ingest_file("sample_docs/sample_brd.md")
    again = coord.extract_requirements(analyze=False)
    assert ids == {r.id for r in again.requirements}
    assert not old_chunks.intersection(s.chunk_id for r in again.requirements for s in r.sources)
    queried = coord.extract_requirements("login", k=1, mode="query", analyze=False)
    assert {r.id for r in queried.requirements}.issubset(ids)
    assert queried.scope.mode == "query" and not queried.scope.all_selected_chunks_processed


def test_requirement_id_ignores_classification_and_whitespace_but_keeps_document_identity():
    assert requirement_id("doc-a", "Login", "The system must login.") == requirement_id("doc-a", "Login", "The  system must login.")
    assert requirement_id("doc-a", "Login", "The system must login.") != requirement_id("doc-b", "Login", "The system must login.")
    assert requirement_id("doc-a", "Login", "The system must login.") != requirement_id("doc-a", "Login", "The system must not login.")


def test_document_mode_ignores_top_k_and_covers_every_chunk(coord, tmp_path):
    document = tmp_path / "many_sections.md"
    document.write_text("\n".join(f"## Section {i}\nFR-{i}: The system must export module{i} records."
                                  for i in range(15)), encoding="utf-8")
    coord.ingest_file(document, "Other")
    report = coord.extract_requirements(k=1, filters={"doc": document.name}, analyze=False)
    assert len(report.requirements) == 15
    assert report.scope.chunks_processed == report.scope.selected_document_chunks == 15
    assert report.scope.all_selected_chunks_processed
    queried = coord.extract_requirements("module14", k=1, filters={"doc": document.name}, mode="query", analyze=False)
    assert len(queried.requirements) == queried.scope.chunks_processed == 1
    assert "module14" in queried.requirements[0].text


def test_same_wording_different_documents_has_distinct_ids_and_duplicate_finding(coord, tmp_path):
    path = tmp_path / "copy.md"
    path.write_text("## Rules\nFR-1: The system must export loan statements.", encoding="utf-8")
    coord.ingest_file(path, name="a-b.md")
    coord.ingest_file(path, name="a_b.md")
    report = coord.extract_requirements(filters={"doc_type": "BRD"})
    copies = [r for r in report.requirements if "export loan statements" in r.text]
    assert len(copies) == 2 and copies[0].id != copies[1].id
    assert any(f.kind == "duplicate" and set(f.requirement_ids) == {r.id for r in copies} for f in report.findings)


def test_overlap_does_not_create_false_duplicate_findings(coord, tmp_path):
    coord.s.chunk_words, coord.s.chunk_overlap = 16, 8
    path = tmp_path / "overlap.md"
    path.write_text("## Rules\nThis background paragraph provides ordinary context to all readers. "
                    "FR-1: The system must export loan statements. "
                    "Additional background explains document organization and contains ordinary descriptive prose for training readers.", encoding="utf-8")
    coord.ingest_file(path)
    report = coord.extract_requirements(filters={"doc": path.name})
    assert len(report.requirements) == 1
    requirement = report.requirements[0]
    assert len(requirement.sources) >= 2
    assert len({s.start_word for s in requirement.sources}) == 1
    assert not any(f.kind == "duplicate" for f in report.findings)


def test_identical_original_occurrences_are_retained_and_reported(coord, tmp_path):
    path = tmp_path / "repeated.md"
    sentence = "FR-1: The system must export loan statements."
    path.write_text(f"## Rules\n{sentence} {sentence}", encoding="utf-8")
    coord.ingest_file(path)
    report = coord.extract_requirements(filters={"doc": path.name})
    assert len(report.requirements) == 1
    assert report.requirements[0].text == sentence
    assert len({s.start_word for s in report.requirements[0].sources}) == 2
    assert any(f.kind == "duplicate" and f.detector == "rule" for f in report.findings)


@pytest.mark.parametrize("candidate", [
    {"text": "Invented behavior", "evidence": "Invented behavior", "category": "functional"},
    {"text": "register users", "evidence": "The system must encrypt all personal data at rest and in transit.", "category": "functional"},
])
def test_unsupported_excerpts_are_rejected_with_notes(coord, candidate):
    coord.llm = ScriptedLLM({"requirements": [candidate]})
    report = coord.extract_requirements("login", k=1, mode="query", analyze=False)
    assert not report.requirements
    assert any("Rejected unsupported" in note for note in report.notes)


@pytest.mark.parametrize("response", [
    {"requirements": "invalid"}, {"requirements": [{"text": "x"}]},
    {"requirements": [{"text": "x", "evidence": "x", "category": "made-up"}]},
    {"requirements": [{"text": " ", "evidence": "x", "category": "functional"}]},
])
def test_extraction_schema_retries_then_fails(coord, response):
    coord.llm = ScriptedLLM(response)
    with pytest.raises(LLMResponseError):
        coord.extract_requirements("login", k=1, mode="query")
    assert coord.llm.calls == 2


def test_analysis_rejects_hallucinated_references_and_retains_originals(coord):
    requirements = coord.extract_requirements(analyze=False).requirements
    before = deepcopy(requirements)
    coord.llm = ScriptedLLM({"findings": [{"kind": "conflicting", "requirement_ids": [requirements[0].id, "REQ-unknown"],
                                          "description": "Unsupported issue"}]})
    result = coord.analyze_requirements(requirements)
    assert result["findings"] == [] and result["notes"]
    assert requirements == before


def test_cross_batch_conflicts_are_reviewed(coord, tmp_path):
    coord.s.context_char_budget = 1800
    path = tmp_path / "conflict.md"
    path.write_text("## A\nFR-1: The system must allow guest checkout.\n"
                    "## B\nFR-2: The system must export invoices.\n"
                    "## C\nFR-3: The system must not allow guest checkout.", encoding="utf-8")
    coord.ingest_file(path)
    report = coord.extract_requirements(filters={"doc": path.name})
    assert len(report.requirements) == 3
    ids = {r.id for r in report.requirements if "guest checkout" in r.text}
    assert any(f.kind == "conflicting" and set(f.requirement_ids) == ids for f in report.findings)


def test_complete_generation_preserves_all_requirements_and_reports_story_cap(coord):
    run = coord.run(mode="document", max_stories=2)
    assert len(run.requirements) == 11
    assert len(run.stories) == 2
    assert run.scope.all_selected_chunks_processed
    cov = run.requirement_coverage
    assert cov["requirements_total"] == 11
    assert cov["requirements_with_stories"] == cov["requirements_with_tests"] == 2
    assert len(cov["requirements_without_stories"]) == len(cov["requirements_without_tests"]) == 9
    assert any("max_stories" in note for note in run.notes)
    assert cov["semantic_verification"] == {"status": "not_performed", "percent": None}
    assert coord.load_run(run.run_id) == run


def test_links_are_explicit_and_consistent_from_requirements_to_tests(coord):
    run = coord.run("loan login", max_stories=4)
    reqs = {r.id for r in run.requirements}
    stories = {s.id: s for s in run.stories}
    for story in run.stories:
        assert set(story.requirement_ids).issubset(reqs)
        assert len(story.criterion_ids) == len(story.criterion_requirement_ids) == len(story.acceptance_criteria)
        assert set(story.requirement_ids) == {rid for ids in story.criterion_requirement_ids for rid in ids}
    for case in run.test_cases:
        story = stories[case.story_id]
        assert set(case.requirement_ids) == {rid for i in case.covers for rid in story.criterion_requirement_ids[i]}
        assert set(case.criterion_ids) == {story.criterion_ids[i] for i in case.covers}
    rows = run.requirement_coverage["traceability"]
    assert all(row["all_mapped_criteria_tested"] for row in rows if row["story_ids"])


def test_requirement_coverage_rejects_invalid_or_tampered_test_links(coord):
    run = coord.run("login", max_stories=1)
    case = run.test_cases[0].model_copy(update={"requirement_ids": ["REQ-unrelated"]})
    cov = compute_requirement_coverage(run.requirements, run.stories, [case])
    assert cov["requirements_with_stories"] == 1
    assert cov["requirements_with_tests"] == 0
    assert compute_coverage(run.stories, [case])["criteria_covered"] == 0
    for updates in [{"steps": []}, {"criterion_ids": ["AC-other"]}, {"story_id": "US-orphan"}]:
        bad = run.test_cases[0].model_copy(update=updates)
        assert compute_requirement_coverage(run.requirements, run.stories, [bad])["requirements_with_tests"] == 0


def test_no_case_gives_requirement_test_coverage_without_matching_story(coord):
    run = coord.run("login", max_stories=1)
    cov = compute_requirement_coverage(run.requirements, [], run.test_cases)
    assert cov["requirements_with_tests"] == cov["requirements_with_stories"] == 0
    assert compute_requirement_coverage([], [], [])["test_percent"] == 0


def test_requirement_coverage_validates_story_source_links(coord):
    run = coord.run("login", max_stories=1)
    bad = run.stories[0].model_copy(update={"sources": ["unrelated-chunk"]})
    cov = compute_requirement_coverage(run.requirements, [bad], run.test_cases)
    assert cov["requirements_with_stories"] == cov["requirements_with_tests"] == 0


def test_story_generation_cannot_omit_or_invent_requirement_links(coord):
    requirements = coord.extract_requirements(analyze=False).requirements[:1]
    context, labels = requirement_context(requirements)
    valid = MockLLM._requirement_stories({"requirements": [
        {"id": requirements[0].id, "text": requirements[0].text, "sources": ["S1"]}], "max_items": 1})
    missing = deepcopy(valid)
    del missing["stories"][0]["requirement_ids"]
    agent = UserStoryAgent(ScriptedLLM(missing), ShortTermMemory(), coord.long)
    with pytest.raises(LLMResponseError):
        agent.run(context, labels, 1, "login", requirements=requirements)
    invented = deepcopy(valid)
    invented["stories"][0]["requirement_ids"] = ["REQ-invented"]
    invented["stories"][0]["criterion_requirement_ids"] = [["REQ-invented"], ["REQ-invented"]]
    agent = UserStoryAgent(ScriptedLLM(invented), ShortTermMemory(), coord.long)
    assert agent.run(context, labels, 1, "login", requirements=requirements) == []


@pytest.mark.parametrize("field", ["requirement_ids", "criterion_ids", "criterion_requirement_ids"])
def test_refinement_cannot_rewrite_traceability(coord, field):
    run = coord.run("login", max_stories=1)
    story = run.stories[0]
    proposal = story.model_dump()
    if field == "criterion_ids":
        proposal[field] = ["AC-other-1", "AC-other-2"]
    else:
        proposal["requirement_ids"] = ["REQ-other"]
        proposal["criterion_requirement_ids"] = [["REQ-other"], ["REQ-other"]]
    response = {"stories": [proposal], "added_test_cases": []}
    agent = RefinementAgent(ScriptedLLM(response), ShortTermMemory(), coord.long)
    revised, extra, notes = agent.run(run.stories, run.test_cases, [], "context")
    assert revised == run.stories and not extra and notes


def test_query_generation_and_extraction_use_matching_scope(coord):
    extracted = coord.extract_requirements("login", k=1, mode="query", analyze=False)
    run = coord.run("login", k=1, max_stories=2)
    assert {r.id for r in extracted.requirements} == {r.id for r in run.requirements}
    assert run.scope.mode == "query" and run.scope.chunks_processed == 1


def test_legacy_runs_without_new_artifacts_remain_readable(coord):
    run = coord.run("login", max_stories=1)
    data = run.model_dump()
    for field in ["requirements", "findings", "requirement_coverage", "scope"]:
        data.pop(field)
    for story in data["stories"]:
        for field in ["requirement_ids", "criterion_ids", "criterion_requirement_ids"]:
            story.pop(field)
    for case in data["test_cases"]:
        case.pop("requirement_ids")
        case.pop("criterion_ids")
    data["run_id"] = "01234567"
    (coord.s.data_dir / "runs" / "01234567.json").write_text(json.dumps(data), encoding="utf-8")
    restored = coord.load_run("01234567")
    assert not restored.requirements and restored.requirement_coverage == {} and restored.scope is None
    assert restored.stories and restored.test_cases


@pytest.mark.parametrize("payload", [
    {"mode": "query"}, {"mode": "query", "query": " "}, {"mode": "document", "query": "login"},
    {"mode": "typo"}, {"mode": "document", "k": 0}, {"doc_type": "unknown"}, {"analyze": "false"},
])
def test_extraction_api_validates_scope(client, payload):
    assert client.post("/requirements/extract", json=payload).status_code == 422


def test_requirement_api_analysis_and_generation_exports(client, coord):
    coord.ingest_file("sample_docs/requirements_review.md", "PRD")
    response = client.post("/requirements/extract", json={"doc": "requirements_review.md"})
    assert response.status_code == 200
    report = response.json()
    assert report["scope"]["mode"] == "document" and len(report["requirements"]) == 13
    analysis = client.post("/requirements/analyze", json={"requirements": report["requirements"]})
    assert analysis.status_code == 200
    assert analysis.json()["requirements"] == report["requirements"]
    generated = client.post("/generate", json={"mode": "document", "doc": "requirements_review.md", "max_stories": 2})
    assert generated.status_code == 200
    run = generated.json()
    assert len(run["requirements"]) == 13 and run["requirement_coverage"]["requirements_with_stories"] == 2
    for kind, expected in [("requirements", "evidence"), ("findings", "description"),
                           ("traceability", "requirement_id"), ("stories", "criterion_requirement_ids"),
                           ("test_cases", "criterion_ids")]:
        exported = client.get(f"/runs/{run['run_id']}/export/{kind}")
        assert exported.status_code == 200 and expected in exported.text
    assert client.get(f"/runs/{run['run_id']}").json() == run


def test_analysis_api_rejects_empty_or_malformed_requirements(client):
    for requirements in [[], [{"id": "REQ-x"}], "invalid"]:
        assert client.post("/requirements/analyze", json={"requirements": requirements}).status_code == 422


def test_requirement_api_surfaces_bad_provider_responses(client, coord):
    coord.llm = ScriptedLLM({"requirements": "bad"})
    assert client.post("/requirements/extract", json={"mode": "query", "query": "login", "k": 1}).status_code == 502


def test_cli_extract_analyze_generate_and_original_commands(tmp_path):
    env = os.environ | {"DATA_DIR": str(tmp_path / "data"), "LLM_PROVIDER": "mock",
                        "HUGGINGFACE_EMBEDDING_MODEL": "test-dim-4096",
                        "PYTHONIOENCODING": "utf-8"}
    def cli(*args):
        result = subprocess.run([sys.executable, "-c", "from tests.conftest import offline_cli; offline_cli()", *args],
                                cwd=ROOT, env=env,
                                capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert result.returncode == 0, result.stderr
        return result.stdout
    assert "chunks" in cli("ingest", "sample_docs/requirements_review.md", "--type", "PRD")
    report = json.loads(cli("extract", "--doc", "requirements_review.md"))
    assert len(report["requirements"]) == 13
    report_file = tmp_path / "requirements.json"
    report_file.write_text(json.dumps(report), encoding="utf-8")
    analyzed = json.loads(cli("analyze", str(report_file)))
    assert analyzed["requirements"] == report["requirements"] and analyzed["findings"]
    generated = json.JSONDecoder().raw_decode(cli("generate", "--mode", "document", "--max-stories", "2"))[0]
    assert len(generated["requirements"]) == 13 and len(generated["stories"]) == 2
    assert json.JSONDecoder().raw_decode(cli("generate", "guest", "--max-stories", "1"))[0]["scope"]["mode"] == "query"
    queried = json.loads(cli("extract", "guest", "--mode", "query", "--k", "1", "--no-analyze"))
    assert queried["findings"] == [] and queried["scope"]["chunks_processed"] == 1


@pytest.mark.parametrize("extension", [".txt", ".md", ".docx", ".pdf"])
def test_requirements_from_each_supported_document_format(coord, tmp_path, extension):
    path = tmp_path / ("format" + extension)
    text = "FR-1: The system must export loan statements."
    if extension == ".docx":
        from docx import Document
        document = Document()
        document.add_heading("Requirements", level=1)
        document.add_paragraph(text)
        document.save(path)
    elif extension == ".pdf":
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
        writer = PdfWriter()
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
        with path.open("wb") as file:
            writer.write(file)
    else:
        path.write_text(text, encoding="utf-8")
    coord.ingest_file(path, "Other")
    report = coord.extract_requirements(filters={"doc": path.name}, analyze=False)
    assert len(report.requirements) == 1 and report.requirements[0].text == text
    assert report.requirements[0].sources[0].page == (1 if extension == ".pdf" else None)


def test_document_refinement_uses_bounded_groups_and_unique_test_ids(coord, tmp_path):
    class Gaps(MockLLM):
        refinement_calls = 0
        def _tests(self, prompt, payload):
            return {"test_cases": []}
        def _refine(self, prompt, payload):
            self.refinement_calls += 1
            context = prompt.split("CONTEXT:", 1)[1].split("INPUT_JSON:", 1)[0]
            assert len(context.strip()) <= coord.s.context_char_budget
            return super()._refine(prompt, payload)
    coord.s.context_char_budget = 1800
    coord.llm = Gaps()
    path = tmp_path / "batched.md"
    path.write_text("\n".join(f"## Section {i}\nFR-{i}: The system must export module{i} statements."
                                  for i in range(6)), encoding="utf-8")
    coord.ingest_file(path)
    run = coord.run(mode="document", filters={"doc": path.name}, max_stories=6)
    assert len(run.stories) == len(run.requirements) == 6
    assert len({c.id for c in run.test_cases}) == len(run.test_cases) == 12
    assert coord.llm.refinement_calls > 1
    assert run.coverage["percent"] == run.requirement_coverage["test_percent"] == 100


def test_many_to_many_links_only_credit_requirements_of_tested_criteria(coord):
    requirements = coord.extract_requirements(analyze=False).requirements[:2]
    first, second = requirements
    story = UserStory(id="US-combined", title="Registration and verification", as_a="customer",
                      i_want="registration and verification", so_that="my account is ready",
                      sources=list(dict.fromkeys(s.chunk_id for r in requirements for s in r.sources)),
                      acceptance_criteria=[first.text, second.text],
                      requirement_ids=[first.id, second.id], criterion_ids=["AC-first", "AC-second"],
                      criterion_requirement_ids=[[first.id], [second.id]])
    case = TestCaseAgent.build({"story_id": story.id, "title": "Registration", "steps": [first.text],
                                "expected": first.text, "covers": [0]}, story, 1)
    assert case.requirement_ids == [first.id] and case.criterion_ids == ["AC-first"]
    coverage = compute_requirement_coverage(requirements, [story], [case])
    assert coverage["requirements_with_stories"] == 2 and coverage["requirements_with_tests"] == 1
    assert coverage["requirements_without_tests"] == [second.id]
    assert coverage["traceability"][0]["all_mapped_criteria_tested"]
    assert not coverage["traceability"][1]["all_mapped_criteria_tested"]


@pytest.mark.parametrize("response", [
    {"findings": "invalid"},
    {"findings": [{"kind": "resolved", "requirement_ids": ["REQ-x"], "description": "bad kind"}]},
    {"findings": [{"kind": "ambiguous", "requirement_ids": [], "description": "no links"}]},
    {"findings": [], "requirements": [{"text": "A rewritten requirement"}]},
])
def test_analysis_schema_rejects_malformed_or_mutating_responses(coord, response):
    requirements = coord.extract_requirements(analyze=False).requirements[:1]
    before = deepcopy(requirements)
    coord.llm = ScriptedLLM(response)
    with pytest.raises(LLMResponseError):
        coord.analyze_requirements(requirements)
    assert requirements == before and coord.llm.calls == 2


def test_analysis_api_rejects_duplicate_requirement_ids(client):
    requirement = client.post("/requirements/extract", json={"analyze": False}).json()["requirements"][0]
    response = client.post("/requirements/analyze", json={"requirements": [requirement, requirement]})
    assert response.status_code == 422


def test_unicode_requirement_evidence_round_trips_in_saved_runs(coord, tmp_path):
    path = tmp_path / "unicode.md"
    word = "\u0928\u092e\u0938\u094d\u0924\u0947"
    text = f"FR-1: The system must display {word} in the welcome message."
    path.write_text(f"## Welcome {word}\n{text}", encoding="utf-8")
    coord.ingest_file(path)
    run = coord.run(mode="document", filters={"doc": path.name}, max_stories=1)
    restored = coord.load_run(run.run_id)
    assert restored == run
    assert restored.requirements[0].text == text
    assert restored.requirements[0].sources[0].evidence == text
