"""Streamlit client for the requirements-first SDLC workflow."""
import json
import os

import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="AI SDLC Automation", layout="wide")
st.title("AI-Powered SDLC Automation")

if "token" not in st.session_state:
    signup = st.radio("Account", ["Sign in", "Sign up"], horizontal=True) == "Sign up"
    with st.form("login", clear_on_submit=True):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if signup:
            confirm = st.text_input("Confirm password", type="password")
            st.caption("Use 3–32 characters for your username and at least 8 for your password.")
        if st.form_submit_button("Create account" if signup else "Sign in"):
            if signup and password != confirm:
                st.error("Passwords do not match.")
                st.stop()
            try:
                endpoint = "signup" if signup else "login"
                result = requests.post(f"{API}/auth/{endpoint}", json={"username": username, "password": password}, timeout=10)
                if result.ok:
                    st.session_state.token = result.json()["access_token"]
                    st.rerun()
                if result.status_code in (409, 422):
                    st.error(result.json()["detail"])
                else:
                    st.error("Could not authenticate. Check your credentials and API connection.")
            except requests.RequestException:
                st.error("Cannot reach the API.")
    st.stop()


def authenticated(method, url, **kwargs):
    response = method(url, headers={"Authorization": "Bearer " + st.session_state.token}, **kwargs)
    if response.status_code == 401:
        st.session_state.clear()
        st.rerun()
    return response


if st.sidebar.button("Sign out"):
    try:
        authenticated(requests.post, f"{API}/auth/logout", timeout=5)
    finally:
        st.session_state.clear()
        st.rerun()

try:
    health = authenticated(requests.get, f"{API}/health", timeout=5)
    health.raise_for_status()
    docs_response = authenticated(requests.get, f"{API}/documents", timeout=10)
    docs_response.raise_for_status()
    documents = docs_response.json()
    st.caption(f"Backend: {health.json()}")
except requests.RequestException as error:
    st.error(f"Cannot reach API at {API}. Start it with: uvicorn sdlc.api:app. {error}")
    st.stop()


def post(path, payload):
    try:
        response = authenticated(requests.post, f"{API}{path}", json=payload, timeout=300)
        if not response.ok:
            st.error(response.json().get("detail", response.text))
            return None
        return response.json()
    except (requests.RequestException, ValueError) as error:
        st.error(str(error))
        return None


def source_filter_controls(prefix):
    options = {}
    with st.expander("Additional source filters"):
        for field, label in (("section", "Section title"), ("sheet", "Excel sheet"), ("requirement_ref", "Original requirement reference")):
            value = st.text_input(label, key=f"{prefix}_{field}")
            if value:
                options[field] = value
        page = st.number_input("PDF page (0 = any)", min_value=0, value=0, key=f"{prefix}_page")
        version = st.number_input("Active document version (0 = any)", min_value=0, value=0, key=f"{prefix}_version")
        if page:
            options["page"] = page
        if version:
            options["version"] = version
    return options


def retrieval_controls(prefix):
    options = {}
    with st.expander("Retrieval options"):
        mode = st.selectbox("Search method", ["hybrid", "keyword", "vector"],
                            index=["hybrid", "keyword", "vector"].index(health.json().get("retrieval_mode", "hybrid")), key=f"{prefix}_retrieval")
        options["retrieval_mode"] = mode
        options["min_score"] = st.slider("Minimum fused rank score", 0.0, 1.0, 0.0, key=f"{prefix}_score")
        configured = health.json().get("reranker", "none") != "none"
        options["rerank"] = st.checkbox("Use configured reranker", value=configured, disabled=not configured, key=f"{prefix}_rerank")
        options["include_neighbors"] = st.checkbox("Include related neighboring chunks", key=f"{prefix}_neighbors")
        maximum = health.json().get("context_token_budget", 8000)
        options["token_budget"] = st.number_input("Context token budget", min_value=1, max_value=maximum,
                                                  value=maximum, key=f"{prefix}_budget")
    return options


def processing_controls(prefix, document_default=False):
    choice = st.radio("Processing scope", ["Query", "Complete documents"],
                      index=1 if document_default else 0, key=f"{prefix}_mode", horizontal=True)
    payload = {"mode": "query" if choice == "Query" else "document"}
    selected = st.selectbox("Document", ["All documents"] + list(documents), key=f"{prefix}_doc")
    if selected != "All documents":
        payload["doc"] = selected
    doc_type = st.selectbox("Document type filter", ["All", "BRD", "PRD", "Test", "Other"], key=f"{prefix}_type")
    if doc_type != "All":
        payload["doc_type"] = doc_type
    if choice == "Query":
        payload["query"] = st.text_input("Query", "user registration and login", key=f"{prefix}_query")
        payload["k"] = st.slider("Retrieved chunks", 1, 50, 8, key=f"{prefix}_k")
        payload.update(retrieval_controls(prefix))
    else:
        st.caption("Every chunk in the selected documents is processed. Retrieval top-k does not limit extraction.")
    payload.update(source_filter_controls(prefix))
    return payload


def render_requirements(report):
    scope = report.get("scope") or {}
    if scope:
        st.caption(f"Scope: {scope['mode']}; processed {scope['chunks_processed']} of "
                   f"{scope['selected_document_chunks']} selected document chunks.")
    for requirement in report.get("requirements", []):
        with st.expander(f"{requirement['id']} [{requirement['category']}]"):
            st.write(requirement["text"])
            for source in requirement["sources"]:
                st.caption(f"{source['doc']} > {source['section']}; version {source.get('version')}; page {source['page']}; "
                           f"sheet {source.get('sheet')}; cells {source.get('cell_range')}; chunk {source['chunk_id']}")
                st.write("Supporting evidence: " + source["evidence"])
    if report.get("analysis_performed") is False:
        st.caption("Requirement analysis has not been run.")
    findings = report.get("findings", [])
    st.write("Review findings (original requirements are unchanged)")
    if findings:
        st.dataframe(pd.DataFrame([{"kind": f["kind"], "requirement_ids": ", ".join(f["requirement_ids"]),
                                    "description": f["description"], "status": f["status"]} for f in findings]),
                     use_container_width=True)
    else:
        st.caption("No findings reported. This does not establish completeness or consistency.")


t1, t2, tr, t3, t4 = st.tabs(["1. Knowledge base", "2. Search", "3. Requirements", "4. Generate", "5. Export / Push"])
with t1:
    dtype = st.selectbox("Document type", ["BRD", "PRD", "Test", "Other"])
    files = st.file_uploader("Upload BRD / PRD / Test docs", type=["pdf", "docx", "md", "txt", "xlsx", "xlsm"], accept_multiple_files=True)
    ocr = st.checkbox("Use OCR for scanned PDF pages", value=health.json().get("ocr_enabled", False), key="upload_ocr")
    if files and st.button("Ingest"):
        for file in files:
            try:
                response = authenticated(requests.post, f"{API}/documents", files={"file": (file.name, file.getvalue())},
                                         data={"doc_type": dtype, "ocr": str(ocr).lower()}, timeout=120)
                st.write(file.name, response.json())
                if response.ok:
                    documents = authenticated(requests.get, f"{API}/documents", timeout=10).json()
            except (requests.RequestException, ValueError) as error:
                st.error(str(error))
    st.json(documents)
    selected_version_doc = st.selectbox("Inspect document versions", ["Select a document"] + list(documents), key="versions_doc")
    if selected_version_doc != "Select a document" and st.button("Show versions", key="show_versions"):
        try:
            response = authenticated(requests.get, f"{API}/documents/{selected_version_doc}/versions", timeout=30)
            response.raise_for_status()
            st.json(response.json())
        except requests.RequestException as error:
            st.error(str(error))

with t2:
    query = st.text_input("Search your documents", key="search_query")
    search_options = retrieval_controls("search")
    search_options["mode"] = search_options.pop("retrieval_mode")
    search_options.update(source_filter_controls("search"))
    if query:
        results = post("/search", {"query": query, **search_options})
        for hit in results or []:
            with st.expander(f"{hit['doc']} > {hit['section']} (rank score {hit['score']})"):
                st.write(hit["text"])
                st.caption(f"Version {hit.get('version')}; page {hit.get('page')}; sheet {hit.get('sheet')}; cells {hit.get('cell_range')}")
                st.json(hit.get("scores", {}))
    if st.button("Evaluate sample retrieval dataset", key="evaluate_retrieval"):
        evaluation = post("/retrieval/evaluate", {"k": 3, "mode": "all"})
        if evaluation is not None:
            st.session_state["retrieval_evaluation"] = evaluation
    evaluation = st.session_state.get("retrieval_evaluation")
    if evaluation:
        st.caption("Small labeled classroom fixture; scores do not establish production accuracy.")
        st.dataframe(pd.DataFrame([{ "mode": mode, **result["metrics"] } for mode, result in evaluation["results"].items()]),
                     use_container_width=True)

with tr:
    options = processing_controls("extract", document_default=True)
    if st.button("Extract requirements", key="extract_requirements"):
        report = post("/requirements/extract", options)
        if report is not None:
            st.session_state["requirements_report"] = report
    report = st.session_state.get("requirements_report")
    if report:
        st.metric("Extracted requirements", len(report["requirements"]))
        if report["requirements"] and st.button("Analyze again", key="analyze_requirements"):
            analysis = post("/requirements/analyze", {"requirements": report["requirements"]})
            if analysis is not None:
                report["findings"] = analysis["findings"]
                report["notes"] = analysis["notes"]
                report["analysis_performed"] = True
        render_requirements(report)
        for note in report.get("notes", []):
            st.info(note)
        st.download_button("Download requirement report", json.dumps(report, ensure_ascii=False, indent=2),
                           "requirements.json", mime="application/json")

with t3:
    options = processing_controls("generate")
    col1, col2 = st.columns(2)
    options["max_stories"] = col1.slider("Max stories", 1, 20, 6)
    options["max_refine_rounds"] = col2.slider("Refinement rounds", 0, 4, 2)
    if st.button("Generate", key="generate_run"):
        run = post("/generate", options)
        if run is not None:
            st.session_state["run"] = run
    run = st.session_state.get("run")
    if run:
        coverage = run["coverage"]
        st.metric("Mapped acceptance-criteria coverage", f"{coverage['percent']}%",
                  f"{coverage['criteria_covered']}/{coverage['criteria_total']}")
        st.caption("Coverage uses structural and lexical checks. Semantic verification has not been performed.")
        requirement_coverage = run.get("requirement_coverage", {})
        if requirement_coverage:
            col1, col2 = st.columns(2)
            col1.metric("Requirements with stories", f"{requirement_coverage['story_percent']}%")
            col2.metric("Requirements with tests", f"{requirement_coverage['test_percent']}%")
            with st.expander("Requirement coverage and traceability"):
                st.json(requirement_coverage)
        for note in run["notes"]:
            st.info(note)
        with st.expander("Original requirements and review findings"):
            render_requirements(run)
        st.subheader("User stories")
        for story in run["stories"]:
            with st.expander(f"{story['id']} - {story['title']} [{story['priority']}]"):
                st.write(f"**As a** {story['as_a']}, **I want** {story['i_want']}, **so that** {story['so_that']}")
                st.caption("Requirements: " + ", ".join(story.get("requirement_ids", [])))
                for i, criterion in enumerate(story["acceptance_criteria"]):
                    ids = story.get("criterion_ids", [])
                    criterion_id = ids[i] if ids else f"Criterion {i + 1}"
                    st.write(f"{criterion_id}: {criterion}")
                    links = story.get("criterion_requirement_ids", [])
                    if links:
                        st.caption("Requirement links: " + ", ".join(links[i]))
                st.caption("Sources: " + "; ".join(
                    f"{run['citations'][cid]['doc']} > {run['citations'][cid]['section']}" for cid in story["sources"]))
        st.subheader("Test cases")
        st.dataframe(pd.DataFrame([{**case, "steps": " > ".join(case["steps"])} for case in run["test_cases"]]),
                     use_container_width=True)
        feedback = st.text_input("Feedback for future runs (stored in long-term memory)")
        if feedback and st.button("Save feedback"):
            if post("/feedback", {"text": feedback}) is not None:
                st.success("Saved")

with t4:
    run = st.session_state.get("run")
    if not run:
        st.write("Generate something first.")
    else:
        for kind in ("stories", "test_cases", "requirements", "findings", "traceability"):
            try:
                response = authenticated(requests.get, f"{API}/runs/{run['run_id']}/export/{kind}", timeout=30)
                response.raise_for_status()
                st.download_button(f"Download {kind}.csv", response.text, f"{run['run_id']}_{kind}.csv")
            except requests.RequestException as error:
                st.error(str(error))
        st.info("Publishing requires artifact approvals in the project workbench.")
        st.link_button("Open review workbench", f"{API}/workbench/")
