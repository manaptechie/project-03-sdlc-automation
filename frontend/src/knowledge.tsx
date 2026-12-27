import React, { useEffect, useState } from "react";
import { authorizedFetch } from "./auth";

type Api = <T>(path: string, method?: string, body?: unknown) => Promise<T>;
type ProjectTool = { api: Api; base: string };
type DocumentTool = ProjectTool & { names: string[] };
type Health = { retrieval_mode: string; reranker: string; context_token_budget: number };
type Citation = {
  chunk_id: string;
  doc: string;
  section: string;
  version?: number | null;
  page?: number | null;
  sheet?: string | null;
  cell_range?: string | null;
};
type Hit = Citation & { text: string; score: number; scores: Record<string, number>; is_neighbor: boolean };
type Requirement = { id: string; text: string; category: string; sources: (Citation & { evidence: string })[] };
type Analysis = {
  findings: { id: string; kind: string; description: string; requirement_ids: string[]; status: string }[];
  notes: string[];
};
type Report = Analysis & {
  requirements: Requirement[];
  analysis_performed: boolean;
  scope: { mode: string; chunks_processed: number; selected_document_chunks: number };
};
type Metrics = { precision_at_k: number; recall_at_k: number; mrr: number };
type Evaluation = {
  dataset: string;
  results: Record<string, { k: number; queries: number; metrics: Metrics }>;
};
type Version = { version: number; active: boolean; chunks: number; content_hash?: string };

const modes = ["hybrid", "vector", "keyword"];
const exportKinds = [
  ["requirements", "Requirements"], ["findings", "Findings"], ["stories", "User stories"],
  ["test_cases", "Test cases"], ["traceability", "Traceability"],
];

function useRequest() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function run(request: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await request();
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  }
  return { busy, error, run };
}

function RequestError({ error }: { error: string }) {
  return error ? <p className="error" role="alert">{error}</p> : null;
}

function SourceFilters({ names }: { names: string[] }) {
  return <details>
    <summary>Source filters</summary>
    <div className="knowledge-grid">
      <label>Document<select name="doc"><option value="">All documents</option>
        {names.map((name) => <option key={name}>{name}</option>)}
      </select></label>
      <label>Document type<select name="doc_type"><option value="">Any type</option>
        {["BRD", "PRD", "Test", "Other"].map((kind) => <option key={kind}>{kind}</option>)}
      </select></label>
      <label>Document ID<input name="doc_id" /></label>
      <label>Section title<input name="section" /></label>
      <label>Excel sheet<input name="sheet" /></label>
      <label>Original requirement reference<input name="requirement_ref" placeholder="FR-1" /></label>
      <label>PDF page<input name="page" type="number" min="1" /></label>
      <label>Active document version<input name="version" type="number" min="1" /></label>
    </div>
  </details>;
}

function RetrievalControls({ defaultK, api }: { defaultK: number; api: Api }) {
  const [health, setHealth] = useState<Health>();
  useEffect(() => {
    let active = true;
    api<Health>("/health").then((value) => { if (active) setHealth(value); }).catch(() => {});
    return () => { active = false; };
  }, [api]);
  const reranker = health?.reranker ?? "none";
  return <details>
    <summary>Retrieval options</summary>
    <div className="knowledge-grid">
      <label>Search method<select name="retrieval_mode">
        <option value="">Server default{health ? ` (${health.retrieval_mode})` : ""}</option>
        {modes.map((mode) => <option key={mode}>{mode}</option>)}
      </select></label>
      <label>Top-k<input name="k" type="number" min="1" max="50" defaultValue={defaultK} required /></label>
      <label>Minimum relevance<input name="min_score" type="number" min="0" max="1" step="any" /></label>
      <label>Context token budget<input name="token_budget" type="number" min="1"
        max={health?.context_token_budget ?? 128000} placeholder="Server default" /></label>
      <label>Reranking<select name="rerank" disabled={reranker === "none"}>
        <option value="">{reranker === "none" ? "Reranker not configured" : `Server default (${reranker})`}</option>
        <option value="true">Enabled</option><option value="false">Disabled</option>
      </select></label>
      <label className="knowledge-checkbox"><input type="checkbox" name="include_neighbors" />
        Include related neighboring chunks</label>
    </div>
  </details>;
}

function sourceOptions(form: FormData) {
  const options: Record<string, string | number> = {};
  for (const name of ["doc", "doc_type", "doc_id", "section", "sheet", "requirement_ref", "page", "version"]) {
    const value = String(form.get(name) ?? "").trim();
    if (value) options[name] = name === "page" || name === "version" ? Number(value) : value;
  }
  return options;
}

function retrievalOptions(form: FormData) {
  const values: Record<string, number | boolean> = { include_neighbors: form.has("include_neighbors") };
  for (const name of ["k", "min_score", "token_budget"]) {
    const value = form.get(name);
    if (value) values[name] = Number(value);
  }
  const rerank = form.get("rerank");
  if (rerank) values.rerank = rerank === "true";
  return values;
}

function citationLabel(citation: Citation) {
  return [citation.doc, citation.section, citation.version && `version ${citation.version}`,
    citation.page && `page ${citation.page}`, citation.sheet, citation.cell_range].filter(Boolean).join(" · ");
}

export function SourceInspection({ api, base, chunkId, label }: ProjectTool & { chunkId: string; label?: string }) {
  const [source, setSource] = useState<{ text: string; metadata: Record<string, unknown> }>();
  const { busy, error, run } = useRequest();
  const load = () => run(async () => setSource(await api(base + "/sources/" + encodeURIComponent(chunkId))));
  return <details onToggle={(event) => {
    if (event.currentTarget.open && !source && !busy && !error) {
      void load();
    }
  }}>
    <summary>{label ?? `Inspect source ${chunkId}`}</summary>
    {busy && <p role="status">Loading source…</p>}
    <RequestError error={error} />
    {error && <button type="button" onClick={() => void load()}>Retry source lookup</button>}
    {source && <><pre>{source.text}</pre><pre>{JSON.stringify(source.metadata, null, 2)}</pre></>}
  </details>;
}

export function DocumentVersions({ api, base, name }: ProjectTool & { name: string }) {
  const [versions, setVersions] = useState<Version[]>();
  const { busy, error, run } = useRequest();
  return <>
    <button type="button" disabled={busy} onClick={() => void run(async () =>
      setVersions(await api(base + "/documents/" + encodeURIComponent(name) + "/versions")))}>
      {busy ? "Loading versions…" : "Inspect versions"}
    </button>
    <RequestError error={error} />
    {versions && <ul>{versions.map((version) => <li key={version.version}>
      Version {version.version} · {version.active ? "Active" : "Archived"} · {version.chunks} chunks
      {version.content_hash && <small className="knowledge-metadata">SHA-256 {version.content_hash}</small>}
    </li>)}</ul>}
  </>;
}

export function Search({ api, base, names }: DocumentTool) {
  const [hits, setHits] = useState<Hit[]>();
  const [evaluation, setEvaluation] = useState<Evaluation>();
  const search = useRequest();
  const evaluate = useRequest();
  return <>
    <section>
      <h2>Search project documents</h2>
      <form onSubmit={(event) => {
        event.preventDefault();
        const form = new FormData(event.currentTarget);
        setHits(undefined);
        void search.run(async () => setHits(await api(base + "/search", "POST", {
          query: form.get("query"), mode: form.get("retrieval_mode") || undefined,
          ...sourceOptions(form), ...retrievalOptions(form),
        })));
      }}>
        <label>Search query<input name="query" required maxLength={4000} /></label>
        <SourceFilters names={names} />
        <RetrievalControls defaultK={5} api={api} />
        <button disabled={search.busy}>{search.busy ? "Searching…" : "Search"}</button>
      </form>
      <RequestError error={search.error} />
      {hits?.length === 0 && <p role="status">No matching chunks.</p>}
      {hits?.map((hit) => <article key={hit.chunk_id}>
        <h3>{citationLabel(hit)}</h3>
        <p>Relevance {hit.score.toFixed(4)}{hit.is_neighbor ? " · Related context" : ""}</p>
        <pre>{hit.text}</pre>
        <details><summary>Ranking details</summary><pre>{JSON.stringify(hit.scores, null, 2)}</pre></details>
        <SourceInspection api={api} base={base} chunkId={hit.chunk_id} label="Inspect source metadata" />
      </article>)}
    </section>
    <section>
      <h2>Retrieval evaluation</h2>
      <p>Scores use the bundled labeled classroom dataset.</p>
      <form className="knowledge-grid" onSubmit={(event) => {
        event.preventDefault();
        const form = new FormData(event.currentTarget);
        void evaluate.run(async () => setEvaluation(await api("/retrieval/evaluate", "POST", {
          k: Number(form.get("k")), mode: form.get("mode"),
        })));
      }}>
        <label>Evaluation top-k<input name="k" type="number" min="1" max="50" defaultValue={3} required /></label>
        <label>Evaluation mode<select name="mode"><option value="all">All modes</option>
          {modes.map((mode) => <option key={mode}>{mode}</option>)}
        </select></label>
        <button disabled={evaluate.busy}>{evaluate.busy ? "Evaluating…" : "Evaluate retrieval"}</button>
      </form>
      <RequestError error={evaluate.error} />
      {evaluation && <div className="knowledge-table"><table>
        <caption>{evaluation.dataset}</caption>
        <thead><tr><th>Mode</th><th>Top-k</th><th>Queries</th><th>Precision@k</th><th>Recall@k</th><th>MRR</th></tr></thead>
        <tbody>{Object.entries(evaluation.results).map(([mode, { k, queries, metrics }]) =>
          <tr key={mode}><th scope="row">{mode}</th><td>{k}</td><td>{queries}</td>
            <td>{metrics.precision_at_k.toFixed(4)}</td><td>{metrics.recall_at_k.toFixed(4)}</td>
            <td>{metrics.mrr.toFixed(4)}</td></tr>)}</tbody>
      </table></div>}
    </section>
  </>;
}

export function download(filename: string, blob: Blob) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadJson(filename: string, value: unknown) {
  download(filename, new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }));
}

export function ExtractRequirements({ api, base, names }: DocumentTool) {
  const [scope, setScope] = useState("document");
  const [report, setReport] = useState<Report>();
  const { busy, error, run } = useRequest();
  return <section>
    <h2>Standalone requirement extraction</h2>
    <form onSubmit={(event) => {
      event.preventDefault();
      const form = new FormData(event.currentTarget);
      const queryOptions = scope === "query" ? {
        query: form.get("query"), retrieval_mode: form.get("retrieval_mode") || undefined, ...retrievalOptions(form),
      } : {};
      setReport(undefined);
      void run(async () => setReport(await api(base + "/requirements/extract", "POST", {
        mode: scope, analyze: form.has("analyze"), ...sourceOptions(form), ...queryOptions,
      })));
    }}>
      <label>Processing scope<select value={scope} onChange={(event) => setScope(event.target.value)}>
        <option value="document">Complete documents</option><option value="query">Query</option>
      </select></label>
      {scope === "query" && <label>Extraction query<input name="query" required maxLength={4000} /></label>}
      <SourceFilters names={names} />
      {scope === "query" && <RetrievalControls defaultK={8} api={api} />}
      <label className="knowledge-checkbox"><input name="analyze" type="checkbox" defaultChecked />
        Analyze requirements after extraction</label>
      <button disabled={busy}>{busy ? "Working…" : "Extract requirements"}</button>
    </form>
    <RequestError error={error} />
    {report && <>
      <h3>{report.requirements.length} requirements extracted</h3>
      <p>Processed {report.scope.chunks_processed} of {report.scope.selected_document_chunks} selected chunks.</p>
      <div className="knowledge-buttons">
        <button type="button" disabled={busy || !report.requirements.length} onClick={() => void run(async () => {
          const analysis = await api<Analysis>(base + "/requirements/analyze", "POST", {
            requirements: report.requirements,
          });
          setReport({ ...report, findings: analysis.findings, notes: analysis.notes, analysis_performed: true });
        })}>{report.analysis_performed ? "Analyze again" : "Analyze requirements"}</button>
        <button type="button" onClick={() => downloadJson("requirements.json", report)}>Download report JSON</button>
      </div>
      {report.requirements.map((requirement) => <article key={requirement.id}>
        <h3>{requirement.id} · {requirement.category}</h3><p>{requirement.text}</p>
        {requirement.sources.map((source, index) => <div key={source.chunk_id + ":" + index}>
          <blockquote>{source.evidence}</blockquote>
          <SourceInspection api={api} base={base} chunkId={source.chunk_id} label={citationLabel(source)} />
        </div>)}
      </article>)}
      <h3>Review findings</h3>
      {!report.analysis_performed ? <p>Analysis has not been run.</p> : report.findings.length === 0
        ? <p>No findings reported.</p> : <ul>{report.findings.map((finding) =>
          <li key={finding.id}>{finding.kind} · {finding.requirement_ids.join(", ")} · {finding.status}
            <p>{finding.description}</p></li>)}</ul>}
      {report.notes.length > 0 && <ul>{report.notes.map((note, index) => <li key={index}>{note}</li>)}</ul>}
    </>}
  </section>;
}

export function Exports({ path, runId, run }: { path: string; runId: string; run: unknown }) {
  const { busy, error, run: request } = useRequest();
  return <section>
    <h2>Export workflow snapshot</h2>
    <p>Downloads contain artifacts from the selected snapshot, including saved edits.</p>
    <div className="knowledge-buttons">
      {exportKinds.map(([kind, label]) => <button type="button" key={kind} disabled={busy}
        onClick={() => void request(async () => {
          const response = await authorizedFetch(path + "/export/" + kind);
          if (!response.ok) throw Error(`Export failed (${response.status})`);
          download(`${runId}_${kind}.csv`, new Blob([await response.text()], { type: "text/csv;charset=utf-8" }));
        })}>{label} CSV</button>)}
      <button type="button" onClick={() => downloadJson(`${runId}.json`, run)}>Workflow JSON</button>
    </div>
    <RequestError error={error} />
  </section>;
}

export function Feedback({ api, base }: ProjectTool) {
  const { busy, error, run } = useRequest();
  const [saved, setSaved] = useState(false);
  return <section>
    <h2>Reviewer feedback</h2>
    <p>Save guidance to this project's long-term memory for future runs.</p>
    <form onSubmit={(event) => {
      event.preventDefault();
      const form = event.currentTarget;
      const text = String(new FormData(form).get("feedback") ?? "").trim();
      if (!text) return;
      setSaved(false);
      void run(async () => {
        await api(base + "/feedback", "POST", { text });
        form.reset();
        setSaved(true);
      });
    }}>
      <label>Feedback for future runs<textarea name="feedback" required /></label>
      <button disabled={busy}>Save feedback</button>
    </form>
    <RequestError error={error} />
    {saved && <p role="status">Feedback saved to project memory.</p>}
  </section>;
}
