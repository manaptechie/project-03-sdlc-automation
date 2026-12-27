import React, { useEffect, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";
import { ProtectedRoute, authorizedFetch } from "./auth";
import { Delivery, Incidents } from "./delivery";
import { DocumentVersions, Exports, ExtractRequirements, Feedback, Search, SourceInspection } from "./knowledge";
type Artifact = { id: string; [key: string]: unknown };
type RunSummary = { run_id: string; query: string };
type IngestionResult = {
  document: string;
  doc_type: string;
  version: number;
  chunks: number;
  embedding_model: string;
  embedding_dimensions: number;
  indexing: { vector: string; bm25: string };
  processing_time_seconds: number;
  metadata: Record<string, unknown>;
};
type Job = {
  id: string;
  kind?: string;
  status: string;
  stage: string;
  progress: number;
  error?: string;
  run_id?: string;
  document?: string;
  doc_type?: string;
  result?: IngestionResult;
  events?: { stage: string; status: string; at: number; elapsed_seconds?: number }[];
  failed_stage?: string;
  elapsed_seconds?: number;
  started_at?: number;
  created?: number;
  client_started_at?: number;
};
type DocumentInfo = {
  doc_type?: string;
  version?: number;
  chunks?: number;
  [key: string]: unknown;
};
type Project = {
  id: string;
  name: string;
  settings: { integration_mode: string };
};
type State = {
  run: {
    run_id: string;
    requirements: Artifact[];
    stories: Artifact[];
    test_cases: Artifact[];
    requirement_coverage: { traceability: unknown[] };
    coverage: { percent: number };
    [key: string]: unknown;
  };
  revision: number;
  approvals: Record<string, { action: string }>;
  versions: Record<string, number>;
  history: unknown[];
  publications: Record<string, unknown>[];
  semantic_review: Record<string, unknown>;
  metrics: unknown;
};
const tabs = [
  "Documents",
  "Search",
  "Extract",
  "Requirements",
  "Stories",
  "Tests",
  "Traceability",
  "Approvals",
  "Integrations",
  "History",
  "Exports",
  "Settings",
  "Delivery",
  "Incidents",
] as const;
type Tab = typeof tabs[number];
const tabIcons: Record<Tab, string> = {
  Documents: "M6 3h8l4 4v14H6z M14 3v5h4 M9 12h6 M9 16h6",
  Search: "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0z M15 15l5 5",
  Extract: "M4 4h16l-6 7v7l-4 2v-9z",
  Requirements: "M4 6h3 M10 6h10 M4 12h3 M10 12h10 M4 18h3 M10 18h10",
  Stories: "M12 6a6 6 0 0 0-5-2H3v14h4a6 6 0 0 1 5 2 6 6 0 0 1 5-2h4V4h-4a6 6 0 0 0-5 2z M12 6v14",
  Tests: "M9 3h6 M10 3v6l-6 9a2 2 0 0 0 2 3h12a2 2 0 0 0 2-3l-6-9V3 M7 14h10",
  Traceability: "M5 3h4v4H5z M15 10h4v4h-4z M15 17h4v4h-4z M7 7v12h8 M7 12h8",
  Approvals: "M3 12l5 5L21 4 M21 12v7a2 2 0 0 1-2 2H5",
  Integrations: "M9 3v5 M15 3v5 M7 8h10v3a5 5 0 0 1-10 0z M12 16v5",
  History: "M3 12a9 9 0 1 1 3 7 M3 6v6h6 M12 7v5l3 2",
  Exports: "M12 3v12m-4-4 4 4 4-4 M4 15v5h16v-5",
  Settings: "M4 6h5m4 0h7 M4 12h10m4 0h2 M4 18h3m4 0h9 M9 4v4m5 2v4m-7 2v4",
  Delivery: "M3 7l9-4 9 4v10l-9 4-9-4z M3 7l9 4 9-4 M12 11v10 M7 5l10 4",
  Incidents: "M12 3 2 20h20z M12 9v5 M12 17h.01",
};
const sidebarMin = 200;
const sidebarMax = 400;
const sidebarDefault = 260;
const clampSidebarWidth = (width: number) => Math.min(sidebarMax, Math.max(sidebarMin, width));
const artifactKinds = ["requirements", "stories", "test_cases"] as const;
type ArtifactKind = typeof artifactKinds[number];
const artifactTab: Partial<Record<Tab, ArtifactKind>> = {
  Requirements: "requirements",
  Stories: "stories",
  Tests: "test_cases",
};

function artifactStatus(snapshot: State, kind: ArtifactKind, id: string) {
  return snapshot.approvals[kind + ":" + id]?.action || "draft";
}

async function api<T>(
  path: string,
  method = "GET",
  body?: unknown,
): Promise<T> {
  const response = await authorizedFetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!response.ok) {
    const text = await response.text();
    let detail: unknown = text;
    try {
      detail = (JSON.parse(text) as { detail?: unknown }).detail ?? text;
    } catch {
      // Keep plain-text API errors readable.
    }
    throw Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return response.json();
}

async function uploadApi<T>(path: string, body: FormData): Promise<T> {
  const response = await authorizedFetch(path, { method: "POST", body });
  if (!response.ok) {
    if (response.status === 401) throw Error("Session expired.");
    const text = await response.text();
    let detail: unknown = text;
    try {
      detail = (JSON.parse(text) as { detail?: unknown }).detail ?? text;
    } catch {
      // Keep plain-text API errors readable.
    }
    throw Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return response.json();
}

const ingestionStages = [
  ["uploading", "Uploading document"],
  ["parsing", "Parsing document"],
  ["chunking", "Creating chunks"],
  ["embedding_generation", "Generating embeddings"],
  ["vector_indexing", "Updating vector index"],
  ["bm25_indexing", "Updating BM25 index"],
  ["completed", "Ready for retrieval"],
] as const;

function stageLabel(stage: string) {
  return ingestionStages.find(([key]) => key === stage)?.[1] ?? stage;
}

function elapsedLabel(job: Job, now: number) {
  const started = job.client_started_at ?? job.started_at ?? job.created;
  const elapsed = (job.status === "completed" || job.status === "failed")
    && job.elapsed_seconds !== undefined
    ? job.elapsed_seconds
    : started ? Math.max(0, now / 1000 - started) : 0;
  return `${elapsed.toFixed(1)}s`;
}
function HeaderActions({ theme, toggleTheme, username, logout }: {
  theme: "dark" | "light";
  toggleTheme: () => void;
  username: string;
  logout: () => void;
}) {
  const [profileOpen, setProfileOpen] = useState(false);
  const profile = useRef<HTMLDivElement>(null);
  const profileButton = useRef<HTMLButtonElement>(null);
  const themeLabel = theme === "dark" ? "Switch to light theme" : "Switch to dark theme";

  useEffect(() => {
    if (!profileOpen) return;
    function closeOutside(event: PointerEvent) {
      if (event.target instanceof Node && !profile.current?.contains(event.target)) {
        setProfileOpen(false);
      }
    }
    function closeWithEscape(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      setProfileOpen(false);
      profileButton.current?.focus();
    }
    document.addEventListener("pointerdown", closeOutside);
    document.addEventListener("keydown", closeWithEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOutside);
      document.removeEventListener("keydown", closeWithEscape);
    };
  }, [profileOpen]);

  return (
    <div className="account-actions">
      <button type="button" className="header-icon theme-toggle" aria-label={themeLabel}
        data-tooltip={themeLabel} onClick={toggleTheme}>
        <svg viewBox="0 0 24 24" aria-hidden="true">
          {theme === "dark"
            ? <path d="M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M19 5l-1.5 1.5m-11 11L5 19" />
            : <path d="M20.8 14.1A9 9 0 0 1 9.9 3.2 9 9 0 1 0 20.8 14.1Z" />}
        </svg>
      </button>
      <div className="profile-control" ref={profile}>
        <button type="button" className="header-icon profile-toggle" aria-label="Account"
          aria-expanded={profileOpen} aria-controls="workbench-account" ref={profileButton}
          onClick={() => setProfileOpen((open) => !open)}>
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M15.5 8a3.5 3.5 0 1 1-7 0 3.5 3.5 0 0 1 7 0Z M5 20v-1a5 5 0 0 1 5-5h4a5 5 0 0 1 5 5v1" />
          </svg>
        </button>
        <div className="profile-dropdown" id="workbench-account" hidden={!profileOpen}>
          <div className="profile-username">{username}</div>
          <button type="button" className="sign-out" onClick={logout}>
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M10 4H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h5M10 12h11m-5-5 5 5-5 5" />
            </svg>
            Sign out
          </button>
        </div>
      </div>
    </div>
  );
}

function App({ username, logout }: { username: string; logout: () => void }) {
  const [theme, setTheme] = useState<"dark" | "light">(
    () => (localStorage.getItem("sdlc-theme") === "light" ? "light" : "dark"),
  );
  const [sidebarWidth, setSidebarWidth] = useState(() => {
    const stored = localStorage.getItem("sdlc-sidebar-width");
    const width = Number(stored);
    return stored && Number.isFinite(width) ? clampSidebarWidth(width) : sidebarDefault;
  });
  const [sidebarCollapsed, setSidebarCollapsed] = useState(
    () => localStorage.getItem("sdlc-sidebar-collapsed") === "true",
  );
  const [resizing, setResizing] = useState(false);
  const drag = useRef<{ pointerId: number; startX: number; startWidth: number } | null>(null);
  useEffect(() => {
    if (!resizing) localStorage.setItem("sdlc-sidebar-width", String(sidebarWidth));
  }, [sidebarWidth, resizing]);
  useEffect(() => {
    localStorage.setItem("sdlc-sidebar-collapsed", String(sidebarCollapsed));
  }, [sidebarCollapsed]);
  useEffect(() => {
    const timer = setInterval(() => setClock(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  const [projects, setProjects] = useState<Project[]>([]),
    [project, setProject] = useState(""),
    [name, setName] = useState(""),
    [tab, setTab] = useState<Tab>("Documents");
  const [runs, setRuns] = useState<RunSummary[]>([]),
    [runId, setRunId] = useState(""),
    [state, setState] = useState<State | null>(null);
  const [documents, setDocuments] = useState<Record<string, DocumentInfo>>({}),
    [jobs, setJobs] = useState<Job[]>([]);
  const [pendingUploads, setPendingUploads] = useState<Job[]>([]);
  const [clock, setClock] = useState(Date.now());
  const [error, setError] = useState(""),
    [actor, setActor] = useState("Reviewer"),
    [comment, setComment] = useState(""),
    [query, setQuery] = useState(""),
    [maxStories, setMax] = useState(8),
    [busy, setBusy] = useState(false);
  const [editing, setEditing] = useState<Artifact | null>(null),
    [impact, setImpact] = useState<unknown>(null),
    [mode, setMode] = useState("mock");
  const context = useRef("");
  context.current = project + ":" + runId;
  const settingsDirty = useRef(false);
  const submittedJob = useRef<string | null>(null);
  const [editRevision, setEditRevision] = useState(0);
  const base = "/projects/" + project,
    runBase = base + "/runs/" + runId;
  const kind = artifactTab[tab] ?? "stories";
  const selectedProject = projects.find((item) => item.id === project);
  const hasDocuments = Object.keys(documents).length > 0;
  const needsManualReview = state?.semantic_review.method === "review_incomplete";
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("sdlc-theme", theme);
  }, [theme]);
  async function refresh() {
    if (!project) return;
    const selection = project + ":" + runId;
    const [nextDocuments, nextRuns, nextJobs, settings] = await Promise.all([
      api<Record<string, DocumentInfo>>(base + "/documents"),
      api<typeof runs>(base + "/runs"),
      api<typeof jobs>(base + "/jobs"),
      api<Project>(base + "/settings"),
    ]);
    if (context.current !== selection) return;
    setDocuments(nextDocuments);
    setRuns(nextRuns);
    setJobs(nextJobs);
    if (!settingsDirty.current) setMode(settings.settings.integration_mode);
    const completed = nextJobs.find(
      (job) => job.id === submittedJob.current && job.status === "completed",
    );
    const id = completed?.run_id || runId || nextRuns.at(-1)?.run_id;
    if (completed) submittedJob.current = null;
    if (!id) return;
    setRunId(id);
    const snapshot = await api<State>(base + "/runs/" + id);
    const changes = await api(base + "/runs/" + id + "/impact");
    if (context.current !== selection) return;
    setState(snapshot);
    setImpact(changes);
  }
  async function action(fn: () => Promise<unknown>, refreshAfter = true) {
    setError("");
    setBusy(true);
    try {
      await fn();
      if (refreshAfter) await refresh();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    api<Project[]>("/projects")
      .then(setProjects)
      .catch((e) => setError(String(e)));
  }, []);
  useEffect(() => {
    setState(null);
    setEditing(null);
    const selection = project + ":" + runId;
    const poll = () => void refresh().catch((e) => {
      if (context.current === selection) setError(String(e));
    });
    poll();
    const timer = setInterval(poll, 2000);
    return () => clearInterval(timer);
  }, [project, runId]);
  function selectProject(id: string) {
    context.current = id + ":";
    settingsDirty.current = false;
    submittedJob.current = null;
    setProject(id);
    setRunId("");
    setRuns([]);
    setDocuments({});
    setJobs([]);
    setPendingUploads([]);
    setState(null);
    setEditing(null);
    setImpact(null);
  }
  async function create() {
    await action(async () => {
      const p = await api<Project>("/projects", "POST", { name });
      setProjects(await api<Project[]>("/projects"));
      selectProject(p.id);
    });
  }
  async function deleteProject() {
    if (!selectedProject || busy) return;
    if (!window.confirm(
      `Permanently delete "${selectedProject.name}"? Its local documents, runs, approvals, and feedback will be removed.`,
    )) return;
    await action(async () => {
      await api("/projects/" + encodeURIComponent(selectedProject.id), "DELETE");
      setProjects((items) => items.filter((item) => item.id !== selectedProject.id));
      selectProject("");
      setError("");
    }, false);
  }
  async function decide(kind: ArtifactKind, artifact: Artifact, decision: "approved" | "rejected") {
    await action(() =>
      api(runBase + "/decisions", "POST", {
        kind,
        artifact_id: artifact.id,
        decision,
        revision: state!.revision,
        actor,
        comment,
      }),
    );
  }
  async function upload(form: HTMLFormElement) {
    const options = new FormData(form);
    const files = options.getAll("files").filter((item): item is File => item instanceof File && !!item.name);
    if (!files.length) return;
    setError("");
    setBusy(true);
    const failed: string[] = [];
    async function waitForIngestionJob(id: string) {
      while (true) {
        const latestJobs = await api<Job[]>(base + "/jobs");
        const latest = latestJobs.find((job) => job.id === id);
        if (!latest) throw Error("The ingestion job disappeared before it finished.");
        setJobs((items) => [latest, ...items.filter((item) => item.id !== id)]);
        if (latest.status === "completed" || latest.status === "failed") return latest;
        await new Promise((resolve) => setTimeout(resolve, 500));
      }
    }
    try {
      for (const file of files) {
        const localId = `upload-${Date.now()}-${Math.random().toString(16).slice(2)}`;
        const localJob: Job = {
          id: localId,
          kind: "ingestion",
          status: "running",
          stage: "uploading",
          progress: 0,
          document: file.name,
          doc_type: String(options.get("doc_type")),
          client_started_at: Date.now() / 1000,
          events: [{ stage: "uploading", status: "running", at: Date.now() / 1000 }],
        };
        setPendingUploads((items) => [...items, localJob]);
        const body = new FormData();
        body.set("file", file);
        body.set("doc_type", String(options.get("doc_type")));
        const ocr = options.get("ocr");
        if (ocr) body.set("ocr", String(ocr));
        try {
          const job = await uploadApi<Job>(base + "/documents/jobs", body);
          setPendingUploads((items) => items.filter((item) => item.id !== localId));
          setJobs((items) => [job, ...items.filter((item) => item.id !== job.id)]);
          const finished = await waitForIngestionJob(job.id);
          if (finished.status === "failed") {
            failed.push(`${file.name}: ${finished.error ?? "Document ingestion failed."}`);
          }
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          setPendingUploads((items) => items.map((item) => item.id === localId
            ? {
              ...item,
              status: "failed",
              stage: "failed",
              failed_stage: "uploading",
              error: message,
              events: item.events?.map((event) => ({ ...event, status: "failed" })),
            }
            : item));
          failed.push(`${file.name}: ${message}`);
          if (message === "Session expired.") break;
        }
      }
      try {
        await refresh();
      } catch (error) {
        failed.push(String(error));
      }
    } finally {
      setBusy(false);
    }
    setError(failed.join("\n"));
    const input = form.elements.namedItem("files");
    if (input instanceof HTMLInputElement) input.value = "";
  }
  const ingestionJobs = [...pendingUploads, ...jobs.filter((job) => job.kind === "ingestion")];
  const activeOrFailedIngestions = ingestionJobs.filter((job) =>
    ["running", "queued", "failed", "interrupted"].includes(job.status),
  );
  function artifacts(kind: ArtifactKind) {
    return state?.run[kind] ?? [];
  }
  return (
    <div className="shell" data-sidebar-collapsed={sidebarCollapsed} data-sidebar-resizing={resizing}
      style={{ "--sidebar-width": `${sidebarWidth}px` } as React.CSSProperties}>
      <aside id="workbench-sidebar" aria-label="Workbench sidebar">
        <div className="sidebar-top">
          <div className="brand" hidden={sidebarCollapsed}>
            SDLC<span>Requirements to reviewed delivery</span>
          </div>
          <button type="button" className="sidebar-toggle" aria-expanded={!sidebarCollapsed}
            aria-controls="sidebar-controls" aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            onClick={() => setSidebarCollapsed((collapsed) => !collapsed)}>
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
              strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M4 5h16v14H4z M9 5v14" />
              <path d={sidebarCollapsed ? "m13 9 3 3-3 3" : "m16 9-3 3 3 3"} />
            </svg>
          </button>
        </div>
        <div className="sidebar-scroll">
          <div id="sidebar-controls" hidden={sidebarCollapsed}>
            <label>
              Project
              <select
                value={project}
                disabled={busy}
                onChange={(e) => selectProject(e.target.value)}
              >
                <option value="">Select project</option>
                {projects.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </label>
            <button type="button" className="project-delete" disabled={!selectedProject || busy}
              onClick={() => void deleteProject()}>
              Delete project
            </button>
            <div className="create">
              <input
                aria-label="New project name"
                placeholder="New project name"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
              <button disabled={!name.trim() || busy} onClick={() => void create()}>
                Create
              </button>
            </div>
          </div>
          <nav aria-label="Workbench navigation">
            {tabs.map((t) => (
              <button
                className={tab === t ? "active" : ""}
                aria-current={tab === t ? "page" : undefined}
                aria-label={t}
                title={sidebarCollapsed ? t : undefined}
                onClick={() => {
                  setEditing(null);
                  setTab(t);
                }}
                key={t}
              >
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                  strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d={tabIcons[t]} />
                </svg>
                {!sidebarCollapsed && <span>{t}</span>}
              </button>
            ))}
          </nav>
          <small hidden={sidebarCollapsed}>Local JSON storage<br />Offline mock available</small>
        </div>
        {!sidebarCollapsed && <div className="sidebar-resize" role="separator" tabIndex={0}
          aria-label="Resize sidebar" aria-orientation="vertical" aria-controls="workbench-sidebar"
          aria-valuemin={sidebarMin} aria-valuemax={sidebarMax} aria-valuenow={sidebarWidth}
          onPointerDown={(event) => {
            if (event.button !== 0 || drag.current) return;
            event.currentTarget.setPointerCapture(event.pointerId);
            drag.current = { pointerId: event.pointerId, startX: event.clientX, startWidth: sidebarWidth };
            setResizing(true);
          }}
          onPointerMove={(event) => {
            const start = drag.current;
            if (start?.pointerId === event.pointerId) {
              setSidebarWidth(clampSidebarWidth(start.startWidth + event.clientX - start.startX));
            }
          }}
          onLostPointerCapture={(event) => {
            if (drag.current?.pointerId !== event.pointerId) return;
            drag.current = null;
            setResizing(false);
          }}
          onKeyDown={(event) => {
            if (event.key === "Home") setSidebarWidth(sidebarMin);
            else if (event.key === "End") setSidebarWidth(sidebarMax);
            else if (event.key === "ArrowLeft") setSidebarWidth((width) => clampSidebarWidth(width - 10));
            else if (event.key === "ArrowRight") setSidebarWidth((width) => clampSidebarWidth(width + 10));
            else return;
            event.preventDefault();
          }} />}
      </aside>
      <main>
        <header>
          <div>
            <p className="eyebrow">AI WORKBENCH</p>
            <h1>{tab}</h1>
          </div>
          <label>
            Workflow snapshot
            <select value={runId} onChange={(e) => setRunId(e.target.value)}>
              <option value="">Select run</option>
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.query} · {r.run_id.slice(0, 8)}
                </option>
              ))}
            </select>
          </label>
          <HeaderActions theme={theme} username={username} logout={logout}
            toggleTheme={() => setTheme((current) => current === "dark" ? "light" : "dark")} />
        </header>
        {error && (
          <div role="alert" className="error">
            {error}
          </div>
        )}
        {!project ? (
          <section>
            <h2>Start with a project</h2>
            <p>
              Create an isolated workspace, upload your requirements and
              generate a reviewable workflow.
            </p>
          </section>
        ) : (
          <>
            <section className="toolbar">
              <input
                aria-label="Generation query"
                placeholder="Optional query; empty processes complete documents"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
              <label>
                Story limit
                <input
                  type="number"
                  min="1"
                  max="20"
                  value={maxStories}
                  onChange={(e) => setMax(Number(e.target.value))}
                />
              </label>
              <button
                disabled={busy || !hasDocuments}
                onClick={() =>
                  void action(() =>
                    api<{ id: string }>(base + "/jobs", "POST", {
                      mode: query ? "query" : "document",
                      ...(query ? { query } : {}),
                      max_stories: maxStories,
                      max_refine_rounds: 2,
                    }).then((job) => {
                      submittedJob.current = job.id;
                    }),
                  )
                }
              >
                Generate workflow
              </button>
              {!hasDocuments && <small>Upload a document in Documents to enable generation.</small>}
            </section>
            {needsManualReview && tab !== "Traceability" && (
              <section className="review-notice" role="status">
                <strong>Needs manual review</strong>
                <p>The generated snapshot is available. Some criteria still need semantic review.</p>
                <button type="button" onClick={() => { setEditing(null); setTab("Traceability"); }}>
                  Open quality review
                </button>
              </section>
            )}
            {jobs
              .filter((j) =>
                j.kind !== "ingestion" && ["queued", "running", "failed", "interrupted"].includes(
                  j.status,
                ),
              )
              .map((j) => (
                <section key={j.id}>
                  <strong>
                    {j.status}: {j.stage}
                  </strong>
                  <progress value={j.progress} max="100" />
                  {j.error && <p>{j.error}</p>}
                </section>
              ))}
            {tab === "Documents" && (
              <section>
                <h2>Project knowledge base</h2>
                <p>
                  PDF, DOCX, Markdown, TXT and Excel. Uploading the same name
                  creates a new source version.
                </p>
                {activeOrFailedIngestions.map((job) => (
                  <article className={`ingestion-card ingestion-${job.status}`} key={job.id} aria-live="polite">
                    <div className="row">
                      <h3>{job.document}</h3>
                      <span className={`badge status-${job.status}`}>
                        {job.status === "running" ? "Processing" : job.status}
                      </span>
                    </div>
                    <p className="ingestion-current">
                      {job.status === "failed"
                        ? `Failed during ${stageLabel(job.failed_stage ?? job.stage)}`
                        : job.status === "queued"
                          ? "Queued for processing"
                          : stageLabel(job.stage)}
                      {job.status === "running" && <span className="ingestion-spinner" aria-label="Processing" />}
                    </p>
                    {job.stage === "uploading" && job.status === "running"
                      ? <progress className="indeterminate" max="100" aria-label="Uploading document" />
                      : <progress value={job.progress} max="100" aria-label="Ingestion stages completed" />}
                    <div className="ingestion-progress-label">
                      <span>{job.progress}% of stages complete</span>
                      <span>Elapsed {elapsedLabel(job, clock)}</span>
                    </div>
                    <ol className="ingestion-stages">
                      {ingestionStages.map(([stage, label]) => {
                        const event = job.events?.find((item) => item.stage === stage);
                        const state = event?.status
                          ?? (job.stage === stage && job.status === "running" ? "running" : "pending");
                        return <li className={`stage-${state}`} key={stage}>{label}</li>;
                      })}
                    </ol>
                    {job.error && <p className="ingestion-error" role="alert">{job.error}</p>}
                  </article>
                ))}
                <form className="knowledge-grid" onSubmit={(event) => {
                  event.preventDefault();
                  void upload(event.currentTarget);
                }}>
                  <label>Documents<input name="files" type="file" multiple required
                    accept=".pdf,.docx,.md,.txt,.xlsx,.xlsm" /></label>
                  <label>Document type<select name="doc_type">
                    <option>BRD</option><option>PRD</option><option>Test</option><option>Other</option>
                  </select></label>
                  <label>OCR for scanned PDFs<select name="ocr">
                    <option value="">Server default</option><option value="true">Enabled</option>
                    <option value="false">Disabled</option>
                  </select></label>
                  <button disabled={busy}>Upload documents</button>
                </form>
                {Object.entries(documents).map(([name, details]) => {
                  const ingestion = ingestionJobs
                    .filter((job) => job.result?.document === name
                      && job.result.version === details.version)
                    .sort((left, right) => (right.created ?? 0) - (left.created ?? 0))[0];
                  const result = ingestion?.result;
                  return (
                    <article className="document-card" key={name}>
                      <div className="row">
                        <h3>{name}</h3>
                        <span className="badge status-approved">Ready for retrieval</span>
                      </div>
                      <dl className="document-facts">
                        <div><dt>Type</dt><dd>{details.doc_type ?? result?.doc_type ?? "Not recorded"}</dd></div>
                        <div><dt>Version</dt><dd>{details.version ?? "—"}</dd></div>
                        <div><dt>Total chunks</dt><dd>{details.chunks ?? result?.chunks ?? "—"}</dd></div>
                        <div><dt>Embedding model</dt><dd>{result?.embedding_model ?? "Not recorded for this version"}</dd></div>
                        <div><dt>Embedding dimensions</dt><dd>{result?.embedding_dimensions ?? "Not recorded"}</dd></div>
                        <div><dt>Vector indexing</dt><dd>{result?.indexing.vector ?? "Previously indexed"}</dd></div>
                        <div><dt>BM25 indexing</dt><dd>{result?.indexing.bm25 ?? "Previously indexed"}</dd></div>
                        <div><dt>Total processing time</dt><dd>{result ? `${result.processing_time_seconds.toFixed(2)}s` : "Not recorded"}</dd></div>
                      </dl>
                      <details className="document-technical">
                        <summary>Technical details</summary>
                        <pre>{JSON.stringify({
                          document: details,
                          ...(result ? { ingestion: result } : {}),
                        }, null, 2)}</pre>
                      </details>
                      <DocumentVersions key={base + name} api={api} base={base} name={name} />
                      <button
                        onClick={() =>
                          void action(() =>
                            api(
                              base + "/documents/" + encodeURIComponent(name),
                              "DELETE",
                            ),
                          )
                        }
                      >
                        Delete source and versions
                      </button>
                    </article>
                  );
                })}
              </section>
            )}
            {tab === "Search" && <Search key={base} api={api} base={base} names={Object.keys(documents)} />}
            {tab === "Extract" && <ExtractRequirements key={base} api={api} base={base} names={Object.keys(documents)} />}
            {!state && (artifactTab[tab] || ["Traceability", "Approvals", "Integrations", "History", "Exports"].includes(tab)) && (
              <section>
                Generate a workflow to review requirements, stories and tests.
              </section>
            )}
            {state && artifactTab[tab] && (
              <>
                <div className="stats">
                  <span>Snapshot revision {state.revision}</span>
                  <span>
                    Mapped criterion coverage {state.run.coverage.percent}%
                  </span>
                  <span>{artifacts(kind).length} artifacts</span>
                </div>
                {artifacts(kind).map((a) => {
                  const status = artifactStatus(state, kind, a.id);
                  return (
                    <article key={a.id}>
                      <div className="row">
                        <h3>{String(a.title || a.text)}</h3>
                        <span className={`badge status-${status}`}>
                          {status}
                        </span>
                      </div>
                      <small>
                        {a.id} ? version {state.versions[kind + ":" + a.id]}
                      </small>
                      {a.i_want !== undefined && (
                        <p>
                          As a {String(a.as_a)}, I want {String(a.i_want)}, so
                          that {String(a.so_that)}.
                        </p>
                      )}
                      {["acceptance_criteria", "steps"].map(
                        (field) =>
                          Array.isArray(a[field]) && (
                            <ol key={field}>
                              {(a[field] as string[]).map((text, i) => (
                                <li key={i}>{text}</li>
                              ))}
                            </ol>
                          ),
                      )}
                      {a.expected !== undefined && (
                        <p>Expected: {String(a.expected)}</p>
                      )}
                      <details>
                        <summary>Traceability and supporting evidence</summary>
                        <pre>
                          {JSON.stringify(
                            {
                              sources: a.sources,
                              requirements: a.requirement_ids,
                              criteria: a.criterion_ids,
                            },
                            null,
                            2,
                          )}
                        </pre>
                        {Array.isArray(a.sources) && a.sources.map((source, index) => {
                          const chunkId = typeof source === "string" ? source : source?.chunk_id;
                          return typeof chunkId === "string" &&
                            <SourceInspection key={base + chunkId + ":" + index}
                              api={api} base={base} chunkId={chunkId} />;
                        })}
                      </details>
                      <div className="actions">
                        <button
                          onClick={() => {
                            setEditRevision(state.revision);
                            setEditing({ ...a });
                          }}
                        >
                          Edit
                        </button>
                        <button
                          onClick={() => void decide(kind, a, "approved")}
                        >
                          Approve
                        </button>
                        <button
                          onClick={() => void decide(kind, a, "rejected")}
                        >
                          Reject
                        </button>
                        <button
                          onClick={() =>
                            void action(() =>
                              api(runBase + "/regenerate", "POST", {
                                requirement_ids:
                                  kind === "requirements" ? [a.id] : [],
                                story_ids: kind === "stories" ? [a.id] : [],
                                test_case_ids:
                                  kind === "test_cases" ? [a.id] : [],
                                actor,
                              }),
                            )
                          }
                        >
                          Regenerate selected artifact
                        </button>
                      </div>
                    </article>
                  );
                })}
              </>
            )}
            {editing && (
              <section className="editor">
                <h2>Edit artifact</h2>
                <p>
                  Saving clears approvals and semantic review. Changing criteria
                  removes stale tests; regenerate them after editing.
                </p>
                {Object.entries(editing)
                  .filter(
                    ([key, value]) =>
                      [
                        "text",
                        "title",
                        "as_a",
                        "i_want",
                        "so_that",
                        "preconditions",
                        "expected",
                        "acceptance_criteria",
                        "steps",
                      ].includes(key) &&
                      (typeof value === "string" || Array.isArray(value)),
                  )
                  .map(([key, value]) => (
                    <label key={key}>
                      {key.replaceAll("_", " ")}
                      <textarea
                        value={
                          Array.isArray(value)
                            ? value.join("\n")
                            : String(value)
                        }
                        onChange={(e) =>
                          setEditing({
                            ...editing,
                            [key]: Array.isArray(value)
                              ? e.target.value.split("\n").filter(Boolean)
                              : e.target.value,
                          })
                        }
                      />
                    </label>
                  ))}
                <button
                  disabled={busy}
                  onClick={() =>
                    void action(async () => {
                      await api(
                        runBase + "/artifacts/" + kind + "/" + editing.id,
                        "PUT",
                        {
                          payload: editing,
                          revision: editRevision,
                          actor,
                          comment,
                        },
                      );
                      setEditing(null);
                    })
                  }
                >
                  Save draft
                </button>
                <button onClick={() => setEditing(null)}>Cancel</button>
              </section>
            )}
            {state && tab === "Traceability" && (
              <>
                <section>
                  <h2>Requirement coverage and gaps</h2>
                  <pre>
                    {JSON.stringify(state.run.requirement_coverage, null, 2)}
                  </pre>
                </section>
                <section>
                  <h2>Semantic quality review</h2>
                  <p>
                    Mock mode marks semantic entailment as unverified. Real
                    model judgments still require human review.
                  </p>
                  {needsManualReview && <p className="review-notice" role="status">
                    <strong>Needs manual review.</strong> Inspect the saved artifacts or retry AI review.
                  </p>}
                  <button
                    disabled={busy}
                    onClick={() =>
                      void action(() => api(runBase + "/review", "POST"))
                    }
                  >
                    {needsManualReview ? "Retry AI review" : "Review current snapshot"}
                  </button>
                  <pre>{JSON.stringify(state.semantic_review, null, 2)}</pre>
                </section>
                <section>
                  <h2>Source change impact</h2>
                  <pre>{JSON.stringify(impact, null, 2)}</pre>
                </section>
              </>
            )}
            {state && tab === "Approvals" && (
              <section>
                <h2>Review queue</h2>
                <label>
                  Reviewer
                  <input
                    value={actor}
                    onChange={(e) => setActor(e.target.value)}
                  />
                </label>
                <label>
                  Review note
                  <textarea
                    value={comment}
                    onChange={(e) => setComment(e.target.value)}
                  />
                </label>
                {artifactKinds.flatMap((k) =>
                  artifacts(k).map((a) => {
                    const status = artifactStatus(state, k, a.id);
                    return (
                      <article key={k + a.id}>
                        <strong>
                          {k}: {String(a.title || a.text)}
                        </strong>
                        <p className={`status-text status-${status}`}>
                          {status}
                        </p>
                        <button onClick={() => void decide(k, a, "approved")}>
                          Approve current version
                        </button>
                        <button onClick={() => void decide(k, a, "rejected")}>
                          Reject
                        </button>
                      </article>
                    );
                  }),
                )}
              </section>
            )}
            {state && tab === "Integrations" && (
              <section>
                <h2>Publish approved artifacts</h2>
                <p>
                  Mode: {mode}. Upstream requirements and stories must also be
                  approved. Credentials remain on the backend.
                </p>
                {["jira", "testrail"].map((target) => (
                  <button
                    key={target}
                    disabled={busy}
                    onClick={() =>
                      void action(() =>
                        api(runBase + "/publish", "POST", { target }),
                      )
                    }
                  >
                    Publish to {target}
                  </button>
                ))}
                {state.publications.map((p, i) => (
                  <article key={i}>
                    <pre>{JSON.stringify(p, null, 2)}</pre>
                    {p.status !== "published" && p.status !== "failed" && (
                      <button
                        onClick={() => {
                          const external_id = window.prompt(
                            "Verified remote ID, or ABSENT after checking the remote system",
                          );
                          if (external_id)
                            void action(() =>
                              api(runBase + "/publications/reconcile", "POST", {
                                key: p.key,
                                actor,
                                ...(external_id === "ABSENT"
                                  ? { confirmed_absent: true }
                                  : { external_id }),
                              }),
                            );
                        }}
                      >
                        Reconcile outcome
                      </button>
                    )}
                  </article>
                ))}
              </section>
            )}
            {state && tab === "History" && (
              <section>
                <h2>Workflow metrics</h2>
                <pre>{JSON.stringify(state.metrics, null, 2)}</pre>
                <h2>Approval and artifact history</h2>
                {state.history.map((event, i) => (
                  <details key={i}>
                    <summary>
                      Event {i + 1}:{" "}
                      {String((event as Record<string, unknown>).action)}
                    </summary>
                    <pre>{JSON.stringify(event, null, 2)}</pre>
                  </details>
                ))}
              </section>
            )}
            {state && state.run.run_id === runId && tab === "Exports" &&
              <Exports key={runBase} path={runBase} runId={state.run.run_id} run={state.run} />}
            {tab === "Delivery" && (runId
              ? <Delivery key={runBase} api={api} path={runBase + "/delivery"} runId={runId} />
              : <section>Select a workflow snapshot to generate a delivery bundle.</section>)}
            {tab === "Incidents" && <Incidents key={base} api={api} path={base + "/incidents"} />}
            {tab === "Settings" && <Feedback key={base} api={api} base={base} />}
            {tab === "Settings" && (
              <section>
                <h2>Project settings</h2>
                <label>
                  Integration mode
                  <select
                    value={mode}
                    onChange={(e) => {
                      settingsDirty.current = true;
                      setMode(e.target.value);
                    }}
                  >
                    <option value="mock">Mock ? local records</option>
                    <option value="real">
                      Real ? configured REST services
                    </option>
                  </select>
                </label>
                <button
                  onClick={() =>
                    void action(async () => {
                      await api(base + "/settings", "PUT", {
                        integration_mode: mode,
                      });
                      settingsDirty.current = false;
                    })
                  }
                >
                  Save settings
                </button>
                <p>
                  Signed in as <strong>{username}</strong>. Everyone in this
                  classroom shares the workspace. Reviewer names are audit labels.
                </p>
                <p>
                  Set the LLM provider and credentials in .env. Configure models,
                  embeddings, OCR and integration destinations in sdlc/config.py.
                </p>
              </section>
            )}
          </>
        )}
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <ProtectedRoute>{(session) => <App {...session} />}</ProtectedRoute>
  </React.StrictMode>,
);
