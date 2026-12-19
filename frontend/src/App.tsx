import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent, ReactNode } from "react";
import {
  Activity,
  ArrowDownToLine,
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Clock3,
  Copy,
  Download,
  Film,
  FolderOpen,
  Gauge,
  HardDrive,
  LayoutDashboard,
  LoaderCircle,
  Menu,
  MessageSquareText,
  Play,
  Plus,
  RefreshCw,
  Scissors,
  Search,
  Settings2,
  ShieldCheck,
  Sparkles,
  Square,
  Subtitles,
  Timer,
  Upload,
  Video,
  WandSparkles,
  X,
  AlertTriangle,
  BookOpen,
  Layers3,
  Cpu,
  CircleDot,
} from "lucide-react";
import { api, request } from "./api";
import type {
  Clip,
  Dashboard,
  Job,
  Mode,
  FormatId,
  Project,
  ProjectDetail,
  Story,
  SystemInfo,
  View,
} from "./types";

const NAV: { id: View; label: string; icon: typeof Video }[] = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "library", label: "Video Library", icon: Film },
  { id: "stories", label: "Cerita & Klip", icon: Scissors },
  { id: "activity", label: "Aktivitas", icon: Activity },
  { id: "settings", label: "Pengaturan", icon: Settings2 },
];
const MODE_LABEL: Record<Mode, string> = {
  segment: "Per segmen",
  context: "Dengan konteks",
  context_glossary: "Konteks + glosarium",
};
const FORMAT_LABEL: Record<FormatId, string> = {
  landscape: "Video biasa · 16:9",
  shorts: "YouTube Shorts · 9:16",
};
const STORY_SELECTION_LABEL: Record<Project["story_selection_status"], string> = {
  curated: "Kurasi dari transkrip",
  partial: "Seleksi cerita sebagian",
  running: "Seleksi cerita berjalan",
  failed: "Seleksi cerita terkendala",
  completed: "Seleksi cerita selesai",
  no_story: "Belum ada cerita utuh",
  not_run: "Seleksi cerita belum dijalankan",
};
const FILE_LABEL: Record<string, string> = {
  "youtube_landscape.mp4": "Video biasa · 16:9 · 1080p",
  "youtube_shorts.mp4": "YouTube Shorts · 9:16 · 1080 × 1920",
  "clip_subbed.mp4": "Video sumber bersubtitle",
  "clip.mp4": "Klip tanpa subtitle",
  "title.txt": "Judul posting",
  "caption.txt": "Caption posting",
  "posting.md": "Judul, caption & inti cerita",
  "subtitles.youtube_landscape.ass": "Subtitle video biasa",
  "subtitles.youtube_shorts.ass": "Subtitle YouTube Shorts",
};
const CATEGORY: Record<string, string> = {
  anecdote: "Cerita personal",
  humorous_dialogue: "Dialog lucu",
  gameplay_commentary: "Momen gameplay",
  explanation: "Penjelasan",
  reaction_dialogue: "Reaksi & percakapan",
};
const ACTION: Record<string, string> = {
  process: "Analisis video",
  editorial: "Generate cerita & caption",
  translate: "Terjemahkan subtitle",
  export: "Export klip",
  preview: "Buat preview",
};
const STATUS: Record<string, string> = {
  ready: "Export tersedia",
  review: "Perlu review",
  analyzed: "Transkrip tersedia",
  imported: "Belum ditranskripsikan",
  processing: "Sedang diproses",
  error: "Ada kendala",
  queued: "Dalam antrean",
  running: "Sedang berjalan",
  completed: "Selesai",
  failed: "Gagal",
  cancelled: "Dibatalkan",
  interrupted: "Terhenti",
};
const STAGE: Record<string, string> = {
  ingest: "Membaca video",
  audio: "Menyiapkan audio",
  asr: "Transkripsi Jepang",
  summary: "Merangkum konteks",
  highlights: "Mencari alur cerita",
  editorial: "Menulis judul & caption",
  translation: "Menerjemahkan subtitle",
  translate: "Menerjemahkan subtitle",
  export: "Merender klip",
  render: "Merender video",
  preview: "Membuat preview",
};

function time(value: number, precise = false) {
  const secs = Math.max(0, value || 0);
  const h = Math.floor(secs / 3600),
    m = Math.floor((secs % 3600) / 60),
    s = Math.floor(secs % 60);
  return `${h ? `${h}:` : ""}${h ? String(m).padStart(2, "0") : m}:${String(s).padStart(2, "0")}${precise ? `.${String(Math.round((secs % 1) * 100)).padStart(2, "0")}` : ""}`;
}
function duration(value: number) {
  if (value >= 3600)
    return `${Math.floor(value / 3600)}j ${Math.round((value % 3600) / 60)}m`;
  if (value >= 60)
    return `${Math.floor(value / 60)}m ${Math.round(value % 60)}d`;
  return `${Math.round(value)} detik`;
}
function date(value?: string | null) {
  if (!value) return "—";
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime())
    ? "—"
    : parsed.toLocaleString("id-ID", {
        day: "numeric",
        month: "short",
        hour: "2-digit",
        minute: "2-digit",
      });
}
function active(job: Job) {
  return ["queued", "running"].includes(job.status);
}
function stageName(stage: { stage?: string; name?: string }) {
  const value = stage.stage || stage.name || "proses";
  return STAGE[value] || value.replaceAll("_", " ");
}
function initials(name: string) {
  return (name || "VT")
    .split(/\s+/)
    .map((x) => x[0])
    .slice(0, 2)
    .join("")
    .toUpperCase();
}
function installedLocalModels(values: unknown[]) {
  return Array.from(new Set(values.flatMap((value) => {
    const record = value && typeof value === "object" ? value as Record<string, unknown> : null;
    if (record?.remote_host || record?.remote_model) return [];
    const name = typeof value === "string" ? value : String(record?.name || record?.model || "");
    return /^[A-Za-z0-9][A-Za-z0-9._-]*(?:\/[A-Za-z0-9][A-Za-z0-9._-]*)*(?::[A-Za-z0-9][A-Za-z0-9._-]*)?$/.test(name) && name.length <= 128 && !name.toLowerCase().endsWith(":cloud") ? [name] : [];
  }))).sort();
}
function Button({
  children,
  onClick,
  className = "",
  disabled,
  type = "button",
  title,
}: {
  children: ReactNode;
  onClick?: () => void;
  className?: string;
  disabled?: boolean;
  type?: "button" | "submit";
  title?: string;
}) {
  return (
    <button
      type={type}
      onClick={onClick}
      className={`button ${className}`}
      disabled={disabled}
      title={title}
    >
      {children}
    </button>
  );
}
function Badge({
  children,
  tone = "",
}: {
  children: ReactNode;
  tone?: string;
}) {
  return <span className={`badge ${tone}`}>{children}</span>;
}
function Thumbnail({
  url,
  className = "",
  alt = "",
}: {
  url?: string | null;
  className?: string;
  alt?: string;
}) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [url]);
  return (
    <div className={`thumbnail ${className}`}>
      {url && !failed ? (
        <img
          src={url}
          alt={alt}
          loading="lazy"
          onError={() => setFailed(true)}
        />
      ) : (
        <div className="thumbnail-placeholder">
          <Film size={30} />
          <span>Video lokal</span>
        </div>
      )}
    </div>
  );
}
function Empty({
  icon: Icon = Film,
  title,
  description,
  action: actionNode,
}: {
  icon?: typeof Film;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="empty">
      <div className="empty-icon">
        <Icon size={28} strokeWidth={1.5} />
      </div>
      <h3>{title}</h3>
      <p>{description}</p>
      {actionNode}
    </div>
  );
}
function SectionHeading({
  eyebrow,
  title,
  children,
}: {
  eyebrow?: string;
  title: string;
  children?: ReactNode;
}) {
  return (
    <div className="section-heading">
      <div>
        {eyebrow && <span className="eyebrow">{eyebrow}</span>}
        <h2>{title}</h2>
      </div>
      {children}
    </div>
  );
}
function ReviewBadge({ clip }: { clip: Clip }) {
  return clip.needs_review ? (
    <Badge tone="amber">
      <CircleDot size={11} /> Perlu review
    </Badge>
  ) : clip.exports?.length ? (
    <Badge tone="green">
      <Check size={11} /> Export tersedia
    </Badge>
  ) : (
    <Badge tone="violet">Kandidat klip</Badge>
  );
}

export default function App() {
  const [view, setView] = useState<View>("dashboard");
  const [dashboard, setDashboard] = useState<Dashboard | null>(null);
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [projectId, setProjectId] = useState<string | null>(null);
  const [clipId, setClipId] = useState<string | null>(null);
  const [project, setProject] = useState<ProjectDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [projectLoading, setProjectLoading] = useState(false);
  const [error, setError] = useState("");
  const [toast, setToast] = useState("");
  const [importOpen, setImportOpen] = useState(false);
  const [mobileNav, setMobileNav] = useState(false);
  const [busy, setBusy] = useState("");
  const [search, setSearch] = useState("");
  const [connection, setConnection] = useState(true);
  const firstLoad = useRef(true);
  const toastTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const activeProjectId = useRef<string | null>(null);
  const projectRequest = useRef<{
    id: string;
    controller: AbortController;
    promise: Promise<void>;
  } | null>(null);
  const dashboardRequest = useRef<Promise<void> | null>(null);

  const selectProject = useCallback((id: string | null) => {
    if (activeProjectId.current !== id) {
      activeProjectId.current = id;
      projectRequest.current?.controller.abort();
      projectRequest.current = null;
      setProject(null);
      setProjectLoading(Boolean(id));
    }
    setProjectId(id);
  }, []);
  const loadProject = useCallback((id: string) => {
    if (activeProjectId.current !== id) return Promise.resolve();
    if (projectRequest.current?.id === id) return projectRequest.current.promise;
    const controller = new AbortController();
    const promise = request<ProjectDetail>(`/api/projects/${encodeURIComponent(id)}`, {
      signal: controller.signal,
    })
      .then((data) => {
        if (!controller.signal.aborted && activeProjectId.current === id) setProject(data);
      })
      .catch((e) => {
        if (!controller.signal.aborted && activeProjectId.current === id) setError(e.message);
      })
      .finally(() => {
        if (projectRequest.current?.controller === controller) projectRequest.current = null;
      });
    projectRequest.current = { id, controller, promise };
    return promise;
  }, []);

  const notify = useCallback((message: string) => {
    setToast(message);
    if (toastTimer.current) clearTimeout(toastTimer.current);
    toastTimer.current = setTimeout(() => setToast(""), 5500);
  }, []);
  const refresh = useCallback(
    (withProject = false) => {
      if (dashboardRequest.current) return dashboardRequest.current;
      const selectedProject = activeProjectId.current;
      const promise = (async () => {
        try {
          const data = await api.dashboard();
          setDashboard(data);
          setConnection(true);
          if (withProject && selectedProject && activeProjectId.current === selectedProject)
            await loadProject(selectedProject);
          if (firstLoad.current) setError("");
        } catch (e) {
          setConnection(false);
          if (firstLoad.current || withProject) setError((e as Error).message);
        } finally {
          firstLoad.current = false;
          setLoading(false);
          dashboardRequest.current = null;
        }
      })();
      dashboardRequest.current = promise;
      return promise;
    },
    [loadProject],
  );
  useEffect(() => {
    void refresh();
    const timer = setInterval(() => void refresh(Boolean(activeProjectId.current)), 6000);
    return () => clearInterval(timer);
  }, [refresh]);
  useEffect(() => {
    void api
      .system()
      .then(setSystem)
      .catch(() => {});
  }, []);
  useEffect(() => {
    if (!projectId) return;
    let alive = true;
    setProjectLoading(true);
    void loadProject(projectId).finally(() => {
      if (alive && activeProjectId.current === projectId) setProjectLoading(false);
    });
    return () => {
      alive = false;
    };
  }, [loadProject, projectId]);
  useEffect(() => () => projectRequest.current?.controller.abort(), []);
  useEffect(() => {
    const parse = () => {
      const hash = location.hash.slice(1);
      if (hash.startsWith("project/")) {
        const [, id, cid] = hash.split("/");
        selectProject(decodeURIComponent(id));
        setClipId(cid ? decodeURIComponent(cid) : null);
      } else if (NAV.some((x) => x.id === hash)) {
        setView(hash as View);
        selectProject(null);
        setClipId(null);
      }
    };
    parse();
    addEventListener("hashchange", parse);
    return () => removeEventListener("hashchange", parse);
  }, [selectProject]);
  const navigate = (next: View) => {
    setView(next);
    selectProject(null);
    setClipId(null);
    setMobileNav(false);
    setSearch("");
    location.hash = next;
  };
  const openProject = (id: string, cid?: string) => {
    selectProject(id);
    setClipId(cid || null);
    location.hash = `project/${encodeURIComponent(id)}${cid ? `/${encodeURIComponent(cid)}` : ""}`;
    window.scrollTo({ top: 0, behavior: "smooth" });
  };
  const runJob = async (
    action: string,
    id: string | null,
    options: Record<string, unknown> = {},
  ) => {
    setBusy(action);
    setError("");
    try {
      await api.job(action, id, options);
      notify(`${ACTION[action] || action} masuk antrean.`);
      await refresh();
      if (action === "process") {
        setImportOpen(false);
        navigate("activity");
      }
    } catch (e) {
      setError((e as Error).message);
      throw e;
    } finally {
      setBusy("");
    }
  };
  const jobAction = async (job: Job, action: "cancel" | "retry") => {
    setBusy(job.id);
    try {
      await api[action](job.id);
      notify(
        action === "cancel"
          ? "Permintaan pembatalan dikirim."
          : "Proses masuk antrean lagi.",
      );
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy("");
    }
  };
  const jobs = dashboard?.jobs || [];
  const runningJobs = jobs.filter(active);
  const stories = dashboard?.stories || [];
  const pageTitle = projectId
    ? "Clip workspace"
    : NAV.find((x) => x.id === view)?.label || "Dashboard";
  const filteredProjects = (dashboard?.projects || []).filter((p) =>
    `${p.title} ${p.creator} ${p.creator_display_name} ${p.clips.map((c) => c.essence).join(" ")}`
      .toLowerCase()
      .includes(search.toLowerCase()),
  );
  const filteredStories = stories.filter((s) =>
    `${s.title} ${s.essence} ${s.creator} ${s.project_title}`
      .toLowerCase()
      .includes(search.toLowerCase()),
  );
  const hasActive = Boolean(busy || runningJobs.length);

  return (
    <div className="app-shell" data-testid="app-shell">
      {mobileNav && (
        <div className="sidebar-scrim" onClick={() => setMobileNav(false)} />
      )}
      <aside className={`sidebar ${mobileNav ? "is-open" : ""}`}>
        <a
          className="brand"
          href="#dashboard"
          onClick={() => navigate("dashboard")}
          aria-label="VTubeClip Dashboard"
        >
          <span className="brand-mark">
            <span />
            <Play size={17} fill="currentColor" />
          </span>
          <span>
            vtubeclip<span className="brand-studio">CREATOR STUDIO</span>
          </span>
        </a>
        <div className="workspace-label">
          WORKSPACE <span>LOCAL</span>
        </div>
        <nav aria-label="Navigasi utama">
          {NAV.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={`nav-item ${!projectId && view === id ? "active" : ""}`}
              onClick={() => navigate(id)}
            >
              <Icon size={19} />
              <span>{label}</span>
              {id === "activity" && runningJobs.length > 0 && (
                <span className="nav-count">{runningJobs.length}</span>
              )}
              {id === "stories" && stories.length > 0 && (
                <span className="nav-count muted">{stories.length}</span>
              )}
            </button>
          ))}
        </nav>
        <div className="sidebar-note">
          <div className="note-orbit">
            <Sparkles size={22} />
          </div>
          <h3>
            Momen bagus.
            <br />
            Cerita yang utuh.
          </h3>
          <p>Temukan konteks, reaksi, dan bagian yang membuat klip berarti.</p>
          <button onClick={() => navigate("stories")}>
            Jelajahi cerita <ArrowUpRight size={14} />
          </button>
        </div>
        <div className="sidebar-bottom">
          <div className="local-indicator">
            <span className={`connection-dot ${connection ? "" : "offline"}`} />
            <span>{connection ? "Local workspace" : "Backend terputus"}</span>
            <ShieldCheck size={14} />
          </div>
          <div className="workspace-user">
            <div className="avatar">VT</div>
            <div>
              <strong>My Creator Studio</strong>
              <span>Di komputer ini</span>
            </div>
            <Settings2
              size={16}
              onClick={() => navigate("settings")}
              className="muted-icon"
            />
          </div>
        </div>
      </aside>
      <div className="main-shell">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="icon-button mobile-menu"
              onClick={() => setMobileNav(true)}
              aria-label="Buka navigasi"
            >
              <Menu size={21} />
            </button>
            <span className="breadcrumb">
              Workspace <ChevronRight size={13} /> <strong>{pageTitle}</strong>
            </span>
          </div>
          <div className="topbar-right">
            <span className="local-pill">
              <span /> LOCAL MODE
            </span>
            <button
              className={`icon-button ${loading ? "spinning" : ""}`}
              aria-label="Refresh data"
              onClick={() => void refresh(true)}
            >
              <RefreshCw size={17} />
            </button>
            <div className="top-avatar">VT</div>
          </div>
        </header>
        <main>
          {error && (
            <div className="notice error" role="alert">
              <AlertTriangle size={18} />
              <div>
                <strong>Ada kendala</strong>
                <p>{error}</p>
              </div>
              <Button
                className="small ghost"
                onClick={() => void refresh(true)}
              >
                Coba refresh
              </Button>
              <button
                className="icon-button"
                onClick={() => setError("")}
                aria-label="Tutup pesan error"
              >
                <X size={17} />
              </button>
            </div>
          )}
          {runningJobs.length > 0 && view !== "activity" && (
            <button
              className="running-banner"
              onClick={() => navigate("activity")}
            >
              <LoaderCircle size={17} className="spinning" />
              <strong>
                {ACTION[runningJobs[0].action] || runningJobs[0].action}
              </strong>
              <span>
                {runningJobs[0].message || STATUS[runningJobs[0].status]}
              </span>
              <span className="banner-link">
                Lihat aktivitas <ArrowRight size={14} />
              </span>
            </button>
          )}
          {projectId ? (
            projectLoading ? (
              <div className="page-loading">
                <LoaderCircle className="spinning" />
                <span>Membuka workspace video…</span>
              </div>
            ) : project ? (
              <ProjectWorkspace
                project={project}
                selectedClipId={clipId}
                onClipChange={setClipId}
                onBack={() => navigate("stories")}
                onProjectChange={setProject}
                onJob={runJob}
                busy={hasActive}
                notify={notify}
                onError={setError}
              />
            ) : (
              <Empty
                title="Video belum bisa dibuka"
                description="Refresh data atau kembali ke library untuk memilih video."
                action={
                  <Button onClick={() => navigate("library")}>
                    <ArrowLeft size={16} /> Video Library
                  </Button>
                }
              />
            )
          ) : (
            <>
              {view === "dashboard" && (
                <DashboardView
                  dashboard={dashboard}
                  loading={loading}
                  onImport={() => setImportOpen(true)}
                  onProject={openProject}
                  onView={navigate}
                />
              )}
              {view === "library" && (
                <>
                  <PageHeading
                    eyebrow="YOUR SOURCE MATERIAL"
                    title="Video Library"
                    description="Semua video sumber dan perjalanan ceritanya, di satu tempat."
                    action={
                      <Button
                        className="primary"
                        onClick={() => setImportOpen(true)}
                      >
                        <Plus size={17} /> Import video
                      </Button>
                    }
                  />
                  <SearchBar
                    value={search}
                    onChange={setSearch}
                    placeholder="Cari video, kreator, atau cerita…"
                    count={filteredProjects.length}
                    unit="video"
                  />
                  {filteredProjects.length ? (
                    <div className="library-grid">
                      {filteredProjects.map((p) => (
                        <ProjectCard
                          key={p.id}
                          project={p}
                          onOpen={() => openProject(p.id)}
                        />
                      ))}
                    </div>
                  ) : (
                    <Empty
                      title={
                        search
                          ? "Belum ada hasil yang cocok"
                          : "Mulai dari satu video"
                      }
                      description={
                        search
                          ? "Coba kata kunci lain atau hapus pencarian."
                          : "Tambahkan lokasi file video. Audio, cerita, dan klip diproses langsung di komputer ini."
                      }
                      action={
                        <Button
                          className="primary"
                          onClick={() => setImportOpen(true)}
                        >
                          <Plus size={16} /> Import video
                        </Button>
                      }
                    />
                  )}
                </>
              )}
              {view === "stories" && (
                <>
                  <PageHeading
                    eyebrow="MAKE EVERY CLIP MATTER"
                    title="Cerita & Klip"
                    description="Lihat apa yang terjadi, mengapa menarik, dan konteks yang perlu dipertahankan."
                    action={
                      <Button
                        className="primary"
                        onClick={() => setImportOpen(true)}
                      >
                        <Plus size={17} /> Temukan cerita baru
                      </Button>
                    }
                  />
                  <SearchBar
                    value={search}
                    onChange={setSearch}
                    placeholder="Cari inti cerita, judul, atau kreator…"
                    count={filteredStories.length}
                    unit="cerita"
                  />
                  {filteredStories.length ? (
                    <div className="story-grid">
                      {filteredStories.map((s) => (
                        <StoryCard
                          key={`${s.project_id}-${s.id}`}
                          story={s}
                          onOpen={() => openProject(s.project_id, s.id)}
                        />
                      ))}
                    </div>
                  ) : (
                    <Empty
                      icon={BookOpen}
                      title={
                        search
                          ? "Cerita belum ditemukan"
                          : "Cerita berikutnya mulai di sini"
                      }
                      description={
                        search
                          ? "Coba pencarian lain."
                          : "Analisis video untuk menemukan percakapan dan momen dengan alur yang utuh. Kandidat tetap bisa direview sebelum export."
                      }
                      action={
                        <Button
                          className="primary"
                          onClick={() => setImportOpen(true)}
                        >
                          <WandSparkles size={16} /> Analisis video
                        </Button>
                      }
                    />
                  )}
                </>
              )}
              {view === "activity" && (
                <ActivityView
                  jobs={jobs}
                  busy={busy}
                  onAction={jobAction}
                  onProject={openProject}
                />
              )}
              {view === "settings" && (
                <SettingsView
                  system={system}
                  onRefresh={async () => {
                    try {
                      setSystem(await api.system());
                      notify("Status sistem diperbarui.");
                    } catch (e) {
                      setError((e as Error).message);
                    }
                  }}
                />
              )}
            </>
          )}
          <footer className="page-footer">
            <span>VTubeClip Creator Studio</span>
            <span>
              Setiap klip, satu cerita. <span className="footer-dot">·</span>{" "}
              Workspace lokal
            </span>
          </footer>
        </main>
      </div>
      {toast && (
        <div className="toast" role="status">
          <CheckCircle2 size={18} />
          <span>{toast}</span>
          <button onClick={() => setToast("")} aria-label="Tutup notifikasi">
            <X size={15} />
          </button>
        </div>
      )}
      {importOpen && (
        <ImportModal
          onClose={() => setImportOpen(false)}
          onSubmit={(options) => runJob("process", null, options)}
          busy={busy === "process"}
          system={system}
        />
      )}
    </div>
  );
}

function PageHeading({
  eyebrow,
  title,
  description,
  action,
}: {
  eyebrow: string;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="page-heading">
      <div>
        <span className="eyebrow">{eyebrow}</span>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </div>
  );
}
function SearchBar({
  value,
  onChange,
  placeholder,
  count,
  unit,
}: {
  value: string;
  onChange: (s: string) => void;
  placeholder: string;
  count: number;
  unit: string;
}) {
  return (
    <div className="filter-bar">
      <label className="search-input">
        <Search size={17} />
        <input
          type="search"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={placeholder}
          aria-label={placeholder}
        />
      </label>
      <span>
        {count} {unit}
      </span>
    </div>
  );
}

function DashboardView({
  dashboard,
  loading,
  onImport,
  onProject,
  onView,
}: {
  dashboard: Dashboard | null;
  loading: boolean;
  onImport: () => void;
  onProject: (id: string, clip?: string) => void;
  onView: (view: View) => void;
}) {
  const stats = dashboard?.stats;
  const stories = dashboard?.stories || [];
  const projects = dashboard?.projects || [];
  const spotlight = stories[0];
  const coverage = stats?.source_duration_s
    ? Math.min(100, (stats.analyzed_duration_s / stats.source_duration_s) * 100)
    : 0;
  const categories = Object.entries(
    stories.reduce<Record<string, number>>(
      (values, s) => ({
        ...values,
        [s.category]: (values[s.category] || 0) + 1,
      }),
      {},
    ),
  );
  const ready = stats?.ready_clip_count || 0,
    review = stats?.review_clip_count || 0;
  return (
    <>
      <div className="page-heading dashboard-heading">
        <div>
          <span className="eyebrow">LET'S MAKE SOMETHING MEANINGFUL</span>
          <h1>
            Your creative overview<span className="heading-spark">✦</span>
          </h1>
          <p>Video panjang masuk. Cerita yang layak dibagikan keluar.</p>
        </div>
        <Button className="primary" onClick={onImport}>
          <Plus size={18} /> Import video
        </Button>
      </div>
      <section className="hero-panel">
        <div className="hero-copy">
          <span className="hero-kicker">
            <Sparkles size={13} /> MOMENTS WITH MEANING
          </span>
          <h2>
            Temukan momen terbaik.
            <br />
            Bikin <span>ceritanya terasa.</span>
          </h2>
          <p>
            Temukan inti percakapan, jaga konteksnya, lalu ubah menjadi klip
            dengan judul dan caption yang punya arti.
          </p>
          <div className="hero-actions">
            <Button
              className="primary"
              onClick={() =>
                spotlight
                  ? onProject(spotlight.project_id, spotlight.id)
                  : onImport
              }
            >
              {spotlight ? (
                <>
                  <Scissors size={16} /> Lanjutkan review
                </>
              ) : (
                <>
                  <Plus size={16} /> Mulai dari video
                </>
              )}
            </Button>
            <button className="text-button" onClick={() => onView("stories")}>
              Jelajahi cerita <ArrowRight size={15} />
            </button>
          </div>
          <div className="hero-meta">
            <span>
              <ShieldCheck size={13} /> Diproses lokal
            </span>
            <span>
              <MessageSquareText size={13} /> Berbasis transkrip
            </span>
          </div>
        </div>
        <div className="hero-feature">
          {spotlight ? (
            <button
              className="featured-video"
              onClick={() => onProject(spotlight.project_id, spotlight.id)}
              aria-label={`Review klip ${spotlight.title}`}
            >
              <Thumbnail
                url={spotlight.thumbnail_url}
                alt={spotlight.creator}
              />
              <div className="featured-top">
                <Badge tone="glass">
                  <span className="tiny-dot" /> CERITA PILIHAN
                </Badge>
                <span className="duration-tag">
                  {time(spotlight.duration_s)}
                </span>
              </div>
              <div className="featured-play">
                <Play size={21} fill="currentColor" />
              </div>
              <div className="featured-caption">
                <span>{spotlight.creator}</span>
                <h3>{spotlight.title}</h3>
                <div>
                  <Scissors size={12} /> {time(spotlight.start_s)} –{" "}
                  {time(spotlight.end_s)}{" "}
                  <span className="dot-separator">·</span>{" "}
                  {CATEGORY[spotlight.category] || "Cerita"}
                </div>
              </div>
            </button>
          ) : (
            <div className="hero-empty">
              <div className="hero-empty-art">
                <Video size={42} />
                <span className="floating-spark">
                  <Sparkles size={19} />
                </span>
              </div>
              <h3>Ruang untuk cerita pertamamu</h3>
              <p>Import satu video untuk mulai menemukan momen yang berarti.</p>
            </div>
          )}
          <span className="feature-under">
            {spotlight ? (
              <>
                <CircleDot size={12} />{" "}
                {spotlight.needs_review
                  ? "Draft cerita · periksa konteks sebelum dibagikan"
                  : "Kandidat dari video sumbermu"}
              </>
            ) : (
              <>
                <FolderOpen size={12} /> Mendukung video lokal berukuran besar
              </>
            )}
          </span>
        </div>
      </section>
      <section className="stats-grid" data-testid="dashboard-stats">
        {[
          {
            icon: Video,
            label: "Video di library",
            value: stats?.video_count || 0,
            detail: `${duration(stats?.source_duration_s || 0)} total video sumber`,
            className: "violet",
          },
          {
            icon: BookOpen,
            label: "Cerita ditemukan",
            value: stats?.story_count || 0,
            detail: "Inti momen dari transkrip",
            className: "pink",
          },
          {
            icon: Scissors,
            label: "Kandidat klip",
            value: stats?.clip_count || 0,
            detail: `${stats?.analyzed_video_count || 0} video memiliki transkrip`,
            className: "blue",
          },
          {
            icon: CheckCircle2,
            label: "Export tersedia",
            value: ready,
            detail: `${stats?.ready_video_variant_count || 0} versi YouTube · ${review} perlu review`,
            className: "green",
          },
        ].map(({ icon: Icon, label, value, detail, className }) => (
          <div className="stat-card" key={label}>
            <div className="stat-top">
              <span>{label}</span>
              <div className={`stat-icon ${className}`}>
                <Icon size={18} />
              </div>
            </div>
            <div className={`stat-value ${loading ? "skeleton-text" : ""}`}>
              {loading ? "—" : value}
              <span>
                {label.includes("Video")
                  ? "video"
                  : label.includes("Cerita")
                    ? "cerita"
                    : "klip"}
              </span>
            </div>
            <p>{detail}</p>
          </div>
        ))}
      </section>
      <div className="dashboard-content">
        <section className="stories-section">
          <SectionHeading
            eyebrow="THE STORY BEHIND THE MOMENT"
            title="Cerita yang perlu kamu lihat"
          >
            <button className="text-button" onClick={() => onView("stories")}>
              Semua cerita <ArrowUpRight size={15} />
            </button>
          </SectionHeading>
          {stories.length ? (
            <div className="spotlight-list">
              {stories.slice(0, 3).map((s, index) => (
                <button
                  className="story-row"
                  key={`${s.project_id}-${s.id}`}
                  onClick={() => onProject(s.project_id, s.id)}
                >
                  <Thumbnail url={s.thumbnail_url} />
                  <div className="story-row-body">
                    <div className="story-row-meta">
                      <span className="story-number">0{index + 1}</span>
                      <span>{s.creator}</span>
                      <span className="dot-separator">·</span>
                      <span>{CATEGORY[s.category] || "Cerita"}</span>
                    </div>
                    <h3>{s.title}</h3>
                    <p>
                      {s.essence ||
                        s.selection_reason ||
                        "Inti cerita belum digenerate. Buka review untuk melengkapinya."}
                    </p>
                    <div className="story-row-bottom">
                      <ReviewBadge clip={s} />
                      <span>
                        <Clock3 size={12} /> {Math.round(s.duration_s)} detik
                      </span>
                    </div>
                  </div>
                  <ArrowUpRight className="row-arrow" size={20} />
                </button>
              ))}
            </div>
          ) : (
            <Empty
              icon={BookOpen}
              title="Belum ada cerita"
              description="Momen akan muncul di sini setelah video dianalisis."
              action={
                <button className="text-button" onClick={onImport}>
                  Import video pertama <ArrowRight size={15} />
                </button>
              }
            />
          )}
        </section>
        <aside className="insights-column">
          <div className="insight-panel">
            <div className="insight-title">
              <div className="mini-icon">
                <Gauge size={17} />
              </div>
              <h3>Cakupan transkripsi</h3>
              <CircleHelp
                size={14}
                aria-label="Cakupan adalah durasi sumber yang diproses ASR dibanding total durasi sumber unik"
              />
            </div>
            <div className="coverage-number">
              {coverage > 0 && coverage < 1 ? "<1" : Math.round(coverage)}
              <span>%</span>
              <Badge tone="subtle">dari video sumber</Badge>
            </div>
            <div className="progress-track">
              <div style={{ width: `${coverage}%` }} />
            </div>
            <div className="coverage-detail">
              <span>
                {duration(stats?.analyzed_duration_s || 0)} ditranskripsikan
              </span>
              <span>{duration(stats?.source_duration_s || 0)} total</span>
            </div>
            <p className="insight-note">
              Statistik cerita hanya mencakup bagian video yang sudah
              ditranskripsikan. Seleksi cerita dicatat terpisah pada setiap video.
            </p>
          </div>
          <div className="insight-panel">
            <div className="insight-title">
              <div className="mini-icon pink">
                <Layers3 size={17} />
              </div>
              <h3>Jenis cerita</h3>
            </div>
            {categories.length ? (
              <div className="category-list">
                {categories.map(([category, count], index) => (
                  <div key={category}>
                    <span className={`category-dot c${index % 4}`} />
                    <span>{CATEGORY[category] || category}</span>
                    <strong>{count}</strong>
                  </div>
                ))}
              </div>
            ) : (
              <p className="insight-note">
                Jenis cerita muncul setelah analisis pertama.
              </p>
            )}
            <div className="insight-divider" />
            <div className="mini-note">
              <Sparkles size={15} />
              <p>
                Potensi klip dinilai dari alur dan konteks. Skor bukan prediksi
                viral.
              </p>
            </div>
          </div>
        </aside>
      </div>
      <section className="recent-section">
        <SectionHeading
          eyebrow="YOUR MATERIAL, ORGANIZED"
          title="Video terbaru"
        >
          <button className="text-button" onClick={() => onView("library")}>
            Buka library <ArrowUpRight size={15} />
          </button>
        </SectionHeading>
        {projects.length ? (
          <div className="video-table">
            <div className="video-table-head">
              <span>VIDEO SUMBER</span>
              <span>CAKUPAN TRANSKRIPSI</span>
              <span>CERITA & KLIP</span>
              <span>STATUS</span>
              <span />
            </div>
            {projects.slice(0, 4).map((p) => (
              <button
                className="video-table-row"
                key={p.id}
                onClick={() => onProject(p.id)}
              >
                <div className="table-video">
                  <Thumbnail url={p.thumbnail_url} />
                  <div>
                    <strong>
                      {p.creator_display_name || p.creator || p.title}
                    </strong>
                    <span>{p.title}</span>
                    <small>
                      <Film size={11} /> {duration(p.duration_s)} <span>·</span>{" "}
                      {p.width} × {p.height}
                    </small>
                  </div>
                </div>
                <div className="table-coverage">
                  <strong>{duration(p.analyzed_duration_s)}</strong>
                  <span>
                    {p.sample
                      ? `${time(p.sample.start_s)} – ${time(p.sample.end_s)}`
                      : p.analyzed_duration_s
                        ? "Cakupan tercatat"
                        : "Belum ditranskripsikan"}
                  </span>
                </div>
                <div className="table-count">
                  <strong>{p.story_count} cerita</strong>
                  <span>{p.clip_count} kandidat klip</span>
                </div>
                <div>
                  <Badge tone={p.review_clip_count ? "amber" : "violet"}>
                    {p.review_clip_count
                      ? "Perlu review"
                      : STATUS[p.status] || p.status}
                  </Badge>
                </div>
                <ChevronRight size={17} />
              </button>
            ))}
          </div>
        ) : (
          <div className="library-empty-strip">
            <FolderOpen size={23} />
            <div>
              <strong>Library-mu masih kosong</strong>
              <span>Video lokal pertama akan muncul di sini.</span>
            </div>
            <Button className="secondary small" onClick={onImport}>
              <Plus size={14} /> Import video
            </Button>
          </div>
        )}
      </section>
    </>
  );
}

function ProjectCard({
  project,
  onOpen,
}: {
  project: Project;
  onOpen: () => void;
}) {
  return (
    <button className="project-card" onClick={onOpen}>
      <div className="project-card-media">
        <Thumbnail url={project.thumbnail_url} />
        <span className="duration-tag">{time(project.duration_s)}</span>
        <Badge tone={project.review_clip_count ? "amber" : "glass"}>
          {project.review_clip_count
            ? "Perlu review"
            : STATUS[project.status] || project.status}
        </Badge>
      </div>
      <div className="project-card-body">
        <span className="card-creator">
          {project.creator_display_name || project.creator}
        </span>
        <h3>{project.title}</h3>
        {project.clips[0]?.essence && <p>{project.clips[0].essence}</p>}
        <div className="project-card-stats">
          <span>
            <BookOpen size={13} /> {project.story_count} cerita
          </span>
          <span>
            <Scissors size={13} /> {project.clip_count} klip
          </span>
          <span>
            <Timer size={13} /> {duration(project.analyzed_duration_s)}
          </span>
        </div>
        <div className="project-card-footer">
          <span>
            {project.sample
              ? `Transkripsi ${time(project.sample.start_s)} – ${time(project.sample.end_s)}`
              : "Lihat workspace video"}
          </span>
          <ArrowUpRight size={17} />
        </div>
      </div>
    </button>
  );
}
function StoryCard({ story, onOpen }: { story: Story; onOpen: () => void }) {
  return (
    <article className="story-card">
      <button
        className="story-card-media"
        onClick={onOpen}
        aria-label={`Buka klip ${story.title}`}
      >
        <Thumbnail url={story.thumbnail_url} />
        <div className="story-card-top">
          <Badge tone="glass">{CATEGORY[story.category] || "Cerita"}</Badge>
          <span className="duration-tag">{time(story.duration_s)}</span>
        </div>
        <span className="card-play">
          <Play size={18} fill="currentColor" />
        </span>
      </button>
      <div className="story-card-body">
        <div className="card-author">
          <span className="small-avatar">{initials(story.creator)}</span>
          <span>{story.creator}</span>
          <ReviewBadge clip={story} />
        </div>
        <h3>{story.title}</h3>
        <p className="card-essence">
          {story.essence || story.selection_reason}
        </p>
        {story.selection_mode === "assistant_curated_from_asr" ? (
          <div className="unrated-score"><CircleHelp size={14} /> Kurasi asisten · skor belum dinilai</div>
        ) : <div className="potential-row">
          <span>
            <Sparkles size={13} /> Skor seleksi
          </span>
          <span className="score-dots">
            {Array.from({ length: 5 }, (_, i) => (
              <i
                className={i < Math.round(story.rubric_score) ? "filled" : ""}
                key={i}
              />
            ))}
          </span>
          <strong>
            {story.rubric_score.toFixed(1)}
            <span>/5</span>
          </strong>
        </div>}
        <div className="story-card-footer">
          <span>
            {time(story.start_s)} – {time(story.end_s)}
          </span>
          <Button className="secondary small" onClick={onOpen}>
            Review klip <ArrowUpRight size={14} />
          </Button>
        </div>
      </div>
    </article>
  );
}

function ProjectWorkspace({
  project,
  selectedClipId,
  onClipChange,
  onBack,
  onProjectChange,
  onJob,
  busy,
  notify,
  onError,
}: {
  project: ProjectDetail;
  selectedClipId: string | null;
  onClipChange: (id: string) => void;
  onBack: () => void;
  onProjectChange: (p: ProjectDetail) => void;
  onJob: (
    action: string,
    id: string | null,
    options: Record<string, unknown>,
  ) => Promise<void>;
  busy: boolean;
  notify: (s: string) => void;
  onError: (s: string) => void;
}) {
  const clip =
    project.clips.find((c) => c.id === selectedClipId) || project.clips[0];
  const [mode, setMode] = useState<Mode>(project.translation_modes.some((t) => t.mode === "context_glossary") ? "context_glossary" : "context");
  useEffect(() => { setMode(project.translation_modes.some((t) => t.mode === "context_glossary") ? "context_glossary" : "context"); }, [project.id]);
  const [tab, setTab] = useState<"story" | "subtitle" | "export">("story");
  const [mediaChoice, setMediaChoice] = useState<"clip" | "source">("clip");
  const [format, setFormat] = useState<FormatId>("landscape");
  const player = useRef<HTMLVideoElement>(null);
  const exported =
    clip?.exports.find((e) => e.mode === mode && !e.stale) ||
    clip?.exports.find((e) => !e.stale);
  const formatVideo = exported?.formats?.find((item) => item.id === format && !item.stale);
  const media =
    mediaChoice === "source"
      ? project.source_url
      : formatVideo?.video_url || clip?.preview_url || exported?.video_url || project.source_url;
  const isSource = media === project.source_url;
  const isPortrait = !isSource && media === formatVideo?.video_url && format === "shorts";
  useEffect(() => {
    if (isSource && clip && player.current && player.current.readyState >= 1)
      player.current.currentTime = clip.start_s;
  }, [isSource, clip?.id, clip?.start_s]);
  const sampleCoverage = project.duration_s
    ? Math.round((project.analyzed_duration_s / project.duration_s) * 100)
    : 0;
  const action = (name: string, options: Record<string, unknown> = {}) => {
    void onJob(name, name === "process" ? null : project.id, {
      ...(name === "translate" || name === "export" || name === "process"
        ? { mode }
        : {}),
      resume: true,
      ...options,
    }).catch(() => {});
  };
  const seek = (seconds: number) => {
    if (player.current) {
      if (!isSource) {
        setMediaChoice("source");
        setTimeout(() => {
          if (player.current) player.current.currentTime = seconds;
        }, 350);
      } else player.current.currentTime = seconds;
    }
  };
  const sectionEvidence = clip?.evidence_segment_ids
    .map((id) => project.transcript.find((s) => s.segment_id === id))
    .filter(Boolean);
  return (
    <div className="project-workspace" data-testid="project-detail">
      <button className="text-button back-button" onClick={onBack}>
        <ArrowLeft size={15} /> Kembali ke Cerita & Klip
      </button>
      <div className="page-heading project-heading">
        <div>
          <span className="eyebrow">
            CLIP WORKSPACE <span className="dot-separator">·</span>{" "}
            {project.creator_display_name || project.creator}
          </span>
          <h1>{clip?.title || project.title}</h1>
          <p>
            {project.title} <span className="dot-separator">·</span> Video
            sumber {duration(project.duration_s)}
          </p>
        </div>
        <Button
          className="secondary"
          disabled={busy}
          onClick={() =>
            action("editorial", {
              creator_display_name:
                project.creator_display_name || project.creator,
            })
          }
        >
          <WandSparkles size={16} /> Generate cerita
        </Button>
      </div>
      <div className="project-summary-strip">
        <span>
          <Video size={14} /> {project.width} × {project.height}
        </span>
        <span>
          <Timer size={14} /> {duration(project.analyzed_duration_s)} ditranskripsikan
          ({sampleCoverage}%)
        </span>
        <span>
          <BookOpen size={14} /> {project.story_count} cerita
        </span>
        <span>{STORY_SELECTION_LABEL[project.story_selection_status] || "Status seleksi belum tersedia"}</span>
        <span><Cpu size={14} /> Model bahasa: {project.llm_model}</span>
        {project.sample && (
          <span>
            Cakupan {time(project.sample.start_s)} –{" "}
            {time(project.sample.end_s)}
          </span>
        )}
        {project.synthetic && <Badge tone="amber">Data sintetis</Badge>}
      </div>
      {project.model_fallback?.actual_model && project.model_fallback.actual_model !== project.model_fallback.requested_model && (
        <div className="notice warning compact">
          <CircleHelp size={16} />
          <p>Sesi ini memakai {project.model_fallback.actual_model} sebagai alternatif {project.model_fallback.requested_model}. Periksa draft cerita dan subtitle.</p>
        </div>
      )}
      {!project.source_available && (
        <div className="notice warning">
          <AlertTriangle size={18} />
          <div>
            <strong>File sumber tidak ditemukan</strong>
            <p>
              Export yang sudah ada tetap bisa dibuka. Preview atau render baru
              memerlukan file di lokasi semula.
            </p>
          </div>
        </div>
      )}
      <div className="workspace-grid">
        <section className="workspace-main">
          <div className={`player-panel ${isPortrait ? "portrait-player" : ""}`}>
            <div className="player-top">
              <div>
                <span className="live-dot" />{" "}
                {isSource
                  ? "VIDEO SUMBER"
                  : formatVideo
                    ? FORMAT_LABEL[format].toUpperCase()
                    : clip?.preview_url
                    ? "PREVIEW KLIP"
                    : "EXPORT KLIP"}
              </div>
              <div className="segmented small">
                <button
                  className={mediaChoice === "clip" ? "selected" : ""}
                  onClick={() => setMediaChoice("clip")}
                >
                  Klip
                </button>
                <button
                  className={mediaChoice === "source" ? "selected" : ""}
                  onClick={() => setMediaChoice("source")}
                  disabled={!project.source_available}
                >
                  Sumber
                </button>
              </div>
            </div>
            {exported?.formats?.length ? (
              <div className="player-format-picker" role="group" aria-label="Format preview">
                {Object.entries(FORMAT_LABEL).map(([id, label]) => {
                  const item = exported.formats.find((value) => value.id === id && !value.stale);
                  return (
                    <button
                      key={id}
                      className={format === id && mediaChoice === "clip" ? "selected" : ""}
                      disabled={!item}
                      onClick={() => { setFormat(id as FormatId); setMediaChoice("clip"); }}
                      aria-pressed={format === id && mediaChoice === "clip"}
                    >{label}</button>
                  );
                })}
              </div>
            ) : null}
            {media && (project.source_available || !isSource) ? (
              <video
                key={media}
                ref={player}
                controls
                preload="metadata"
                poster={clip?.thumbnail_url || project.thumbnail_url}
                src={media}
                onLoadedMetadata={() => {
                  if (isSource && clip && player.current)
                    player.current.currentTime = clip.start_s;
                }}
                onTimeUpdate={() => {
                  if (
                    isSource &&
                    clip &&
                    mediaChoice === "clip" &&
                    player.current &&
                    player.current.currentTime >= clip.end_s
                  )
                    player.current.pause();
                }}
                aria-label="Video preview klip"
              />
            ) : (
              <div className="player-empty">
                <Video size={36} />
                <span>Video belum tersedia untuk diputar.</span>
              </div>
            )}
            <div className="player-bottom">
              <span>
                <Clock3 size={14} />{" "}
                {clip
                  ? `${time(clip.start_s, true)} – ${time(clip.end_s, true)}`
                  : time(project.duration_s)}{" "}
                <strong>
                  {clip ? `${clip.duration_s.toFixed(2)} detik` : ""}
                </strong>
              </span>
              <Button
                className="small ghost"
                disabled={!clip || busy || !project.source_available}
                onClick={() => clip && action("preview", { clip_id: clip.id })}
              >
                <Play size={14} /> Buat preview
              </Button>
            </div>
          </div>
          <div className="timeline-panel">
            <div className="timeline-heading">
              <span>
                <Scissors size={14} /> Posisi klip di video sumber
              </span>
              <span>{time(project.duration_s)}</span>
            </div>
            <div className="source-timeline">
              {project.sample && (
                <span
                  className="analyzed-range"
                  style={{
                    left: `${(project.sample.start_s / project.duration_s) * 100}%`,
                    width: `${Math.max(0.4, ((project.sample.end_s - project.sample.start_s) / project.duration_s) * 100)}%`,
                  }}
                />
              )}
              {project.clips.map((c) => (
                <button
                  key={c.id}
                  className={`timeline-marker ${c.id === clip?.id ? "selected" : ""}`}
                  style={{
                    left: `${(c.start_s / project.duration_s) * 100}%`,
                    width: `${Math.max(0.6, (c.duration_s / project.duration_s) * 100)}%`,
                  }}
                  onClick={() => onClipChange(c.id)}
                  title={`${c.title} · ${time(c.start_s)} – ${time(c.end_s)}`}
                  aria-label={`Pilih klip ${c.title}`}
                />
              ))}
            </div>
            <div className="timeline-labels">
              <span>0:00</span>
              <span>
                <i className="analyzed-key" /> Bagian ditranskripsikan{" "}
                <i className="clip-key" /> Kandidat klip
              </span>
              <span>{time(project.duration_s)}</span>
            </div>
          </div>
          {clip ? (
            <div className="editor-panel" data-testid="clip-editor">
              <div className="tabs" role="tablist" aria-label="Editor klip">
                <button
                  role="tab"
                  aria-selected={tab === "story"}
                  className={tab === "story" ? "active" : ""}
                  onClick={() => setTab("story")}
                >
                  <BookOpen size={16} /> Cerita & caption
                </button>
                <button
                  role="tab"
                  aria-selected={tab === "subtitle"}
                  className={tab === "subtitle" ? "active" : ""}
                  onClick={() => setTab("subtitle")}
                >
                  <Subtitles size={16} /> Batas & subtitle
                </button>
                <button
                  role="tab"
                  aria-selected={tab === "export"}
                  className={tab === "export" ? "active" : ""}
                  onClick={() => setTab("export")}
                >
                  <Download size={16} /> Export & unduh
                </button>
              </div>
              {tab === "story" && (
                <EditorialEditor
                  key={clip.id}
                  clip={clip}
                  project={project}
                  onSave={onProjectChange}
                  notify={notify}
                  onError={onError}
                  onGenerate={() =>
                    action("editorial", {
                      creator_display_name:
                        project.creator_display_name || project.creator,
                    })
                  }
                  busy={busy}
                />
              )}
              {tab === "subtitle" && (
                <SubtitleEditor
                  key={`${clip.id}-${mode}`}
                  clip={clip}
                  project={project}
                  mode={mode}
                  onModeChange={setMode}
                  onSave={onProjectChange}
                  notify={notify}
                  onError={onError}
                  onTranslate={() => action("translate")}
                  busy={busy}
                />
              )}
              {tab === "export" && (
                <ExportPanel
                  clip={clip}
                  project={project}
                  mode={mode}
                  onModeChange={setMode}
                  onExport={(options) => action("export", options)}
                  busy={busy}
                />
              )}
            </div>
          ) : (
            <div className="panel">
              <Empty
                icon={BookOpen}
                title="Belum ada alur cerita yang terpilih"
                description="Transkrip dan ringkasan tetap tersedia. Tidak setiap bagian video menghasilkan klip dengan konteks yang utuh."
                action={
                  <Button
                    className="secondary"
                    disabled={busy}
                    onClick={() =>
                      action("process", {
                        source_path: project.source_path,
                        title: project.title,
                        creator: project.creator,
                        creator_display_name: project.creator_display_name,
                        permission_confirmed: true,
                        permission_note:
                          "Analisis ulang proyek lokal yang sudah diimpor dan diizinkan oleh pengguna.",
                        top_k: 6,
                        profile: "laptop",
                        sample_start_s: project.sample?.start_s || 0,
                        sample_end_s: project.sample?.end_s || null,
                        // Same audio track, hence the same project folder (and its recorded source URL).
                        audio_track: project.audio_track ?? 0,
                        analysis_only: true,
                      })
                    }
                  >
                    <RefreshCw size={15} /> Analisis ulang
                  </Button>
                }
              />
            </div>
          )}
        </section>
        <aside className="workspace-aside">
          <div className="panel story-context">
            <span className="eyebrow">THE ESSENCE</span>
            <h2>Jadi, ada cerita apa?</h2>
            {clip ? (
              <>
                <p className="essence-highlight">
                  {clip.essence ||
                    clip.selection_reason ||
                    "Generate cerita untuk merangkum inti klip."}
                </p>
                <div className="context-category">
                  <Badge tone="violet">
                    {CATEGORY[clip.category] || clip.category}
                  </Badge>
                  <span>{clip.duration_s.toFixed(1)} detik</span>
                </div>
                <div className="context-divider" />
                {clip.selection_mode === "assistant_curated_from_asr" ? (
                  <div className="unrated-score"><CircleHelp size={15} /> Kurasi asisten · skor belum dinilai</div>
                ) : <>
                <div className="context-score">
                  <span>
                    <Sparkles size={15} /> Skor seleksi
                  </span>
                  <strong>
                    {clip.rubric_score.toFixed(1)}
                    <small>/5</small>
                  </strong>
                </div>
                <div className="score-track">
                  <span
                    style={{ width: `${(clip.rubric_score / 5) * 100}%` }}
                  />
                </div>
                <p className="score-disclaimer">
                  Rubrik kualitas alur, bukan prediksi jumlah view atau peluang
                  viral.
                </p>
                </>}
                <div className="context-divider" />
                {clip.needs_review && (
                  <div className="review-callout">
                    <AlertTriangle size={16} />
                    <div>
                      <strong>Perlu pemeriksaan konteks</strong>
                      <p>
                        {clip.review_note ||
                          clip.review_flags.join(", ") ||
                          "Periksa transkrip, makna, dan batas klip sebelum dibagikan."}
                      </p>
                    </div>
                  </div>
                )}
                {clip.editorial_reviewed && (
                  <span className="review-saved">
                    <CheckCircle2 size={13} /> Posting sudah diedit
                  </span>
                )}
                <div className="evidence-heading">
                  <BookOpen size={13} /> Bukti dari transkrip{" "}
                  <span>{sectionEvidence?.length || 0}</span>
                </div>
                <div className="evidence-list">
                  {sectionEvidence?.map(
                    (s) =>
                      s && (
                        <button
                          key={s.segment_id}
                          onClick={() => seek(s.start_s)}
                        >
                          <span>
                            {time(s.start_s)} <Play size={10} />
                          </span>
                          <p lang="ja">{s.text_ja}</p>
                          {s.review_flags?.length > 0 && (
                            <small>ASR perlu review</small>
                          )}
                        </button>
                      ),
                  )}
                </div>
              </>
            ) : (
              <p className="muted">
                Cerita akan muncul setelah kandidat klip ditemukan.
              </p>
            )}
          </div>
          <div className="panel candidate-panel">
            <div className="candidate-heading">
              <h3>Kandidat dari video ini</h3>
              <Badge tone="subtle">{project.clips.length}</Badge>
            </div>
            {project.clips.map((c, index) => (
              <button
                className={`candidate-item ${c.id === clip?.id ? "selected" : ""}`}
                key={c.id}
                onClick={() => onClipChange(c.id)}
              >
                <span className="candidate-index">
                  {String(index + 1).padStart(2, "0")}
                </span>
                <div>
                  <strong>{c.title}</strong>
                  <span>
                    {time(c.start_s)} – {time(c.end_s)}
                  </span>
                </div>
                <ChevronRight size={14} />
              </button>
            ))}
          </div>
          {project.summary && (
            <details className="panel summary-details">
              <summary>
                <MessageSquareText size={15} /> {project.summary_scope_kind === "selected_conversation_windows" ? "Ringkasan percakapan terpilih" : "Ringkasan bagian video"}{" "}
                <ChevronDown size={15} />
              </summary>
              <h4>{project.summary.title_en}</h4>
              {project.summary.points.map((p, i) => (
                <p key={i}>{p.text_en}</p>
              ))}
              <small>{project.summary_scope_kind === "selected_conversation_windows" ? "Merangkum hanya percakapan terpilih, belum seluruh isi stream. " : ""}Ringkasan otomatis dalam bahasa Inggris.</small>
            </details>
          )}
        </aside>
      </div>
    </div>
  );
}

function ModeSelect({
  value,
  onChange,
}: {
  value: Mode;
  onChange: (mode: Mode) => void;
}) {
  return (
    <label className="mode-select">
      Mode subtitle
      <select
        aria-label="Mode subtitle"
        value={value}
        onChange={(e) => onChange(e.target.value as Mode)}
      >
        {Object.entries(MODE_LABEL).map(([id, label]) => (
          <option key={id} value={id}>
            {label}
          </option>
        ))}
      </select>
    </label>
  );
}
function EditorialEditor({
  clip,
  project,
  onSave,
  notify,
  onError,
  onGenerate,
  busy,
}: {
  clip: Clip;
  project: ProjectDetail;
  onSave: (p: ProjectDetail) => void;
  notify: (s: string) => void;
  onError: (s: string) => void;
  onGenerate: () => void;
  busy: boolean;
}) {
  const [title, setTitle] = useState(clip.title);
  const [caption, setCaption] = useState(clip.caption);
  const [essence, setEssence] = useState(clip.essence);
  const [saving, setSaving] = useState(false);
  const original = useRef({
    title: clip.title,
    caption: clip.caption,
    essence: clip.essence,
  });
  const changed =
    title !== original.current.title ||
    caption !== original.current.caption ||
    essence !== original.current.essence;
  useEffect(() => {
    if (!changed) {
      setTitle(clip.title);
      setCaption(clip.caption);
      setEssence(clip.essence);
      original.current = {
        title: clip.title,
        caption: clip.caption,
        essence: clip.essence,
      };
    }
  }, [clip.title, clip.caption, clip.essence, changed]);
  const save = async (e: FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const data = await api.editorial(project.id, clip.id, {
        title_id: title.trim(),
        caption_id: caption.trim(),
        essence_id: essence.trim(),
      });
      original.current = {
        title: title.trim(),
        caption: caption.trim(),
        essence: essence.trim(),
      };
      onSave(data.project);
      notify(
        "Judul, caption, dan inti cerita tersimpan. Export lagi untuk memperbarui file posting.",
      );
    } catch (e) {
      onError((e as Error).message);
    } finally {
      setSaving(false);
    }
  };
  const copy = async () => {
    // Same opening as the exported caption.txt and posting.md: rights holders' clip guidelines
    // ask for the original title and URL at the start of the description.
    const sourceName = (project.source_path || "").split(/[\\/]/).pop() || "";
    const sourceTitle = sourceName.replace(/\.[^.]+$/, "");
    const url = (project.original_source_url || "").trim();
    const attribution = [
      `Sumber asli: ${sourceTitle} (judul dari nama file sumber; cocokkan sebelum posting)`,
      url
        ? `URL video asli: ${url}`
        : "URL video asli: BELUM TERCATAT — wajib ditambahkan sebelum posting.",
    ].join("\n");
    try {
      await navigator.clipboard.writeText(`${title}\n\n${attribution}\n\n${caption}`);
      notify(
        "Judul, sumber, dan caption disalin. Ketentuan konten pihak ketiga (musik, gim, kolaborasi) belum diperiksa otomatis.",
      );
    } catch {
      onError(
        "Browser tidak bisa menyalin otomatis. Pilih teks judul dan caption untuk menyalinnya.",
      );
    }
  };
  return (
    <div className="editor-content">
      <div className="editor-intro">
        <div>
          <h3>Beri klipnya sebuah cerita.</h3>
          <p>Judul menangkap momen. Caption memberi konteks.</p>
        </div>
        {clip.editorial_generated ? (
          <Badge tone="subtle">
            {clip.editorial_reviewed ? "Posting diedit" : clip.editorial_generated ? "Draft otomatis" : "Draft cerita"}
          </Badge>
        ) : (
          <Button
            className="small secondary"
            onClick={onGenerate}
            disabled={busy}
          >
            <WandSparkles size={14} /> Generate
          </Button>
        )}
      </div>
      <form onSubmit={save}>
        <label className="field">
          Inti cerita<span>Hal utama yang terjadi dalam klip ini.</span>
          <textarea
            aria-label="Inti cerita"
            value={essence}
            onChange={(e) => setEssence(e.target.value)}
            maxLength={400}
            rows={3}
            required
            placeholder="Contoh: Kreator salah menebak isi kotak hadiah, lalu menertawakan tebakannya sendiri."
          />
        </label>
        <label className="field">
          Judul posting
          <div className="field-caption">
            <span>Spesifik, jelas, dan tetap sesuai ucapan.</span>
            <span>{title.length}/180</span>
          </div>
          <input
            aria-label="Judul posting"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            maxLength={180}
            required
          />
        </label>
        <label className="field">
          Caption posting
          <div className="field-caption">
            <span>Jelaskan satu inti cerita, bukan kumpulan topik.</span>
            <span>{caption.length}/650</span>
          </div>
          <textarea
            aria-label="Caption posting"
            value={caption}
            onChange={(e) => setCaption(e.target.value)}
            maxLength={650}
            rows={4}
            required
            placeholder="Apa yang terjadi dan mengapa momen ini menarik?"
          />
        </label>
        <div className="posting-preview">
          <span className="eyebrow">
            <MessageSquareText size={12} /> POSTING PREVIEW
          </span>
          <h4>{title || "Judul klipmu"}</h4>
          <p>{caption || "Caption akan tampil di sini."}</p>
          <span className="preview-creator">
            {project.creator_display_name || project.creator} <span>·</span>{" "}
            {Math.round(clip.duration_s)} detik
          </span>
        </div>
        <div className="form-actions">
          <Button
            className="primary"
            type="submit"
            disabled={
              saving || !title.trim() || !caption.trim() || !essence.trim()
            }
          >
            {saving ? (
              <LoaderCircle size={15} className="spinning" />
            ) : (
              <Check size={15} />
            )}{" "}
            Simpan cerita & caption
          </Button>
          <Button
            className="ghost"
            onClick={() => void copy()}
            disabled={!caption.trim()}
          >
            <Copy size={15} /> Salin posting
          </Button>
          {changed && (
            <span className="unsaved-note">Ada perubahan belum disimpan</span>
          )}
        </div>
        <p className="form-note">
          <ShieldCheck size={12} /> Posting berlaku untuk semua mode subtitle.
          Edit tidak mengubah transkrip asli.
        </p>
      </form>
    </div>
  );
}

function SubtitleEditor({
  clip,
  project,
  mode,
  onModeChange,
  onSave,
  notify,
  onError,
  onTranslate,
  busy,
}: {
  clip: Clip;
  project: ProjectDetail;
  mode: Mode;
  onModeChange: (m: Mode) => void;
  onSave: (p: ProjectDetail) => void;
  notify: (s: string) => void;
  onError: (s: string) => void;
  onTranslate: () => void;
  busy: boolean;
}) {
  const [start, setStart] = useState(clip.segment_ids[0]);
  const [end, setEnd] = useState(clip.segment_ids[clip.segment_ids.length - 1]);
  const [translations, setTranslations] = useState<Record<string, string>>({});
  const [japanese, setJapanese] = useState<Record<string, string>>({});
  const [saving, setSaving] = useState(false);
  const indices = {
    start: project.transcript.findIndex((s) => s.segment_id === start),
    end: project.transcript.findIndex((s) => s.segment_id === end),
  };
  const included =
    indices.start >= 0 && indices.end >= indices.start
      ? project.transcript.slice(indices.start, indices.end + 1)
      : [];
  const clipDuration = included.length
    ? included[included.length - 1].end_s - included[0].start_s
    : 0;
  const valid = clipDuration >= 30 && clipDuration <= 90;
  const values = project.translations[mode] || {};
  const save = async (e: FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const data = await api.review(project.id, clip.id, {
        start_segment_id: start,
        end_segment_id: end,
        mode,
        translations: Object.fromEntries(
          Object.entries(translations).filter(([, v]) => v.trim()),
        ),
        transcript_edits: japanese,
      });
      onSave(data.project);
      setTranslations({});
      setJapanese({});
      notify(
        "Batas klip dan koreksi subtitle tersimpan. Preview atau export ulang untuk melihat hasilnya.",
      );
    } catch (e) {
      onError((e as Error).message);
    } finally {
      setSaving(false);
    }
  };
  return (
    <div className="editor-content">
      <div className="editor-intro">
        <div>
          <h3>Jaga setup dan payoff-nya.</h3>
          <p>Pilih ucapan awal dan akhir agar klip bisa dipahami sendiri.</p>
        </div>
        <ModeSelect value={mode} onChange={onModeChange} />
      </div>
      <form onSubmit={save}>
        <div className="boundary-fields">
          <label className="field">
            Awal klip
            <select
              aria-label="Awal klip"
              value={start}
              onChange={(e) => setStart(e.target.value)}
            >
              {project.transcript.map((s) => (
                <option value={s.segment_id} key={s.segment_id}>
                  {time(s.start_s)} · {s.text_ja.slice(0, 34)}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            Akhir klip
            <select
              aria-label="Akhir klip"
              value={end}
              onChange={(e) => setEnd(e.target.value)}
            >
              {project.transcript.map((s) => (
                <option value={s.segment_id} key={s.segment_id}>
                  {time(s.end_s)} · {s.text_ja.slice(0, 34)}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className={`boundary-note ${valid ? "" : "invalid"}`}>
          <Timer size={14} />
          <span>
            Durasi terpilih <strong>{clipDuration.toFixed(2)} detik</strong>
          </span>
          <span>
            {valid
              ? "Dalam rentang 30–90 detik"
              : "Pilih batas berurutan dengan durasi 30–90 detik"}
          </span>
        </div>
        <div className="subtitle-toolbar">
          <span>{included.length} ucapan dalam klip</span>
          <Button
            className="small secondary"
            onClick={onTranslate}
            disabled={busy}
          >
            <Subtitles size={14} /> Generate terjemahan
          </Button>
        </div>
        {included.length ? (
          <div className="subtitle-list">
            {included.map((s, i) => (
              <div className="subtitle-row" key={s.segment_id}>
                <div className="subtitle-time">
                  <strong>{String(i + 1).padStart(2, "0")}</strong>
                  <span>{time(s.start_s)}</span>
                  <small>{time(s.end_s)}</small>
                  {s.review_flags.length > 0 && (
                    <AlertTriangle size={13} className="amber-text" />
                  )}
                </div>
                <div className="subtitle-text">
                  <label>
                    <span>JEPANG · SUMBER</span>
                    <textarea
                      aria-label={`Transkrip Jepang ${s.segment_id}`}
                      lang="ja"
                      value={japanese[s.segment_id] ?? s.text_ja}
                      onChange={(e) =>
                        setJapanese((v) => ({
                          ...v,
                          [s.segment_id]: e.target.value,
                        }))
                      }
                      rows={2}
                    />
                  </label>
                  <label>
                    <span>SUBTITLE INGGRIS</span>
                    <textarea
                      aria-label={`Terjemahan ${s.segment_id}`}
                      value={
                        translations[s.segment_id] ?? values[s.segment_id] ?? ""
                      }
                      onChange={(e) =>
                        setTranslations((v) => ({
                          ...v,
                          [s.segment_id]: e.target.value,
                        }))
                      }
                      placeholder="Terjemahan belum tersedia. Generate terjemahan atau isi koreksi."
                      rows={2}
                    />
                  </label>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <p className="muted">Pilih batas awal dan akhir yang berurutan.</p>
        )}
        <div className="form-actions">
          <Button type="submit" className="primary" disabled={!valid || saving}>
            {saving ? (
              <LoaderCircle size={15} className="spinning" />
            ) : (
              <Check size={15} />
            )}{" "}
            Simpan batas & subtitle
          </Button>
          <span className="form-note">Koreksi Inggris disimpan per mode.</span>
        </div>
      </form>
    </div>
  );
}

function ExportPanel({
  clip,
  project,
  mode,
  onModeChange,
  onExport,
  busy,
}: {
  clip: Clip;
  project: ProjectDetail;
  mode: Mode;
  onModeChange: (m: Mode) => void;
  onExport: (options: Record<string, unknown>) => void;
  busy: boolean;
}) {
  const [fontSize, setFontSize] = useState(project.export_settings?.subtitle_font_size || 60);
  const [renderFormats, setRenderFormats] = useState<"both" | FormatId>(
    project.export_settings?.render_formats?.length === 1 ? project.export_settings.render_formats[0] : "both",
  );
  const locked = project.export_settings?.locked;
  useEffect(() => {
    setFontSize(project.export_settings?.subtitle_font_size || 60);
    setRenderFormats(project.export_settings?.render_formats?.length === 1 ? project.export_settings.render_formats[0] : "both");
  }, [project.id]);
  return (
    <div className="editor-content">
      <div className="editor-intro">
        <div>
          <h3>Siapkan hasil untuk dibagikan.</h3>
          <p>
            Video bersubtitle, file subtitle, dan teks posting. Export memproses
            semua kandidat dari video ini.
          </p>
        </div>
        <ModeSelect value={mode} onChange={onModeChange} />
      </div>
      {clip.needs_review && (
        <div className="notice warning compact">
          <AlertTriangle size={16} />
          <p>
            Draft ini masih memiliki catatan review. Periksa ucapan dan konteks
            sebelum mempublikasikannya.
          </p>
        </div>
      )}
      <div className="export-format-controls" data-testid="export-format-controls">
        <label className="field">
          Format YouTube
          <select aria-label="Format export" value={renderFormats} onChange={(e) => setRenderFormats(e.target.value as "both" | FormatId)} disabled={locked}>
            <option value="both">Dua versi · Video biasa + Shorts</option>
            <option value="landscape">Video biasa · 1920 × 1080 · 16:9</option>
            <option value="shorts">YouTube Shorts · 1080 × 1920 · 9:16</option>
          </select>
          <span>Shorts memakai bingkai vertikal; seluruh gambar sumber tetap terlihat.</span>
        </label>
        <label className="field subtitle-size-control">
          <span>Ukuran subtitle <strong>{fontSize} px / {Math.round(fontSize * 1.2)} px Shorts</strong></span>
          <input aria-label="Ukuran subtitle" type="range" min="36" max="100" step="2" value={fontSize} onChange={(e) => setFontSize(Number(e.target.value))} disabled={locked} />
          <span>Huruf tebal dengan outline. Ukuran ini diterapkan saat export.</span>
        </label>
        <div className="subtitle-style-preview" style={{ fontSize: `${Math.max(18, fontSize * .43)}px` }} aria-label="Contoh gaya subtitle">Creator punya cerita!</div>
        {locked && <p className="form-note">Pengaturan penelitian dibekukan.</p>}
      </div>
      <div className="export-action-card">
        <div className="export-icon">
          <ArrowDownToLine size={25} />
        </div>
        <div>
          <h4>Export {project.clip_count} klip + posting</h4>
          <p>
            {MODE_LABEL[mode]} <span>·</span> {clip.duration_s.toFixed(2)} detik{" "}
            <span>·</span> Judul & caption Indonesia
          </p>
        </div>
        <Button className="primary" onClick={() => onExport(locked ? {} : {subtitle_font_size: fontSize, render_formats: renderFormats})} disabled={busy}>
          <Download size={16} /> Export klip
        </Button>
      </div>
      {clip.exports.length ? (
        <div className="export-groups">
          {clip.exports.map((e) => (
            <div className="export-group" key={e.mode + String(e.reviewed)}>
              <div className="export-group-heading">
                <h4>{MODE_LABEL[e.mode]}</h4>
                <Badge tone={e.stale ? "amber" : "green"}>
                  {e.stale ? (
                    <>
                      <AlertTriangle size={11} /> Export perlu diperbarui
                    </>
                  ) : (
                    <>
                      <Check size={11} /> File tersedia
                    </>
                  )}
                </Badge>
              </div>
              {e.stale && (
                <p className="export-stale-note">
                  {e.stale_warnings?.length
                    ? e.stale_warnings.join(" ")
                    : "Judul, caption, atau batas klip sudah berubah. Export ulang agar paket unduhan sesuai hasil review terbaru."}
                </p>
              )}
              {!!e.formats?.length && <div className="export-format-summary">
                {e.formats.map((variant) => <span key={variant.id} className={variant.stale ? "stale" : ""}>
                  {FORMAT_LABEL[variant.id]} <small>{variant.width} × {variant.height} · subtitle {variant.subtitle_font_size} px{variant.stale ? " · perlu export ulang" : ""}</small>
                </span>)}
              </div>}
              <div className="artifact-list">
                {e.files.map((file) => (
                  <a
                    key={file.name}
                    href={file.url}
                    download
                    className={`artifact-link ${file.name.endsWith(".mp4") ? "video-artifact" : ""}`}
                  >
                    <div className="artifact-icon">
                      {file.name.endsWith(".mp4") ? (
                        <Video size={16} />
                      ) : file.name.match(/\.(srt|ass)$/) ? (
                        <Subtitles size={16} />
                      ) : file.name.includes("caption") ||
                        file.name.includes("posting") ||
                        file.name.includes("title") ? (
                        <MessageSquareText size={16} />
                      ) : (
                        <BookOpen size={16} />
                      )}
                    </div>
                    <span>{FILE_LABEL[file.name] || file.name}</span>
                    <Download size={14} />
                  </a>
                ))}
              </div>
            </div>
          ))}
        </div>
      ) : (
        <Empty
          icon={Download}
          title="Belum ada export"
          description="Export pertama akan menyiapkan video, subtitle, serta judul dan caption klip ini."
        />
      )}
    </div>
  );
}

function ActivityView({
  jobs,
  busy,
  onAction,
  onProject,
}: {
  jobs: Job[];
  busy: string;
  onAction: (j: Job, a: "cancel" | "retry") => Promise<void>;
  onProject: (id: string) => void;
}) {
  const [filter, setFilter] = useState("all");
  const filtered = jobs.filter(
    (j) =>
      filter === "all" ||
      (filter === "active"
        ? active(j)
        : filter === "failed"
          ? ["failed", "interrupted"].includes(j.status)
          : j.status === "completed"),
  );
  return (
    <>
      <PageHeading
        eyebrow="THE WORK BEHIND THE CLIPS"
        title="Aktivitas studio"
        description="Pantau tahap sebenarnya, lihat hasil, dan lanjutkan proses yang terhenti."
      />
      <div className="activity-summary">
        <div>
          <span className="summary-icon violet">
            <LoaderCircle size={18} />
          </span>
          <strong>{jobs.filter(active).length}</strong>
          <span>Dalam proses</span>
        </div>
        <div>
          <span className="summary-icon green">
            <CheckCircle2 size={18} />
          </span>
          <strong>{jobs.filter((j) => j.status === "completed").length}</strong>
          <span>Proses selesai</span>
        </div>
        <div>
          <span className="summary-icon amber">
            <AlertTriangle size={18} />
          </span>
          <strong>
            {
              jobs.filter((j) => ["failed", "interrupted"].includes(j.status))
                .length
            }
          </strong>
          <span>Perlu perhatian</span>
        </div>
      </div>
      <div className="segmented filter-tabs">
        {[
          ["all", "Semua"],
          ["active", "Aktif"],
          ["completed", "Selesai"],
          ["failed", "Perlu perhatian"],
        ].map(([id, label]) => (
          <button
            key={id}
            className={filter === id ? "selected" : ""}
            onClick={() => setFilter(id)}
          >
            {label}
          </button>
        ))}
      </div>
      {filtered.length ? (
        <div className="job-list">
          {filtered.map((job) => (
            <JobCard
              key={job.id}
              job={job}
              busy={busy === job.id}
              onAction={onAction}
              onProject={onProject}
            />
          ))}
        </div>
      ) : (
        <Empty
          icon={Activity}
          title={
            filter === "all"
              ? "Studio siap bekerja"
              : "Belum ada aktivitas di kategori ini"
          }
          description={
            filter === "all"
              ? "Proses analisis, terjemahan, preview, dan export akan tercatat di sini."
              : "Semua status akan diperbarui otomatis ketika proses berjalan."
          }
        />
      )}
    </>
  );
}
function JobCard({
  job,
  busy,
  onAction,
  onProject,
}: {
  job: Job;
  busy: boolean;
  onAction: (j: Job, a: "cancel" | "retry") => Promise<void>;
  onProject: (id: string) => void;
}) {
  return (
    <article
      className={`job-card ${active(job) ? "active-job" : ""}`}
      data-testid="job-card"
    >
      <div className="job-heading">
        <div
          className={`job-icon ${job.status === "failed" ? "amber" : job.status === "completed" ? "green" : "violet"}`}
        >
          {active(job) ? (
            <LoaderCircle
              className={job.status === "running" ? "spinning" : ""}
              size={20}
            />
          ) : job.status === "completed" ? (
            <CheckCircle2 size={20} />
          ) : (
            <Activity size={20} />
          )}
        </div>
        <div>
          <h3>{ACTION[job.action] || job.action}</h3>
          <span>
            {date(job.created_at)} <span>·</span> {job.id.slice(0, 12)}
          </span>
        </div>
        <Badge
          tone={
            job.status === "completed"
              ? "green"
              : ["failed", "interrupted"].includes(job.status)
                ? "amber"
                : "violet"
          }
        >
          {STATUS[job.status] || job.status}
        </Badge>
        <div className="job-buttons">
          {active(job) && (
            <Button
              className="small ghost"
              disabled={busy}
              onClick={() => void onAction(job, "cancel")}
            >
              <Square size={12} /> Batalkan
            </Button>
          )}
          {["failed", "cancelled", "interrupted"].includes(job.status) && (
            <Button
              className="small secondary"
              disabled={busy}
              onClick={() => void onAction(job, "retry")}
            >
              <RefreshCw size={13} /> Coba lagi
            </Button>
          )}
          {job.project_id && (
            <Button
              className="small ghost"
              onClick={() => onProject(job.project_id!)}
            >
              Buka video <ArrowUpRight size={13} />
            </Button>
          )}
        </div>
      </div>
      <p className="job-message">
        {job.error ||
          job.message ||
          (job.status === "queued"
            ? "Menunggu giliran proses lokal."
            : "Status proses tercatat.")}
      </p>
      {job.stages?.length > 0 && (
        <div className="job-stages">
          {job.stages.map((stage, i) => (
            <div className={`job-stage ${stage.status}`} key={i}>
              {["complete", "completed", "cached", "success", "done"].includes(
                stage.status,
              ) ? (
                <CheckCircle2 size={14} />
              ) : ["running", "started"].includes(stage.status) ? (
                <LoaderCircle className="spinning" size={14} />
              ) : ["failed", "error"].includes(stage.status) ? (
                <AlertTriangle size={14} />
              ) : (
                <CircleDot size={14} />
              )}
              <span>{stageName(stage)}</span>
              <small>
                {stage.status === "cached"
                  ? "Cache"
                  : stage.elapsed_s !== undefined
                    ? `${Number(stage.elapsed_s).toFixed(1)}d`
                    : STATUS[stage.status] || stage.status}
              </small>
            </div>
          ))}
        </div>
      )}
      {job.log_tail &&
        (Array.isArray(job.log_tail)
          ? job.log_tail.length
          : job.log_tail.length) > 0 && (
          <details className="job-log">
            <summary>
              Lihat log proses <ChevronDown size={13} />
            </summary>
            <pre>
              {Array.isArray(job.log_tail)
                ? job.log_tail.join("\n")
                : job.log_tail}
            </pre>
          </details>
        )}
    </article>
  );
}

function SettingsView({
  system,
  onRefresh,
}: {
  system: SystemInfo | null;
  onRefresh: () => Promise<void>;
}) {
  const modelName = (value: unknown) =>
    typeof value === "string"
      ? value
      : value && typeof value === "object"
        ? String(
            (value as Record<string, unknown>).name ||
              (value as Record<string, unknown>).model ||
              "",
          )
        : "";
  return (
    <>
      <PageHeading
        eyebrow="YOUR LOCAL ENGINE"
        title="Pengaturan studio"
        description="Status mesin lokal dan informasi workspace yang sedang digunakan."
        action={
          <Button className="secondary" onClick={() => void onRefresh()}>
            <RefreshCw size={15} /> Periksa sistem
          </Button>
        }
      />
      <div className="settings-grid">
        <section className="panel settings-panel">
          <div className="settings-panel-title">
            <Cpu size={20} />
            <div>
              <h2>Mesin pemrosesan</h2>
              <p>Model dan alat yang dipakai untuk video kamu.</p>
            </div>
          </div>
          <div className="setting-row">
            <span>Transkripsi Jepang</span>
            <strong>{system?.models.asr || "Memuat…"}</strong>
          </div>
          <div className="setting-row">
            <span>Model bahasa lokal</span>
            <strong>{system?.models.llm || "Memuat…"}</strong>
          </div>
          <div className="setting-row">
            <span>Ollama</span>
            <Badge tone={system?.ollama.available ? "green" : "amber"}>
              {system
                ? system.ollama.available
                  ? "Terhubung"
                  : "Tidak tersedia"
                : "Memuat"}
            </Badge>
          </div>
          <div className="setting-row">
            <span>FFmpeg</span>
            <Badge tone={system?.ffmpeg_available ? "green" : "amber"}>
              {system
                ? system.ffmpeg_available
                  ? "Tersedia"
                  : "Tidak tersedia"
                : "Memuat"}
            </Badge>
          </div>
          {system?.ollama.error && (
            <div className="notice warning compact">
              <AlertTriangle size={15} />
              <p>{system.ollama.error}</p>
            </div>
          )}
          <div className="loaded-models">
            <span className="eyebrow">MODEL SEDANG DIMUAT</span>
            {system?.ollama.loaded_models.length ? (
              system.ollama.loaded_models.map((m, i) => (
                <Badge tone="violet" key={i}>
                  {modelName(m)}
                </Badge>
              ))
            ) : (
              <p>Tidak ada model yang sedang dimuat.</p>
            )}
          </div>
        </section>
        <section className="panel settings-panel">
          <div className="settings-panel-title">
            <HardDrive size={20} />
            <div>
              <h2>Workspace lokal</h2>
              <p>Artefak dan data tetap berada di komputer ini.</p>
            </div>
          </div>
          <div className="setting-row">
            <span>Versi aplikasi</span>
            <strong>{system?.version || "—"}</strong>
          </div>
          <div className="setting-row">
            <span>Jumlah proyek</span>
            <strong>{system?.storage.project_count ?? "—"}</strong>
          </div>
          <div className="setting-path">
            <span>Folder hasil</span>
            <code>{system?.storage.outputs_path || "Memuat…"}</code>
          </div>
          <div className="local-settings-note">
            <ShieldCheck size={18} />
            <div>
              <strong>Berjalan di localhost</strong>
              <p>
                File video dibaca dari lokasi lokal. Import tidak mengunggah
                video ke server cloud.
              </p>
            </div>
          </div>
        </section>
        <section className="panel settings-panel">
          <div className="settings-panel-title">
            <Scissors size={20} />
            <div>
              <h2>Aturan klip</h2>
              <p>Supaya setiap momen punya ruang untuk bercerita.</p>
            </div>
          </div>
          <div className="setting-row">
            <span>Durasi kandidat</span>
            <strong>
              {system?.constraints.min_clip_s || 30}–
              {system?.constraints.max_clip_s || 90} detik
            </strong>
          </div>
          <div className="setting-row">
            <span>Maksimum kandidat per analisis</span>
            <strong>{system?.constraints.max_top_k || 12} klip</strong>
          </div>
          <div className="setting-row">
            <span>Profil pemrosesan</span>
            <strong>Laptop lokal</strong>
          </div>
          <p className="settings-explanation">
            Skor seleksi menilai alur dan konteks ucapan. Judul dan caption
            otomatis ditandai untuk review jika makna belum pasti.
          </p>
        </section>
        <section className="panel settings-panel workflow-note">
          <span className="eyebrow">A BETTER WORKFLOW</span>
          <h2>Dari sumber ke cerita.</h2>
          <ol>
            {[
              ["Import", "Pilih lokasi video dan bagian yang mau dianalisis."],
              ["Temukan", "Transkrip menjadi kandidat dengan inti cerita."],
              ["Review", "Periksa konteks, judul, caption, dan subtitle."],
              ["Export", "Unduh klip dan teks posting yang siap digunakan."],
            ].map(([title, text], i) => (
              <li key={title}>
                <span>{i + 1}</span>
                <div>
                  <strong>{title}</strong>
                  <p>{text}</p>
                </div>
              </li>
            ))}
          </ol>
        </section>
      </div>
    </>
  );
}

function ImportModal({
  onClose,
  onSubmit,
  busy,
  system,
}: {
  onClose: () => void;
  onSubmit: (options: Record<string, unknown>) => Promise<void>;
  busy: boolean;
  system: SystemInfo | null;
}) {
  const [path, setPath] = useState("");
  const [title, setTitle] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");
  const [creator, setCreator] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [sample, setSample] = useState(true);
  const [start, setStart] = useState("0");
  const [end, setEnd] = useState("300");
  const [topK, setTopK] = useState(6);
  const modelNames = installedLocalModels(system?.ollama.models || []);
  const preferredModel = modelNames.includes(system?.models.llm || "") ? system!.models.llm : modelNames.includes("qwen3:4b") ? "qwen3:4b" : modelNames[0] || "";
  const [llmModel, setLlmModel] = useState(preferredModel);
  const [llmDevice, setLlmDevice] = useState<"auto" | "cpu">("auto");
  const modelInventory = modelNames.join("|");
  useEffect(() => {
    setLlmModel((current) => modelNames.includes(current) ? current : preferredModel);
  }, [modelInventory, preferredModel]);
  const [mode, setMode] = useState<Mode>("context");
  const [analysisOnly, setAnalysisOnly] = useState(true);
  const [permission, setPermission] = useState(false);
  const [permissionNote, setPermissionNote] = useState("");
  const [glossaryPath, setGlossaryPath] = useState("");
  const [error, setError] = useState("");
  const dialog = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const oldOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    dialog.current?.querySelector<HTMLInputElement>("input")?.focus();
    const handle = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busy) onClose();
      if (e.key === "Tab" && dialog.current) {
        const nodes = Array.from(
          dialog.current.querySelectorAll<HTMLElement>(
            "button:not([disabled]),input:not([disabled]),select:not([disabled]),textarea:not([disabled]),a[href]",
          ),
        );
        if (e.shiftKey && document.activeElement === nodes[0]) {
          e.preventDefault();
          nodes[nodes.length - 1]?.focus();
        } else if (
          !e.shiftKey &&
          document.activeElement === nodes[nodes.length - 1]
        ) {
          e.preventDefault();
          nodes[0]?.focus();
        }
      }
    };
    document.addEventListener("keydown", handle);
    return () => {
      document.body.style.overflow = oldOverflow;
      document.removeEventListener("keydown", handle);
    };
  }, [onClose, busy]);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    if (!llmModel || !modelNames.includes(llmModel)) {
      setError("Pilih model lokal yang sudah terpasang sebelum memulai.");
      return;
    }
    if (sample && (!(Number(end) > Number(start)) || Number(start) < 0)) {
      setError("Waktu akhir harus lebih besar dari waktu awal.");
      return;
    }
    try {
      await onSubmit({
        source_path: path.trim(),
        title: title.trim(),
        ...(sourceUrl.trim() ? { source_url: sourceUrl.trim() } : {}),
        creator: creator.trim(),
        creator_display_name: displayName.trim() || undefined,
        permission_confirmed: permission,
        permission_note: permissionNote.trim(),
        top_k: topK,
        llm_model: llmModel,
        llm_device: llmDevice,
        sample_start_s: sample ? Number(start) : 0,
        sample_end_s: sample ? Number(end) : null,
        mode,
        ...(mode === "context_glossary"
          ? { glossary_path: glossaryPath.trim() }
          : {}),
        profile: "laptop",
        analysis_only: analysisOnly,
        skip_render: analysisOnly,
        resume: true,
      });
    } catch (e) {
      setError((e as Error).message);
    }
  };
  return (
    <div
      className="modal-overlay"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && !busy) onClose();
      }}
    >
      <div
        className="import-modal"
        ref={dialog}
        role="dialog"
        aria-modal="true"
        aria-label="Import video lokal"
      >
        <div className="modal-header">
          <div className="modal-icon">
            <Upload size={23} />
          </div>
          <div>
            <span className="eyebrow">START WITH YOUR SOURCE</span>
            <h2>Import video lokal</h2>
          </div>
          <button
            className="icon-button"
            onClick={onClose}
            disabled={busy}
            aria-label="Tutup import"
          >
            <X size={20} />
          </button>
        </div>
        <p className="modal-description">
          Video besar? Cukup masukkan lokasi file. Studio membaca file langsung
          dari komputer ini.
        </p>
        <form onSubmit={submit} data-testid="import-form">
          <label className="field">
            Lokasi file video
            <div className="path-input">
              <FolderOpen size={17} />
              <input
                aria-label="Lokasi file video"
                autoComplete="off"
                value={path}
                onChange={(e) => setPath(e.target.value)}
                placeholder={"<PROJECT_ROOT>\\video.mp4"}
                required
              />
            </div>
            <span>MP4, MKV, WEBM, atau MOV. Tidak perlu upload.</span>
          </label>
          <label className="field">
            Judul video
            <input
              aria-label="Judul video"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Judul yang mudah kamu kenali (opsional)"
            />
          </label>
          <label className="field">
            URL video asli
            <input
              aria-label="URL video asli"
              type="url"
              value={sourceUrl}
              onChange={(e) => setSourceUrl(e.target.value)}
              placeholder="https://… (opsional; dipakai untuk atribusi di deskripsi posting)"
            />
          </label>
          <div className="two-fields">
            <label className="field">
              Nama kreator
              <input
                aria-label="Nama kreator"
                value={creator}
                onChange={(e) => setCreator(e.target.value)}
                placeholder="Contoh: 合成配信者"
                required
              />
            </label>
            <label className="field">
              Nama tampil kreator
              <input
                aria-label="Nama tampil kreator"
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
                placeholder="Contoh: Creator"
              />
            </label>
          </div>
          <div className="sample-control">
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={sample}
                onChange={(e) => setSample(e.target.checked)}
              />
              <span className="toggle-switch" />
              <div>
                <strong>Mulai dari bagian tertentu</strong>
                <span>Lebih cepat untuk mencoba dan menemukan cerita.</span>
              </div>
            </label>
            {sample && (
              <div className="two-fields">
                <label className="field">
                  Awal (detik)
                  <input
                    aria-label="Awal analisis (detik)"
                    type="number"
                    min="0"
                    step="0.01"
                    value={start}
                    onChange={(e) => setStart(e.target.value)}
                    required
                  />
                </label>
                <label className="field">
                  Akhir (detik)
                  <input
                    aria-label="Akhir analisis (detik)"
                    type="number"
                    min="0.01"
                    step="0.01"
                    value={end}
                    onChange={(e) => setEnd(e.target.value)}
                    required
                  />
                </label>
              </div>
            )}
          </div>
          <div className="two-fields">
            <label className="field">
              Jumlah kandidat
              <select
                aria-label="Jumlah kandidat"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
              >
                {Array.from(
                  { length: system?.constraints.max_top_k || 12 },
                  (_, i) => (
                    <option key={i} value={i + 1}>
                      Maksimum {i + 1} klip
                    </option>
                  ),
                )}
              </select>
            </label>
            <ModeSelect value={mode} onChange={setMode} />
          </div>
          <div className="two-fields">
            <label className="field">
              Model bahasa lokal
              <select aria-label="Model bahasa lokal" value={llmModel} onChange={(e) => setLlmModel(e.target.value)} required disabled={!modelNames.length}>
                {!modelNames.length && <option value="">{system ? "Belum ada model lokal tersedia" : "Memuat model terpasang…"}</option>}
                {modelNames.map((name) => <option key={name} value={name}>{name}</option>)}
              </select>
              <span>Daftar berasal dari model terpasang. Pilihan ini tidak mengunduh model.</span>
            </label>
            <label className="field">
              Perangkat model bahasa
              <select aria-label="Perangkat model bahasa" value={llmDevice} onChange={(e) => setLlmDevice(e.target.value as "auto" | "cpu")}>
                <option value="auto">Otomatis · GPU jika tersedia</option>
                <option value="cpu">CPU · gunakan RAM</option>
              </select>
              <span>CPU bisa dipilih saat GPU sibuk; pemrosesan biasanya lebih lambat.</span>
            </label>
          </div>
          {mode === "context_glossary" && (
            <label className="field">
              Lokasi glosarium CSV
              <input
                aria-label="Lokasi glosarium CSV"
                value={glossaryPath}
                onChange={(e) => setGlossaryPath(e.target.value)}
                placeholder="<PROJECT_ROOT>\\data\\glossary.csv"
                required
              />
              <span>Mode ini memerlukan file glosarium yang valid.</span>
            </label>
          )}
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={analysisOnly}
              onChange={(e) => setAnalysisOnly(e.target.checked)}
            />
            <div>
              <strong>Analisis cerita dulu, export setelah review</strong>
              <span>Kamu bisa mengecek konteks sebelum merender klip.</span>
            </div>
          </label>
          <div className="permission-box">
            <label className="checkbox-label">
              <input
                type="checkbox"
                aria-label="Saya memiliki izin menggunakan video ini"
                checked={permission}
                onChange={(e) => setPermission(e.target.checked)}
                required
              />
              <div>
                <strong>Saya memiliki izin menggunakan video ini</strong>
                <span>Catat konteks izin untuk workspace ini.</span>
              </div>
            </label>
            <input
              aria-label="Catatan izin"
              value={permissionNote}
              onChange={(e) => setPermissionNote(e.target.value)}
              placeholder="Contoh: video pribadi / izin kreator untuk membuat klip"
              required
            />
          </div>
          {error && (
            <div className="notice error compact" role="alert">
              <AlertTriangle size={16} />
              <p>{error}</p>
            </div>
          )}
          <div className="modal-footer">
            <span>
              <Cpu size={14} /> {llmModel || "Model belum tersedia"} · {llmDevice === "cpu" ? "CPU" : "perangkat otomatis"}
            </span>
            <Button
              type="submit"
              className="primary"
              disabled={busy || !permission || !llmModel}
            >
              {busy ? (
                <LoaderCircle className="spinning" size={16} />
              ) : (
                <WandSparkles size={16} />
              )}{" "}
              Mulai analisis
            </Button>
          </div>
        </form>
      </div>
    </div>
  );
}
