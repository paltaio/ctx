import { useEffect, useRef, useState } from "preact/hooks";
import { listFiles, rawFileUrl } from "../actions";
import { fmtAgo, fmtBytes } from "../format";
import type { FileEntry } from "../wire";
import { Spinner } from "./bits";

const IMAGE_EXT = new Set(["png", "jpg", "jpeg", "gif", "webp", "svg", "avif", "bmp", "ico"]);
const TEXT_FETCH_MAX = 512 * 1024;
const TEXT_RENDER_MAX = 200_000;

interface Preview {
  path: string;
  name: string;
  size: number;
  state: "loading" | "image" | "text" | "binary" | "toolarge" | "error";
  text?: string;
  truncated?: boolean;
  error?: string;
}

function ext(name: string): string {
  const i = name.lastIndexOf(".");
  return i < 0 ? "" : name.slice(i + 1).toLowerCase();
}

function isTextType(contentType: string): boolean {
  if (contentType.startsWith("text/")) return true;
  return /json|xml|javascript|yaml|toml|x-sh/.test(contentType);
}

function joinPath(dir: string, name: string): string {
  return dir ? `${dir}/${name}` : name;
}

function Crumbs({ path, onGo }: { path: string; onGo: (p: string) => void }) {
  const segs = path ? path.split("/") : [];
  return (
    <nav class="files-crumbs mono" aria-label="workspace path">
      <button class="crumb" onClick={() => onGo("")} disabled={!path}>
        workspace
      </button>
      {segs.map((seg, i) => {
        const target = segs.slice(0, i + 1).join("/");
        const last = i === segs.length - 1;
        return (
          <span key={target}>
            <span class="crumb-sep">/</span>
            <button class="crumb" onClick={() => onGo(target)} disabled={last}>
              {seg}
            </button>
          </span>
        );
      })}
    </nav>
  );
}

function EntryRow({ entry, onOpen }: { entry: FileEntry; onOpen: (e: FileEntry) => void }) {
  const dir = entry.kind === "dir";
  return (
    <li>
      <button class="file-row" onClick={() => onOpen(entry)}>
        <span class={`file-mark mono ${dir ? "file-mark-dir" : ""}`} aria-hidden="true">
          {dir ? "/" : "\u00B7"}
        </span>
        <span class="file-name mono" title={entry.name}>
          {entry.name}
        </span>
        <span class="file-size num">{dir ? "" : fmtBytes(entry.size)}</span>
        <span class="file-when">{fmtAgo(entry.mtime)}</span>
      </button>
    </li>
  );
}

function PreviewView({ sid, p, onBack }: { sid: string; p: Preview; onBack: () => void }) {
  return (
    <div class="file-preview">
      <div class="file-preview-head">
        <button class="btn btn-ghost btn-sm" onClick={onBack}>
          {"\u2039"} Back
        </button>
        <span class="file-name mono" title={p.path}>
          {p.name}
        </span>
        <span class="file-size num">{fmtBytes(p.size)}</span>
        <a class="btn btn-ghost btn-sm" href={rawFileUrl(sid, p.path, true)} download={p.name}>
          Download
        </a>
      </div>
      {p.state === "loading" && (
        <p class="files-note">
          <Spinner /> Loading preview
        </p>
      )}
      {p.state === "error" && <p class="form-error">{p.error}</p>}
      {p.state === "image" && (
        <img class="file-image" src={rawFileUrl(sid, p.path)} alt={p.name} />
      )}
      {p.state === "text" && (
        <>
          {p.truncated && (
            <p class="files-note">Showing the first {fmtBytes(TEXT_RENDER_MAX)}. Download for the full file.</p>
          )}
          <pre class="file-text mono">{p.text}</pre>
        </>
      )}
      {p.state === "toolarge" && (
        <p class="files-note">Too large to preview inline. Use the download link above.</p>
      )}
      {p.state === "binary" && (
        <p class="files-note">Binary file. Use the download link above.</p>
      )}
    </div>
  );
}

export function FilesPanel({
  sid,
  sessionState,
  onClose,
}: {
  sid: string;
  sessionState: string;
  onClose: () => void;
}) {
  const [path, setPath] = useState("");
  const [entries, setEntries] = useState<FileEntry[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | undefined>(undefined);
  const [preview, setPreview] = useState<Preview | null>(null);
  const genRef = useRef(0);

  const load = (target: string) => {
    const gen = ++genRef.current;
    setLoading(true);
    setError(undefined);
    listFiles(sid, target)
      .then((r) => {
        if (gen !== genRef.current) return;
        setPath(target);
        setEntries(r.entries);
        setLoading(false);
      })
      .catch((err) => {
        if (gen !== genRef.current) return;
        setError(err instanceof Error ? err.message : String(err));
        setLoading(false);
      });
  };

  useEffect(() => {
    load("");
  }, [sid]);

  // refresh the current listing when a turn ends (state leaves running)
  const prevState = useRef(sessionState);
  useEffect(() => {
    const was = prevState.current;
    prevState.current = sessionState;
    if (was === "running" && sessionState !== "running" && !preview) load(path);
  }, [sessionState]);

  const openEntry = (entry: FileEntry) => {
    if (entry.kind === "dir") {
      load(joinPath(path, entry.name));
      return;
    }
    const filePath = joinPath(path, entry.name);
    const base = { path: filePath, name: entry.name, size: entry.size };
    if (IMAGE_EXT.has(ext(entry.name))) {
      setPreview({ ...base, state: "image" });
      return;
    }
    if (entry.size > TEXT_FETCH_MAX) {
      setPreview({ ...base, state: "toolarge" });
      return;
    }
    setPreview({ ...base, state: "loading" });
    fetch(rawFileUrl(sid, filePath))
      .then(async (res) => {
        if (!res.ok) throw new Error(`fetch failed (${res.status})`);
        const type = res.headers.get("content-type") ?? "";
        if (type && !isTextType(type)) {
          setPreview({ ...base, state: "binary" });
          return;
        }
        const text = await res.text();
        setPreview({
          ...base,
          state: "text",
          text: text.slice(0, TEXT_RENDER_MAX),
          truncated: text.length > TEXT_RENDER_MAX,
        });
      })
      .catch((err) => {
        setPreview({ ...base, state: "error", error: err instanceof Error ? err.message : String(err) });
      });
  };

  return (
    <aside class="files-panel" aria-label="workspace files">
      <div class="files-head">
        <h2 class="panel-title files-title">Files</h2>
        <button class="btn btn-ghost btn-sm" onClick={() => load(path)} disabled={loading}>
          {loading ? <Spinner /> : "Refresh"}
        </button>
        <button class="btn btn-ghost btn-sm" onClick={onClose} aria-label="close files panel">
          {"\u00D7"}
        </button>
      </div>
      {preview ? (
        <PreviewView sid={sid} p={preview} onBack={() => setPreview(null)} />
      ) : (
        <>
          <Crumbs path={path} onGo={load} />
          {error && <p class="form-error files-error">{error}</p>}
          {!error && entries && entries.length === 0 && (
            <p class="files-note">{path ? "This directory is empty." : "The workspace is empty."}</p>
          )}
          {!error && entries && entries.length > 0 && (
            <ul class="files-list">
              {entries.map((e) => (
                <EntryRow entry={e} onOpen={openEntry} key={`${e.kind}:${e.name}`} />
              ))}
            </ul>
          )}
        </>
      )}
    </aside>
  );
}
