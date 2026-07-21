import { useEffect, useRef, useState } from "preact/hooks";
import { downloadWorkspaceFile, listFiles, message, readWorkspaceFile } from "../actions";
import { isImagePath } from "../attachments";
import { fmtAgo, fmtBytes } from "../format";
import type { FileEntry } from "../wire";
import { Spinner } from "./bits";

const TEXT_FETCH_MAX = 512 * 1024;
const TEXT_RENDER_MAX = 200_000;

interface Preview {
  path: string;
  name: string;
  size: number;
  state: "loading" | "image" | "text" | "binary" | "toolarge" | "error";
  // an object URL over the fetched image bytes; revoked when the
  // preview goes
  imageUrl?: string;
  text?: string;
  truncated?: boolean;
  error?: string;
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

function DownloadButton({ sid, path }: { sid: string; path: string }) {
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  return (
    <>
      <button
        class="btn btn-ghost btn-sm"
        disabled={busy}
        onClick={() => {
          setBusy(true);
          setFailed(false);
          downloadWorkspaceFile(sid, path)
            .catch(() => setFailed(true))
            .finally(() => setBusy(false));
        }}
      >
        {busy ? <Spinner /> : "Download"}
      </button>
      {failed && <span class="form-error">Download failed</span>}
    </>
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
        <DownloadButton sid={sid} path={p.path} />
      </div>
      {p.state === "loading" && (
        <p class="files-note">
          <Spinner /> Loading preview
        </p>
      )}
      {p.state === "error" && <p class="form-error">{p.error}</p>}
      {p.state === "image" && p.imageUrl && (
        <img class="file-image" src={p.imageUrl} alt={p.name} />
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
        <p class="files-note">Too large to preview inline. Use the download button above.</p>
      )}
      {p.state === "binary" && (
        <p class="files-note">Binary file. Use the download button above.</p>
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
  const [preview, setPreviewState] = useState<Preview | null>(null);
  const genRef = useRef(0);
  const previewGen = useRef(0);

  // one seam for preview replacement, so a superseded image's object
  // URL is always revoked
  const setPreview = (next: Preview | null) => {
    setPreviewState((prev) => {
      if (prev?.imageUrl && prev.imageUrl !== next?.imageUrl) {
        URL.revokeObjectURL(prev.imageUrl);
      }
      return next;
    });
  };

  useEffect(() => () => setPreview(null), []);

  const load = (target: string) => {
    const gen = ++genRef.current;
    setLoading(true);
    setError(undefined);
    listFiles(sid, target)
      .then((r) => {
        if (gen !== genRef.current) return;
        setPath(target);
        setEntries(r);
        setLoading(false);
      })
      .catch((err) => {
        if (gen !== genRef.current) return;
        setError(message(err));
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
    const gen = ++previewGen.current;
    if (isImagePath(entry.name)) {
      setPreview({ ...base, state: "loading" });
      readWorkspaceFile(sid, filePath, Number.MAX_SAFE_INTEGER)
        .then(({ bytes }) => {
          if (gen !== previewGen.current) return;
          const imageUrl = URL.createObjectURL(new Blob([bytes]));
          setPreview({ ...base, state: "image", imageUrl });
        })
        .catch((err: unknown) => {
          if (gen !== previewGen.current) return;
          setPreview({ ...base, state: "error", error: message(err) });
        });
      return;
    }
    if (entry.size > TEXT_FETCH_MAX) {
      setPreview({ ...base, state: "toolarge" });
      return;
    }
    setPreview({ ...base, state: "loading" });
    readWorkspaceFile(sid, filePath, TEXT_FETCH_MAX)
      .then(({ bytes }) => {
        if (gen !== previewGen.current) return;
        let text: string;
        try {
          text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
        } catch {
          setPreview({ ...base, state: "binary" });
          return;
        }
        setPreview({
          ...base,
          state: "text",
          text: text.slice(0, TEXT_RENDER_MAX),
          truncated: text.length > TEXT_RENDER_MAX,
        });
      })
      .catch((err: unknown) => {
        if (gen !== previewGen.current) return;
        setPreview({ ...base, state: "error", error: message(err) });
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
        <PreviewView
          sid={sid}
          p={preview}
          onBack={() => {
            previewGen.current++;
            setPreview(null);
          }}
        />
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
