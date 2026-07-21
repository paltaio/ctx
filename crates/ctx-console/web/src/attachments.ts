// The attachment note parsed out of stored messages for display; the
// shape matches what clients that upload into the workspace append.

const PREFIX = "/workspace/";

const NOTE_RE =
  /\n{0,2}<system-reminder>\nThe user attached (?:a file|files) to this message, uploaded into the workspace\. Read (?:it|them) before responding:\n([\s\S]*?)\n<\/system-reminder>$/;

// Splits a stored message into the user's text and the attached files'
// workspace-relative paths; messages without a note pass through whole.
export function splitAttachments(text: string): { text: string; attachments: string[] } {
  const m = NOTE_RE.exec(text);
  if (!m) return { text, attachments: [] };
  const attachments = (m[1] ?? "")
    .split("\n")
    .filter((line) => line.startsWith(PREFIX))
    .map((line) => line.slice(PREFIX.length));
  if (attachments.length === 0) return { text, attachments: [] };
  return { text: text.slice(0, m.index), attachments };
}

const IMAGE_EXT = new Set(["png", "jpg", "jpeg", "gif", "webp", "svg", "avif", "bmp", "ico"]);

function fileExt(path: string): string {
  const name = fileName(path);
  const i = name.lastIndexOf(".");
  return i < 0 ? "" : name.slice(i + 1).toLowerCase();
}

export function isImagePath(path: string): boolean {
  return IMAGE_EXT.has(fileExt(path));
}

export function fileName(path: string): string {
  return path.split("/").pop() ?? path;
}
