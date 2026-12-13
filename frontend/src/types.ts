export type Session = { id: string; title: string };
export type Message = {
  role: "user" | "assistant"; content: string; board_page?: number; transcript?: boolean; pending?: boolean;
};
export type Evidence = { concept: string; score: number; feedback: string; evidence: string };
export type DocumentItem = { id: string; title: string; chunks: number };
export type Element = {
  id: string; kind: string; label: string; x: number; y: number; width: number; height: number;
  latex?: string;
  number?: number | null;
  edge_role?: "flow" | "reverse" | "skip" | "feedback" | "conditioning" | null;
  visible: boolean; highlighted: boolean; source: string | null; target: string | null;
  members: string[]; values: number[][]; simulation: string | null; parameters: Record<string, number>;
  style: { fill: string; stroke: string }; animation: string | null;
};
export type Board = { revision: number; page: number; elements: Record<string, Element> };
export type Snapshot = { board: Board; messages: Message[]; documents: DocumentItem[]; knowledge: Evidence[] };
export type Health = { ok: boolean; model: string; input: boolean; voices: string[] };
export type Event = {
  type: string; turn?: string; text?: string; message?: string; board?: Board;
  voice_only?: boolean;
  transcript?: boolean;
  replay?: boolean;
  wav?: string; duration_ms?: number;
  cues?: { start_ms: number; focus: string | null }[];
  focus?: string | null;
};

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch("/api" + path, init);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "Некорректный запрос");
  }
  return (response.status === 204 ? undefined : await response.json()) as T;
}

export function json(method: string, body: unknown): RequestInit {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}
