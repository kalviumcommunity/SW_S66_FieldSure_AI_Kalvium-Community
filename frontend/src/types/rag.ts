/**
 * FieldSure AI — RAG frontend types.
 *
 * Mirrors the FastAPI contract served by `src.server:app` (knowledge-base mode).
 * Optional fields keep the client compatible with the legacy API.
 */

export interface SourceCitation {
  source: string;
  chunk_id: string | null;
  score: number | null;
  id?: string;
  label?: string;
  document?: string;
  title?: string;
  filename?: string;
  doc_id?: string;
  section?: string | null;
  page_start?: number | null;
  page_end?: number | null;
  semantic_score?: number | null;
  keyword_score?: number | null;
  text?: string;
  highlights?: string[];
}

export interface QueryMetadata {
  top_score?: number | null;
  threshold?: number | null;
  chunks_used?: number | null;
  is_refused?: boolean | null;
  refusal_reason?: string | null;
  unknown_terms?: string[];
  total_sources?: number | null;
  generator?: string;
  mode?: string;
  note?: string;
  notice?: string;
  embedding_backend?: string;
  retrieval_ms?: number;
  generation_ms?: number;
}

export interface StreamCitationsEvent {
  type: "citations";
  sources: SourceCitation[];
  status?: string;
  metadata?: QueryMetadata;
}

export interface StreamTokenEvent {
  type: "token";
  text: string;
}

export interface StreamDoneEvent {
  type: "done";
}

export interface StreamErrorEvent {
  type: "error";
  message: string;
}

export type StreamEvent =
  | StreamCitationsEvent
  | StreamTokenEvent
  | StreamDoneEvent
  | StreamErrorEvent;

export interface QueryResponse {
  answer: string;
  sources: SourceCitation[];
  status: "answered" | "refused_weak_context" | string;
  metadata?: QueryMetadata | null;
}

export interface KnowledgeBaseStats {
  ready: boolean;
  documents: number;
  chunks: number;
  embedding_backend: string;
  embedding_description?: string | null;
  semantic_search?: boolean | null;
  error?: string | null;
}

export interface HealthStatus {
  status: string;
  service: string;
  version: string;
  knowledge_base?: KnowledgeBaseStats | null;
  answer_mode?: string | null;
  latency_ms?: number;
}

export interface DocumentRecord {
  doc_id: string;
  filename: string;
  title: string;
  file_type: string;
  size_bytes: number;
  pages: number | null;
  chunks: number;
  content_hash: string;
  uploaded_at: string;
  stored_path: string;
}

export interface DocumentListResponse {
  documents: DocumentRecord[];
  knowledge_base: KnowledgeBaseStats;
}

export interface UploadResponse {
  status: "indexed" | "updated" | "duplicate" | string;
  filename: string;
  summary: { document: string; chunks: number; indexed: number };
  message?: string;
  document?: DocumentRecord;
}

/** One question and its (possibly still streaming) answer in the conversation. */
export type TurnState = "pending" | "streaming" | "answered" | "refused" | "error" | "stopped";

export interface ConversationTurn {
  id: string;
  question: string;
  askedAt: Date;
  answer: string;
  sources: SourceCitation[];
  metadata: QueryMetadata;
  state: TurnState;
  error?: string;
}
