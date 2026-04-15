export type ToolCall = {
  id: string;
  name: string;
  input: string;
  output?: string;
  status: "pending" | "running" | "completed" | "error";
};

export type TaskItem = {
  id: string;
  label: string;
  status: "pending" | "running" | "completed" | "error";
};

export type MemoryHit = {
  memoryId: string;
  memoryType: string;
  content: string;
  source: string;
  confidence: number;
  tags: string[];
  metadata: Record<string, unknown>;
};

export type GuardianEvent = {
  runId: string;
  stage: "user_input" | "plan" | "tool_call" | "tool_output" | "final_answer";
  riskLevel: "low" | "medium" | "high";
  allowed: boolean;
  reasons: string[];
  action: "allow" | "sanitize" | "block" | "human_review";
  timestamp: string;
};

export type AiMessage = {
  id: string;
  role: "assistant";
  content: string;
  thinking: string[];
  toolCalls: ToolCall[];
  tasks: TaskItem[];
  memoryHits: MemoryHit[];
  guardianEvents: GuardianEvent[];
  status: "thinking" | "streaming" | "done" | "error";
};

export type UserMessage = {
  id: string;
  role: "user";
  content: string;
};

export type ChatMessage = AiMessage | UserMessage;

export type ChatSession = {
  id: string;
  title: string;
  messages: ChatMessage[];
  threadId?: string | null;
  updatedAt: number;
};

export type StreamEvent =
  | { type: "start"; query: string; thread_id?: string }
  | { type: "log"; message: string; level?: "info" | "success" | "warning" | "error" }
  | { type: "task_start"; task_id: string; description: string }
  | { type: "task_running"; task_id: string }
  | { type: "tool_call"; tool_name: string; arguments?: string }
  | { type: "tool_result"; tool_name: string; result: string }
  | {
      type: "guardian_event";
      run_id: string;
      stage: GuardianEvent["stage"];
      risk_level: GuardianEvent["riskLevel"];
      allowed: boolean;
      reasons: string[];
      action: GuardianEvent["action"];
      timestamp: string;
    }
  | { type: "task_complete"; task_id: string }
  | { type: "task_failed"; task_id: string; error: string }
  | { type: "hitl_request"; task_id: string; tool_name: string; arguments: string; description: string }
  | { type: "thinking_token"; delta: string }
  | { type: "content_token"; delta: string }
  | {
      type: "memory_hit";
      memory_id: string;
      memory_type: string;
      content: string;
      source: string;
      confidence: number;
      tags?: string[];
      metadata?: Record<string, unknown>;
    }
  | { type: "final"; reply: string }
  | { type: "error"; message: string }
  | { type: "end" };

export type HitlRequest = {
  threadId: string;
  taskId: string;
  toolName: string;
  arguments: string;
  description: string;
};

// ─── Auth & User ─────────────────────────────────────────────────────────────

export type AuthUser = {
  user_id: string;
  username: string;
};

export type TokenResponse = {
  access_token: string;
  token_type: string;
  user_id: string;
  username: string;
};

// ─── Backend Thread / Message ─────────────────────────────────────────────────

export type BackendThread = {
  id: string;
  title: string;
  updated_at: string;
  created_at: string;
};

export type BackendMessage = {
  id: number;
  role: "user" | "assistant";
  content: string;
  meta: Record<string, unknown> | null;
  created_at: string;
};

// ─── Knowledge Base / RAG Pipeline ──────────────────────────────────────────

export type KnowledgeSource = {
  source_id: string;
  filename: string;
  stored_path: string;
  file_sha256: string;
  byte_size: number;
  parser: string;
  chunk_count: number;
  uploaded_at: string;
  metadata: Record<string, unknown>;
};

export type KnowledgeUploadResponse = {
  source_id: string;
  filename: string;
  stored_path: string;
  kb_path: string;
  index_path: string;
  chunk_count: number;
  byte_size: number;
  parser: string;
};

export type KnowledgeReindexResponse = {
  kb_path: string;
  index_path: string;
  document_count: number;
};

export type KnowledgeDeleteResponse = {
  source_id: string;
  deleted: boolean;
  index_path: string;
  document_count: number;
};
