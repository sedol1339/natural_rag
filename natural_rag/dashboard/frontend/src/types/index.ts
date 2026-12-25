export interface Score { actual: number; maximum: number }
export interface Cell {
  has_answer: boolean
  score: Score | null
  has_log: boolean
  inference: number
  evaluation: number
}
export interface Run {
  models: Record<string, string>
  preset: string
  config_name: string
  // Qualified run ID for links, request logs and timings.
  config: string
  description: string | null
  judge: string | null
  judge_description: string | null
  custom_judge: boolean
  judge_preset: string | null
  run_path: string
  index_done: boolean
  answers_done: boolean
  evals_done: boolean
  index: {
    graph: { nodes: number; edges: number } | null
    status: string | null
    started_at: string | null
    finished_at: string | null
    duration_ms: number | null
    has_log: boolean
    requests: number
  }
  mean: number | null
  cells: Record<number, Cell>
}
export interface Summary {
  tooltip_labels: Record<string, string>
  schema_version: number
  dataset: string
  rubric_questions: number[]
  question_count: number
  questions: number[]
  runs: Run[]
  pareto_group_colors?: Record<string, string>
  pareto_excluded_groups?: string[]
  config_groups?: Record<string, string[]>
}
export interface TimingSummary { runs: Record<string, Record<number, number | null>> }

export interface Question {
  text: string
  reference_answers: string[]
  metadata: Record<string, unknown>
  relevant: { doc_id: string; loc: (string | [number, number])[] | null }[] | null
  rules: Record<string, { rubric: string; score: number; comment: string | null }>
}
export interface Answer {
  started_at_ms: number | null
  answer: string | null
  unevaluated_tail: string | null
  prompt: string | null
  verdicts: Record<string, { decision: boolean; reasoning: string; confidence: string }> | null
  usage: { input_tokens: number | null; output_tokens: number | null }
  timing: { duration_ms: number | null; answer_ready_offset_ms: number | null; first_token_offset_ms: number | null } | null
}

export type Stage = 'index' | 'inference' | 'evaluation'
export interface RequestInfo {
  archive_name?: string
  question?: number
  number?: number
  unreadable?: boolean
  sequence?: number
  model?: string | null
  status?: number | null
  duration_ms?: number | null
  ttft_ms?: number | null
  full_duration_ms?: number | null
  failed?: boolean
  input_tokens?: number | null
  output_tokens?: number | null
  waterfall?: Omit<WaterfallRequest, 'number'> | null
  previews?: { role: string; text: string }[]
}

export interface LogContext {
  config: string
  stage: Stage
  question?: number
}

export interface Message {
  role?: string
  content?: unknown
  reasoning_content?: unknown
  reasoning?: unknown
  thinking?: unknown
  reasoning_details?: unknown
  name?: string
  tool_call_id?: string
  tool_calls?: { id: string | null; name: string | null; arguments: unknown }[]
}

export interface Attempt extends RequestInfo {
  messages: Message[]
  tools?: unknown[]
  reply: Message | null
  choices: number
}

export interface WaterfallRequest {
  number: number
  start_ms: number
  duration_ms: number
  ttft_ms: number | null
}

export interface Waterfall { requests: WaterfallRequest[]; skipped: number }
