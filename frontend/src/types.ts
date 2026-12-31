export const STAGES = [
  'prompt_analysis',
  'first_draft',
  'grammar_revision',
  'structure_revision',
  'content_expansion',
  'language_refinement',
  'second_draft',
  'final_evaluation',
] as const

export type Stage = (typeof STAGES)[number]
export type Mode = 'guided' | 'semi_guided' | 'independent'

export const STAGE_LABELS: Record<Stage, string> = {
  prompt_analysis: '审题',
  first_draft: '初稿',
  grammar_revision: '语法修改',
  structure_revision: '结构修改',
  content_expansion: '内容补充',
  language_refinement: '语言优化',
  second_draft: '二次重写',
  final_evaluation: '最终评估',
}

export const MODE_LABELS: Record<Mode, string> = {
  guided: '强引导',
  semi_guided: '半引导',
  independent: '独立写作',
}

export const ESSAY_DIMENSIONS = {
  grammar: '语法',
  structure: '结构',
  content: '内容',
  language: '语言表达',
} as const
export type EssayDimension = keyof typeof ESSAY_DIMENSIONS

export interface DiagnosticSuggestion {
  category: string
  advice: string
  pending: boolean
  quote: string | null
}

export interface Task {
  id: string
  prompt: string
  genre: string
  grade: number
  required_points: string[]
}

export interface AbilityState {
  dimension: string
  rubric_score: number
  confidence: number
  evidence_count: number
}

export interface KnowledgeState {
  node_id: string
  mastery: number
  confidence: number
  evidence_count: number
}

export interface StudentState {
  student: { id: string; grade: number; learning_goal: string }
  abilities: AbilityState[]
  knowledge: KnowledgeState[]
  prompt_dependency: {
    evidence_count: number
    average_hint_level: number
    independent_revision_count: number
    transfer_success_count: number
  }
}

export interface GrammarHint {
  start_offset: number
  end_offset: number
  original_expression: string
  category: string
  knowledge_node_id: string | null
  is_advisory?: boolean
}

export interface GrammarLesson {
  original_expression: string
  explanation: string
  options: { label: string; text: string }[]
}

export interface StructureOverview {
  draft_version: number
  sections: {
    section: 'opening' | 'body' | 'conclusion'
    status: 'available' | 'not_separate' | 'unavailable'
    summary: string | null
    diagnosis: string | null
  }[]
}

export interface NodeOverlay {
  node: { id: string; label: string; description: string }
  mastery: number | null
  confidence: number | null
  evidence_count: number
}

export interface KnowledgePath {
  target: NodeOverlay
  prerequisites: NodeOverlay[]
  learning_path?: {
    goal_node_id: string
    review_node_ids: string[]
    next_node_id: string | null
    completed: boolean
    steps: {
      node: { id: string; label: string }
      prerequisite_node_ids: string[]
      status: 'mastered' | 'ready' | 'blocked' | 'prerequisite_unverified'
      mastery_state: 'unknown' | 'learn' | 'verify' | 'mastered'
      provisionally_ready?: boolean
      purpose: 'current' | 'review'
      blocked_by_node_ids: string[]
    }[]
  } | null
}

export interface DraftComparison {
  resolved: Record<string, number>
  repeated: Record<string, number>
  new: Record<string, number>
  remaining_count: number
}

export interface LeafCaseReference {
  case_id: string
  source_row_id: string
  corpus_version: string
  teaching_quote: string
  feedback_strategy: string
  review_status: 'verified' | 'research_preview'
  source: string | null
  attribution: string
  license: 'CC BY-NC 4.0'
}

export interface WorkflowResult {
  request_id: string
  session_id: string
  stage: Stage
  mode: Mode
  stage_passed: boolean
  completed: boolean
  feedback: string
  teaching_text: string | null
  case_references?: LeafCaseReference[]
  evaluation_verdict: 'pass' | 'directive' | 'block' | null
  transfer_prompt: string | null
  final_comparison: DraftComparison | null
  action: string | null
  target_knowledge_node_id: string | null
  retries: number
  blocked: boolean
  draft_id?: string | null
  draft_version?: number | null
  report_id?: string | null
  report_status?: 'complete' | 'partial' | 'failed' | null
  target_issue_id?: string | null
  hint_level?: number
  micro_test?: { opportunity_id: string; skill_id: string; prompt: string } | null
  teaching_status?: string | null
}

export interface SessionView {
  id: string
  student_id: string
  task: Task
  stage: Stage
  mode: Mode
  visited_stages?: Stage[]
  stage_submission?: import('./api').Submission | null
  second_draft_feedback?: string | null
  redraft_review?: { stage: Stage; feedback: string } | null
  current_draft: string | null
  current_draft_id?: string | null
  draft_version?: number
  diagnosis_summary?: {
    draft_version: number; status: 'complete' | 'partial' | 'failed'
    branches: { kind: EssayDimension; status: 'complete' | 'partial' | 'failed' }[]
    pending?: { dimension: EssayDimension; explanation: string; quotes: string[]; from_previous: boolean }[]
    reviews?: { original: string; quote: string; status: 'resolved' | 'persistent' | 'removed' | 'uncertain'; reason: string }[]
  } | null
  essay_status?: {
    draft_version: number
    dimensions: {
      dimension: EssayDimension
      status: 'available' | 'partial' | 'failed' | 'unavailable'
      score: number | null
      verified_count: number
      pending_count: number
      summary?: string | null
      criteria?: { code: string; label: string; weight: number; level: number; reason: string; quote: string }[]
    }[]
  } | null
  point_checks?: { prompt_quote: string; requirement: string; status: 'covered' | 'partial' | 'missing' | 'uncertain'; quotes: string[]; reason: string }[]
  structure_suggestions?: DiagnosticSuggestion[]
  content_suggestions?: DiagnosticSuggestion[]
  language_suggestions?: DiagnosticSuggestion[]
  can_continue_content?: boolean
  analysis_job?: { job_id: string; status: string; draft_version: number | null } | null
  completed: boolean
  student_state: StudentState
  last_result: WorkflowResult | null
  grammar_hints: GrammarHint[]
  grammar_highlights: GrammarHint[]
  grammar_lesson: GrammarLesson | null
  grammar_map: { id: string; label: string; parent_id: string | null }[]
  knowledge_paths: KnowledgePath[]
}

export interface FormState {
  audience: string
  purpose: string
  genre: string
  requiredPoints: string
  tense: string
  person: string
  constraints: string
  opening: string
  body: string
  conclusion: string
  viewpoint: string
  reason: string
  example: string
  detail: string
  resultOrFeeling: string
  relationExplanation: string
  transferResponse: string
  message: string
}

export const EMPTY_FORM: FormState = {
  audience: '', purpose: '', genre: '', requiredPoints: '', tense: '', person: '', constraints: '',
  opening: '', body: '', conclusion: '', viewpoint: '', reason: '', example: '', detail: '',
  resultOrFeeling: '', relationExplanation: '', transferResponse: '',
  message: '',
}
