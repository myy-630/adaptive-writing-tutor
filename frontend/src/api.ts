import type { FormState, SessionView, Stage, StructureOverview, Task, WorkflowResult } from './types'

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? ''
const CREDENTIALS_KEY = 'awt.studentTokens'

function credentials(): Record<string, string> {
  try { return JSON.parse(localStorage.getItem(CREDENTIALS_KEY) ?? '{}') as Record<string, string> }
  catch { return {} }
}

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message)
  }
}

async function request<T>(path: string, options?: RequestInit, studentId?: string): Promise<T> {
  const token = studentId ? credentials()[studentId] : undefined
  let response: Response
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}), ...options?.headers },
    })
  } catch {
    throw new ApiError('无法连接教学服务，请检查后端是否运行。', 0)
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const message = body?.error?.message
      ?? (response.status === 422 ? '输入未通过检查，请补齐本阶段必填项。' : `请求失败（${response.status}）`)
    throw new ApiError(message, response.status)
  }
  return response.json() as Promise<T>
}

export async function createWorkspace(input: {
  grade: number
  learningGoal: string
  prompt: string
  genre: string
  requiredPoints: string[]
  studentId?: string
  mode?: 'guided' | 'independent'
}): Promise<{ sessionId: string; studentId: string; firstResult: WorkflowResult }> {
  const studentId = input.studentId ?? crypto.randomUUID()
  const taskId = crypto.randomUUID()
  const sessionId = crypto.randomUUID()
  if (!input.studentId) {
  const registration = await request<{ access_token?: string }>('/students', {
    method: 'POST',
    body: JSON.stringify({ id: studentId, grade: input.grade, learning_goal: input.learningGoal }),
  })
  if (registration.access_token) localStorage.setItem(CREDENTIALS_KEY, JSON.stringify({ ...credentials(), [studentId]: registration.access_token }))
  }
  await request<Task>('/tasks', {
    method: 'POST',
    body: JSON.stringify({
      id: taskId,
      prompt: input.prompt,
      genre: input.genre,
      grade: input.grade,
      required_points: input.requiredPoints,
    }),
  }, studentId)
  await request('/sessions', {
    method: 'POST',
    body: JSON.stringify({ id: sessionId, student_id: studentId, task_id: taskId, mode: input.mode ?? 'guided' }),
  }, studentId)
  const firstResult = await submitTurn(sessionId, studentId, { kind: 'start' })
  return { sessionId, studentId, firstResult }
}

export function getSession(sessionId: string, studentId: string): Promise<SessionView> {
  return request(`/sessions/${encodeURIComponent(sessionId)}?student_id=${encodeURIComponent(studentId)}`, undefined, studentId)
}

export function goToPreviousStage(session: SessionView): Promise<{ stage: Stage; previous_submission: Submission | null }> {
  return request(`/sessions/${encodeURIComponent(session.id)}/previous-stage`, {
    method: 'POST', body: JSON.stringify({ student_id: session.student_id, expected_stage: session.stage, draft_version: session.draft_version ?? 0 }),
  }, session.student_id)
}

export interface StageHistory {
  view: SessionView
  event_id: string
  submission: Submission | null
  stage_passed: boolean
}

export function getStageHistory(session: SessionView, stage: Stage): Promise<StageHistory> {
  return request(`/sessions/${encodeURIComponent(session.id)}/stages/${encodeURIComponent(stage)}?student_id=${encodeURIComponent(session.student_id)}`, undefined, session.student_id)
}

export function activateStage(session: SessionView, history: StageHistory): Promise<{ stage: Stage; draft_version: number }> {
  return request(`/sessions/${encodeURIComponent(session.id)}/activate-stage`, {
    method: 'POST', body: JSON.stringify({ student_id: session.student_id, expected_stage: session.stage, draft_version: session.draft_version ?? 0, target_stage: history.view.stage, snapshot_event_id: history.event_id }),
  }, session.student_id)
}

export function continueSavedContent(session: SessionView, requestId: string): Promise<WorkflowResult> {
  return request(`/sessions/${encodeURIComponent(session.id)}/continue-content`, {
    method: 'POST', body: JSON.stringify({ student_id: session.student_id, draft_version: session.draft_version, request_id: requestId }),
  }, session.student_id)
}

export function getStructureOverview(sessionId: string, studentId: string, draftVersion: number, signal?: AbortSignal): Promise<StructureOverview> {
  return request(`/sessions/${encodeURIComponent(sessionId)}/structure-overview`, {
    method: 'POST', signal, body: JSON.stringify({ student_id: studentId, draft_version: draftVersion }),
  }, studentId)
}

export interface Submission {
  kind: 'start' | 'response' | 'finalize' | 'retry_analysis'
  text?: string
  message?: string
  prompt_analysis?: {
    audience: string; purpose: string; genre: string; required_points: string[]
    tense: string; person: string; constraints: string
  }
  structure_plan?: { opening: string; body: string; conclusion: string }
  content_plan?: {
    viewpoint: string; reason: string; example: string; detail: string; result_or_feeling: string
  }
  relation_explanation?: string
  transfer_response?: string
  independent_revision?: boolean
  based_on_version?: number
}

export function buildSubmission(stage: Stage, mode: SessionView['mode'], draft: string, form: FormState, basedOnVersion?: number, reviewingRewrite = false): Submission {
  if (stage === 'final_evaluation') return { kind: 'finalize' }
  if (stage === 'second_draft') return { kind: 'response', text: draft, based_on_version: basedOnVersion }
  const base: Submission = { kind: 'response', message: form.message || undefined, ...(basedOnVersion !== undefined ? { based_on_version: basedOnVersion } : {}) }
  if (reviewingRewrite) return { ...base, text: draft }
  if (stage === 'prompt_analysis') {
    if (mode === 'independent') return { ...base, text: draft }
    return {
      ...base,
      prompt_analysis: {
        audience: form.audience,
        purpose: form.purpose,
        genre: form.genre,
        required_points: form.requiredPoints.split(/[,，\n]/).map(value => value.trim()).filter(Boolean),
        tense: form.tense,
        person: form.person,
        constraints: form.constraints,
      },
    }
  }
  base.text = draft
  if (stage === 'grammar_revision') base.transfer_response = form.transferResponse || undefined
  if (stage === 'content_expansion' && mode !== 'independent') {
    base.content_plan = {
      viewpoint: form.viewpoint, reason: form.reason, example: form.example,
      detail: form.detail, result_or_feeling: form.resultOrFeeling,
    }
  }
  if (stage === 'language_refinement' && mode !== 'independent') {
    base.relation_explanation = form.relationExplanation
  }
  return base
}

export interface AnalysisJob {
  job_id: string
  status: 'queued' | 'running' | 'partial' | 'complete' | 'failed'
  draft_version: number | null
  error_code?: string | null
  result?: WorkflowResult | null
}

export async function waitForJob(jobId: string, studentId: string, onStatus?: (status: string) => void, signal?: AbortSignal): Promise<WorkflowResult> {
  const deadline = Date.now() + 10 * 60 * 1000
  while (Date.now() < deadline) {
    if (signal?.aborted) throw new ApiError('分析仍保存在服务端，可重新打开工作区查看。', 0)
    const job = await request<AnalysisJob>(`/analysis-jobs/${encodeURIComponent(jobId)}?student_id=${encodeURIComponent(studentId)}`, { signal }, studentId)
    onStatus?.(job.status)
    if (job.status === 'failed') throw new ApiError('本次分析未完成，请检查服务后重试。', 503)
    if ((job.status === 'complete' || job.status === 'partial') && job.result) return job.result
    await new Promise(resolve => setTimeout(resolve, 500))
  }
  throw new ApiError('分析仍在进行，重新打开工作区可继续查看。', 408)
}

export async function submitTurn(sessionId: string, studentId: string, submission: Submission, requestId: string = crypto.randomUUID(), onStatus?: (status: string) => void, signal?: AbortSignal): Promise<WorkflowResult> {
  const queued = submission.text !== undefined || submission.kind === 'retry_analysis'
  const value = await request<WorkflowResult | AnalysisJob>(`/sessions/${encodeURIComponent(sessionId)}/${queued ? 'submissions' : 'turn'}`, {
    method: 'POST', signal,
    body: JSON.stringify({
      student_id: studentId,
      submission: { ...submission, request_id: requestId },
    }),
  }, studentId)
  if (queued) return waitForJob((value as AnalysisJob).job_id, studentId, onStatus, signal)
  return value as WorkflowResult
}

export function answerExercise(opportunityId: string, studentId: string, answer: string): Promise<{ outcome: string; explanation?: string }> {
  return request(`/exercise-opportunities/${encodeURIComponent(opportunityId)}/answer`, {
    method: 'POST', body: JSON.stringify({ student_id: studentId, answer }),
  }, studentId)
}

export type PracticePrompt = { prompt: string; source: string; attribution: string; license: string }

export function getPracticePrompts(id: string, studentId: string): Promise<PracticePrompt[]> {
  return request(`/sessions/${encodeURIComponent(id)}/practice-prompts?student_id=${encodeURIComponent(studentId)}`, undefined, studentId)
}
