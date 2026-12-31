import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, ArrowRight, Feather, LoaderCircle, RotateCcw, Sparkles } from 'lucide-react'
import { getPracticePrompts, activateStage, answerExercise, buildSubmission, continueSavedContent, createWorkspace, getSession, getStageHistory, goToPreviousStage, submitTurn, waitForJob } from './api'
import type { PracticePrompt, StageHistory, Submission } from './api'
import { COMPONENT_REGISTRY } from './components'
import type { WorkspaceProps } from './components'
import { layoutFor } from './layout'
import { EMPTY_FORM, ESSAY_DIMENSIONS, MODE_LABELS, STAGES, STAGE_LABELS } from './types'
import type { ComponentKey } from './layout'
import type { FormState, SessionView, Stage } from './types'
import './styles.css'

const STORAGE_KEY = 'awt.activeSession'
type SavedSession = { sessionId: string; studentId: string }
type RewriteBuffer = { base: string; text: string }

function rewriteKey(saved: SavedSession) {
  return `awt.rewrite.${saved.studentId}.${saved.sessionId}`
}

function rewriteBase(session: SessionView) {
  return JSON.stringify([session.current_draft_id ?? null, session.draft_version ?? 0])
}

function readRewrite(saved: SavedSession, session: SessionView): RewriteBuffer | null {
  try {
    const raw = sessionStorage.getItem(rewriteKey(saved))
    if (raw === null) return null
    try {
      const cached = JSON.parse(raw)
      if (typeof cached?.base === 'string' && typeof cached?.text === 'string') return cached
    } catch { /* Earlier versions stored the unfinished text directly. */ }
    if (session.stage === 'second_draft' && !session.redraft_review && !session.stage_submission && !session.visited_stages?.includes('final_evaluation')) {
      const migrated = { base: rewriteBase(session), text: raw }
      sessionStorage.setItem(rewriteKey(saved), JSON.stringify(migrated))
      return migrated
    }
  } catch { /* Storage may be unavailable in this browser. */ }
  return null
}

function savedRewrite(session: SessionView, submittedText = session.stage_submission?.text) {
  return (session.redraft_review?.stage === 'second_draft' ? session.current_draft ?? submittedText : submittedText) ?? ''
}

function readSaved(): SavedSession | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return null
    const value = JSON.parse(raw) as SavedSession
    return value.sessionId && value.studentId ? value : null
  } catch {
    return null
  }
}

function WorkspaceSection({ keys, props }: { keys: ComponentKey[]; props: WorkspaceProps }) {
  return <>{keys.map(key => {
    const Component = COMPONENT_REGISTRY[key]
    return <Component key={key} {...props} />
  })}</>
}

function Practice({ session, onChoose }: { session: SessionView; onChoose: (prompt: string) => void }) {
  const [items, setItems] = useState<PracticePrompt[]>([])
  const [status, setStatus] = useState('正在查找相似题目…')
  const { id, student_id } = session
  useEffect(() => {
    let active = true
    getPracticePrompts(id, student_id).then(rows => {
      if (!active) return
      if (!Array.isArray(rows)) throw new Error('Invalid practice response')
      setItems(rows)
      setStatus(rows.length ? '选择一道题，确认文体和写作要求后开始练习。' : '题库中暂无可推荐的题目，你可以自行输入下一题。')
    }).catch(() => { if (active) setStatus('暂时无法加载推荐题目，你可以自行输入下一题。') })
    return () => { active = false }
  }, [id, student_id])
  return <section className="practice-list"><h2>相似题练习</h2><p role="status">{status}</p>
    {items.map(item => <article key={item.prompt}><p>{item.prompt}</p>
      <small>{item.attribution} · {item.source} · {item.license}</small>
      <button className="primary-button" onClick={() => onChoose(item.prompt)}>练习这道题</button>
    </article>)}
    <button className="primary-button" onClick={() => onChoose('')}>继续下一篇作文 <ArrowRight size={17} /></button>
  </section>
}

function Welcome({ onCreate, onResume, busy, error, initialPrompt = '' }: {
  initialPrompt?: string
  onCreate: (value: Parameters<typeof createWorkspace>[0]) => Promise<void>
  onResume?: () => void
  busy: boolean
  error: string | null
}) {
  const [grade, setGrade] = useState(8)
  const [initialMode, setInitialMode] = useState<'guided' | 'independent'>('guided')
  const [learningGoal, setLearningGoal] = useState('提升英语写作表达')
  const [prompt, setPrompt] = useState(initialPrompt)
  const [genre, setGenre] = useState('narrative')
  const [points, setPoints] = useState('')
  return <div className="welcome-wrap"><div className="welcome-card">
    {onResume && <button className="back-button" type="button" onClick={onResume}><ArrowLeft size={16} /> 返回当前写作</button>}
    <div className="welcome-mark"><Feather size={28} /></div>
    <span className="eyebrow">ADAPTIVE WRITING TUTOR</span>
    <h1>让每一篇作文，<br /><em>成为一次成长。</em></h1>
    <p className="welcome-description">从读懂题目到独立重写，按你的学习状态一步步推进。</p>
    <form onSubmit={event => { event.preventDefault(); void onCreate({ grade, learningGoal, prompt, genre, mode: initialMode, requiredPoints: points.split(/[,，\n]/).map(item => item.trim()).filter(Boolean) }) }}>
      <div className="welcome-grid"><label className="field"><span>年级</span><input type="number" min="7" max="12" value={grade} onChange={event => setGrade(Number(event.target.value))} required /></label>
      <label className="field"><span>文体</span><select value={genre} onChange={event => setGenre(event.target.value)}><option value="narrative">记叙文</option><option value="argumentative">议论文</option><option value="expository">说明文</option><option value="letter">书信</option></select></label></div>
      <label className="field"><span>开始方式</span><select value={initialMode} onChange={event => setInitialMode(event.target.value as 'guided' | 'independent')}><option value="guided">跟随引导</option><option value="independent">独立写作</option></select></label>
      <label className="field"><span>学习目标</span><input value={learningGoal} onChange={event => setLearningGoal(event.target.value)} required /></label>
      <label className="field"><span>作文题目</span><textarea value={prompt} onChange={event => setPrompt(event.target.value)} placeholder="输入老师布置的英文作文题目…" rows={4} required /></label>
      <label className="field"><span>必写要点（逗号分隔）</span><input value={points} onChange={event => setPoints(event.target.value)} placeholder="例如：经历，原因，感受" /></label>
      {error && <p className="error-banner" role="alert">{error}</p>}
      <button className="primary-button welcome-submit" type="submit" disabled={busy || !prompt.trim()}>{busy ? <><LoaderCircle className="spin" size={18} /> 正在创建…</> : <>开始写作 <ArrowRight size={18} /></>}</button>
    </form>
  </div><div className="welcome-aside"><span className="aside-orb"><Sparkles size={30} /></span><h2>你的写作旅程</h2><div className="journey-list"><p><span>01</span> 理解题目与目标</p><p><span>02</span> 写出属于自己的初稿</p><p><span>03</span> 逐步修改语法、结构与内容</p><p><span>04</span> 独立完成二次重写</p></div></div></div>
}

function restoreForm(submission: Submission | null, session: SessionView): FormState {
  const prompt = submission?.prompt_analysis
  const content = submission?.content_plan
  return {
    ...EMPTY_FORM, genre: prompt?.genre ?? session.task.genre,
    requiredPoints: (prompt?.required_points ?? session.task.required_points).join(', '),
    audience: prompt?.audience ?? '', purpose: prompt?.purpose ?? '', tense: prompt?.tense ?? '',
    person: prompt?.person ?? '', constraints: prompt?.constraints ?? '',
    viewpoint: content?.viewpoint ?? '', reason: content?.reason ?? '', example: content?.example ?? '',
    detail: content?.detail ?? '', resultOrFeeling: content?.result_or_feeling ?? '',
    relationExplanation: submission?.relation_explanation ?? '', transferResponse: submission?.transfer_response ?? '',
    message: submission?.message ?? '',
  }
}

function currentProgressStage(session: SessionView): Stage {
  const visited = session.visited_stages?.length ? session.visited_stages : [session.stage]
  return STAGES[Math.max(STAGES.indexOf(session.stage), ...visited.map(stage => STAGES.indexOf(stage)))]
}

export default function App() {
  const [saved, setSaved] = useState<SavedSession | null>(() => readSaved())
  const [nextPrompt, setNextPrompt] = useState('')
  const [returningStudent, setReturningStudent] = useState<string | undefined>(undefined)
  const [exerciseAnswer, setExerciseAnswer] = useState('')
  const [exerciseFeedback, setExerciseFeedback] = useState<string | null>(null)
  const [session, setSession] = useState<SessionView | null>(null)
  const [loading, setLoading] = useState(Boolean(saved))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [draft, setDraft] = useState('')
  const [rewrite, setRewrite] = useState<RewriteBuffer | null>(null)
  const [analysisStatus, setAnalysisStatus] = useState<string | null>(null)
  const [form, setForm] = useState<FormState>(EMPTY_FORM)
  const [history, setHistory] = useState<StageHistory | null>(null)
  const [restoredNotice, setRestoredNotice] = useState<string | null>(null)
  const [showWelcome, setShowWelcome] = useState(false)
  const stageForms = useRef<Partial<Record<Stage, FormState>>>({})
  const stageBuffers = useRef<Partial<Record<Stage, { draft: string; form: FormState; draftVersion: number }>>>({})
  const sendController = useRef<AbortController | null>(null)
  useEffect(() => () => sendController.current?.abort(), [])
  const pendingTurn = useRef<{ fingerprint: string; requestId: string } | null>(null)
  const pendingRetry = useRef<string | null>(null)
  const pendingContinue = useRef<string | null>(null)

  function updateRewrite(text: string | null) {
    if (!session || !saved) return
    const buffer = text === null ? null : { base: rewriteBase(session), text }
    setRewrite(buffer)
    try {
      if (buffer === null) sessionStorage.removeItem(rewriteKey(saved))
      else sessionStorage.setItem(rewriteKey(saved), JSON.stringify(buffer))
    } catch { /* The editor still keeps the text for this visit. */ }
  }
  const editorText = session?.stage === 'second_draft'
    ? (rewrite?.base === rewriteBase(session) ? rewrite.text : savedRewrite(session))
    : draft

  useEffect(() => {
    if (!saved) return
    let active = true
    const controller = new AbortController()
    getSession(saved.sessionId, saved.studentId).then(async value => {
      if (!active) return
      const job = value.analysis_job
      const resumingAnalysis = job && ['queued', 'running'].includes(job.status)
      if (resumingAnalysis) {
        setBusy(true)
        try {
          await waitForJob(job.job_id, saved.studentId, status => { if (active) setAnalysisStatus(status) }, controller.signal)
          value = await getSession(saved.sessionId, saved.studentId)
        } finally { if (active) { setBusy(false); setAnalysisStatus(null) } }
      }
      if (!active) return
      setSession(value)
      setDraft(value.current_draft ?? '')
      setRewrite(readRewrite(saved, value))
      setForm(restoreForm(value.stage_submission ?? null, value))
      setError(null)
      const currentProgress = currentProgressStage(value)
      // A second draft can be sent back to any revision stage. Its older rewrite
      // or assessment remains accessible in the journey while the latest stage is active.
      const reachedRewrite = currentProgress === 'second_draft' || currentProgress === 'final_evaluation'
      if (currentProgress !== value.stage && !resumingAnalysis && !reachedRewrite && !value.redraft_review) {
        try {
          const latest = await getStageHistory(value, currentProgress)
          if (active) setHistory(latest)
        } catch {
          if (active) setError('暂时无法恢复最远进度，请点击左侧当前进度重试。')
        }
      }
    }).catch(cause => { if (active) setError(cause instanceof Error ? cause.message : '工作区加载失败。') })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false; controller.abort() }
  }, [saved])

  async function create(input: Parameters<typeof createWorkspace>[0]) {
    setBusy(true)
    setError(null)
    try {
      const value = await createWorkspace({ ...input, studentId: returningStudent })
      const ids = { sessionId: value.sessionId, studentId: value.studentId }
      localStorage.setItem(STORAGE_KEY, JSON.stringify(ids))
      stageForms.current = {}
      stageBuffers.current = {}
      setHistory(null)
      setRestoredNotice(null)
      setShowWelcome(false)
      setLoading(true)
      setSaved(ids)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '创建工作区失败。')
    } finally {
      setBusy(false)
    }
  }

  async function send() {
    if (!session || !saved) return
    if (session.stage === 'second_draft' && !editorText.trim()) return
    setBusy(true)
    setError(null)
    try {
      const submission = buildSubmission(session.stage, session.mode, editorText, form, session.draft_version ?? 0, Boolean(session.redraft_review))
      const fingerprint = JSON.stringify({ stage: session.stage, mode: session.mode, submission })
      if (pendingTurn.current?.fingerprint !== fingerprint) {
        pendingTurn.current = { fingerprint, requestId: crypto.randomUUID() }
      }
      sendController.current = new AbortController()
      const result = await submitTurn(saved.sessionId, saved.studentId, submission, pendingTurn.current.requestId, setAnalysisStatus, sendController.current.signal)
      const value = await getSession(saved.sessionId, saved.studentId)
      if (session.stage === 'second_draft' && (value.stage !== 'second_draft' || savedRewrite(value) === editorText)) {
        updateRewrite(null)
      }
      if (session.stage === 'second_draft' && value.stage === 'second_draft' && !value.redraft_review && !result.stage_passed && result.feedback) {
        setError(result.feedback)
      }
      setSession(value)
      delete stageBuffers.current[session.stage]
      setRestoredNotice(null)
      if (submission.text !== undefined || draft === (session.current_draft ?? '')) setDraft(value.current_draft ?? '')
      if (value.stage !== session.stage) {
        stageForms.current[session.stage] = form
        setForm((!value.redraft_review && stageForms.current[value.stage]) || restoreForm(value.stage_submission ?? null, value))
      }
      pendingTurn.current = null
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '提交失败，请重试。')
    } finally {
      setBusy(false)
      setAnalysisStatus(null)
    }
  }

  async function goBack() {
    if (!session || !saved || busy) return
    if (history) {
      const index = STAGES.indexOf(history.view.stage)
      if (index > 0) await goToStage(STAGES[index - 1])
      else setShowWelcome(true)
      return
    }
    if (session.stage === 'prompt_analysis') { setShowWelcome(true); return }
    if (session.redraft_review) {
      await goToStage(STAGES[STAGES.indexOf(session.stage) - 1])
      return
    }
    if (session.stage === 'final_evaluation') {
      await goToStage('second_draft')
      return
    }
    setBusy(true)
    setError(null)
    try {
      const result = await goToPreviousStage(session)
      if (session.stage === 'second_draft') setDraft(result.previous_submission?.text ?? session.current_draft ?? '')
      stageForms.current[session.stage] = form
      setForm(stageForms.current[result.stage] ?? restoreForm(result.previous_submission, session))
      pendingTurn.current = null
      pendingRetry.current = null
      setExerciseFeedback(null)
      setExerciseAnswer('')
      // The server has already moved; reflect that even if the subsequent refresh fails.
      setSession({ ...session, stage: result.stage, completed: false, last_result: null,
        grammar_hints: [], grammar_highlights: [], grammar_lesson: null, grammar_map: [], knowledge_paths: [] })
      setSession(await getSession(saved.sessionId, saved.studentId))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '返回上一阶段失败，请重试。')
    } finally { setBusy(false) }
  }

  async function goToStage(stage: Stage) {
    if (!session || busy) return
    if (stage === session.stage) { setHistory(null); setError(null); return }
    const visited = session.visited_stages?.length ? session.visited_stages : STAGES.slice(0, STAGES.indexOf(session.stage) + 1)
    if (!visited.includes(stage)) return
    setBusy(true)
    setError(null)
    try {
      const target = await getStageHistory(session, stage)
      if (!session.redraft_review && (stage === 'second_draft' || stage === currentProgressStage(session))) await activateTarget(target)
      else setHistory(target)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '暂时无法查看这个阶段。')
    } finally { setBusy(false) }
  }

  async function editHistory() {
    if (!session || !saved || !history || busy) return
    setBusy(true)
    setError(null)
    try {
      await activateTarget(history)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '暂时无法回到这个阶段修改。')
    } finally { setBusy(false) }
  }

  async function activateTarget(target: StageHistory) {
    if (!session || !saved) return
    const activated = await activateStage(session, target)
    const savedForm = restoreForm(session.stage_submission ?? null, session)
    if (draft !== (session.current_draft ?? '') || JSON.stringify(form) !== JSON.stringify(savedForm)) {
      stageBuffers.current[session.stage] = { draft, form, draftVersion: session.draft_version ?? 0 }
    } else {
      delete stageBuffers.current[session.stage]
    }
    pendingTurn.current = null
    pendingRetry.current = null
    pendingContinue.current = null
    setExerciseAnswer('')
    setExerciseFeedback(null)
    const fallbackDraft = target.view.current_draft ?? session.current_draft
    const fallback = { ...target.view, stage: activated.stage, stage_submission: target.submission, current_draft: fallbackDraft,
      draft_version: activated.draft_version, visited_stages: session.visited_stages, completed: false }
    const buffered = stageBuffers.current[activated.stage]
    const restoreBuffer = Boolean(buffered)
    setDraft(buffered ? buffered.draft : (fallbackDraft ?? ''))
    setForm(buffered ? buffered.form : restoreForm(target.submission, target.view))
    setRestoredNotice(restoreBuffer ? '已恢复这个阶段之前未提交的编辑，请确认后再提交。' : null)
    setSession(fallback)
    setHistory(null)
    setSession(await getSession(saved.sessionId, saved.studentId))
  }

  async function submitExercise() {
    const exercise = session?.last_result?.micro_test
    if (!exercise || !saved) return
    setBusy(true)
    setError(null)
    try {
      const graded = await answerExercise(exercise.opportunity_id, saved.studentId, exerciseAnswer)
      setExerciseFeedback(`${graded.outcome === 'success' ? '这次独立作答正确。' : '这个知识点还需要练习。'} ${graded.explanation ?? ''}`)
      await submitTurn(saved.sessionId, saved.studentId, { kind: 'start' })
      setSession(await getSession(saved.sessionId, saved.studentId))
      setExerciseAnswer('')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '练习提交失败。')
    } finally { setBusy(false) }
  }

  async function continueContent() {
    if (!session || !saved || draft !== (session.current_draft ?? '')) return
    setBusy(true)
    setError(null)
    try {
      pendingContinue.current ??= crypto.randomUUID()
      const result = await continueSavedContent(session, pendingContinue.current)
      stageForms.current[session.stage] = form
      setForm(stageForms.current[result.stage] ?? { ...EMPTY_FORM, genre: session.task.genre, requiredPoints: session.task.required_points.join(', ') })
      setSession({ ...session, stage: result.stage, last_result: result, can_continue_content: false, content_suggestions: [] })
      setSession(await getSession(saved.sessionId, saved.studentId))
      pendingContinue.current = null
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '暂时无法继续，请重试。')
    } finally { setBusy(false) }
  }

  async function retryAnalysis() {
    if (!session || !saved || !session.draft_version) return
    setBusy(true)
    setError(null)
    try {
      pendingRetry.current ??= crypto.randomUUID()
      sendController.current = new AbortController()
      await submitTurn(saved.sessionId, saved.studentId, { kind: 'retry_analysis', based_on_version: session.draft_version }, pendingRetry.current, setAnalysisStatus, sendController.current.signal)
      const updated = await getSession(saved.sessionId, saved.studentId)
      setSession(updated)
      if (session.redraft_review && updated.stage !== session.stage) {
        setDraft(updated.current_draft ?? '')
        setForm(restoreForm(updated.stage_submission ?? null, updated))
        if (session.stage === 'second_draft') updateRewrite(null)
      }
      pendingRetry.current = null
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '重新分析失败，请稍后再试。')
    } finally {
      setBusy(false)
      setAnalysisStatus(null)
    }
  }

  if (loading) return <main className="loading-screen" role="status"><LoaderCircle className="spin" size={30} /><span>正在恢复你的写作工作区…</span></main>
  if (!session) {
    if (saved) return <main className="load-error"><Feather size={30} /><h1>暂时无法恢复工作区</h1><p role="alert">{error}</p><button className="primary-button" onClick={() => { setLoading(true); setSaved({ ...saved }) }}><RotateCcw size={16} /> 重试连接</button></main>
    return <Welcome initialPrompt={nextPrompt} onCreate={create} busy={busy} error={error} />
  }
  if (showWelcome) return <Welcome onCreate={create} onResume={() => setShowWelcome(false)} busy={busy} error={error} />

  const displayed = history?.view ?? session
  const layout = layoutFor(displayed.stage, displayed.mode)
  const isRewrite = displayed.stage === 'second_draft'
  const pending = displayed.mode !== 'independent' && displayed.diagnosis_summary?.draft_version === displayed.draft_version
    ? displayed.diagnosis_summary?.pending ?? [] : []
  const reviews = displayed.mode !== 'independent' && displayed.diagnosis_summary?.draft_version === displayed.draft_version
    ? displayed.diagnosis_summary?.reviews ?? [] : []
  const componentProps: WorkspaceProps = history
    ? { session: displayed, draft: isRewrite ? savedRewrite(displayed, history.submission?.text) : displayed.current_draft ?? '', setDraft: () => {}, form: restoreForm(history.submission, displayed), setForm: () => {}, busy, readOnly: true }
    : { session, draft: editorText, setDraft: isRewrite ? updateRewrite : setDraft, form, setForm, busy,
        reassess: !session.completed && session.mode !== 'independent' && ['grammar_revision', 'structure_revision', 'content_expansion', 'language_refinement'].includes(session.stage)
          ? () => void retryAnalysis() : undefined }
  const stageIndex = STAGES.indexOf(displayed.stage)
  const visited = session.visited_stages?.length ? session.visited_stages : STAGES.slice(0, STAGES.indexOf(session.stage) + 1)
  const currentProgress = currentProgressStage(session)
  const review = session.redraft_review?.stage === session.stage ? session.redraft_review : null
  const showingProgressSnapshot = Boolean(!review && history && displayed.stage === currentProgress && session.stage !== currentProgress)
  const rewriteInstructions = displayed.redraft_review?.stage === 'second_draft'
    ? '已恢复最近保存的重写稿。可以重新诊断，也可以修改后再提交。'
    : currentProgress === 'final_evaluation' && displayed.stage_submission?.text
    ? '可以继续修改上次提交的重写稿。提交后，系统会重新检查这一稿。'
    : '重新读一遍题目，想想要写哪些内容，再用自己的话完整写一篇。'
  const stageAction: Record<Stage, string> = {
    prompt_analysis: '提交审题', first_draft: '提交初稿', grammar_revision: '提交语法修改',
    structure_revision: '提交结构修改', content_expansion: '提交内容补充',
    language_refinement: '提交语言优化', second_draft: '提交重写稿', final_evaluation: '完成评估',
  }
  return <div className={`app-shell mode-${displayed.mode}`}>
    <header className="topbar"><div className="brand"><span className="brand-icon"><Feather size={20} /></span><span>Writing <strong>Tutor</strong></span></div><div className="header-right"><span className="mode-pill">{MODE_LABELS[displayed.mode]}</span><span className="student-pill">{displayed.student_state.student.grade} 年级</span></div></header>
    <div className="workspace-wrap"><aside className="stage-sidebar"><div className="sidebar-label">写作旅程</div><p className="sidebar-progress">{review ? `二稿复查：${STAGE_LABELS[review.stage]}（最远已到${STAGE_LABELS[currentProgress]}）` : `当前进度：${STAGE_LABELS[currentProgress]}`}</p><nav aria-label="写作阶段">{STAGES.map((stage, index) => <button type="button" className={`stage-item ${index === stageIndex ? 'active' : ''} ${visited.includes(stage) && stage !== displayed.stage ? 'done' : ''}`} key={stage} aria-current={stage === displayed.stage ? 'step' : undefined} disabled={busy || !visited.includes(stage)} onClick={() => void goToStage(stage)}><span className="stage-dot">{visited.includes(stage) && stage !== displayed.stage ? '✓' : String(index + 1).padStart(2, '0')}</span><span>{STAGE_LABELS[stage]}</span>{stage === (review?.stage ?? currentProgress) && <small className="stage-current">{review ? '本轮复查' : '当前进度'}</small>}</button>)}</nav><div className="sidebar-footer">点击已到达的阶段，查看保存的记录。</div></aside>
      <main className={isRewrite ? "workspace-main rewrite-page" : "workspace-main"}><button className="back-button" type="button" onClick={() => void goBack()} disabled={busy}><ArrowLeft size={16} /> 回到上一页</button><div className="workspace-heading"><div><span className="eyebrow">STAGE {String(stageIndex + 1).padStart(2, '0')} / 08</span><h1>{STAGE_LABELS[displayed.stage]}</h1><p>{history ? showingProgressSnapshot ? '这是你最远到达的阶段，上次保存的内容已恢复。' : '正在查看这个阶段上次保存的记录。' : displayed.completed ? '本次写作已完成，请查看两稿比较与学习反馈。' : isRewrite ? rewriteInstructions : displayed.mode === 'independent' ? '独立完成这一阶段，按自己的节奏思考与修改。' : '查看本阶段任务，完成后提交进入下一步。'}</p></div><span className="progress-label">{!isRewrite && displayed.draft_version ? `第 ${displayed.draft_version} 版 · ` : ''}{Math.round(((STAGES.indexOf(currentProgress) + (session.completed ? 1 : 0)) / STAGES.length) * 100)}% 完成</span></div>
        {history && <div className="feedback-strip history-notice">
          <p>{history.stage_passed ? '这是该阶段上次完成时保存的记录。' : '这是该阶段最近一次保存的记录，尚未完成。'}
            {review ? `本轮二稿正在进行${STAGE_LABELS[review.stage]}。` : `当前进度是${STAGE_LABELS[currentProgress]}，之前的编辑内容已保留。`}</p>
          <div>
            {review && <button className="primary-button" onClick={() => void goToStage(review.stage)} disabled={busy}>返回本轮二稿复查</button>}
            {(!review || displayed.stage !== 'final_evaluation') && <button className={review ? "back-button history-return" : "primary-button"} onClick={() => void editHistory()} disabled={busy}>{showingProgressSnapshot ? '继续当前阶段' : '在此阶段继续修改'}</button>}
            {!review && !showingProgressSnapshot && <button className="back-button history-return" onClick={() => void goToStage(currentProgress)} disabled={busy}>返回当前阶段</button>}
          </div>
        </div>}
        {!history && !review && session.stage !== currentProgress && <div className="feedback-strip history-notice"><p>你正在修改{STAGE_LABELS[session.stage]}，当前进度仍是{STAGE_LABELS[currentProgress]}。</p><button className="back-button history-return" onClick={() => void goToStage(currentProgress)} disabled={busy}>返回当前阶段</button></div>}
        {!history && review && <section className="task-reminder" aria-label="二稿诊断"><span>二稿诊断</span><p>{review.feedback}</p></section>}
        {!history && restoredNotice && <p className="feedback-strip" role="status">{restoredNotice}</p>}
        {['grammar_revision', 'structure_revision', 'content_expansion', 'language_refinement', 'second_draft', 'final_evaluation'].includes(displayed.stage) && <section className="task-reminder" aria-label="原作文题目"><span>原作文题目</span><p>{displayed.task.prompt}</p></section>}
        <div className={isRewrite ? "workspace-grid rewrite-grid" : "workspace-grid"}><div className="main-column"><WorkspaceSection keys={layout.main} props={componentProps} /><WorkspaceSection keys={layout.bottom} props={componentProps} /></div>{layout.side.length > 0 && <div className="side-column"><WorkspaceSection keys={layout.side} props={componentProps} /></div>}</div>
        {!history && !review && !isRewrite && session.last_result?.micro_test && <form className="feedback-strip" onSubmit={event => { event.preventDefault(); void submitExercise() }}>
          <label className="field"><span>独立小练习</span><p>{session.last_result.micro_test.prompt}</p><input aria-label="练习答案" value={exerciseAnswer} onChange={event => setExerciseAnswer(event.target.value)} disabled={busy} required maxLength={4000} /></label>
          <button className="primary-button" type="submit" disabled={busy || !exerciseAnswer.trim()}>提交练习</button>
        </form>}
        {!history && !review && !isRewrite && exerciseFeedback && <p className="feedback-strip" role="status">{exerciseFeedback}</p>}
        {error && <p className="error-banner workspace-error" role="alert">{error}</p>}
        {analysisStatus && <p className="feedback-strip" role="status">{analysisStatus === 'queued' ? '作文已保存，正在等待分析。' : '正在诊断这版作文…'}</p>}
        {!isRewrite && displayed.diagnosis_summary && <div className="feedback-strip" aria-label="作文分析状态">
          <strong>第 {displayed.diagnosis_summary.draft_version} 版</strong>{' · '}
          {displayed.mode !== 'independent' && displayed.diagnosis_summary.status !== 'complete' && (displayed.diagnosis_summary.branches.length > 0 && displayed.diagnosis_summary.branches.every(branch => branch.status === 'complete') ? '分析已完成，部分结果待核实 · ' : '部分分析未完成或尚待核实 · ')}
          {displayed.mode === 'independent' ? (displayed.diagnosis_summary.status === 'complete' ? '分析已完成' : '部分分析未完成，暂不作完整结论') : displayed.diagnosis_summary.branches.map(branch => `${ESSAY_DIMENSIONS[branch.kind]}：${branch.status === 'complete' ? '已检查' : branch.status === 'partial' ? '部分未完成' : '未完成'}`).join(' · ')}
        </div>}
        {reviews.length > 0 && (!isRewrite || displayed.redraft_review) && <section className="feedback-strip revision-results" aria-label="旧问题复核">
          <h2>第 {displayed.draft_version} 版 · 旧问题复核</h2>
          {(['resolved', 'persistent', 'removed', 'uncertain'] as const).map(status => {
            const items = reviews.filter(item => item.status === status)
            const label = { resolved: '已解决', persistent: '仍存在', removed: '相关内容已删除', uncertain: '待核实（不扣分）' }[status]
            return items.length > 0 && <details key={status}>
              <summary>{label} · {items.length} 条</summary>
              <ol>{items.map((item, index) => <li key={index}>
                {item.original && <p>原文 “{item.original}”</p>}
                {item.quote && <p>本版 “{item.quote}”</p>}
                <p>{item.reason}</p>
              </li>)}</ol>
            </details>
          })}
        </section>}
        {pending.length > 0 && (!isRewrite || displayed.redraft_review) && <section id="pending-results" className="feedback-strip pending-results" aria-label="待核实结果">
          <h2>第 {displayed.draft_version} 版 · 待核实结果（{pending.length} 条）</h2>
          <p>以下提示不扣分。请对照已保存的作文判断，已改对的地方无需重复修改。</p>
          {!history && !review && !session.completed && ['grammar_revision', 'structure_revision', 'content_expansion', 'language_refinement'].includes(session.stage) &&
            <button type="button" className="primary-button" disabled={busy || editorText !== session.current_draft} onClick={() => void retryAnalysis()}>重新分析本版并复核旧问题</button>}
          {!history && editorText !== session.current_draft && <p>请先提交当前修改，再复核已保存的版本。</p>}
          {Object.entries(ESSAY_DIMENSIONS).map(([dimension, label]) => {
            const items = pending.filter(item => item.dimension === dimension)
            return items.length > 0 && <details open key={dimension}>
              <summary>{label}（{items.length} 条）</summary>
              <ol>{items.map((item, index) => <li key={index}>
                <small>{item.from_previous ? '来自旧版' : '本版提示'} · {item.quotes.length ? '本版相关原文' : '本版未定位到原文'}</small>
                {item.quotes.map((quote, i) => <blockquote key={i} lang="en">{quote}</blockquote>)}
                <p>{item.explanation}</p>
              </li>)}</ol>
            </details>
          })}
        </section>}
        {!history && !review && session.stage === 'grammar_revision' && session.mode !== 'independent' && session.draft_version && (!session.last_result || session.diagnosis_summary?.branches.some(branch => branch.kind === 'grammar' && branch.status !== 'complete')) && <div className="feedback-strip"><p>{!session.last_result ? '当前版本没有这一阶段的分析引导。' : '语法分析未完成。'}重新分析会检查已保存的第 {session.draft_version} 版，不会提交编辑框里尚未保存的修改。</p><button className="primary-button" onClick={() => void retryAnalysis()} disabled={busy}><RotateCcw size={16} /> 重新分析语法</button></div>}
        {!history && review && session.draft_version && (review.stage === 'second_draft' || session.diagnosis_summary?.status !== 'complete') && <div className="feedback-strip"><p>{editorText === session.current_draft ? '可以重新诊断已保存的二稿。' : '当前有未提交的修改，请先提交这版作文。'}</p><button className="primary-button" onClick={() => void retryAnalysis()} disabled={busy || editorText !== session.current_draft}><RotateCcw size={16} /> 重新诊断这版二稿</button></div>}
        {isRewrite && displayed.second_draft_feedback !== review?.feedback && displayed.second_draft_feedback && !error && <p className="feedback-strip" role="status">{displayed.second_draft_feedback}</p>}
        {!isRewrite && displayed.last_result?.feedback !== review?.feedback && displayed.last_result?.feedback && <p className="feedback-strip" role="status">{displayed.last_result.feedback}</p>}
        {!history && !review && session.stage === 'content_expansion' && session.can_continue_content && <div className="feedback-strip"><p>你的内容补充已经保存。上述建议尚待核实，可以自行判断后继续。</p>{draft !== session.current_draft && <p>当前有未提交的修改，请先提交修改后再继续。</p>}<button className="primary-button" onClick={() => void continueContent()} disabled={busy || draft !== session.current_draft}>继续下一步 <ArrowRight size={16} /></button></div>}
        {!history && session.completed && <Practice key={session.id} session={session} onChoose={prompt => {
          setNextPrompt(prompt)
          setReturningStudent(session.student_id)
          localStorage.removeItem(STORAGE_KEY)
          setSaved(null); setSession(null); setDraft(''); setForm(EMPTY_FORM); setExerciseFeedback(null)
        }} />}
        {!history && <div className="action-bar"><span>{session.completed ? '本次写作已完成' : isRewrite ? '提交后先检查这篇重写稿，有问题时会进入对应的修改阶段。' : '你的文字由你决定，提交后会保存当前版本。'}</span><button className="primary-button" onClick={() => void send()} disabled={busy || session.completed || (isRewrite && !editorText.trim())}>{busy ? <><LoaderCircle className="spin" size={17} /> 提交中…</> : <>{stageAction[session.stage]} <ArrowRight size={17} /></>}</button></div>}
      </main></div>
  </div>
}
