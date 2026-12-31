import { useEffect, useRef, useState } from 'react'
import type { ComponentType } from 'react'
import { BookOpen, CheckCircle2, CircleHelp, GitBranch, Lightbulb, MessageCircle, PenLine, Sparkles, Target } from 'lucide-react'
import { ESSAY_DIMENSIONS } from './types'
import type { DiagnosticSuggestion, EssayDimension, FormState, LeafCaseReference, SessionView, StructureOverview } from './types'
import { mapGrammarHighlights } from './grammarHighlights'
import { GrammarMindMap } from './GrammarMindMap'
import { getStructureOverview } from './api'

export interface WorkspaceProps {
  session: SessionView
  draft: string
  setDraft: (value: string) => void
  form: FormState
  setForm: (value: FormState) => void
  busy: boolean
  readOnly?: boolean
  reassess?: () => void
}

function Field({ label, value, onChange, multiline = false, placeholder = '', readOnly = false }: {
  label: string; value: string; onChange: (value: string) => void; multiline?: boolean; placeholder?: string; readOnly?: boolean
}) {
  return <label className="field"><span>{label}</span>{multiline
    ? <textarea value={value} onChange={event => onChange(event.target.value)} placeholder={placeholder} rows={3} readOnly={readOnly} />
    : <input value={value} onChange={event => onChange(event.target.value)} placeholder={placeholder} readOnly={readOnly} />}</label>
}

function update(props: WorkspaceProps, key: keyof FormState, value: string | boolean) {
  props.setForm({ ...props.form, [key]: value })
}

export function EssayEditor({ session, draft, setDraft, busy, readOnly }: WorkspaceProps) {
  const isFinal = session.stage === 'final_evaluation'
  const isRewrite = session.stage === 'second_draft'
  const highlightLayer = useRef<HTMLDivElement>(null)
  const highlights = session.stage === 'grammar_revision' && session.mode !== 'independent'
    ? mapGrammarHighlights(session.current_draft ?? '', draft, session.grammar_highlights ?? []) : []
  let cursor = 0
  const highlightedText = highlights.flatMap((range, index) => {
    const before = draft.slice(cursor, range.start)
    cursor = range.end
    return [before, <mark key={`${range.start}-${index}`}>{draft.slice(range.start, range.end)}</mark>]
  })
  highlightedText.push(draft.slice(cursor) + '\n')
  return <section className="panel editor-panel" aria-label="作文编辑器">
    <div className="panel-heading"><span className="icon-box"><PenLine size={18} /></span><div><h2>{isRewrite ? '我的重写稿' : session.stage === 'prompt_analysis' ? '写下你的审题想法' : '我的作文'}</h2>{!isRewrite && <p>{session.mode === 'independent' ? session.task.prompt : '直接修改你的文字，保留自己的表达。'}</p>}</div></div>
    <div className="essay-edit-wrap">
      <div className="essay-highlight-layer" aria-hidden="true" ref={highlightLayer}><div className="essay-highlight-content">{highlightedText}</div></div>
      <textarea className="essay-input" aria-label="作文内容" aria-describedby="essay-highlight-status" value={draft} onChange={event => setDraft(event.target.value)} onScroll={event => { if (highlightLayer.current) { highlightLayer.current.scrollTop = event.currentTarget.scrollTop; highlightLayer.current.scrollLeft = event.currentTarget.scrollLeft } }} disabled={busy || isFinal} readOnly={readOnly} placeholder={session.stage === 'prompt_analysis' ? '写下你对题目、写作对象和需要覆盖的要点的理解…' : '从这里开始写作…'} />
    </div>
    <div className="editor-footer"><span>{draft.trim() ? draft.trim().split(/\s+/).length : 0} 词</span><span id="essay-highlight-status">{highlights.length ? `已标出 ${highlights.length} 处待检查语法` : !isRewrite && draft !== session.current_draft && session.grammar_highlights?.length ? '已修改的标记将在提交后更新' : '内容会随每次提交保存'}</span></div>
  </section>
}

export function PromptCard(props: WorkspaceProps) {
  const { session, form } = props
  const analysis = session.stage === 'prompt_analysis'
  return <section className="panel" aria-label="审题卡">
    <div className="panel-heading"><span className="icon-box teal"><CircleHelp size={18} /></span><div><h2>写作任务</h2><p>先弄清要求，再动笔。</p></div></div>
    <p className="task-prompt">{session.task.prompt}</p>
    <div className="task-meta"><span>{session.task.genre}</span><span>{session.task.grade} 年级</span></div>
    {session.task.required_points.length > 0 && <div className="required-points"><strong>需要覆盖</strong>{session.task.required_points.map(point => <span key={point}>✓ {point}</span>)}</div>}
    {analysis && <fieldset className="form-grid history-fieldset" disabled={props.readOnly}>
      <Field label="写给谁看" value={form.audience} onChange={value => update(props, 'audience', value)} />
      <Field label="写作目的" value={form.purpose} onChange={value => update(props, 'purpose', value)} />
      <Field label="文体" value={form.genre} onChange={value => update(props, 'genre', value)} />
      <Field label="必须写到的要点（逗号分隔）" value={form.requiredPoints} onChange={value => update(props, 'requiredPoints', value)} />
      <Field label="时态" value={form.tense} onChange={value => update(props, 'tense', value)} />
      <Field label="人称" value={form.person} onChange={value => update(props, 'person', value)} />
      <Field label="其他限制" value={form.constraints} onChange={value => update(props, 'constraints', value)} multiline />
    </fieldset>}
  </section>
}

function CaseReferences({ references }: { references: LeafCaseReference[] }) {
  if (!references.length) return null
  return <details className="case-references">
    <summary>查看这段引导参考的 LEAF 案例（{references.length}）</summary>
    {references.map(ref => <div className="case-reference" key={ref.case_id}>
      <dl>
        <dt>本轮引导</dt><dd>“{ref.teaching_quote.replace(/\*\*/g, '')}”</dd>
        <dt>案例中的指导方法</dt><dd>{ref.feedback_strategy}</dd>
      </dl>
      <p>{ref.review_status === 'research_preview' ? '研究预览案例 · 未经人工审核' : '已人工审核的案例'}</p>
      <p>案例编号 <code>{ref.case_id}</code> · 案例库版本 <code>{ref.corpus_version}</code></p>
      <p>来源记录 <code>{ref.source_row_id}</code></p>
      <p>{ref.source && /^https?:\/\//i.test(ref.source)
        ? <a href={ref.source} target="_blank" rel="noreferrer">{ref.attribution}</a>
        : ref.attribution} · <a href="https://creativecommons.org/licenses/by-nc/4.0/" target="_blank" rel="noreferrer">{ref.license}</a></p>
    </div>)}
  </details>
}

export function TeachingDialog({ session, form, ...props }: WorkspaceProps) {
  const result = session.last_result
  const message = result?.teaching_text || result?.feedback || ''
  const oldSafePrompt = 'Read the passage you are working on. Explain what you want the reader to understand, then choose one part to check yourself.'
  const stageGuidance: Record<SessionView['stage'], string> = {
    prompt_analysis: '请先阅读题目，想一想写作对象、目的和需要覆盖的要点。',
    first_draft: '请围绕题目写出自己的初稿，先把主要想法表达出来。',
    grammar_revision: '请查看作文中的标记和右侧讲解，结合上下文尝试修改。',
    structure_revision: '请对照右侧的结构讲解和当前段落，检查开头、主体与结尾是否清晰。',
    content_expansion: '请检查题目要点，并用自己的理由、例子或细节丰富内容。',
    language_refinement: '请检查句子之间的关系，尝试让表达和衔接更加清楚。',
    second_draft: '请结合前面的修改，独立完成第二稿。',
    final_evaluation: '请查看本次写作反馈，回顾自己做过的修改。',
  }
  const chinese = (message.match(/[\u3400-\u9fff]/g) ?? []).length >= 2
  const guidance = !message ? '提交后，这里会出现与你当前写作阶段相关的引导。'
    : chinese ? message : message === oldSafePrompt ? '请阅读正在修改的内容，想一想你希望读者理解什么，再选一处自己检查。'
      : `原有引导暂无中文版本。${stageGuidance[session.stage]}`
  return <section className="panel teaching-panel" aria-label="教学对话区">
    <div className="panel-heading"><span className="icon-box violet"><MessageCircle size={18} /></span><div><h2>{session.completed ? '学习反馈' : '学习引导'}</h2><p>{session.completed ? 'Draft 1 与 Draft 2 的比较结果' : '根据本轮诊断给出的提示'}</p></div></div>
    <div className="teaching-bubble">{guidance.replace(/\*\*/g, '')}</div>
    {result?.teaching_text === guidance && <CaseReferences references={(result.case_references ?? []).filter(ref => guidance.includes(ref.teaching_quote))} />}
    {result?.blocked && <p className="inline-warning">本轮教学未通过质量检查，请先根据反馈调整。</p>}
    {!session.completed && !props.readOnly && <Field label="给导师的问题或说明（选填）" value={form.message} onChange={value => props.setForm({ ...form, message: value })} placeholder="我想重点练习…" />}
  </section>
}

export function GrammarErrorCard({ session }: WorkspaceProps) {
  const incomplete = session.diagnosis_summary?.branches.some(branch => branch.kind === 'grammar' && branch.status !== 'complete')
  const labels: Record<string, string> = { subject_verb_agreement: '主谓一致', past_tense: '一般过去时', a_an_choice: '冠词', missing_article: '冠词', wrong_article: '冠词', incorrect_verb_form: '动词形式', word_order: '语序', spelling: '拼写', punctuation: '标点', preposition: '介词', pronoun_reference: '代词', other_grammar: '语法' }
  return <section className="panel" aria-label="语法错误卡">
    <div className="panel-heading"><span className="icon-box coral"><Target size={18} /></span><div><h2>语法定位</h2><p>先自己观察，再尝试修改。</p></div></div>
    {session.grammar_hints.length === 0 ? <p className="muted">{incomplete ? '语法分析未完成，请点击下方“重新分析语法”。' : '本轮没有需要展示的语法定位。'}</p> : <div className="stack">{session.grammar_hints.map((hint, index) => <div className="error-item" key={`${hint.start_offset}-${index}`}><div className="error-top"><span>{hint.is_advisory ? '表达建议' : `发现 ${index + 1}`}</span><span>{labels[hint.category] ?? '语法'}</span></div><strong>“{hint.original_expression}”</strong></div>)}</div>}
  </section>
}

export function GrammarKnowledgeGraph({ session }: WorkspaceProps) {
  const incomplete = session.diagnosis_summary?.branches.some(branch => branch.kind === 'grammar' && branch.status !== 'complete')
  return <section className="panel" aria-label="语法知识图谱">
    <div className="panel-heading"><span className="icon-box teal"><GitBranch size={18} /></span><div><h2>语法思维导图</h2><p>在语法体系中找到当前知识点</p></div></div>
    {session.knowledge_paths.length > 0 ? session.knowledge_paths.map(path => <GrammarMindMap key={path.target.node.id} path={path} nodes={session.grammar_map ?? []} />)
      : session.grammar_map?.length ? <><GrammarMindMap nodes={session.grammar_map} />{incomplete && <p className="muted">语法分析完成后，才能确定是否有需要标注的知识点。</p>}</>
      : <p className="muted">语法思维导图暂时无法加载，请稍后刷新重试。</p>}
  </section>
}

export function MicroLessonCard({ session, draft }: WorkspaceProps) {
  const target = session.knowledge_paths[0]?.target
  const incomplete = session.diagnosis_summary?.branches.some(branch => branch.kind === 'grammar' && branch.status !== 'complete')
  const lesson = session.grammar_lesson
  const current = lesson && mapGrammarHighlights(session.current_draft ?? '', draft, session.grammar_hints).length > 0
  return <section className="panel" aria-label="微课卡">
    <div className="panel-heading"><span className="icon-box amber"><BookOpen size={18} /></span><div><h2>知识小讲堂</h2><p>理解原因，结合上下文修改</p></div></div>
    {target && <strong className="lesson-title">{target.node.label}</strong>}
    {lesson && current ? <div className="lesson-detail">
      <div className="lesson-section"><span>原句</span><p lang="en">{lesson.original_expression}</p></div>
      <div className="lesson-section"><span>为什么</span><p>{lesson.explanation}</p></div>
      {lesson.options.length > 0 && <div className="lesson-section"><span>参考修改</span>{lesson.options.map(option => <div className="lesson-option" key={`${option.label}-${option.text}`}><small>{option.label}</small><p lang="en">{option.text}</p></div>)}<small className="lesson-note">修改建议供参考，请结合上下文判断。</small></div>}
    </div> : lesson ? <p className="muted">这处原句已经修改，提交后会按新版本更新讲解。</p> : target ? <p>{target.node.description}</p> : <p className="muted">{incomplete ? '语法分析完成后才能确定相关微课。' : '当前没有需要补充的语法微课。'}</p>}
  </section>
}

export function PracticeQuestion(props: WorkspaceProps) {
  const { session } = props
  const prompt = session.last_result?.transfer_prompt
  if (session.stage === 'language_refinement') {
    return <section className="panel" aria-label="语言表达">
      <div className="panel-heading"><span className="icon-box amber"><Lightbulb size={18} /></span><div><h2>语言表达</h2></div></div>
      <DraftSuggestions dimension="语言表达" suggestions={session.language_suggestions} session={session} draft={props.draft} />
      {!session.redraft_review && <><p className="practice-prompt">选一个句子，说明它和前后句的关系，再修改自己的表达。</p><Field label="句子关系说明" value={props.form.relationExplanation} onChange={value => update(props, 'relationExplanation', value)} multiline readOnly={props.readOnly} /></>}
    </section>
  }
  if (session.redraft_review) return null
  return <section className="panel" aria-label="练习题">
    <div className="panel-heading"><span className="icon-box amber"><Lightbulb size={18} /></span><div><h2>迁移练习</h2><p>把刚学到的方法用于新句子</p></div></div>
    {prompt ? <><p className="practice-prompt">{prompt}</p><Field label="我的回答" value={props.form.transferResponse} onChange={value => update(props, 'transferResponse', value)} multiline readOnly={props.readOnly} /></>
      : <p className="muted">完成本轮修改后会出现练习。</p>}
  </section>
}

export function ParagraphStructure({ draft, session, readOnly }: WorkspaceProps) {
  const [overview, setOverview] = useState<StructureOverview | null>(null)
  const [loading, setLoading] = useState(false)
  const [failed, setFailed] = useState(false)
  const [retry, setRetry] = useState(0)
  const isSaved = draft === session.current_draft && Boolean(session.draft_version)
  useEffect(() => {
    if (readOnly || !isSaved || !session.draft_version) return
    const controller = new AbortController()
    let active = true
    setLoading(true)
    setFailed(false)
    setOverview(null)
    getStructureOverview(session.id, session.student_id, session.draft_version, controller.signal)
      .then(value => { if (active) setOverview(value) })
      .catch(() => { if (active) setFailed(true) })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false; controller.abort() }
  }, [session.id, session.student_id, session.draft_version, session.current_draft, isSaved, retry, readOnly])
  const guides: Record<string, [string, string, string]> = {
    narrative: ['交代与事件有关的时间、人物或背景，引出要写的经历。', '按照事情的发展写清经过，可加入关键动作、对话和细节。', '交代结果和感受或收获，让结尾与这次经历相呼应。'],
    argumentative: ['引出讨论的话题，并让读者明白你的主要观点。', '用理由和具体例子支持观点，注意说明例子与观点的关系。', '回扣观点，总结最重要的理由或提出思考。'],
    expository: ['介绍要说明的主题，让读者知道文章要解释什么。', '分层说明主要信息，使用事实、步骤或例子帮助理解。', '总结主要信息，或说明这个主题的意义。'],
    letter: ['结合称呼和写信目的，自然引出要交流的内容。', '按照写信目的展开要点，提供对方需要的具体信息。', '用合适的话语收束，并根据需要写上结束语。'],
  }
  const guide = guides[session.task.genre] ?? ['引出主题，让读者知道文章要写什么。', '围绕主题展开主要内容，加入必要的细节。', '收束全文，回应开头的主题。']
  const sections = [
    { id: 'opening', title: '开头', advice: guide[0] },
    { id: 'body', title: '主体', advice: guide[1] },
    { id: 'conclusion', title: '结尾', advice: guide[2] },
  ]
  return <section className="panel" aria-label="段落结构图">
    <div className="panel-heading"><span className="icon-box teal"><GitBranch size={18} /></span><div><h2>段落结构</h2><p>对照讲解，看看当前作文的结构</p></div></div>
    <DraftSuggestions dimension="结构" suggestions={session.structure_suggestions} session={session} draft={draft} />
    <p className="structure-disclaimer">结构观察由 AI 根据已保存的作文生成，供你结合原文判断。</p>
    <div className="structure-sections">{sections.map((section, index) => {
      const observation = overview && overview.draft_version === session.draft_version ? overview.sections.find(item => item.section === section.id) : undefined
      return <div className="structure-section" key={section.title}>
      <div className="structure-section-heading"><span>{String(index + 1).padStart(2, '0')}</span><strong>{section.title}</strong></div>
      <div className="structure-guide"><span>可以怎样写</span><p>{section.advice}</p></div>
      <div className="structure-current"><span>当前段落诊断</span>
        {readOnly ? <p>历史版本的段落诊断未保存，当前展示该阶段的作文和结构讲解。</p>
          : !isSaved ? <p>作文有未提交的修改，提交后会分析新版本。</p>
          : loading ? <p>正在分析当前作文的结构…</p>
          : observation?.status === 'available' ? <><p>{observation.summary}</p><p>{observation.diagnosis}</p></>
          : observation?.status === 'not_separate' ? <p>目前没有单独分出这一部分，相关内容可能与其他段落写在一起。</p>
          : <p>当前版本暂时无法生成这一部分的结构诊断。</p>}
      </div>
    </div>})}</div>
    {!readOnly && isSaved && !loading && (failed || overview?.sections.some(item => item.status === 'unavailable')) && <button type="button" className="structure-retry" onClick={() => setRetry(value => value + 1)}>重新分析结构</button>}
  </section>
}

function DraftSuggestions({ dimension, suggestions, session, draft }: {
  dimension: string; suggestions?: DiagnosticSuggestion[]; session: SessionView; draft: string
}) {
  if (!suggestions?.length) return null
  return <div className="content-questions" aria-label={dimension + '检查建议'}>
    <strong>第 {session.draft_version} 版的{dimension}建议</strong>
    <p>这些是检查建议，请结合题目和自己的表达判断。</p>
    {suggestions.map((hint, index) => <div className="content-hint" key={`${hint.category}-${index}`}>
      <strong>{hint.category}{hint.pending ? ' · 待核实' : ''}</strong>
      {hint.quote && <p>相关原文：<span lang="en">“{hint.quote}”</span></p>}
      <p>{hint.advice}</p>
      {hint.pending && !hint.quote && <p>这条建议没有可核对的原文，仅供参考。</p>}
    </div>)}
    {draft !== session.current_draft && <p>当前编辑内容尚未提交，以上建议仍对应已保存版本。</p>}
  </div>
}

export function ContentExpansion(props: WorkspaceProps) {
  const { session } = props
  const text = `${session.task.prompt}\n${session.current_draft ?? ''}`.toLowerCase()
  const questions = /\bshar(?:e|es|ed|ing)\b|分享/.test(text)
    ? ['你是在什么时候、什么情况下有了这次分享的经历？', '分享过程中，哪个时刻让你印象最深？当时发生了什么？', '当时你和对方有什么反应或感受？为什么会有这样的感受？', '这次经历最后有什么结果？你从中收获或明白了什么？']
    : session.task.genre === 'argumentative'
      ? ['你对这个话题的主要看法是什么？', '你为什么这样认为？', '什么具体例子可以支持你的看法？', '这个例子与你的观点有什么联系？']
      : session.task.genre === 'expository'
        ? ['你希望读者了解这个主题的什么内容？', '有哪些重要特点、原因或步骤值得说明？', '什么具体事实或例子可以帮助读者理解？', '这些信息有什么意义或实际作用？']
        : session.task.genre === 'letter'
          ? ['你为什么给对方写信，希望对方了解什么？', '对方最需要知道哪些具体信息？', '你能用什么例子或细节说清楚？', '你希望对方读完后有什么感受或行动？']
          : ['这件事发生在什么时候、什么情况下？', '经过中哪个时刻让你印象最深？当时发生了什么？', '当时你和其他人有什么反应或感受？', '事情最后有什么结果？你从中收获或明白了什么？']
  const fields: { key: keyof FormState; label: string }[] = [
    { key: 'viewpoint', label: '观点' }, { key: 'reason', label: '原因' },
    { key: 'example', label: '例子' }, { key: 'detail', label: '细节' },
    { key: 'resultOrFeeling', label: '结果或感受' },
  ]
  return <section className="panel" aria-label="内容展开卡">
    <div className="panel-heading"><span className="icon-box violet"><Sparkles size={18} /></span><div><h2>展开一个想法</h2><p>让段落更具体、更有说服力</p></div></div>
    {!!session.point_checks?.length && <div className="content-questions" aria-label="题目要点自查">
      <strong>第 {session.draft_version} 版的题目要点</strong>
      <p>AI 根据题目整理，供你对照原文自查。若题目允许任选，请按原题判断。</p>
      {session.point_checks.map((point, i) => <div className="content-hint" key={i}>
        <strong>{{ covered: '已回应', partial: '可再展开', missing: '可能遗漏', uncertain: '待确认' }[point.status]} · {point.requirement}</strong>
        <p>题目原文 “{point.prompt_quote}”</p>
        {point.quotes.map((q, j) => <p key={j} lang="en">“{q}”</p>)}
        <p>{point.reason}</p>
      </div>)}
      {props.draft !== session.current_draft && <p>以上判断对应已保存版本。提交修改后再看新结果。</p>}
    </div>}
    <DraftSuggestions dimension="内容" suggestions={session.content_suggestions} session={session} draft={props.draft} />
    <div className="content-questions" aria-label="内容思考问题">
      <strong>先想一想</strong>
      <p>结合题目，选择适合自己的问题思考。</p>
      <ol>{questions.map(question => <li key={question}>{question}</li>)}</ol>
      <p>{session.redraft_review ? '把你想到的细节直接补进这篇重写稿。' : '把想法写在下方，再补充到左侧作文中。'}</p>
    </div>
    {!session.redraft_review && <div className="stack">{fields.map(({ key, label }, index) => <div className="expansion-row" key={key}><span className="step-number">{index + 1}</span><Field label={label} value={String(props.form[key])} onChange={value => update(props, key, value)} multiline readOnly={props.readOnly} /></div>)}</div>}
  </section>
}

export function RevisionChecklist({ session }: WorkspaceProps) {
  const items = ['我覆盖了题目要求的所有要点', '每段都有清楚的作用', '我检查了语法与用词', '我加入了自己的例子和细节']
  return <section className="panel" aria-label="Revision Checklist">
    <div className="panel-heading"><span className="icon-box teal"><CheckCircle2 size={18} /></span><div><h2>修改清单</h2><p>用自己的判断完成最后一轮</p></div></div>
    <ul className="checklist">{items.map(item => <li key={item}><span>□</span>{item}</li>)}</ul>
    {session.last_result?.final_comparison && <div className="comparison"><strong>修改结果</strong><p>仍需关注的问题：{session.last_result.final_comparison.remaining_count}</p></div>}
  </section>
}

export function EssayStatusPanel({ session, draft, busy, reassess }: WorkspaceProps) {
  const assessment = session.essay_status?.draft_version === session.draft_version ? session.essay_status : null
  const dimensions = Object.keys(ESSAY_DIMENSIONS) as EssayDimension[]
  return <section className="panel" aria-label="作文状态面板">
    <div className="panel-heading"><span className="icon-box violet"><Target size={18} /></span><div><h2>作文状态</h2><p>{session.draft_version ? `第 ${session.draft_version} 版 · 已保存作文` : '提交初稿后查看分析'}</p></div></div>
    <div className="stack">{dimensions.map(dimension => {
      const item = assessment?.dimensions.find(result => result.dimension === dimension)
      const score = item?.status === 'available' ? item.score : null
      let summary = '等待完整分析'
      if (!session.draft_version) summary = '提交初稿后分析'
      else if (item?.status === 'unavailable' || (assessment && !item)) summary = '本版暂无诊断'
      else if (item?.status === 'failed') summary = '分析未完成'
      else if (item?.status === 'partial') summary = '仅完成部分分析'
      else if (score != null) summary = `${score} 分（估计）`
      else if (item?.status === 'available') summary = '评分依据不足'
      return <div className="mastery-row" key={dimension}>
        <div><span>{ESSAY_DIMENSIONS[dimension]}</span><strong>{summary}</strong></div>
        {item && score != null && <>
          <div className="meter"><span style={{ width: `${score}%` }} /></div>
          {item.summary && <p className="score-summary">{item.summary}</p>}
          {!!item.criteria?.length && <details className="score-breakdown">
            <summary>查看{ESSAY_DIMENSIONS[dimension]}评分依据</summary>
            {item.criteria.map(c => <div key={c.code}>
              <strong>{c.label} · {c.level}/5</strong>（权重 {c.weight}%）
              <p>{c.reason}</p>
              <blockquote lang="en">“{c.quote}”</blockquote>
            </div>)}
          </details>}
        </>}
      </div>
    })}</div>
    {session.mode !== 'independent' && session.diagnosis_summary?.draft_version === session.draft_version && !!session.diagnosis_summary?.pending?.length && (session.stage !== 'second_draft' || session.redraft_review) && <a className="pending-link" href="#pending-results">查看待核实结果（{session.diagnosis_summary.pending.length} 条）</a>}
    {session.draft_version && draft !== (session.current_draft ?? '') && <p className="essay-score-detail">作文有未提交的修改，分数仍对应已保存版本，提交后更新。</p>}
    {assessment?.dimensions.some(item => item.score == null) && <>
      <p className="score-summary">旧版报告或评分依据不完整时，暂不显示相应分数。</p>
      {reassess && <button type="button" className="primary-button" disabled={busy || draft !== session.current_draft} onClick={reassess}>重新评估本版作文</button>}
    </>}
    <small className="state-footnote">各项按 0–5 级评价，按权重折算为百分制。待核实提示不直接扣分。AI 参考分不是教师评分。</small>
  </section>
}

export const COMPONENT_REGISTRY = {
  essayEditor: EssayEditor,
  promptCard: PromptCard,
  teachingDialog: TeachingDialog,
  grammarErrorCard: GrammarErrorCard,
  grammarGraph: GrammarKnowledgeGraph,
  microLessonCard: MicroLessonCard,
  practiceQuestion: PracticeQuestion,
  paragraphStructure: ParagraphStructure,
  contentExpansion: ContentExpansion,
  revisionChecklist: RevisionChecklist,
  learningStatePanel: EssayStatusPanel,
} satisfies Record<string, ComponentType<WorkspaceProps>>
