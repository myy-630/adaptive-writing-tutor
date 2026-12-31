import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import { sessionFor } from './testFixtures'

const saved = { sessionId: 'session-1', studentId: 'student-1' }

function okJson(value: unknown) {
  return { ok: true, json: async () => value } as Response
}

beforeEach(() => {
  localStorage.clear()
  sessionStorage.clear()
  vi.unstubAllGlobals()
})
afterEach(() => vi.unstubAllGlobals())

describe('adaptive workspace', () => {
  it('opens visited stage snapshots and returns to the current unsaved work', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const current = sessionFor('content_expansion')
    current.current_draft = 'Saved content version.'
    current.draft_version = 5
    current.visited_stages = ['prompt_analysis', 'first_draft', 'grammar_revision', 'structure_revision', 'content_expansion']
    const grammar = { ...sessionFor('grammar_revision'), current_draft: 'Grammar stage version.', draft_version: 3 }
    const structure = { ...sessionFor('structure_revision'), current_draft: 'Structure stage version.', draft_version: 4 }
    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url.includes('/stages/grammar_revision')) return Promise.resolve(okJson({ view: grammar, event_id: 'grammar-event', submission: null, stage_passed: true }))
      if (url.includes('/stages/structure_revision')) return Promise.resolve(okJson({ view: structure, event_id: 'structure-event', submission: null, stage_passed: true }))
      return Promise.resolve(okJson(current))
    })
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    const editor = await screen.findByLabelText('作文内容')
    fireEvent.change(editor, { target: { value: 'Unsaved content changes.' } })
    const nav = screen.getByRole('navigation', { name: '写作阶段' })
    expect(within(nav).getByRole('button', { name: /语言优化/ })).toBeDisabled()
    fireEvent.click(within(nav).getByRole('button', { name: /语法修改/ }))
    expect(await screen.findByDisplayValue('Grammar stage version.')).toHaveAttribute('readonly')
    expect(screen.getByText(/上次完成时保存的记录/)).toBeInTheDocument()
    fireEvent.click(within(nav).getByRole('button', { name: /结构修改/ }))
    expect(await screen.findByDisplayValue('Structure stage version.')).toHaveAttribute('readonly')
    expect(screen.getAllByText(/历史版本的段落诊断未保存/)).toHaveLength(3)
    fireEvent.click(within(nav).getByRole('button', { name: /内容补充/ }))
    expect(await screen.findByDisplayValue('Unsaved content changes.')).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledTimes(3)
  })

  it('allows a visited stage after the current stage to be reopened for editing', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const current = sessionFor('grammar_revision')
    current.draft_version = 4
    current.visited_stages = ['prompt_analysis', 'first_draft', 'grammar_revision', 'structure_revision', 'content_expansion']
    const past = sessionFor('content_expansion')
    past.draft_version = 5
    past.current_draft = 'Saved content submission.'
    const history = { view: past, event_id: 'content-event', stage_passed: false, submission: { kind: 'response', content_plan: { viewpoint: 'sharing', reason: 'friendship', example: 'a book', detail: 'we talked', result_or_feeling: 'happy' } } }
    past.visited_stages = current.visited_stages
    const fetchMock = vi.fn().mockResolvedValueOnce(okJson(current)).mockResolvedValueOnce(okJson(history))
      .mockResolvedValueOnce(okJson(history)).mockResolvedValueOnce(okJson({ stage: 'content_expansion', draft_version: 5 })).mockResolvedValueOnce(okJson(past))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    expect(await screen.findByDisplayValue('Saved content submission.')).toHaveAttribute('readonly')
    expect(screen.getByText('当前进度：内容补充')).toBeInTheDocument()
    const nav = screen.getByRole('navigation', { name: '写作阶段' })
    fireEvent.click(within(nav).getByRole('button', { name: /语法修改/ }))
    expect(await screen.findByRole('heading', { name: '语法修改', level: 1 })).toBeInTheDocument()
    expect(screen.getByText('当前进度：内容补充')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '返回当前阶段' }))
    expect(await screen.findByDisplayValue('Saved content submission.')).not.toHaveAttribute('readonly')
    expect(screen.getByDisplayValue('sharing')).toHaveValue('sharing')
    expect(JSON.parse(fetchMock.mock.calls[3][1].body as string)).toMatchObject({ target_stage: 'content_expansion', snapshot_event_id: 'content-event', draft_version: 4 })
  })

  it('restores the current stage answers after a refresh', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const current = sessionFor('content_expansion')
    current.stage_submission = { kind: 'response', content_plan: { viewpoint: 'sharing', reason: 'friendship', example: 'a book', detail: 'we talked', result_or_feeling: 'happy' } }
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(current)))
    render(<App />)
    expect(await screen.findByDisplayValue('sharing')).toHaveValue('sharing')
    expect(screen.getByDisplayValue('happy')).toHaveValue('happy')
  })

  it.each(['second_draft', 'final_evaluation'] as const)('restores the live correction instead of the previous %s snapshot when review metadata is missing', async milestone => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const active = sessionFor('grammar_revision')
    active.current_draft = 'My submitted rewrite with a grammar issue.'
    active.visited_stages = ['grammar_revision', 'second_draft', milestone]
    const fetchMock = vi.fn().mockResolvedValue(okJson(active))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    expect(await screen.findByRole('heading', { name: '语法修改', level: 1 })).toBeInTheDocument()
    expect(screen.getByDisplayValue(active.current_draft)).not.toHaveAttribute('readonly')
    expect(screen.getByRole('button', { name: '提交语法修改' })).toBeEnabled()
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('follows the completed job and restores its live revision page when the browser refreshes during analysis', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const pending = sessionFor('second_draft')
    pending.visited_stages = ['grammar_revision', 'second_draft', 'final_evaluation']
    pending.analysis_job = { job_id: 'pending-rewrite', status: 'running', draft_version: 7 }
    const checked = sessionFor('grammar_revision')
    checked.current_draft = 'The latest rewrite from the job.'
    checked.visited_stages = pending.visited_stages
    checked.redraft_review = { stage: 'grammar_revision', feedback: '请修改二稿中的语法问题。' }
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(okJson(pending))
      .mockResolvedValueOnce(okJson({ status: 'complete', result: { stage: checked.stage } }))
      .mockResolvedValueOnce(okJson(checked))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    expect(await screen.findByLabelText('二稿诊断')).toHaveTextContent(checked.redraft_review.feedback)
    expect(screen.getByDisplayValue(checked.current_draft)).not.toHaveAttribute('readonly')
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
      '/sessions/session-1?student_id=student-1',
      '/analysis-jobs/pending-rewrite?student_id=student-1',
      '/sessions/session-1?student_id=student-1',
    ])
  })

  it('restores unsaved work when reopening its stage even if the saved snapshot is older', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const content = sessionFor('content_expansion')
    content.draft_version = 5
    content.current_draft = 'Saved current content.'
    content.visited_stages = ['grammar_revision', 'structure_revision', 'content_expansion']
    const grammar = { ...sessionFor('grammar_revision'), draft_version: 3, current_draft: 'Old grammar draft.', visited_stages: content.visited_stages }
    const oldContent = { ...content, draft_version: 4, current_draft: 'Old content snapshot.' }
    const fetchMock = vi.fn().mockImplementation((url: string, options?: RequestInit) => {
      if (url.includes('/stages/grammar_revision')) return Promise.resolve(okJson({ view: grammar, event_id: 'g', submission: null, stage_passed: true }))
      if (url.includes('/stages/content_expansion')) return Promise.resolve(okJson({ view: oldContent, event_id: 'c', submission: null, stage_passed: true }))
      if (url.endsWith('/activate-stage')) {
        const body = JSON.parse(options?.body as string)
        return Promise.resolve(okJson({ stage: body.target_stage, draft_version: body.target_stage === 'grammar_revision' ? 3 : 4 }))
      }
      const gets = fetchMock.mock.calls.filter(call => String(call[0]).includes('?student_id=') && !String(call[0]).includes('/stages/')).length
      return Promise.resolve(okJson(gets === 1 ? content : gets === 2 ? grammar : oldContent))
    })
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    fireEvent.change(await screen.findByLabelText('作文内容'), { target: { value: 'My unsaved content.' } })
    const nav = screen.getByRole('navigation', { name: '写作阶段' })
    fireEvent.click(within(nav).getByRole('button', { name: /语法修改/ }))
    await screen.findByDisplayValue('Old grammar draft.')
    fireEvent.click(screen.getByRole('button', { name: '在此阶段继续修改' }))
    await waitFor(() => expect(screen.getByLabelText('作文内容')).not.toHaveAttribute('readonly'))
    expect(screen.getByText('当前进度：内容补充')).toBeInTheDocument()
    fireEvent.click(within(nav).getByRole('button', { name: /内容补充/ }))
    expect(await screen.findByDisplayValue('My unsaved content.')).toBeInTheDocument()
    expect(screen.getByText(/已恢复这个阶段之前未提交的编辑/)).toBeInTheDocument()
  })
  it('shows saved content suggestions and continues without forcing another edit', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const current = sessionFor('content_expansion')
    current.draft_version = 5
    current.can_continue_content = true
    current.point_checks = [{ prompt_quote: 'Explain why.', requirement: '说明原因', status: 'missing', quotes: [], reason: '全文尚未找到原因。' }]
    current.content_suggestions = [{ category: '与主题的联系', advice: '检查这部分与主题的联系。', pending: true, quote: null }]
    const next = sessionFor('language_refinement')
    next.draft_version = 5
    const result = { request_id: 'request', session_id: current.id, stage: 'language_refinement', mode: 'guided', stage_passed: true, completed: false, feedback: '已保存。', retries: 0 }
    const fetchMock = vi.fn().mockResolvedValueOnce(okJson(current)).mockResolvedValueOnce(okJson(result)).mockResolvedValueOnce(okJson(next))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    expect(await screen.findByText('检查这部分与主题的联系。')).toBeInTheDocument()
    expect(screen.getByText('可能遗漏 · 说明原因')).toBeInTheDocument()
    expect(screen.getByText('题目原文 “Explain why.”')).toBeInTheDocument()
    expect(screen.getByText('这条建议没有可核对的原文，仅供参考。')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /继续下一步/ }))
    expect(await screen.findByRole('heading', { name: '语言优化', level: 1 })).toBeInTheDocument()
    expect(JSON.parse(fetchMock.mock.calls[1][1].body as string)).toMatchObject({ draft_version: 5, student_id: saved.studentId })
  })

  it('does not continue with unsaved edits', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const current = sessionFor('content_expansion')
    current.draft_version = 5
    current.can_continue_content = true
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(current)))
    render(<App />)
    fireEvent.change(await screen.findByLabelText('作文内容'), { target: { value: 'Unsaved edits' } })
    expect(screen.getByRole('button', { name: /继续下一步/ })).toBeDisabled()
    expect(screen.getByText(/当前有未提交的修改/)).toBeInTheDocument()
  })
  it('returns to the previous stage without losing unsaved writing and submits it there', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const current = sessionFor('structure_revision', 'independent')
    current.draft_version = 2
    const previous = { ...sessionFor('grammar_revision', 'independent'), draft_version: 2 }
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(okJson(current))
      .mockResolvedValueOnce(okJson({ stage: 'grammar_revision', previous_submission: null }))
      .mockResolvedValueOnce(okJson(previous))
      .mockResolvedValueOnce(okJson({ job_id: 'job-1', status: 'queued' }))
      .mockResolvedValueOnce(okJson({ job_id: 'job-1', status: 'complete', result: {} }))
      .mockResolvedValueOnce(okJson(previous))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    fireEvent.change(await screen.findByLabelText('作文内容'), { target: { value: 'My unsaved revision.' } })
    fireEvent.click(screen.getByRole('button', { name: '回到上一页' }))
    expect(await screen.findByRole('heading', { name: '语法修改', level: 1 })).toBeInTheDocument()
    expect(screen.getByDisplayValue('My unsaved revision.')).toBeInTheDocument()
    expect(JSON.parse(fetchMock.mock.calls[1][1].body as string)).toMatchObject({ expected_stage: 'structure_revision', draft_version: 2 })
    await waitFor(() => expect(screen.getByRole('button', { name: /提交语法修改/ })).toBeEnabled())
    fireEvent.click(screen.getByRole('button', { name: /提交语法修改/ }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(6))
    expect(JSON.parse(fetchMock.mock.calls[3][1].body as string).submission).toMatchObject({ text: 'My unsaved revision.', based_on_version: 2 })
  })

  it('allows returning from the first stage to the welcome screen and resuming', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(sessionFor('prompt_analysis'))))
    render(<App />)
    await screen.findByRole('heading', { name: '审题', level: 1 })
    fireEvent.change(screen.getByLabelText('写给谁看'), { target: { value: '我的同学' } })
    fireEvent.click(screen.getByRole('button', { name: '回到上一页' }))
    expect(screen.getByRole('button', { name: '返回当前写作' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '返回当前写作' }))
    expect(screen.getByDisplayValue('我的同学')).toBeInTheDocument()
  })
  it('shows a useful empty state', () => {
    render(<App />)
    expect(screen.getByText(/让每一篇作文/)).toBeInTheDocument()
    expect(screen.getByLabelText('作文题目')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /开始写作/ })).toBeDisabled()
  })

  it('restores a session on refresh and selects components from backend state', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const fetchMock = vi.fn().mockResolvedValue(okJson(sessionFor('grammar_revision')))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    expect(screen.getByText('正在恢复你的写作工作区…')).toBeInTheDocument()
    expect(await screen.findByRole('heading', { name: '语法修改', level: 1 })).toBeInTheDocument()
    expect(screen.getByLabelText('语法知识图谱')).toBeInTheDocument()
    expect(screen.getByRole('region', { name: '语法思维导图' })).toHaveTextContent('主谓一致')
    expect(screen.getByDisplayValue('I has a memorable day.')).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledWith('/sessions/session-1?student_id=student-1', expect.any(Object))
  })

  it('explains an incomplete grammar check and retries the saved version', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const partial = sessionFor('grammar_revision')
    partial.draft_version = 1
    partial.grammar_hints = []
    partial.knowledge_paths = []
    partial.diagnosis_summary = { draft_version: 1, status: 'partial', branches: [{ kind: 'grammar', status: 'partial' }] }
    const complete = sessionFor('grammar_revision')
    complete.draft_version = 1
    const fetchMock = vi.fn().mockResolvedValueOnce(okJson(partial))
      .mockResolvedValueOnce(okJson({ job_id: 'job-1', status: 'queued' }))
      .mockResolvedValueOnce(okJson({ job_id: 'job-1', status: 'complete', result: { report_status: 'complete' } }))
      .mockResolvedValueOnce(okJson(complete))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    expect(await screen.findByText(/语法分析未完成，请点击/)).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('作文内容'), { target: { value: 'Unsaved changes' } })
    fireEvent.click(screen.getByRole('button', { name: /重新分析语法/ }))
    expect(await screen.findByText('“has”')).toBeInTheDocument()
    expect(screen.getByDisplayValue('Unsaved changes')).toBeInTheDocument()
    const sent = JSON.parse(fetchMock.mock.calls[1][1].body as string)
    expect(sent.submission).toMatchObject({ kind: 'retry_analysis', based_on_version: 1 })
    expect(sent.submission.text).toBeUndefined()
  })

  it('distinguishes completed checks with unverified findings from unfinished analysis', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const session = sessionFor('grammar_revision')
    session.diagnosis_summary = { draft_version: 2, status: 'partial', branches: [
      { kind: 'grammar', status: 'complete' }, { kind: 'content', status: 'complete' },
      { kind: 'structure', status: 'complete' },
    ] }
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(session)))
    render(<App />)
    expect(await screen.findByLabelText('作文分析状态')).toHaveTextContent('分析已完成，部分结果待核实')
    expect(screen.queryByRole('button', { name: /重新分析语法/ })).not.toBeInTheDocument()
  })

  it('shows pending explanations and distinguishes old feedback from current quotes', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const session = sessionFor('grammar_revision')
    session.draft_version = 2
    session.diagnosis_summary = { draft_version: 2, status: 'partial', branches: [], reviews: [
      { original: 'percents', quote: 'percent', status: 'resolved', reason: '本版已改正' },
      { original: 'old sentence', quote: '', status: 'removed', reason: '原句已删除' },
    ], pending: [
      { dimension: 'grammar', explanation: '检查百分比', from_previous: true, quotes: [] },
      { dimension: 'language', explanation: '检查搭配', from_previous: false, quotes: ['sample phrase'] },
    ] }
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(session)))
    render(<App />)
    const pending = await screen.findByLabelText('待核实结果')
    expect(pending).toHaveTextContent('来自旧版 · 本版未定位到原文')
    expect(pending).toHaveTextContent('检查百分比')
    expect(pending).toHaveTextContent('sample phrase')
    expect(pending).toHaveTextContent('检查搭配')
    expect(pending).toHaveTextContent('不扣分')
    expect(screen.getByRole('button', { name: '重新分析本版并复核旧问题' })).toBeInTheDocument()
    const reviews = screen.getByLabelText('旧问题复核')
    expect(reviews).toHaveTextContent('已解决 · 1 条')
    expect(reviews).toHaveTextContent('相关内容已删除 · 1 条')
    expect(reviews).toHaveTextContent('本版 “percent”')
  })

  it('renders independent mode with the writing area only', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(sessionFor('grammar_revision', 'independent'))))
    render(<App />)
    expect(await screen.findByRole('heading', { name: '语法修改', level: 1 })).toBeInTheDocument()
    expect(screen.getByLabelText('作文编辑器')).toBeInTheDocument()
    expect(screen.queryByLabelText('语法错误卡')).not.toBeInTheDocument()
    expect(screen.queryByLabelText('语法知识图谱')).not.toBeInTheDocument()
    expect(screen.queryByLabelText('教学对话区')).not.toBeInTheDocument()
  })

  it.each(['grammar_revision', 'structure_revision', 'content_expansion', 'language_refinement', 'second_draft', 'final_evaluation'] as const)(
    'keeps the original writing prompt visible in %s', async stage => {
      localStorage.setItem('awt.activeSession', JSON.stringify(saved))
      const session = sessionFor(stage)
      session.task.prompt = 'Write about a memorable day.\nExplain why it mattered.'
      vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(session)))
      render(<App />)
      expect(await screen.findByLabelText('原作文题目')).toHaveTextContent('Write about a memorable day.')
      expect(screen.getByLabelText('原作文题目')).toHaveTextContent('Explain why it mattered.')
    },
  )

  it('keeps the task prompt visible during independent rewriting', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(sessionFor('second_draft', 'independent'))))
    render(<App />)
    expect(await screen.findByLabelText('原作文题目')).toHaveTextContent('Write about a memorable day.')
  })

  it('shows an existing English fallback as Chinese guidance', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const session = sessionFor('structure_revision')
    session.last_result = {
      request_id: 'req', session_id: session.id, stage: 'structure_revision', mode: 'guided',
      stage_passed: false, completed: false, feedback: '', evaluation_verdict: 'pass',
      teaching_text: 'Read the passage you are working on. Explain what you want the reader to understand, then choose one part to check yourself.',
      transfer_prompt: null, final_comparison: null, action: null, target_knowledge_node_id: null,
      retries: 0, blocked: false,
    }
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(session)))
    render(<App />)
    expect(await screen.findByText('请阅读正在修改的内容，想一想你希望读者理解什么，再选一处自己检查。')).toBeInTheDocument()
  })

  it('shows which part of the teaching used a case and its source', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const session = sessionFor('grammar_revision')
    const quote = '先圈出主语，再检查谓语的形式。'
    session.last_result = {
      request_id: 'req', session_id: session.id, stage: session.stage, mode: 'guided',
      stage_passed: false, completed: false, feedback: '', evaluation_verdict: 'pass',
      teaching_text: `请读一遍你的句子。${quote}`, teaching_status: 'complete',
      transfer_prompt: null, final_comparison: null, action: null, target_knowledge_node_id: null,
      retries: 0, blocked: false,
      case_references: [{
        case_id: 'verified-mapping', source_row_id: 'leaf:test:5', corpus_version: 'test-v1',
        teaching_quote: quote, feedback_strategy: '确定谁发出动作，再检查谓语。',
        review_status: 'research_preview', attribution: 'LEAF / EssayForum',
        source: 'https://example.org/source', license: 'CC BY-NC 4.0',
      }],
    }
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(session)))
    render(<App />)
    fireEvent.click(await screen.findByText('查看这段引导参考的 LEAF 案例（1）'))
    expect(screen.getByText(`“${quote}”`)).toBeVisible()
    expect(screen.getByText('确定谁发出动作，再检查谓语。')).toBeVisible()
    expect(screen.getByText('研究预览案例 · 未经人工审核')).toBeVisible()
    expect(screen.getByText('verified-mapping')).toBeVisible()
    expect(screen.getByText('leaf:test:5')).toBeVisible()
    expect(screen.getByText('test-v1')).toBeVisible()
    expect(screen.getByRole('link', { name: 'LEAF / EssayForum' })).toHaveAttribute('href', 'https://example.org/source')
  })

  it('shows a loading state until the API responds', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    let finish!: (value: Response) => void
    vi.stubGlobal('fetch', vi.fn().mockReturnValue(new Promise<Response>(resolve => { finish = resolve })))
    render(<App />)
    expect(screen.getByRole('status')).toHaveTextContent('正在恢复')
    finish(okJson(sessionFor('structure_revision')))
    expect(await screen.findByLabelText('段落结构图')).toBeInTheDocument()
  })

  it('shows an API failure and retries the same saved session', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const fetchMock = vi.fn().mockRejectedValueOnce(new Error('offline')).mockResolvedValue(okJson(sessionFor('content_expansion')))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    expect(await screen.findByRole('alert')).toHaveTextContent('无法连接教学服务')
    fireEvent.click(screen.getByRole('button', { name: /重试连接/ }))
    expect(await screen.findByLabelText('内容展开卡')).toBeInTheDocument()
    expect(localStorage.getItem('awt.activeSession')).toBe(JSON.stringify(saved))
  })

  it('keeps a draft when submission fails', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const fetchMock = vi.fn().mockResolvedValueOnce(okJson(sessionFor('first_draft'))).mockRejectedValueOnce(new Error('offline'))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    const editor = await screen.findByLabelText('作文内容')
    fireEvent.change(editor, { target: { value: 'My work in progress' } })
    fireEvent.click(screen.getByRole('button', { name: /提交初稿/ }))
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('无法连接教学服务'))
    expect(screen.getByDisplayValue('My work in progress')).toBeInTheDocument()
  })

  it('does not render an AI draft during the second draft stage', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const session = sessionFor('second_draft')
    session.last_result = {
      request_id: 'request-1', session_id: session.id, stage: 'second_draft', mode: 'guided',
      stage_passed: true, completed: false, feedback: 'Revise your draft independently.',
      teaching_text: 'FULL AI REWRITTEN DRAFT', evaluation_verdict: 'pass', transfer_prompt: null,
      final_comparison: null, action: null, target_knowledge_node_id: null, retries: 0, blocked: false,
    }
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(session)))
    render(<App />)
    expect(await screen.findByRole('heading', { name: '二次重写', level: 1 })).toBeInTheDocument()
    expect(screen.queryByText('FULL AI REWRITTEN DRAFT')).not.toBeInTheDocument()
    expect(screen.queryByLabelText('Revision Checklist')).not.toBeInTheDocument()
    expect(screen.getByRole('textbox')).toHaveValue('')
    expect(screen.getByRole('button', { name: '提交重写稿' })).toBeDisabled()
    expect(screen.queryByText(session.last_result.feedback)).not.toBeInTheDocument()
  })

  it('starts a fresh rewrite after language refinement and keeps the rewritten text across refresh', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const language = sessionFor('language_refinement')
    const second = { ...sessionFor('second_draft'), draft_version: 4, current_draft: 'My polished first draft.' }
    const final = { ...sessionFor('final_evaluation'), current_draft: 'A new account of the same day.' }
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(okJson(language))
      .mockResolvedValueOnce(okJson({ job_id: 'language-job' }))
      .mockResolvedValueOnce(okJson({ status: 'complete', result: { stage_passed: true } }))
      .mockResolvedValueOnce(okJson(second))
      .mockResolvedValueOnce(okJson(second))
      .mockResolvedValueOnce(okJson({ job_id: 'rewrite-job' }))
      .mockResolvedValueOnce(okJson({ status: 'complete', result: { stage_passed: true } }))
      .mockResolvedValueOnce(okJson(final))
    vi.stubGlobal('fetch', fetchMock)
    const firstView = render(<App />)
    fireEvent.click(await screen.findByRole('button', { name: '提交语言优化' }))
    await screen.findByRole('heading', { name: '我的重写稿' })
    expect(screen.getAllByRole('textbox')).toHaveLength(1)
    expect(screen.getByRole('textbox')).toHaveValue('')
    fireEvent.change(screen.getByRole('textbox'), { target: { value: final.current_draft } })
    firstView.unmount()
    render(<App />)
    expect(await screen.findByRole('textbox')).toHaveValue(final.current_draft)
    fireEvent.click(screen.getByRole('button', { name: '提交重写稿' }))
    await screen.findByRole('heading', { name: '最终评估', level: 1 })
    expect(JSON.parse(fetchMock.mock.calls[5][1].body).submission).toMatchObject({ text: final.current_draft, based_on_version: 4 })
    expect(screen.getByLabelText('作文内容')).toHaveValue(final.current_draft)
  })

  it('restores this stage’s own submitted text and validation feedback in independent mode', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const session = sessionFor('second_draft', 'independent')
    session.stage_submission = { kind: 'response', text: 'My short rewrite.' }
    session.second_draft_feedback = '请把重写稿写到至少 20 词后再提交。'
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(session)))
    render(<App />)
    expect(await screen.findByRole('textbox')).toHaveValue('My short rewrite.')
    expect(screen.getByText(session.second_draft_feedback)).toBeInTheDocument()
  })

  it('opens grammar feedback for the submitted rewrite, keeps it active on refresh and checks the edited draft', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const start = sessionFor('second_draft')
    const grammar = sessionFor('grammar_revision')
    grammar.current_draft = 'She walk to school.'
    grammar.draft_version = 5
    grammar.redraft_review = { stage: 'grammar_revision', feedback: '重写稿中还有主谓一致问题，请修改后再提交。' }
    grammar.visited_stages = ['grammar_revision', 'second_draft', 'final_evaluation']
    grammar.grammar_hints = [{ original_expression: 'walk', category: '主谓一致', knowledge_node_id: null, start_offset: 4, end_offset: 8 }]
    grammar.grammar_highlights = grammar.grammar_hints
    grammar.diagnosis_summary = { draft_version: 5, status: 'complete', branches: [] }
    const final = { ...sessionFor('final_evaluation'), current_draft: 'She walks to school.', draft_version: 6 }
    const previousFinal = { ...sessionFor('final_evaluation'), current_draft: 'My old draft.', draft_version: 3 }
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(okJson(start))
      .mockResolvedValueOnce(okJson({ job_id: 'rewrite-check' }))
      .mockResolvedValueOnce(okJson({ status: 'complete', result: { stage: 'grammar_revision' } }))
      .mockResolvedValueOnce(okJson(grammar))
      .mockResolvedValueOnce(okJson(grammar))
      .mockResolvedValueOnce(okJson({ view: previousFinal, submission: null, stage_passed: true, event_id: 'old-evaluation' }))
      .mockResolvedValueOnce(okJson({ job_id: 'grammar-check' }))
      .mockResolvedValueOnce(okJson({ status: 'complete', result: { stage: 'final_evaluation' } }))
      .mockResolvedValueOnce(okJson(final))
    vi.stubGlobal('fetch', fetchMock)
    const initial = render(<App />)
    fireEvent.change(await screen.findByRole('textbox', { name: '作文内容' }), { target: { value: grammar.current_draft } })
    fireEvent.click(screen.getByRole('button', { name: '提交重写稿' }))
    expect(await screen.findByLabelText('二稿诊断')).toHaveTextContent(grammar.redraft_review.feedback)
    expect(screen.getByLabelText('作文内容')).toHaveValue(grammar.current_draft)
    expect(screen.getByRole('heading', { name: '语法修改', level: 1 })).toBeInTheDocument()
    initial.unmount()
    render(<App />)
    expect(await screen.findByLabelText('二稿诊断')).toHaveTextContent('主谓一致')
    expect(screen.getByRole('button', { name: '提交语法修改' })).toBeEnabled()
    fireEvent.change(screen.getByLabelText('作文内容'), { target: { value: final.current_draft } })
    fireEvent.click(screen.getByRole('button', { name: /最终评估/ }))
    expect(await screen.findByDisplayValue(previousFinal.current_draft)).toBeDisabled()
    expect(screen.queryByRole('button', { name: '完成评估' })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '返回本轮二稿复查' }))
    expect(screen.getByLabelText('作文内容')).toHaveValue(final.current_draft)
    fireEvent.click(screen.getByRole('button', { name: '提交语法修改' }))
    expect(await screen.findByRole('heading', { name: '最终评估', level: 1 })).toBeInTheDocument()
    expect(JSON.parse(fetchMock.mock.calls[6][1].body).submission).toMatchObject({ text: final.current_draft, based_on_version: 5 })
  })

  it('shows the wording and advice that routed this rewrite to language refinement', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const session = sessionFor('language_refinement')
    session.current_draft = 'It was a nice thing.'
    session.draft_version = 5
    session.redraft_review = { stage: 'language_refinement', feedback: '请检查这篇重写稿的用词。' }
    session.language_suggestions = [{ category: '用词不具体', quote: 'a nice thing', advice: '回想具体发生了什么，选择准确的词。', pending: false }]
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(session)))
    render(<App />)
    const suggestions = await screen.findByLabelText('语言表达检查建议')
    expect(suggestions).toHaveTextContent('a nice thing')
    expect(suggestions).toHaveTextContent(session.language_suggestions[0].advice)
    expect(screen.queryByLabelText('句子关系说明')).not.toBeInTheDocument()
  })

  it('can retry an incomplete review in independent mode without changing or replacing the saved rewrite', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const review = sessionFor('second_draft', 'independent')
    review.draft_version = 4
    review.stage_submission = { kind: 'response', text: review.current_draft! }
    review.redraft_review = { stage: 'second_draft', feedback: '本版二稿的语法分析尚未完成。' }
    review.diagnosis_summary = { status: 'partial', draft_version: 4, branches: [] }
    const final = { ...sessionFor('final_evaluation', 'independent'), current_draft: review.current_draft, draft_version: 4 }
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(okJson(review))
      .mockResolvedValueOnce(okJson({ job_id: 'retry' }))
      .mockResolvedValueOnce(okJson({ status: 'complete', result: { stage: 'final_evaluation' } }))
      .mockResolvedValueOnce(okJson(final))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    expect(await screen.findByLabelText('二稿诊断')).toHaveTextContent(review.redraft_review.feedback)
    const editor = screen.getByLabelText('作文内容')
    fireEvent.change(editor, { target: { value: 'Still editing' } })
    expect(screen.getByRole('button', { name: '重新诊断这版二稿' })).toBeDisabled()
    fireEvent.change(editor, { target: { value: review.current_draft } })
    fireEvent.click(screen.getByRole('button', { name: '重新诊断这版二稿' }))
    expect(await screen.findByRole('heading', { name: '最终评估', level: 1 })).toBeInTheDocument()
    expect(screen.getByLabelText('作文内容')).toHaveValue(review.current_draft)
    expect(JSON.parse(fetchMock.mock.calls[1][1].body).submission).toMatchObject({ kind: 'retry_analysis', based_on_version: 4 })
  })

  it.each(['older revision', 'legacy unversioned text'])('retries the latest corrected text when the rewrite cache contains %s', async cache => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const storageKey = `awt.rewrite.${saved.studentId}.${saved.sessionId}`
    const oldText = 'The text originally submitted at the rewrite stage.'
    const corrected = 'This is the latest version saved after fixing grammar.'
    const older = { ...sessionFor('second_draft'), draft_version: 6, current_draft_id: 'old-id' }
    const hold = { ...older, draft_version: 8, current_draft_id: 'corrected-id', current_draft: corrected,
      stage_submission: { kind: 'response', text: oldText },
      redraft_review: { stage: 'second_draft', feedback: '这版二稿的检查没有完成，请重试。' },
      diagnosis_summary: cache === 'older revision' ? { draft_version: 6, status: 'complete', branches: [] } : null }
    const target = { ...sessionFor('grammar_revision'), draft_version: 8, current_draft: corrected,
      redraft_review: { stage: 'grammar_revision', feedback: '需要检查语法。' } }
    const fetchMock = vi.fn().mockResolvedValueOnce(okJson(older)).mockResolvedValueOnce(okJson(hold))
      .mockResolvedValueOnce(okJson({ job_id: 'latest-check' }))
      .mockResolvedValueOnce(okJson({ status: 'complete', result: { stage: 'grammar_revision' } }))
      .mockResolvedValueOnce(okJson(target))
    vi.stubGlobal('fetch', fetchMock)
    const previous = render(<App />)
    fireEvent.change(await screen.findByLabelText('作文内容'), { target: { value: 'Unsaved edits to a much older draft.' } })
    previous.unmount()
    if (cache === 'legacy unversioned text') sessionStorage.setItem(storageKey, 'Legacy unsaved edits.')
    render(<App />)
    expect(await screen.findByLabelText('作文内容')).toHaveValue(corrected)
    const retry = screen.getByRole('button', { name: '重新诊断这版二稿' })
    expect(retry).toBeEnabled()
    fireEvent.click(retry)
    await screen.findByRole('heading', { name: '语法修改', level: 1 })
    expect(JSON.parse(fetchMock.mock.calls[2][1].body).submission).toEqual({ kind: 'retry_analysis', based_on_version: 8, request_id: expect.any(String) })
    expect(screen.getByLabelText('作文内容')).toHaveValue(corrected)
  })

  it('keeps unfinished rewriting separate when returning to language refinement and back', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const language = { ...sessionFor('language_refinement'), current_draft: 'My polished first draft.', draft_version: 4 }
    const second = { ...language, stage: 'second_draft' as const, stage_submission: null }
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(okJson(second))
      .mockResolvedValueOnce(okJson({ stage: 'language_refinement', previous_submission: { kind: 'response', text: language.current_draft } }))
      .mockResolvedValueOnce(okJson({ ...language, visited_stages: ['language_refinement', 'second_draft'] }))
      .mockResolvedValueOnce(okJson({ event_id: 'enter-rewrite', view: second, submission: null, stage_passed: false }))
      .mockResolvedValueOnce(okJson({ stage: 'second_draft', draft_version: 4 }))
      .mockResolvedValueOnce(okJson(second))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    fireEvent.change(await screen.findByRole('textbox'), { target: { value: 'A fresh beginning.' } })
    fireEvent.click(screen.getByRole('button', { name: '回到上一页' }))
    expect(await screen.findByDisplayValue(language.current_draft)).toBeInTheDocument()
    fireEvent.click(await screen.findByRole('button', { name: '返回当前阶段' }))
    expect(await screen.findByDisplayValue('A fresh beginning.')).not.toHaveAttribute('readonly')
  })

  it('offers the required sentence relation input in language refinement', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(okJson(sessionFor('language_refinement'))))
    render(<App />)
    expect(await screen.findByLabelText('句子关系说明')).toBeInTheDocument()
  })

  it('prefills a selected practice prompt after final evaluation', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const prompt = 'Write to a friend about a recent school trip.'
    const fetchMock = vi.fn().mockResolvedValueOnce(okJson({ ...sessionFor('final_evaluation'), completed: true }))
      .mockResolvedValueOnce(okJson([{ prompt, source: 'School', attribution: 'Teacher', license: 'Demo' }]))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    fireEvent.click(await screen.findByRole('button', { name: '练习这道题' }))
    expect(fetchMock.mock.calls[1][0]).toBe('/sessions/session-1/practice-prompts?student_id=student-1')
    expect(screen.getByDisplayValue(prompt)).toBeInTheDocument()
  })

  it('shows a completed session as feedback without an unusable reply field', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const session = sessionFor('final_evaluation')
    session.completed = true
    vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce(okJson(session)).mockResolvedValue(okJson([])))
    render(<App />)
    expect(await screen.findByRole('heading', { name: '最终评估', level: 1 })).toBeInTheDocument()
    expect(screen.getByText('本次写作已完成，请查看两稿比较与学习反馈。')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: '学习反馈' })).toBeInTheDocument()
    expect(screen.queryByLabelText('给导师的问题或说明（选填）')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /完成评估/ })).toBeDisabled()
  })

  it.each(['二次重写', '回到上一页'])('reopens the evaluated rewrite for editing via %s and evaluates the new submission', async entry => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const previousText = 'At lunch, I shared a book with a classmate.'
    const revisedText = 'At lunch, I shared a book with a new classmate and we talked about our favourite chapter.'
    const final = { ...sessionFor('final_evaluation'), current_draft: previousText, draft_version: 6, completed: true }
    const rewrite = { ...sessionFor('second_draft'), current_draft: previousText, draft_version: 6,
      stage_submission: { kind: 'response', text: previousText },
      visited_stages: ['second_draft', 'final_evaluation'] }
    const reevaluate = { ...final, current_draft: revisedText, draft_version: 7, completed: false }
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(okJson(final))
      .mockResolvedValueOnce(okJson({ view: rewrite, submission: rewrite.stage_submission, event_id: 'saved-rewrite', stage_passed: true }))
      .mockResolvedValueOnce(okJson({ stage: 'second_draft', draft_version: 6 }))
      .mockResolvedValueOnce(okJson(rewrite))
      .mockResolvedValueOnce(okJson(rewrite)) // Refresh while editing the reopened stage.
      .mockResolvedValueOnce(okJson({ job_id: 'new-analysis' }))
      .mockResolvedValueOnce(okJson({ status: 'complete', result: { stage_passed: true } }))
      .mockResolvedValueOnce(okJson(reevaluate))
      .mockResolvedValueOnce(okJson({ completed: true }))
      .mockResolvedValueOnce(okJson({ ...reevaluate, completed: true }))
    vi.stubGlobal('fetch', (url: string, options: RequestInit) => url.includes('/practice-prompts?') ? Promise.resolve(okJson([])) : fetchMock(url, options))
    const page = render(<App />)
    await screen.findByRole('heading', { name: '最终评估', level: 1 })
    fireEvent.click(screen.getByRole('button', { name: new RegExp(entry) }))
    await waitFor(() => expect(screen.getByRole('button', { name: '提交重写稿' })).toBeEnabled())
    const editor = screen.getByRole('textbox', { name: '作文内容' })
    expect(editor).toHaveValue(previousText)
    expect(editor).not.toHaveAttribute('readonly')
    expect(screen.getByText('当前进度：最终评估')).toBeInTheDocument()
    fireEvent.change(editor, { target: { value: revisedText } })
    page.unmount()
    render(<App />)
    expect(await screen.findByRole('textbox', { name: '作文内容' })).toHaveValue(revisedText)
    fireEvent.click(screen.getByRole('button', { name: '提交重写稿' }))
    await waitFor(() => expect(screen.getByRole('button', { name: '完成评估' })).toBeEnabled())
    expect(JSON.parse(fetchMock.mock.calls[5][1].body).submission).toMatchObject({ text: revisedText, based_on_version: 6 })
    fireEvent.click(screen.getByRole('button', { name: '完成评估' }))
    await waitFor(() => expect(screen.getByRole('button', { name: '继续下一篇作文' })).toBeInTheDocument())
    expect(screen.getByLabelText('作文内容')).toHaveValue(revisedText)
  })

  it('reuses the same request ID when retrying an unchanged failed turn', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(okJson(sessionFor('first_draft')))
      .mockRejectedValueOnce(new Error('response lost'))
      .mockResolvedValueOnce(okJson({ job_id: 'job-1', status: 'queued' }))
      .mockResolvedValueOnce(okJson({ job_id: 'job-1', status: 'complete', result: { report_status: 'complete' } }))
      .mockResolvedValueOnce(okJson(sessionFor('first_draft')))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    await screen.findByLabelText('作文内容')
    fireEvent.click(screen.getByRole('button', { name: /提交初稿/ }))
    await screen.findByRole('alert')
    fireEvent.click(screen.getByRole('button', { name: /提交初稿/ }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(5))
    const first = JSON.parse(fetchMock.mock.calls[1][1].body as string)
    const retry = JSON.parse(fetchMock.mock.calls[2][1].body as string)
    expect(first.submission.request_id).toBe(retry.submission.request_id)
  })

  it('ignores a corrupt saved session and shows the empty state', () => {
    localStorage.setItem('awt.activeSession', '{invalid')
    render(<App />)
    expect(screen.getByLabelText('作文题目')).toBeInTheDocument()
  })

  it('shows validation errors from the API without losing the workspace', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(okJson(sessionFor('first_draft')))
      .mockResolvedValueOnce({ ok: false, status: 422, json: async () => ({ detail: [] }) } as Response)
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    await screen.findByLabelText('作文内容')
    fireEvent.click(screen.getByRole('button', { name: /提交初稿/ }))
    expect(await screen.findByRole('alert')).toHaveTextContent('输入未通过检查')
    expect(screen.getByLabelText('作文编辑器')).toBeInTheDocument()
  })
  it('grades a prerequisite check through its server opportunity and refreshes the session', async () => {
    localStorage.setItem('awt.activeSession', JSON.stringify(saved))
    localStorage.setItem('awt.studentTokens', JSON.stringify({ 'student-1': 'private-test-token' }))
    const before = sessionFor('grammar_revision')
    before.last_result = {
      request_id: 'request-1', session_id: before.id, stage: before.stage, mode: before.mode,
      stage_passed: false, completed: false, feedback: '', teaching_text: 'Choose the verb.',
      evaluation_verdict: 'pass', transfer_prompt: null, final_comparison: null,
      action: null, target_knowledge_node_id: 'subject_verb_agreement', retries: 0, blocked: false,
      micro_test: { opportunity_id: 'opportunity-1', skill_id: 'identify_subject_predicate', prompt: 'Identify the subject and verb.' },
    }
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(okJson(before))
      .mockResolvedValueOnce(okJson({ outcome: 'success', explanation: 'The subject determines the verb.' }))
      .mockResolvedValueOnce(okJson({}))
      .mockResolvedValueOnce(okJson(sessionFor('grammar_revision')))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    fireEvent.change(await screen.findByLabelText('练习答案'), { target: { value: 'she | reads' } })
    fireEvent.click(screen.getByRole('button', { name: '提交练习' }))
    await waitFor(() => expect(screen.queryByLabelText('练习答案')).not.toBeInTheDocument())
    expect(screen.getByText(/这次独立作答正确/)).toBeInTheDocument()
    const [url, options] = fetchMock.mock.calls[1]
    expect(url).toBe('/exercise-opportunities/opportunity-1/answer')
    expect(JSON.parse(options.body)).toEqual({ student_id: saved.studentId, answer: 'she | reads' })
    expect(options.headers.Authorization).toBe('Bearer private-test-token')
  })

})
