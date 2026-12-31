import { fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { COMPONENT_REGISTRY } from './components'
import { layoutFor } from './layout'
import { EMPTY_FORM, STAGES } from './types'
import { sessionFor } from './testFixtures'

afterEach(() => vi.unstubAllGlobals())

describe('deterministic workspace layout', () => {
  it('uses a distinct component combination for each stage', () => {
    const signatures = STAGES.map(stage => JSON.stringify(layoutFor(stage, 'guided')))
    expect(new Set(signatures).size).toBe(STAGES.length)
  })

  it('shows KG in grammar, structure in structure, and expansion in content', () => {
    expect(layoutFor('grammar_revision', 'guided').side).toEqual(expect.arrayContaining(['grammarErrorCard', 'grammarGraph', 'microLessonCard', 'practiceQuestion']))
    expect(layoutFor('structure_revision', 'guided').side).toContain('paragraphStructure')
    expect(layoutFor('content_expansion', 'guided').side).toContain('contentExpansion')
  })

  it('shows open sharing questions for a sharing topic', () => {
    const session = sessionFor('content_expansion')
    session.task.prompt = 'Write about a sharing experience.'
    session.draft_version = 3
    const Content = COMPONENT_REGISTRY.contentExpansion
    render(<Content session={session} draft={session.current_draft!} setDraft={vi.fn()} form={EMPTY_FORM} setForm={vi.fn()} busy={false} />)
    expect(screen.getByText(/什么时候、什么情况下有了这次分享/)).toBeInTheDocument()
    expect(screen.getByText(/哪个时刻让你印象最深/)).toBeInTheDocument()
    expect(screen.getByText(/你从中收获或明白了什么/)).toBeInTheDocument()
    expect(screen.getByLabelText('结果或感受')).toBeInTheDocument()
  })

  it('uses questions suited to an argumentative task instead of assuming a story', () => {
    const session = sessionFor('content_expansion')
    session.task.genre = 'argumentative'
    session.task.prompt = 'Should schools start later?'
    const Content = COMPONENT_REGISTRY.contentExpansion
    render(<Content session={session} draft={session.current_draft!} setDraft={vi.fn()} form={EMPTY_FORM} setForm={vi.fn()} busy={false} />)
    expect(screen.getByText('你对这个话题的主要看法是什么？')).toBeInTheDocument()
    expect(screen.getByText('什么具体例子可以支持你的看法？')).toBeInTheDocument()
  })

  it('shows saved rubric scores with explanations and source evidence', () => {
    const session = sessionFor('content_expansion')
    session.draft_version = 4
    session.essay_status = { draft_version: 4, dimensions: [
      { dimension: 'content', status: 'available', score: 85, verified_count: 0, pending_count: 2,
        summary: '观点明确，例子还可展开。', criteria: [
          { code: 'support', label: '例子与细节', weight: 15, level: 3, reason: '补充调查范围。', quote: 'an online survey' },
        ] },
      { dimension: 'structure', status: 'available', score: 90, verified_count: 0, pending_count: 1 },
      { dimension: 'grammar', status: 'available', score: 65, verified_count: 3, pending_count: 0 },
      { dimension: 'language', status: 'available', score: 95, verified_count: 1, pending_count: 0 },
    ] }
    const State = COMPONENT_REGISTRY.learningStatePanel
    const props = { session, draft: session.current_draft!, setDraft: vi.fn(), form: EMPTY_FORM, setForm: vi.fn(), busy: false }
    const { rerender } = render(<State {...props} />)
    expect(screen.getByRole('region', { name: '作文状态面板' })).toHaveTextContent('第 4 版')
    expect(screen.getByText('85 分（估计）')).toBeInTheDocument()
    expect(screen.getByText('90 分（估计）')).toBeInTheDocument()
    expect(screen.getByText('语法').parentElement).toHaveTextContent('65 分（估计）')
    expect(screen.getByText('语言表达').parentElement).toHaveTextContent('95 分（估计）')
    expect(screen.getByText('观点明确，例子还可展开。')).toBeInTheDocument()
    expect(screen.getByText('查看内容评分依据')).toBeInTheDocument()
    expect(screen.getByText('例子与细节 · 3/5')).toBeInTheDocument()
    expect(screen.getByText('“an online survey”')).toBeInTheDocument()
    expect(screen.queryByText(/本轮.*条提示/)).not.toBeInTheDocument()
    expect(screen.getByText(/不是教师评分/)).toBeInTheDocument()
    rerender(<State {...props} draft="unsaved changes" />)
    expect(screen.getByText(/分数仍对应已保存版本/)).toBeInTheDocument()
  })

  it('does not show old or incomplete results as current scores', () => {
    const session = sessionFor('content_expansion')
    session.draft_version = 4
    session.essay_status = { draft_version: 3, dimensions: [{ dimension: 'content', status: 'available', score: 100, verified_count: 0, pending_count: 0 }] }
    const State = COMPONENT_REGISTRY.learningStatePanel
    const { rerender } = render(<State session={session} draft={session.current_draft!} setDraft={vi.fn()} form={EMPTY_FORM} setForm={vi.fn()} busy={false} />)
    expect(screen.queryByText('100 分（估计）')).not.toBeInTheDocument()
    expect(screen.getAllByText('等待完整分析')).toHaveLength(4)
    session.essay_status = { draft_version: 4, dimensions: [{ dimension: 'content', status: 'failed', score: null, verified_count: 0, pending_count: 0 }] }
    rerender(<State session={session} draft={session.current_draft!} setDraft={vi.fn()} form={EMPTY_FORM} setForm={vi.fn()} busy={false} />)
    expect(screen.getByText('分析未完成')).toBeInTheDocument()
    expect(screen.getByText('语言表达').parentElement).toHaveTextContent('本版暂无诊断')
  })

  it.each(STAGES)('independent mode only shows the editor in %s', stage => {
    expect(layoutFor(stage, 'independent')).toEqual({ main: ['essayEditor'], side: [], bottom: [] })
  })

  it('hides teaching and full AI draft during rewrite', () => {
    const layout = layoutFor('second_draft', 'guided')
    expect(layout.bottom).toEqual([])
    expect([...layout.main, ...layout.side]).not.toContain('teachingDialog')
    expect(layout).toEqual({ main: ['essayEditor'], side: [], bottom: [] })
  })

  it('registers every referenced component and renders backend KG state', () => {
    for (const stage of STAGES) {
      const layout = layoutFor(stage, 'guided')
      for (const key of [...layout.main, ...layout.side, ...layout.bottom]) expect(COMPONENT_REGISTRY[key]).toBeTypeOf('function')
    }
    const Graph = COMPONENT_REGISTRY.grammarGraph
    render(<Graph session={sessionFor('grammar_revision')} draft="" setDraft={vi.fn()} form={EMPTY_FORM} setForm={vi.fn()} busy={false} />)
    expect(within(screen.getByRole('region', { name: '语法思维导图' })).getByText('主谓一致')).toBeInTheDocument()
    expect(screen.getByText('待验证 · 2 条独立证据')).toBeInTheDocument()
  })

  it('does not expose corrected expressions in the grammar card', () => {
    const Card = COMPONENT_REGISTRY.grammarErrorCard
    render(<Card session={sessionFor('grammar_revision')} draft="" setDraft={vi.fn()} form={EMPTY_FORM} setForm={vi.fn()} busy={false} />)
    expect(screen.getByText('“has”')).toBeInTheDocument()
    expect(screen.queryByText('have')).not.toBeInTheDocument()
    expect(screen.queryByText(/位置/)).not.toBeInTheDocument()
  })

  it('marks the target through the real hierarchy and lets students explore other branches', () => {
    const session = sessionFor('grammar_revision')
    session.grammar_map.push({ id: 'simple', label: '简单句', parent_id: 'sentence' })
    const Graph = COMPONENT_REGISTRY.grammarGraph
    render(<Graph session={session} draft="" setDraft={vi.fn()} form={EMPTY_FORM} setForm={vi.fn()} busy={false} />)
    const diagram = screen.getByRole('region', { name: '语法思维导图' })
    expect(within(diagram).getByText('主谓一致').closest('.mindmap-node')).toHaveClass('is-target')
    expect(within(diagram).getByRole('button', { name: '词法' })).toHaveClass('is-path')
    expect(within(diagram).getByRole('button', { name: '动词' })).toHaveClass('is-path')
    expect(within(diagram).queryByText('简单句')).not.toBeInTheDocument()
    fireEvent.click(within(diagram).getByRole('button', { name: '句子结构' }))
    expect(within(diagram).getByText('简单句')).toBeInTheDocument()
  })

  it('keeps the grammar mind map browsable when the current draft has no target', () => {
    const session = sessionFor('grammar_revision')
    session.knowledge_paths = []
    session.grammar_hints = []
    const Graph = COMPONENT_REGISTRY.grammarGraph
    render(<Graph session={session} draft={session.current_draft!} setDraft={vi.fn()} form={EMPTY_FORM} setForm={vi.fn()} busy={false} />)
    expect(screen.getByText('当前版本暂未确定')).toBeInTheDocument()
    const diagram = screen.getByRole('region', { name: '语法思维导图' })
    expect(within(diagram).getByRole('button', { name: '语法' })).toHaveAttribute('aria-expanded', 'true')
    fireEvent.click(within(diagram).getByRole('button', { name: '词法' }))
    expect(within(diagram).getByRole('button', { name: '动词' })).toBeInTheDocument()
    expect(diagram.querySelector('.is-target')).not.toBeInTheDocument()
  })

  it('explains the current sentence with alternatives and hides stale advice after editing', () => {
    const session = sessionFor('grammar_revision')
    session.grammar_lesson = {
      original_expression: 'has', explanation: '检查主语和谓语的一致。',
      options: [{ label: '参考修改', text: 'have' }],
    }
    const Lesson = COMPONENT_REGISTRY.microLessonCard
    const props = { session, draft: session.current_draft!, setDraft: vi.fn(), form: EMPTY_FORM, setForm: vi.fn(), busy: false }
    const { rerender } = render(<Lesson {...props} />)
    expect(screen.getByText('检查主语和谓语的一致。')).toBeInTheDocument()
    expect(screen.getByText('have')).toBeInTheDocument()
    rerender(<Lesson {...props} draft="I have a memorable day." />)
    expect(screen.queryByText('have')).not.toBeInTheDocument()
    expect(screen.getByText(/原句已经修改/)).toBeInTheDocument()
  })

  it('shows a diagnosis for each saved section instead of repeating the essay', async () => {
    const session = sessionFor('structure_revision')
    session.draft_version = 1
    session.current_draft = 'First paragraph.\n\nMiddle paragraph.\n\nFinal paragraph.'
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({
      draft_version: 1, sections: [
        { section: 'opening', status: 'available', summary: '开头介绍了事件背景。', diagnosis: '可以检查背景是否足够清楚。' },
        { section: 'body', status: 'available', summary: '主体讲述了事情经过。', diagnosis: '可以检查细节是否连贯。' },
        { section: 'conclusion', status: 'available', summary: '结尾描述了感受。', diagnosis: '可以检查结尾是否呼应开头。' },
      ],
    }) } as Response))
    const Structure = COMPONENT_REGISTRY.paragraphStructure
    const props = { session, draft: session.current_draft, setDraft: vi.fn(), form: EMPTY_FORM, setForm: vi.fn(), busy: false }
    const { rerender } = render(<Structure {...props} />)
    expect(await screen.findByText('开头介绍了事件背景。')).toBeInTheDocument()
    expect(screen.getByText('主体讲述了事情经过。')).toBeInTheDocument()
    expect(screen.getByText('结尾描述了感受。')).toBeInTheDocument()
    expect(screen.queryByText('First paragraph.')).not.toBeInTheDocument()
    expect(screen.getAllByText('可以怎样写')).toHaveLength(3)
    expect(screen.queryByRole('textbox')).not.toBeInTheDocument()
    rerender(<Structure {...props} draft="One paragraph with opening and ending together." />)
    expect(screen.queryByText('开头介绍了事件背景。')).not.toBeInTheDocument()
    expect(screen.getAllByText('作文有未提交的修改，提交后会分析新版本。')).toHaveLength(3)
  })

  it('offers a retry when the saved draft cannot be analyzed', async () => {
    const session = sessionFor('structure_revision')
    session.draft_version = 1
    const fetchMock = vi.fn().mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce({
      ok: true, json: async () => ({ draft_version: 1, sections: [
        { section: 'opening', status: 'available', summary: '开头交代了背景。', diagnosis: '可以检查背景是否清楚。' },
        { section: 'body', status: 'not_separate', summary: null, diagnosis: null },
        { section: 'conclusion', status: 'not_separate', summary: null, diagnosis: null },
      ] }),
    } as Response)
    vi.stubGlobal('fetch', fetchMock)
    const Structure = COMPONENT_REGISTRY.paragraphStructure
    render(<Structure session={session} draft={session.current_draft!} setDraft={vi.fn()} form={EMPTY_FORM} setForm={vi.fn()} busy={false} />)
    fireEvent.click(await screen.findByRole('button', { name: '重新分析结构' }))
    expect(await screen.findByText('开头交代了背景。')).toBeInTheDocument()
    expect(screen.getAllByText(/目前没有单独分出这一部分/)).toHaveLength(2)
  })
})
