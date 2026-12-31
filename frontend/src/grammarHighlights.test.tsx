import { fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { describe, expect, it, vi } from 'vitest'
import { EssayEditor } from './components'
import { mapGrammarHighlights } from './grammarHighlights'
import { sessionFor } from './testFixtures'
import { EMPTY_FORM } from './types'
import type { GrammarHint } from './types'

const text = '😀 She go home. He walk fast.'
const hint = (expression: string, from = 0): GrammarHint => {
  const start = text.indexOf(expression, from)
  return { start_offset: start, end_offset: start + expression.length, original_expression: expression, category: 'grammar', knowledge_node_id: null }
}

describe('grammar highlights', () => {
  it('maps UTF-16 locations, shifts unchanged text and removes edits that overlap a span', () => {
    const hints = [hint('go'), hint('walk')]
    expect(mapGrammarHighlights(text, text, hints)).toEqual([{ start: 7, end: 9 }, { start: 19, end: 23 }])
    expect(mapGrammarHighlights(text, `Hi ${text}`, hints)).toEqual([{ start: 10, end: 12 }, { start: 22, end: 26 }])
    expect(mapGrammarHighlights(text, text.replace('go', 'goes'), hints)).toEqual([{ start: 21, end: 25 }])
    expect(mapGrammarHighlights(text, text, [{ ...hints[0], original_expression: 'incorrect' }])).toEqual([])
  })

  it('merges overlapping locations without duplicating text', () => {
    expect(mapGrammarHighlights(text, text, [hint('She go'), hint('go')])).toEqual([{ start: 3, end: 9 }])
  })

  it('highlights inside the editable essay and updates safely as the student types', () => {
    const session = { ...sessionFor('grammar_revision'), current_draft: text, grammar_highlights: [hint('go'), hint('walk')] }
    function Editor() {
      const [draft, setDraft] = useState(text)
      return <EssayEditor session={session} draft={draft} setDraft={setDraft} form={EMPTY_FORM} setForm={vi.fn()} busy={false} />
    }
    const { container } = render(<Editor />)
    expect(Array.from(container.querySelectorAll('mark')).map(item => item.textContent)).toEqual(['go', 'walk'])
    expect(screen.getByText('已标出 2 处待检查语法')).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('作文内容'), { target: { value: text.replace('go', 'goes') } })
    expect(Array.from(container.querySelectorAll('mark')).map(item => item.textContent)).toEqual(['walk'])
    expect(screen.getByDisplayValue(text.replace('go', 'goes'))).toBeInTheDocument()
  })

  it('does not show grammar markings in independent mode', () => {
    const session = { ...sessionFor('grammar_revision', 'independent'), current_draft: text, grammar_highlights: [hint('go')] }
    const { container } = render(<EssayEditor session={session} draft={text} setDraft={vi.fn()} form={EMPTY_FORM} setForm={vi.fn()} busy={false} />)
    expect(container.querySelector('mark')).toBeNull()
  })
})
