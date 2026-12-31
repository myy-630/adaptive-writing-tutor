import type { GrammarHint } from './types'

export interface HighlightRange { start: number; end: number }

/** Keep only spans whose text and position can be proved unchanged since analysis. */
export function mapGrammarHighlights(saved: string, draft: string, hints: GrammarHint[]): HighlightRange[] {
  const word = (value: string) => /[\p{L}\p{N}_]/u.test(value)
  let prefix = 0
  while (prefix < saved.length && prefix < draft.length && saved[prefix] === draft[prefix]) prefix++
  let suffix = 0
  while (suffix < saved.length - prefix && suffix < draft.length - prefix &&
    saved[saved.length - 1 - suffix] === draft[draft.length - 1 - suffix]) suffix++
  const oldSuffixStart = saved.length - suffix
  const delta = draft.length - saved.length
  const ranges: HighlightRange[] = []
  for (const hint of hints) {
    const { start_offset: start, end_offset: end } = hint
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start || end > saved.length ||
      saved.slice(start, end) !== hint.original_expression) continue
    let mappedStart: number
    let mappedEnd: number
    if (end <= prefix) {
      if (draft !== saved && end === prefix && word(saved[end - 1]) && word(draft[prefix] ?? '')) continue
      mappedStart = start; mappedEnd = end
    } else if (start >= oldSuffixStart) {
      mappedStart = start + delta; mappedEnd = end + delta
      if (draft !== saved && start === oldSuffixStart && word(saved[start]) && word(draft[mappedStart - 1] ?? '')) continue
    } else continue
    if (draft.slice(mappedStart, mappedEnd) === hint.original_expression) ranges.push({ start: mappedStart, end: mappedEnd })
  }
  ranges.sort((a, b) => a.start - b.start || a.end - b.end)
  const merged: HighlightRange[] = []
  for (const range of ranges) {
    const last = merged[merged.length - 1]
    if (last && range.start < last.end) last.end = Math.max(last.end, range.end)
    else merged.push({ ...range })
  }
  return merged
}
