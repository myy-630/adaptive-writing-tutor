import { afterEach, describe, expect, it, vi } from 'vitest'
import { buildSubmission, createWorkspace } from './api'
import { EMPTY_FORM } from './types'

describe('stage submissions', () => {
  it('omits guided scaffolds in independent mode', () => {
    const payload = buildSubmission('structure_revision', 'independent', 'My revised draft', EMPTY_FORM)
    expect(payload).toMatchObject({ kind: 'response', text: 'My revised draft' })
    expect(payload.structure_plan).toBeUndefined()
  })

  it('submits structure revisions without invented opening, body or conclusion answers', () => {
    const payload = buildSubmission('structure_revision', 'guided', 'A revised draft', EMPTY_FORM, 2)
    expect(payload).toMatchObject({ kind: 'response', text: 'A revised draft', based_on_version: 2 })
    expect(payload.structure_plan).toBeUndefined()
  })

  it.each(['independent', 'guided', 'semi_guided'] as const)('submits only the rewrite and its base version in %s mode', mode => {
    expect(buildSubmission('second_draft', mode, 'My second draft', EMPTY_FORM, 4)).toEqual({
      kind: 'response', text: 'My second draft', based_on_version: 4,
    })
  })

  it('uses typed prompt analysis for guided mode and free text for independent mode', () => {
    const form = { ...EMPTY_FORM, genre: 'narrative', requiredPoints: 'event, feeling' }
    expect(buildSubmission('prompt_analysis', 'guided', '', form).prompt_analysis?.required_points).toEqual(['event', 'feeling'])
    expect(buildSubmission('prompt_analysis', 'independent', 'narrative event feeling', form).prompt_analysis).toBeUndefined()
  })

  it('uses the finalization endpoint only at final evaluation', () => {
    expect(buildSubmission('final_evaluation', 'guided', '', EMPTY_FORM)).toEqual({ kind: 'finalize' })
  })
})


afterEach(() => { vi.unstubAllGlobals(); localStorage.clear() })

it('reuses a returning student identity and credential across writing tasks', async () => {
  localStorage.setItem('awt.studentTokens', JSON.stringify({ 'returning-student': 'test-token' }))
  const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({}) } as Response)
  vi.stubGlobal('fetch', fetchMock)
  const created = await createWorkspace({ studentId: 'returning-student', grade: 9,
    learningGoal: 'Write clearly', prompt: 'A different task', genre: 'narrative', requiredPoints: [] })
  expect(created.studentId).toBe('returning-student')
  expect(fetchMock.mock.calls.map(call => call[0])).not.toContain('/students')
  expect(fetchMock.mock.calls).toHaveLength(3)
  expect(fetchMock.mock.calls[0][1].headers.Authorization).toBe('Bearer test-token')
})
