import { expect, it } from 'vitest'
import { LABEL, OUTLINE, sectionLabels } from './outline'

it('numbers sections, subsections and appendices in order', () => {
  expect(LABEL.introduction).toBe('1')
  expect(LABEL.results).toBe('3')
  expect(LABEL['critical-mass']).toBe('3.3')
  expect(LABEL['appendix-modal']).toBe('A')
  expect(LABEL['appendix-panels']).toBe('C')
  expect(LABEL.references).toBe('')
})

it('renumbers when a section moves', () => {
  const moved = [OUTLINE[1], OUTLINE[0], ...OUTLINE.slice(2)]
  expect(sectionLabels(moved).methods).toBe('1')
})
