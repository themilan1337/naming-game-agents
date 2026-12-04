import { describe, expect, it } from 'vitest'
import { columnShapes, parseCell } from './cells'

describe('parseCell', () => {
  it('cuts a rounds cell into number and games', () => {
    expect(parseCell('27.5 (8/8)')).toEqual({ kind: 'num', over: false, int: '27', frac: '.5', tail: '(8/8)' })
  })
  it('keeps the greater-than sign of a cell that never converged', () => {
    expect(parseCell('>75 (0/24)')).toMatchObject({ kind: 'num', over: true, int: '75', tail: '(0/24)' })
  })
  it('keeps an interval and a game count together', () => {
    expect(parseCell('0.27 [0.27, 0.28] (28)')).toMatchObject({ int: '0', frac: '.27', tail: '[0.27, 0.28] (28)' })
  })
  it('treats a dash as not available', () => {
    expect(parseCell('-')).toEqual({ kind: 'empty' })
  })
  it('leaves ranges and triples as text, and splits the people asterisk off', () => {
    expect(parseCell('0.55 / 0.65 / 0.73')).toMatchObject({ kind: 'text' })
    expect(parseCell('20 to 30*')).toEqual({ kind: 'text', text: '20 to 30', star: true })
  })
})

describe('columnShapes', () => {
  it('finds the widest integer and fraction of each column', () => {
    const rows = [['a', '5 (1/1)', '0.25'], ['b', '>75 (0/2)', '0.2']]
    expect(columnShapes(rows, 1)).toEqual([
      { intWidth: 3, fracWidth: 0, hasTail: true },
      { intWidth: 1, fracWidth: 3, hasTail: false },
    ])
  })
})
