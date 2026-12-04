// Cells of summary_table.json are strings such as "21 (40/40)", ">75 (0/24)", "0.27 [0.27, 0.28] (28)" or "-".
// The table splits each one into a number (aligned on the decimal point) and a small tail, so the columns read
// like a printed table. Nothing is recomputed here: the text of the file is only cut apart.

export type Cell =
  | { kind: 'empty' }
  | { kind: 'text'; text: string; star: boolean }
  | { kind: 'num'; over: boolean; int: string; frac: string; tail: string }

const NUM = /^(>?)(\d+)(\.\d+)?((?: [([].*)?)$/

export function parseCell(raw: string): Cell {
  const s = raw.trim()
  if (s === '-' || s === '') return { kind: 'empty' }
  const m = NUM.exec(s)
  if (m) return { kind: 'num', over: m[1] === '>', int: m[2], frac: m[3] ?? '', tail: m[4].trim() }
  const star = s.endsWith('*')
  return { kind: 'text', text: star ? s.slice(0, -1) : s, star }
}

export interface ColumnShape {
  /** Characters left of the decimal point, including a leading ">". */
  intWidth: number
  /** Characters of the fraction, including the point. */
  fracWidth: number
  /** Some cell of the column has a tail (game counts, an interval); a column without one is centred. */
  hasTail: boolean
}

/** The widest number in each column, so every number in it lines up on the decimal point. */
export function columnShapes(rows: string[][], from: number): ColumnShape[] {
  const width = rows[0].length - from
  return Array.from({ length: width }, (_, i) => {
    let intWidth = 0
    let fracWidth = 0
    let hasTail = false
    for (const r of rows) {
      const c = parseCell(r[from + i])
      if (c.kind !== 'num') continue
      intWidth = Math.max(intWidth, c.int.length + (c.over ? 1 : 0))
      fracWidth = Math.max(fracWidth, c.frac.length)
      hasTail ||= c.tail !== ''
    }
    return { intWidth, fracWidth, hasTail }
  })
}
