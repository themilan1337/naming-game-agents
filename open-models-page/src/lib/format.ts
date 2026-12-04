// Small text helpers for the page. Kept out of App.tsx so the prose file holds prose only.

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']

/** "2026-12-02 14:20" (summary_table.json, UTC) -> { date: "2 December 2026", time: "14:20 UTC" }. */
export function dataStamp(generatedUtc: string): { date: string; time: string } {
  const [day, time] = generatedUtc.split(' ')
  const [y, m, d] = day.split('-').map(Number)
  return { date: `${d} ${MONTHS[m - 1]} ${y}`, time: `${time} UTC` }
}

/** Straight quotes to typographic ones. */
export function curly(s: string): string {
  return s.replace(/(^|[\s(])'/g, '$1‘').replace(/'/g, '’')
}

/**
 * A footnote of the table file, as the web table reads it: the PDF says "page 2" and "-" for an empty cell,
 * the web table has no page 2 and shows "n/a".
 */
export function webFootnote(f: string): { lead: string; body: string } {
  const text = curly(f.replace(' (page 2)', '').replaceAll("'-'", "'n/a'").replace(/^(?:\*|‡) /, ''))
  const i = text.indexOf(':')
  return { lead: text.slice(0, i), body: text.slice(i + 1).trim() }
}
