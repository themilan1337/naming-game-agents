// Everything on the page is read from summary_table.json, which scripts/make_summary_table.py writes from the
// raw game files (scripts/refresh_all.sh copies it here). Nothing is typed in by hand except the prose.
import tableJson from '../summary_table.json'

export interface CellStat {
  agent: string
  prompt: string
  test: 'rounds' | 'critical_mass_paper' | 'critical_mass_2018'
  column: string
  n_games: number
  preliminary: boolean
  estimate: number | null
  lo: number | null
  hi: number | null
}

export interface SummaryTable {
  generated_utc: string
  columns: string[]
  rows: string[][]
  footnotes: string[]
  models: { label: string; name: string; provider: string; api_id: string }[]
  cell_stats: CellStat[]
}

export const summary = tableJson as SummaryTable

/** Cells with fewer than 8 finished games ("model|prompt|column"): shown with ‡, left out of every count. */
export const preliminary = new Set(
  summary.cell_stats.filter((x) => x.preliminary && x.prompt).map((x) => `${x.agent}|${x.prompt}|${x.column}`),
)

/** 95% bootstrap interval for each rounds and paper-design critical-mass cell ("model|prompt|column"). */
export const cellIntervals = new Map<string, string>(
  summary.cell_stats
    .filter((x) => x.prompt && x.test !== 'critical_mass_2018' && x.lo !== null && x.hi !== null)
    .flatMap((x) => {
      if (x.test === 'rounds') {
        const fmtR = (v: number) => (v >= 76 ? '>75' : String(Number(v.toFixed(1))))
        if (x.estimate !== null && x.estimate >= 76 && x.lo! >= 76 && x.hi! >= 76) return []
        return [[`${x.agent}|${x.prompt}|${x.column}`, `[${fmtR(x.lo!)}, ${fmtR(x.hi!)}]`]]
      }
      if (x.estimate === null) return []
      return [[`${x.agent}|${x.prompt}|${x.column}`, `[${x.lo!.toFixed(2)}, ${x.hi!.toFixed(2)}]`]]
    }),
)

// Numbers quoted in the prose: scripts/page_claims.py computes them from summary_table.json (never typed in);
// tests/test_page_numbers.py fails when this file is stale or the prose holds a number of its own.
import claimsJson from '../claims.json'
export const claims = claimsJson

// The Modal runs (outside the main table), from scripts/make_modal_appendix.py.
import modalJson from '../appendix_modal.json'
export interface ModalRun {
  label: string
  name: string
  conv: { set: string; n: number; games: number; converged: number }[]
  critical_mass_games: number
  critical_mass_runs?: number
  critical_mass_flipped: number
}
export const modal = modalJson as { runs: ModalRun[]; deepseek_v4_1_flash_history: string }
