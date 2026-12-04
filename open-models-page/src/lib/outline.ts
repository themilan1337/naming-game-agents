// The numbering of sections, tables and figures is computed from these lists, so a reordered section renumbers
// itself and a cross-reference never goes stale.

export interface Section {
  id: string
  title: string
  level: 2 | 3
  /** Appendix sections are lettered, References is not numbered. */
  kind?: 'appendix' | 'plain'
}

export const OUTLINE: Section[] = [
  { id: 'introduction', title: 'Introduction', level: 2 },
  { id: 'methods', title: 'Methods', level: 2 },
  { id: 'game', title: 'Game, prompts and agents', level: 3 },
  { id: 'models', title: 'Models', level: 3 },
  { id: 'seeds', title: 'Seeds and sampling', level: 3 },
  { id: 'reproducibility', title: 'Reproducibility', level: 3 },
  { id: 'counts', title: 'Counts and the summary table', level: 3 },
  { id: 'results', title: 'Results', level: 2 },
  { id: 'next-choice', title: 'Individual level: next choice and P(top name)', level: 3 },
  { id: 'convergence', title: 'Group level: rounds to convergence (Fig. 4A)', level: 3 },
  { id: 'critical-mass', title: 'Group level: critical mass (Fig. 4B)', level: 3 },
  { id: 'robustness', title: 'Robustness', level: 3 },
  { id: 'caveats', title: 'Caveats', level: 2 },
  { id: 'discussion', title: 'Discussion', level: 2 },
  { id: 'appendix-modal', title: 'Modal runs of the cut-off history prompts', level: 2, kind: 'appendix' },
  { id: 'appendix-sonnet', title: 'Claude Sonnet 5.5', level: 2, kind: 'appendix' },
  { id: 'appendix-panels', title: 'Fig. 3 for each model', level: 2, kind: 'appendix' },
  { id: 'references', title: 'References', level: 2, kind: 'plain' },
]

export function sectionLabels(outline: Section[] = OUTLINE): Record<string, string> {
  const out: Record<string, string> = {}
  let sec = 0
  let sub = 0
  let app = 0
  for (const s of outline) {
    if (s.kind === 'plain') out[s.id] = ''
    else if (s.kind === 'appendix') out[s.id] = String.fromCharCode('A'.charCodeAt(0) + app++)
    else if (s.level === 2) {
      out[s.id] = String(++sec)
      sub = 0
    } else out[s.id] = `${sec}.${++sub}`
  }
  return out
}

export const LABEL = sectionLabels()
export const title = (id: string) => OUTLINE.find((s) => s.id === id)!.title

/** "Section 3.2" or "Appendix B", for a link in running text. */
export function sectionName(id: string): string {
  return OUTLINE.find((s) => s.id === id)?.kind === 'appendix' ? `Appendix ${LABEL[id]}` : `Section ${LABEL[id]}`
}

export const TABLES = ['models', 'summary', 'robustness', 'modal'] as const
export const FIGURES = ['twoLevels', 'nextChoice', 'convergence', 'criticalMass'] as const
export type TableId = (typeof TABLES)[number]
export type FigureId = (typeof FIGURES)[number]
