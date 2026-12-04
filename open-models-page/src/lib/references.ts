// The references cited on the page, copied from refs.bib at the root of the repository.

export interface Reference {
  id: string
  /** As cited in running text: "Short (year)". */
  short: string
  year: string
  authors: string
  title: string
  venue: string
  /** Volume(issue): pages. */
  detail: string
  doi: string
}

export const REFERENCES: Reference[] = [
  {
    id: 'centola2015',
    short: 'Centola and Baronchelli',
    year: '2015',
    authors: 'Centola, D. and Baronchelli, A.',
    title: 'The spontaneous emergence of conventions: An experimental study of cultural evolution',
    venue: 'Proceedings of the National Academy of Sciences',
    detail: '112(7): 1989-1994',
    doi: '10.1073/pnas.1418838112',
  },
  {
    id: 'centola2018',
    short: 'Centola et al.',
    year: '2018',
    authors: 'Centola, D., Becker, J., Brackbill, D. and Baronchelli, A.',
    title: 'Experimental evidence for tipping points in social convention',
    venue: 'Science',
    detail: '360(6393): 1116-1119',
    doi: '10.1126/science.aas8827',
  },
  {
    id: 'guilbeault2026',
    short: 'Guilbeault, Caplan and Yang',
    year: '2026',
    authors: 'Guilbeault, D., Caplan, S. and Yang, C.',
    title: 'A simple threshold captures the social learning of conventions',
    venue: 'Proceedings of the National Academy of Sciences',
    detail: '123(17): e2508061123',
    doi: '10.1073/pnas.2508061123',
  },
]

export const reference = (id: string) => {
  const r = REFERENCES.find((x) => x.id === id)
  if (!r) throw new Error(`unknown reference ${id}`)
  return r
}
