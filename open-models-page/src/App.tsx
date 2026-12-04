import type { ReactNode } from 'react'
import { columnShapes, parseCell, type ColumnShape } from './lib/cells'
import { summary, claims, modal, preliminary, cellIntervals } from './lib/data'
import { plate, type Plate } from './lib/figures'
import { curly, dataStamp, webFootnote } from './lib/format'
import {
  FIGURES,
  LABEL,
  OUTLINE,
  TABLES,
  sectionName,
  type FigureId,
  type TableId,
} from './lib/outline'
import { REFERENCES, reference } from './lib/references'

// The first five rows of the table are people and the four rule agents; a rule shows a rule, a model a model.
const RULE_ROWS = 5
const PROMPTS = ['memory', 'history']

const tableNo = (id: TableId) => TABLES.indexOf(id) + 1
const figureNo = (id: FigureId) => FIGURES.indexOf(id) + 1

/* ---------- running text ---------- */

function Cite({ id }: { id: string }) {
  const r = reference(id)
  return (
    <a href={`#ref-${id}`}>
      {r.short} ({r.year})
    </a>
  )
}

function SecRef({ id }: { id: string }) {
  return <a href={`#${id}`}>{sectionName(id)}</a>
}

function TabRef({ id }: { id: TableId }) {
  return <a href={`#table-${id}`}>Table {tableNo(id)}</a>
}

function FigRef({ id }: { id: FigureId }) {
  return <a href={`#figure-${id}`}>Figure {figureNo(id)}</a>
}

/** Typographic quotes, and the variables M, N and k in italics, in a string taken from a data file or a caption. */
function Text({ children }: { children: string }) {
  const parts = curly(children).split(/\b(M|N|k)\b(?= =|\/12| of | committed)/)
  return (
    <>
      {parts.map((part, i) => (i % 2 === 1 ? <i key={i}>{part}</i> : part))}
    </>
  )
}

function Code({ children }: { children: string }) {
  return <code>{children}</code>
}

function Heading({ id }: { id: string }) {
  const s = OUTLINE.find((x) => x.id === id)
  if (!s) throw new Error(`unknown section ${id}`)
  const Tag = s.level === 2 ? 'h2' : 'h3'
  return (
    <Tag id={id}>
      {LABEL[id] && <span className="secnum">{LABEL[id]}</span>}
      {s.title}
      <a className="anchor" href={`#${id}`} aria-label={`Link to ${s.title}`}>
        #
      </a>
    </Tag>
  )
}

/* ---------- tables ---------- */

const footnotes = summary.footnotes.map(webFootnote)
// Letters a, b, c ... in the order of the footnotes; Preliminary keeps ‡ and People keeps *.
const letters = summary.footnotes.map((f, i) =>
  f.startsWith('* ') ? '*' : f.startsWith('‡ ') ? '‡' : String.fromCharCode('a'.charCodeAt(0) + i),
)
const mark = (lead: string) => {
  const i = footnotes.findIndex((f) => f.lead.startsWith(lead))
  if (i < 0) throw new Error(`table footnote "${lead}" not found: update the page`)
  return letters[i]
}
const Fn = ({ lead }: { lead: string }) => <sup className="fn">{mark(lead)}</sup>

function DataCell({
  v,
  shape,
  prelim = false,
  interval,
}: {
  v: string
  shape: ColumnShape
  prelim?: boolean
  interval?: string
}) {
  const c = parseCell(v)
  const centre = shape.hasTail ? '' : ' centre'
  const cls = prelim ? ' prelim' : ''
  if (c.kind === 'empty')
    return (
      <td className={`na${centre}`}>
        <span className="i" style={{ minWidth: `${shape.intWidth + shape.fracWidth}ch` }}>
          n/a
        </span>
      </td>
    )
  if (c.kind === 'text')
    return (
      <td className={`text${centre}${cls}`}>
        {c.text.replaceAll(' / ', '\u2009/\u2009')}
        {c.star && <sup>*</sup>}
      </td>
    )
  return (
    <td className={`num${centre}${cls}`}>
      <span className="i" style={{ minWidth: `${shape.intWidth}ch` }}>
        {c.over ? '>' : ''}
        {c.int}
      </span>
      <span className="f" style={{ minWidth: `${shape.fracWidth}ch` }}>
        {c.frac}
      </span>
      {c.tail && <small>{c.tail.replace(', ', ',\u200a')}</small>}
      {prelim && <sup className="prelim" title="Fewer than 8 finished games: preliminary">&Dagger;</sup>}
      {interval && <span className="ci">{interval.replace(', ', ',\u200a')}</span>}
    </td>
  )
}

function SummaryTable({ labelledby }: { labelledby: string }) {
  const { columns, rows, models } = summary
  if (columns.length !== 12) throw new Error('summary_table.json changed shape: update the headers of the summary table')
  const shapes = columnShapes(rows, 1)
  const span = columns.length + 1
  const providers = [...new Set(models.map((m) => m.provider))]
  const cells = (r: string[], label = '', prompt = '') =>
    r.slice(1).map((v, i) => {
      const key = `${label}|${prompt}|${columns[i + 1]}`
      return (
        <DataCell
          key={i}
          v={v}
          shape={shapes[i]}
          prelim={preliminary.has(key)}
          interval={label ? cellIntervals.get(key) : undefined}
        />
      )
    })
  const rowOf = (name: string, prompt: string) => rows.find((x) => x[0] === `${name}, ${prompt} prompt`)
  return (
    <table className="booktabs" aria-labelledby={labelledby}>
      <thead>
        <tr>
          <th rowSpan={3} colSpan={2} scope="col" className="lead">
            Agent or model
          </th>
          <th colSpan={2} scope="colgroup" className="group">
            <span className="cmid">
              Next choice
              <Fn lead="Next choice" />
            </span>
          </th>
          <th scope="col" className="group">
            <span className="cmid">
              <i>P</i>(top name)
              <Fn lead="P(top name)" />
            </span>
          </th>
          <th colSpan={6} scope="colgroup" className="group">
            <span className="cmid">
              Rounds to convergence
              <Fn lead="Rounds" />
            </span>
          </th>
          <th colSpan={2} scope="colgroup" className="group">
            <span className="cmid">
              Critical mass
              <Fn lead="Critical mass" />
            </span>
          </th>
        </tr>
        <tr>
          <th rowSpan={2} scope="col" className="sub">
            Fig. 3A,
            <br />
            <i>M</i> = 12
          </th>
          <th rowSpan={2} scope="col" className="sub">
            Round 13 on,
            <br />
            TP rows
          </th>
          <th rowSpan={2} scope="col" className="sub">
            5, 6, 7 of
            <br />
            12 slots
          </th>
          <th colSpan={3} scope="colgroup" className="sub">
            <span className="cmid">2015 games</span>
          </th>
          <th colSpan={3} scope="colgroup" className="sub">
            <span className="cmid">2018 games</span>
          </th>
          <th rowSpan={2} scope="col" className="sub">
            Paper design,
            <br />
            <i>N</i> = 24
          </th>
          <th rowSpan={2} scope="col" className="sub">
            2018 design,
            <br />
            18 learners + <i>k</i>
          </th>
        </tr>
        <tr>
          {[0, 1].flatMap((set) =>
            [24, 48, 96].map((n) => (
              <th key={`${set}-${n}`} scope="col" className="sub">
                <i>N</i> = {n}
              </th>
            )),
          )}
        </tr>
      </thead>

      <tbody className="reference">
        <tr>
          <th colSpan={span} scope="colgroup" className="group-label">
            <span className="group-sticky">Reference agents</span>
          </th>
        </tr>
        {rows.slice(0, RULE_ROWS).map((r) => (
          <tr key={r[0]}>
            <th scope="row" colSpan={2} className="model">
              {r[0]}
            </th>
            {cells(r)}
          </tr>
        ))}
      </tbody>

      {providers.map((p) => (
        <tbody key={p}>
          <tr>
            <th colSpan={span} scope="colgroup" className="group-label">
              <span className="group-sticky">
                Language models, {p === 'Perplexity' ? 'Perplexity API' : p}
                {p === 'Perplexity' && <Fn lead="Perplexity models" />}
              </span>
            </th>
          </tr>
          {models
            .filter((m) => m.provider === p)
            .flatMap((m) => {
              // A model can have only one prompt in the table (GLM 5.3 and Inkling 2 Small: memory only).
              const found = PROMPTS.map((prompt) => ({ prompt, row: rowOf(m.name, prompt) })).filter((x) => x.row)
              if (found.length === 0) throw new Error(`no table row for ${m.name}`)
              return found.map(({ prompt, row }, i) => (
                <tr key={`${m.label}-${prompt}`} className={i === 0 ? 'model-first' : undefined}>
                  {i === 0 && (
                    <th rowSpan={found.length} scope="rowgroup" className="model">
                      {m.name}
                      {m.name.startsWith('Claude Sonnet') && <Fn lead="Perplexity models" />}
                    </th>
                  )}
                  <th scope="row" className="prompt">
                    {prompt}
                  </th>
                  {cells(row!, m.label, prompt)}
                </tr>
              ))
            })}
        </tbody>
      ))}
    </table>
  )
}

function Notes() {
  return (
    <div className="notes">
      {footnotes.map((f, i) => (
        <p key={f.lead}>
          <span className="mark">{letters[i]}</span>{' '}
          <span className="lead">{f.lead}:</span> <Text>{f.body}</Text>
        </p>
      ))}
    </div>
  )
}

function ModelsTable({ labelledby }: { labelledby: string }) {
  const { models } = summary
  const providers = [...new Set(models.map((m) => m.provider))]
  const dates = claims.reproducibility.per_model as Record<string, string>
  return (
    <table className="booktabs" aria-labelledby={labelledby}>
      <thead>
        <tr>
          <th scope="col" className="lead">
            Model
          </th>
          <th scope="col" className="lead">
            Model id at the provider
          </th>
          <th scope="col" className="lead">
            Run dates (UTC)
          </th>
        </tr>
      </thead>
      {providers.map((p) => (
        <tbody key={p}>
          <tr>
            <th colSpan={3} scope="colgroup" className="group-label">
              {p === 'Perplexity' ? 'Perplexity API' : p}
            </th>
          </tr>
          {models
            .filter((m) => m.provider === p)
            .map((m) => (
              <tr key={m.label}>
                <th scope="row" className="model-plain">
                  {m.name}
                </th>
                <td className="text">
                  <code>{m.api_id}</code>
                </td>
                <td className="text">{dates[m.label] ?? '-'}</td>
              </tr>
            ))}
        </tbody>
      ))}
    </table>
  )
}

function RobustnessTable({ labelledby }: { labelledby: string }) {
  const rows = claims.robustness.cm_rows
  const names: Record<string, string> = {
    paraphrase: 'Paraphrase (no label)',
    'paraphrase-label': 'Paraphrase + label',
    names: 'Neutral pseudo-names',
    temp0: 'Temperature 0',
    'temp0.5': 'Temperature 0.5',
  }
  return (
    <table className="booktabs" aria-labelledby={labelledby}>
      <thead>
        <tr>
          <th scope="col" className="lead">
            Variant
          </th>
          <th scope="col" className="lead">
            Prompt
          </th>
          <th scope="col" className="r">
            Games (base / var.)
          </th>
          <th scope="col" className="r">
            Strict flip diff.
          </th>
          <th scope="col" className="r">
            Majority flip diff.
          </th>
          <th scope="col" className="r">
            Tipping (strict)
          </th>
          <th scope="col" className="r">
            Tipping (majority)
          </th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={`${r.prompt}-${r.variant}`}>
            <th scope="row" className="model-plain">
              {names[r.variant] ?? r.variant}
            </th>
            <td className="text">{r.prompt}</td>
            <td className="r">{r.games}</td>
            <td className="r">{r.strict_diff}</td>
            <td className="r">{r.majority_diff}</td>
            <td className="r">{r.tip_variant_strict}</td>
            <td className="r">{r.tip_variant_majority}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function ModalTable({ labelledby }: { labelledby: string }) {
  return (
    <table className="booktabs" aria-labelledby={labelledby}>
      <thead>
        <tr>
          <th scope="col" className="lead">
            Cell
          </th>
          <th scope="col" className="r">
            Games
          </th>
          <th scope="col" className="r">
            Converged
          </th>
        </tr>
      </thead>
      <tbody>
        {modal.runs.map((run) => (
          <RunRows key={run.label} name={run.name}>
            {run.conv.map((x) => (
              <tr key={`${x.set}-${x.n}`}>
                <th scope="row" className="model-plain">
                  {x.set} game set, <i>N</i> = {x.n}
                </th>
                <td className="r">{x.games}</td>
                <td className="r">{x.converged}</td>
              </tr>
            ))}
            {run.critical_mass_games > 0 && (
              <tr>
                <th scope="row" className="model-plain">
                  Critical mass, 2018 design, every <i>k</i> above 0
                </th>
                <td className="r">
                  {run.critical_mass_games}
                  {run.critical_mass_runs ? ` (${run.critical_mass_runs} game-k runs)` : ''}
                </td>
                <td className="r">{run.critical_mass_flipped} flipped</td>
              </tr>
            )}
          </RunRows>
        ))}
        <RunRows name="DeepSeek V4.1 Flash (no thinking), history prompt">
          <tr>
            <th scope="row" className="model-plain">
              All cells
            </th>
            <td className="r" colSpan={2}>
              {modal.deepseek_v4_1_flash_history}
            </td>
          </tr>
        </RunRows>
      </tbody>
    </table>
  )
}

function RunRows({ name, children }: { name: string; children: ReactNode }) {
  return (
    <>
      <tr>
        <th colSpan={3} scope="colgroup" className="group-label">
          {name}, Modal
        </th>
      </tr>
      {children}
    </>
  )
}

function TableBlock({
  id,
  caption,
  children,
  notes,
  className = '',
  label,
}: {
  id: TableId
  caption: ReactNode
  children: ReactNode
  notes?: ReactNode
  className?: string
  label: string
}) {
  return (
    <div className={`tblock ${className}`} id={`table-${id}`}>
      <p className="caption" id={`caption-table-${id}`}>
        <span className="label">Table {tableNo(id)}.</span> {caption}
      </p>
      {(className.includes('wide') || id === 'models') && (
        <p className="scroll-hint">On a narrow screen, scroll the table sideways.</p>
      )}
      <div className="scroll" role="region" aria-label={label} tabIndex={0}>
        {children}
      </div>
      {notes}
    </div>
  )
}

/* ---------- figures ---------- */

function Figure({
  id,
  number,
  caption,
  source,
  plates,
  className = '',
  eager = false,
}: {
  id: string
  number: string
  caption: ReactNode
  source: string
  plates: Plate[]
  className?: string
  eager?: boolean
}) {
  const images = plates.map((p) => (
    <a key={p.src} href={`./figures/${p.src}`} aria-label={`Open at full size: ${p.alt}`}>
      <img src={`./figures/${p.src}`} alt={p.alt} width={p.width} height={p.height} loading={eager ? 'eager' : 'lazy'} decoding="async" />
    </a>
  ))
  return (
    <figure className={`fig ${className}`} id={id}>
      {images.length > 1 ? <div className="plates">{images}</div> : images}
      <figcaption>
        <span className="label">Figure {number}.</span>{' '}
        {typeof caption === 'string' ? <Text>{caption}</Text> : caption} <span className="src">{source}</span>
      </figcaption>
    </figure>
  )
}

/* ---------- the article ---------- */

export default function App() {
  const { models, generated_utc } = summary
  const c = claims
  const stamp = dataStamp(generated_utc)
  const nWorkers = c.workers_models
  const nPplx = c.perplexity_models
  const [pplHuman] = [summary.rows[0][3]]

  return (
    <main className="article" lang="en">
      <header className="masthead">
        <h1>Language models in the naming game</h1>
        <p className="subtitle">
          Next choice, rounds to convergence and critical mass, after <Cite id="guilbeault2026" />
        </p>
        <p className="byline">Milan Gorislavets and Kamilya Mukh</p>
        <p className="status">
          <strong>Working draft.</strong> Data of {stamp.date}, {stamp.time}. All runs of the main table have
          stopped. Download the <a href="./summary_table.pdf">summary table as a PDF</a>.
        </p>
      </header>

      <section className="abstract" aria-labelledby="abstract-label">
        <p className="justify">
          <span className="label" id="abstract-label">
            Abstract.
          </span>{' '}
          The memory format decides at which level language models resemble people in the naming game of{' '}
          <Cite id="guilbeault2026" />. We play {c.models} models ({c.labels} settings across {c.providers} providers)
          on the paper&rsquo;s three tests: next choice (Fig. 3), rounds to convergence (Fig. 4A) and critical mass
          (Fig. 4B). Shown the 12 remembered names (the memory prompt), {c.individual.p_top_memory_above_hi} of{' '}
          {c.individual.p_top_models} open models with choice-probability estimates (7 from exact log-probabilities and
          Qwen2.5 Coder 32B from 20 temperature-1 samples) choose the most frequent name above the human 95 percent
          interval at 5, 6 and 7 slots, nearer the optimizing rule than the threshold rule; yet their groups converge
          near the human pace ({c.memory_converge_2015} of {c.memory_converge_2015_decided} non-preliminary settings
          converge across the 2015 cells, median {c.memory_2015_n24_min} to {c.memory_2015_n24_max} rounds at{' '}
          <i>N</i> = 24 and {c.memory_2015_n48_min} to {c.memory_2015_n48_max} at <i>N</i> = 48;{' '}
          {c.memory_converge_everywhere} of {c.memory_converge_decided} decided settings converge across all six
          size-by-set cells) and tip near the human committed share ({c.memory_cm_in_band} of {c.headline_memory} inside
          20 to 25 percent unrounded, {c.memory_cm_in_band_loose} within 0.05). Shown their own history of rounds (the
          history prompt, our own design), {c.individual.p_top_history_within_010} of {c.individual.p_top_models} open
          models choose within 0.10 of people at 5 to 7 slots and the best {c.individual.next_tp_history.above} of{' '}
          {c.individual.next_tp_history.n} settings beat the threshold agent on next choice by{' '}
          {c.individual.next_tp_history.above_diff_min_pts} to {c.individual.next_tp_history.above_diff_max_pts} points,
          but groups converge more slowly in {c.history_slower_n} of {c.history_slower_of} comparable models and tip
          above 0.25 unrounded or not at all in {c.history_cm_above_band} of {c.headline_history} settings (
          {c.history_cm_no_flip} never flip). Neither format reproduces both levels at once. Claude Sonnet 5.5 is
          reported apart because it often falls back to its newest remembered name.
        </p>
      </section>

      {/* 1 */}
      <section aria-labelledby="introduction">
        <Heading id="introduction" />
        <p className="justify">
          <Cite id="guilbeault2026" /> account for human conventions in the naming game of <Cite id="centola2015" /> and{' '}
          <Cite id="centola2018" /> with a threshold rule: once one name fills 8 of 12 memory slots, a player locks it
          in, and otherwise samples a slot at random. They test four rules against recorded human games on three
          measures: next-choice prediction (their Fig. 3), rounds to convergence at 24, 48 and 96 players (Fig. 4A) and
          critical mass under a committed minority (Fig. 4B).
        </p>
        <p className="justify">
          We put language models through the same three tests, next to people and our simulation of the four rule
          agents, under two ways of showing the same 12-round experience: the 12 remembered names alone (the{' '}
          <em>memory</em> prompt) or the player&rsquo;s own last 12 rounds as paired moves (the <em>history</em>{' '}
          prompt). The central result is a dissociation across levels: the memory format decides whether a model
          matches people at the individual level or near the group level, and no format matches both at once.{' '}
          <SecRef id="methods" /> describes the game, models, seeds and reproducibility. <SecRef id="results" />{' '}
          presents the individual level, the group level and the robustness checks, <SecRef id="caveats" /> lists the
          limits of the table, and <SecRef id="discussion" /> sums up.
        </p>
      </section>

      {/* 2 */}
      <section aria-labelledby="methods">
        <Heading id="methods" />

        <Heading id="game" />
        <p className="justify">
          Each model is one player. Players meet in random pairs on a complete network, each writes one name, and a
          player remembers the last 12 names it met. The <em>memory</em> prompt shows those 12 names, newest first. The{' '}
          <em>history</em> prompt shows the player&rsquo;s last 12 rounds as &ldquo;you / partner&rdquo; pairs; it is our
          design, not the authors&rsquo;. Rule agents (threshold, imitating, optimizing with random ties, Luce) are our
          simulation of the paper&rsquo;s agents. Every agent is seeded with the first 12 rounds of recorded players.
        </p>

        <Heading id="models" />
        <p className="justify">
          {c.models} models were run, as {c.labels} settings of model and reasoning effort (GPT-6 Luna runs with none
          and with low reasoning), each with the memory prompt and, in {c.headline_history} of the {c.headline_memory} settings of
          the headline counts (<SecRef id="counts" />), the history prompt: {nWorkers} models on Cloudflare Workers AI and {nPplx} through
          the Perplexity API. <TabRef id="models" /> gives their ids at the provider.
        </p>
        <TableBlock
          id="models"
          className="narrow"
          label="Models and their ids, scrolls sideways"
          caption={
            <>
              The models and their ids at the provider. Games are played at temperature 1.0 and next-choice replays are
              run at temperature 0. Reply caps, reasoning settings and sampler defaults differ between the two providers
              (<SecRef id="caveats" />).
            </>
          }
        >
          <ModelsTable labelledby="caption-table-models" />
        </TableBlock>

        <Heading id="seeds" />
        <p className="justify">
          Every game draws its starting players from the recorded 2015 or 2018 human games and its pairing order from a
          generator seeded by (game set, number of players, game index), so a rule agent and a model see the same seeds.
          No sampling seed is sent to the model API, so a rerun of a model game is a new sample.
        </p>

        <Heading id="reproducibility" />
        <p className="justify">
          The two hosting stacks differ in how far a run can be reproduced. The {nPplx} Perplexity-hosted models
          ({c.perplexity_labels} labels, run {c.reproducibility.perplexity_span} UTC; robustness runs{' '}
          {c.reproducibility.robustness_span} UTC) give no log-probabilities, and their weights, quantization, sampler
          defaults and serving versions belong to the provider and can change without notice; those rows are therefore
          less reproducible. The {nWorkers} Cloudflare Workers AI models (run {c.reproducibility.workers_ai_span} UTC)
          are open weights, though the hosted numeric precision and exact build are not stated behind the model string.{' '}
          <TabRef id="models" /> lists every provider model id and its UTC run dates from the ledgers.
        </p>

        <Heading id="counts" />
        <p className="justify">
          A setting is one model with one prompt. A table cell converges when at least half of its games converged.
          Headline counts leave out Claude Sonnet 5.5 (<SecRef id="appendix-sonnet" />), so they cover{' '}
          {c.headline_memory} memory-prompt and {c.headline_history} history-prompt settings; DeepSeek V4.1 Flash was
          not run with the history prompt. The human range is the green band of the authors&rsquo; Fig. 4: 20 to 30
          rounds and 20 to 25 percent committed. People&rsquo;s cells are that band, not recomputed. Critical-mass band
          checks use exact unrounded crossings rather than 2-decimal display values.
        </p>
        <p className="justify">
          {c.preliminary_note} Today {c.preliminary_cells.rounds} rounds cells, {c.preliminary_cells.critical_mass_paper}{' '}
          critical-mass cells of the paper design and {c.preliminary_cells.critical_mass_2018} of the 2018 design are
          preliminary; they are shown in grey italic with a double dagger (&Dagger;) in <TabRef id="summary" />.
        </p>
        <p className="justify">
          <TabRef id="summary" /> is written by <Code>scripts/make_summary_table.py</Code>, which first recomputes the
          rounds and critical-mass cells of every model, and the next-choice cells on the threshold rows, from the raw
          files, and writes nothing if they disagree. Every number in the prose of this article is computed from the
          table, item and robustness files by <Code>scripts/page_claims.py</Code>.
        </p>
      </section>

      {/* 3 */}
      <section aria-labelledby="results">
        <Heading id="results" />
        <p className="justify">
          <FigRef id="twoLevels" /> puts both levels and both memory formats side by side for every model that ran both
          prompts. <TabRef id="summary" /> collects every model, cell interval and game count. <FigRef id="nextChoice" />,{' '}
          <FigRef id="convergence" /> and <FigRef id="criticalMass" /> follow the layout of the authors&rsquo; Fig. 3,
          Fig. 4A and Fig. 4B.
        </p>
        <Figure
          id="figure-twoLevels"
          eager
          number={String(figureNo('twoLevels'))}
          caption="Individual level (left: P(most frequent name) at 5, 6 and 7 of 12 slots for the 8 open models with choice-probability estimates, 7 from exact log-probabilities and Qwen2.5 Coder 32B from 20 temperature-1 samples, and next-choice accuracy minus the threshold agent) next to group level (right: median rounds to convergence at 2015 N = 24, and critical mass in the paper design at N = 24), with the memory prompt (blue circles) and history prompt (orange diamonds) on the same row. Grey bands: people. Bars: 95 percent intervals (cluster bootstrap over games for next choice; percentile bootstrap over games for rounds and critical mass). Faint markers with dashed bars and a double dagger (‡) are preliminary cells (under 8 games). Claude Sonnet 5.5 is shaded and reported apart. DeepSeek V4.1 Flash is omitted because it has no history games."
          source="Select the figure to open it at full size. Source: results/three_experiments/figures/fig8_two_levels.png."
          plates={[
            plate(
              'fig8_two_levels.png',
              'Six-panel dot plot comparing memory and history prompts for every model with both prompts across P(most frequent name) at 5, 6 and 7 slots, next choice minus the threshold agent, rounds to convergence at N = 24, and critical mass at N = 24.',
            ),
          ]}
        />

        <TableBlock
          id="summary"
          className="wide landscape"
          label="Summary table of the three results, scrolls sideways"
          caption={
            <>
              The three results for the reference agents and for every setting of model and prompt. Rounds are medians
              of the round of first convergence, with converged and played games in brackets; critical mass is the
              committed share at which half of the games flip. Small lines beneath rounds and paper-design critical-mass
              cells give 95 percent bootstrap intervals over games (2,000 resamples); 2018-design intervals are inline
              (1,000 resamples, shown when at least 95 percent of resamples cross 0.5). TP is the threshold agent. Grey
              italic cells with a double dagger (&Dagger;) are preliminary (fewer than 8 games) and neither pass nor fail
              any headline count.
            </>
          }
          notes={<Notes />}
        >
          <SummaryTable labelledby="caption-table-summary" />
        </TableBlock>

        <Heading id="next-choice" />
        <p className="justify">
          Where one name fills 5, 6 or 7 of the 12 memory slots, people write that name {pplHuman} of the time, while
          the optimizing agent writes it always and the threshold agent writes it 5/12, 6/12 or 7/12 of the time. Of the{' '}
          {c.individual.p_top_models} open models with choice-probability estimates (all on Workers AI: 7 from exact
          log-probabilities and Qwen2.5 Coder 32B from 20 temperature-1 samples; the other{' '}
          {c.individual.p_top_no_logprob_models} models have no choice-probability estimates, so 10 models return no
          log-probabilities), {c.individual.p_top_memory_above_hi} clear the upper end of the human 95 percent interval
          at all three counts under the memory prompt ({c.individual.p_top_memory_above_5_min} to{' '}
          {c.individual.p_top_memory_above_5_max} at 5 slots and {c.individual.p_top_memory_above_7_min} to{' '}
          {c.individual.p_top_memory_above_7_max} at 7 slots), and all {c.individual.p_top_memory_nearer_opt} sit nearer
          the optimizing rule than the threshold rule; {c.individual.p_top_memory_partly_above} clears the interval at 5
          and 6 slots only, and {c.individual.p_top_memory_below_people} fall below people. With the history prompt,{' '}
          {c.individual.p_top_history_within_010} of {c.individual.p_top_models} sit within 0.10 of the human share at
          all three counts ({c.individual.p_top_history_within_015} within 0.15).
        </p>
        <p className="justify">
          On the rows from round 13 on where the threshold agent predicts, it is right {c.tp_next_choice} of the time.
          At temperature 0, {c.next_choice_within_002} of {c.next_choice_settings} settings score within 0.02 of that
          (range {c.next_choice_worst} to {c.next_choice_best}). With the memory prompt,{' '}
          {c.individual.next_tp_memory.same} of {c.individual.next_tp_memory.n} settings are indistinguishable from the
          threshold agent, {c.individual.next_tp_memory.below} sit below it and {c.individual.next_tp_memory.above} sits
          above it by {c.individual.next_tp_memory.above_diff_max_pts} points on a subset of rows. With the history
          prompt, the best {c.individual.next_tp_history.above} of {c.individual.next_tp_history.n} settings beat the
          threshold agent by {c.individual.next_tp_history.above_diff_min_pts} to{' '}
          {c.individual.next_tp_history.above_diff_max_pts} points (95 percent intervals excluding zero),{' '}
          {c.individual.next_tp_history.same} match it and {c.individual.next_tp_history.below} sit below it.{' '}
          <FigRef id="nextChoice" /> follows the authors&rsquo; Fig. 3C (accuracy by round at <i>M</i> = 12); per-model
          panels of Fig. 3 are in <SecRef id="appendix-panels" />.
        </p>
        <Figure
          id="figure-nextChoice"
          eager
          number={String(figureNo('nextChoice'))}
          caption="Fig. 3C of the paper for every model: accuracy of predicting the next choice of the recorded players, by round, M = 12, temperature 0. Rule agents are scored only on the rows where they predict, models on every row. Black: Workers AI; purple: Perplexity API; solid: memory prompt; dashed: history prompt."
          source="Select the figure to open it at full size. Source: results/three_experiments/figures/fig5_overview.png, data in fig3C_data.csv."
          plates={[
            plate('fig5_overview.png',
            'Small multiples with one panel per model. Each panel plots next-choice accuracy by round for the model with the memory and the history prompt, next to the four rule agents.'),
          ]}
        />

        <Heading id="convergence" />
        <p className="justify">
          With the memory prompt, {c.memory_converge_2015} of {c.memory_converge_2015_decided} non-preliminary settings
          converge across the 2015 cells, at 2015 <i>N</i> = 24 in {c.memory_2015_n24_min} to {c.memory_2015_n24_max}{' '}
          rounds ({c.memory_2015_n24_in_band} inside 20 to 30) and at <i>N</i> = 48 in {c.memory_2015_n48_min} to{' '}
          {c.memory_2015_n48_max} rounds, just below the 20-round floor ({c.memory_converge_everywhere} of{' '}
          {c.memory_converge_decided} decided settings converge across all six size-by-set cells once DeepSeek V4.1
          Flash and gpt-oss 120B, whose 2018 <i>N</i> = 48 and 96 cells are preliminary, are excluded). Our optimizing
          agent needs {c.optimize_2015[0]}, {c.optimize_2015[1]} and {c.optimize_2015[2]} rounds at <i>N</i> = 24, 48
          and 96, our threshold agent {c.threshold_2015[0]}, {c.threshold_2015[1]} and {c.threshold_2015[2]} when seeded
          (because the 12 seed rounds count toward total rounds and recorded 2015 memories start mixed below 8 of 12
          slots, probabilistic sampling breaks symmetry more slowly than in the paper&rsquo;s unseeded protocol).{' '}
          {c.memory_never_converge.join(' and ')} never converged with the memory prompt. With the history prompt,{' '}
          {c.history_not_converging_somewhere} of {c.history_converge_decided} decided settings leave at least one of
          the six size-by-set cells with fewer than half of the games converged, and history is slower than memory in{' '}
          {c.history_slower_n} of {c.history_slower_of} comparable models (GPT-6 Luna with low reasoning is the
          exception). Only {c.rounds_three_sizes_names.join(', ')} is inside 20 to 30 rounds at all three sizes, and it
          tips at {c.rounds_three_sizes_cm.join(', ')} committed (<SecRef id="critical-mass" />).
        </p>
        <Figure
          id="figure-convergence"
          eager
          number={String(figureNo('convergence'))}
          caption="Mean round of first convergence with one standard deviation, by network size (circle 24, triangle 48, square 96 players), in the layout of the authors' Fig. 4A. (A1) The paper's unseeded protocol for the rule agents; (A2, A3) every agent seeded with the first 12 rounds of the 2015 or the 2018 games. Rows are labeled; black is Workers AI, purple Perplexity; open markers: history prompt. The column on the right gives converged / played games at N = 24, 48 and 96. No marker when fewer than half of the games converged. The table counts a game that did not converge as round 76."
          source="Select the figure to open it at full size. Source: results/three_experiments/figures/fig6_convergence.png, data in fig4A_data.csv."
          plates={[
            plate('fig6_convergence.png',
            'Three panels of mean round to initial convergence by agent and network size: the paper protocol for the rule agents, then agents seeded with the 2015 and the 2018 human games, rule agents and models, with a green band for people.'),
          ]}
        />

        <Heading id="critical-mass" />
        <p className="justify">
          In the paper&rsquo;s design (24 players, <i>k</i> committed, 40 rounds), {c.memory_cm_in_band} of{' '}
          {c.headline_memory} memory-prompt settings tip strictly inside 20 to 25 percent unrounded (Llama 3.3 70B and
          Claude Haiku 5.5 sit just above 0.25 at {c.cm_boundary_raw.llama33_memory} and{' '}
          {c.cm_boundary_raw.haiku_memory}; {c.memory_cm_in_band_loose} sit within 0.05); the{' '}
          {c.memory_cm_flip_count} settings that flip do so between {c.memory_cm_min} and {c.memory_cm_max}. The
          optimizing agent tips at {c.optimize_cm}, the threshold agent at {c.threshold_cm}. With the history prompt,{' '}
          {c.history_cm_above_band} of {c.headline_history} settings tip above 0.25 unrounded or not at all (
          {c.history_cm_ge30_or_no_flip} at 0.30 or higher, {c.history_cm_no_flip} never flip), and{' '}
          {c.history_cm_in_band} sits strictly inside 20 to 25 percent unrounded (the closest is GPT-6 Luna with low
          reasoning at {c.cm_boundary_raw.luna_reason_history}, 0.25 rounded, which has no choice-probability estimates
          and no temperature-0 replay). In the 2018 design (18 learners + <i>k</i>, tested up to <i>k</i> = 12 or
          committed share 0.40), cells that never cross 0.5 are shown as &gt;0.40.{' '}
          {c.settings_in_band_all_four === 0
            ? 'No setting is inside the human range on rounds at all three sizes and on critical mass together.'
            : ''}
        </p>
        <Figure
          id="figure-criticalMass"
          eager
          number={String(figureNo('criticalMass'))}
          caption="Critical mass in two designs. (B1) The paper's design: every learner holds a full memory of one name and k of 24 players always write another. The vertical axis is the final share of learners using the new name, as in the authors' Fig. 4B. The green band is 20 to 25 percent. Rule agents keep their shapes; models are circles. (B2) The 2018 design: 18 learners seeded from recorded players play to convergence, then k committed players join; the curve is the share of games in which most learners adopt the new name within 40 rounds."
          source="Select a figure to open it at full size. Source: results/three_experiments/figures/fig7_critical_mass.png and fig7b_critical_mass_2018.png, data in fig4B_data.csv."
          plates={[
            plate('fig7_critical_mass.png',
            'Design B1. One small panel per model of the final share of learners on the committed players name by committed share, next to four rule agents, with a green band for people.'),
            plate('fig7b_critical_mass_2018.png',
            'Design B2. One small panel per model of the share of games that flip in the 2018 design by committed share, next to four rule agents.'),
          ]}
        />

        <Heading id="robustness" />
        <p className="justify">
          We tested five perturbations on GPT-6 Luna (no reasoning, Perplexity API, same seeds and pairing stream as the
          main runs): a reworded and reordered prompt without the words &ldquo;naming game&rdquo; (paraphrase), the same
          paraphrase with the base prompt&rsquo;s opening sentence &ldquo;You are one player in a naming game.&rdquo;
          restored (label control), neutral 4- to 5-letter pseudo-words in place of real first names (keeping the base
          system prompt), and temperatures 0 and 0.5. The main system prompt of every main run contains the phrase
          &ldquo;naming game&rdquo; in its first sentence, so the label control separates that label from prompt wording.
        </p>
        <p className="justify">
          Across all five variants, {c.robustness.conv_converged} of {c.robustness.conv_games} convergence games
          converged (2015 seeds, <i>N</i> = 24 and 48, 12 games per cell), and every unpaired 95 percent difference
          interval for median and mean round against all 24 baseline games contains zero; under a paired same-seed
          bootstrap across the {c.robustness.conv_same_cells} cells, {c.robustness.conv_same_med_zero_n} of{' '}
          {c.robustness.conv_same_cells} median-round intervals still contain zero while{' '}
          {c.robustness.conv_same_mean_excl0} of {c.robustness.conv_same_cells} mean-round intervals show small shifts
          that leave memory fast and history slower in every variant. On the 2,000-row temperature-0 replay, paraphrase and neutral names move
          next-choice accuracy by at most {c.robustness.replay_max_shift_pts} percentage points, and agreement with the
          threshold agent stays between {c.robustness.replay_eq_min_pct} and {c.robustness.replay_eq_max_pct} percent.
          With neutral names, the model never returned an original real first name ({c.robustness.names_real_replies}{' '}
          real-name replies across all files; {c.robustness.names_outside_conv} replies outside the token set during
          convergence, 0 in critical mass and replay). Temperatures 0 and 0.5 stay close to temperature 1 except a small
          upward shift on the memory majority flip share at temperature 0 ({c.robustness.temp0_mem_maj_diff}).
        </p>
        <p className="justify">
          In the 2018 critical-mass design (<TabRef id="robustness" />), on 8 games of one model, the memory-prompt
          paraphrase without the label shifts the flip curve earlier by roughly half to one committed player (about 0.01
          to 0.02 in tipping fraction: mean flip-share difference {c.robustness.paraphrase_mem_strict_diff} strict and{' '}
          {c.robustness.paraphrase_mem_maj_diff} majority; tipping fraction {c.robustness.paraphrase_mem_tip_strict}{' '}
          strict and {c.robustness.paraphrase_mem_tip_maj} majority against baseline {c.robustness.base_mem_tip}).
          Restoring the single &ldquo;naming game&rdquo; sentence in the label control returns the memory-prompt mean
          flip share to the baseline ({c.robustness.label_mem_strict_diff} strict, {c.robustness.label_mem_maj_diff}{' '}
          majority; tipping {c.robustness.label_mem_tip_strict} strict, {c.robustness.label_mem_tip_maj} majority), and
          lowers the flip share against the unlabeled paraphrase under paired same-seed bootstrap (
          {c.robustness.label_vs_paraphrase_mem_strict} strict, {c.robustness.label_vs_paraphrase_mem_maj} majority,
          both intervals excluding zero). Per committed count <i>k</i>, a small wording trace remains under majority
          (at <i>k</i> = 5, label control flips 3 of 8 vs paraphrase 4 of 8 and baseline 0 of 12, while at <i>k</i> = 6
          it flips 5 of 8 vs baseline 10 of 12 and paraphrase 8 of 8; strict returns <i>k</i> = 5 to 0 of 8). Under the
          history prompt, both the baseline and all variants rarely flip (label control difference{' '}
          {c.robustness.label_hist_strict_diff} strict, {c.robustness.label_hist_maj_diff} majority).
        </p>
        <p className="justify">
          A separate recognition probe asked four Perplexity models (GPT-6 Luna, Claude Haiku 5.5, Gemini 3.5 Flash
          Lite, GLM 5.3 Flash) three questions on both the original and paraphrased descriptions (
          {c.robustness.probe_replies} replies in all). GPT-6 Luna, Haiku 5.5 and GLM 5.3 Flash answered
          &ldquo;partly&rdquo; (with {c.robustness.luna_paraphrase_q1_yes} &ldquo;yes&rdquo; from GPT-6 Luna on
          paraphrase) and never asserted a source paper. Only Gemini answered &ldquo;yes&rdquo; on every recognition
          item ({c.robustness.gemini_q1_yes} of 10) and named a source every time ({c.robustness.gemini_q2_yes} of 10),
          citing other papers in {c.robustness.gemini_q2_other_sources} cases and Centola and Baronchelli (2015) once;
          across all {c.robustness.probe_q12_replies} recognition and source replies, that single reply is the only
          attribution to the actual authors ({c.robustness.probe_source_hits} of {c.robustness.probe_q12_replies}).
        </p>
        <TableBlock
          id="robustness"
          className="wide"
          label="Robustness checks on critical mass for GPT-6 Luna, scrolls sideways"
          caption={
            <>
              Critical-mass robustness checks for GPT-6 Luna (no reasoning), 2018 design (18 learners, 8 variant games
              against 12 baseline games). Differences are variant minus baseline mean flip share over the 10{' '}
              <i>k</i> points with 95 percent unpaired bootstrap intervals (2,000 resamples); baseline memory tipping
              fraction is {c.robustness.base_mem_tip}. History-prompt tipping is n/a where the curve does not cross 0.5,
              and [n/a] where fewer than 95 percent of resamples cross 0.5.
            </>
          }
        >
          <RobustnessTable labelledby="caption-table-robustness" />
        </TableBlock>
      </section>

      {/* 4 */}
      <section aria-labelledby="caveats">
        <Heading id="caveats" />
        <p className="justify">
          <span className="runin">Cells that never converge.</span> A cell with no converged game means &ldquo;not shown
          to converge under this prompt and parser&rdquo;. The files hold no reply text, so a model that does not settle
          and a model whose answers the parser does not read cannot be told apart from them; fallback shares are below
          0.03 percent for the cells concerned. Medians count a game that did not converge by round 75 as 76 and show it
          as &gt;75.
        </p>
        <p className="justify">
          <span className="runin">Two providers, two stacks, and replay subsets.</span> The {nWorkers} Workers AI models
          and the {nPplx} Perplexity models differ in more than weights: reply caps, reasoning settings and sampler
          defaults are the provider&rsquo;s own, and the Perplexity API gives no log-probabilities, so their{' '}
          <i>P</i>(top name) cells are empty. The table PDF shows them on separate pages. Five Perplexity labels (Claude
          Haiku 5.5, GLM 5.3 Flash, GPT-6 Luna with none and with low reasoning, and Gemini 3.5 Flash Lite) play the
          full plan; Claude Sonnet 5.5 plays a small one (1 to 8 games per cell, counts in every cell). All four
          non-reasoning Perplexity models except Sonnet 5.5 are replayed on every recorded row; Sonnet 5.5 rests on a
          random 5,000 prompts per prompt type, four Workers AI models ({c.workers_subset_models.join(', ')}) were also
          replayed on row subsets, and GPT-6 Luna with low reasoning has no temperature-0 replay because the API allows
          only temperature 1 with reasoning on. In temperature-0 replay, Claude Haiku 5.5 falls back on{' '}
          {c.haiku_replay_fallbacks.memory.rows} memory rows ({c.haiku_replay_fallbacks.memory.pct} percent) and{' '}
          {c.haiku_replay_fallbacks.history.rows} history rows ({c.haiku_replay_fallbacks.history.pct} percent),
          lowering its accuracy on those rows.
        </p>
        <p className="justify">
          <span className="runin">
            One-round games at <i>N</i> = 24.
          </span>{' '}
          Of the {c.all_games_n24} convergence games played at <i>N</i> = 24 across both providers,{' '}
          {c.all_one_round_games} ended after one round because the 12 seed rounds had already left a group agreeing:{' '}
          {c.perplexity_one_round_games} of {c.perplexity_games_n24} Perplexity games and {c.workers_one_round_games} of{' '}
          {c.workers_games_n24} Workers AI games ({c.set2015_one_round_games} of {c.set2015_games_n24} on 2015 seeds and{' '}
          {c.set2018_one_round_games} of {c.set2018_games_n24} on 2018 seeds). The files are consistent; whether such
          games make sense is a modeling question. Read the <i>N</i> = 24 medians with this in mind. No game at{' '}
          <i>N</i> = 48 or 96 ended that way.
        </p>
        <p className="justify">
          <span className="runin">Rule agents under seeding.</span> With the paper&rsquo;s unseeded protocol the threshold
          agent converges inside the human range. Seeded with 12 recorded rounds it is slower in our simulation, and many
          games do not converge within 75 rounds, because the 12 seed rounds already count in total rounds and recorded
          2015 memories start mixed below the 8-of-12 lock-in cutoff. We report both protocols; the optimizing agent is
          the one with random ties, as the paper&rsquo;s text says.
        </p>
        <p className="justify">
          <span className="runin">Prompt label and sampling.</span> The main system prompt contains the words
          &ldquo;naming game&rdquo; in its first sentence; the robustness checks (<SecRef id="robustness" />) show that
          on GPT-6 Luna this label shifts the memory-prompt critical mass by roughly half to one committed player
          without changing convergence or the memory-versus-history gap. Next-choice replays are at temperature 0 and
          games at temperature 1; cells with few games lean toward fast games, because fast games finish first. The
          history prompt is our own design, not one used by the authors.
        </p>
      </section>

      {/* 5 */}
      <section aria-labelledby="discussion">
        <Heading id="discussion" />
        <p className="justify">
          The memory format decides which level looks human. Shown the 12 remembered names, models choose like the
          optimizing rule at 5 to 7 slots ({c.individual.p_top_memory_above_hi} of {c.individual.p_top_models} open
          models with choice-probability estimates above the human interval and nearer Optimize than the threshold
          agent), yet their groups converge near the human pace ({c.memory_converge_2015} of{' '}
          {c.memory_converge_2015_decided} non-preliminary settings converge across the 2015 cells, median{' '}
          {c.memory_2015_n24_min} to {c.memory_2015_n24_max} rounds at <i>N</i> = 24 and {c.memory_2015_n48_min} to{' '}
          {c.memory_2015_n48_max} at <i>N</i> = 48; {c.memory_converge_everywhere} of {c.memory_converge_decided} across
          all six size-by-set cells) and tip near the human committed share ({c.memory_cm_in_band} of{' '}
          {c.headline_memory} inside 20 to 25 percent unrounded, {c.memory_cm_in_band_loose} within 0.05). A
          group-level comparison alone would miss that the choice rule underneath is optimizer-like.
        </p>
        <p className="justify">
          Shown their own history of rounds, several models move close to people at the individual level (
          {c.individual.p_top_history_within_010} of {c.individual.p_top_models} within 0.10 at 5 to 7 slots, and the
          best {c.individual.next_tp_history.above} of {c.individual.next_tp_history.n} beating the threshold agent on
          next choice by {c.individual.next_tp_history.above_diff_min_pts} to{' '}
          {c.individual.next_tp_history.above_diff_max_pts} points), yet groups move away from people: history is slower
          than memory in {c.history_slower_n} of {c.history_slower_of} comparable models and needs a critical mass above
          0.25 unrounded or never flips in {c.history_cm_above_band} of {c.headline_history} settings. The lone
          group-level exception, GPT-6 Luna with low reasoning, has no choice-probability estimates and no temperature-0
          replay, so its individual choice is untested. Neither format reproduces both levels at once.
        </p>
        <p className="justify">
          Three questions stay open. Whether seeded or unseeded convergence is the better benchmark for language models
          remains an open methodological choice (<SecRef id="convergence" />). Whether games that end after one round at{' '}
          <i>N</i> = 24 make sense is a modeling question (<SecRef id="caveats" />). And a cell with no converged game
          cannot say whether a model fails to settle or its answers are not read by the parser. Every cell can be
          checked: the table is rebuilt from the raw game files and is written only when it agrees with them.
        </p>
      </section>

      {/* Appendices */}
      <section aria-labelledby="appendix-modal">
        <Heading id="appendix-modal" />
        <p className="justify">
          Workers AI stopped before the history-prompt plans of GLM 4.7 Flash and Llama 3.1 8B were done. The missing
          games ran on Modal with the same seeds. It is another stack (other weights build, sampler defaults and chat
          template), so these games are in no table and no figure of <SecRef id="results" />; <TabRef id="modal" /> lists them.
        </p>
        <TableBlock
          id="modal"
          className="narrow"
          label="Modal runs, scrolls sideways"
          caption="Games added by Modal runs of the cut-off history prompts, by cell."
          notes={
            <div className="notes">
              <p>
                Games shown here are those Modal added, so the counts are not the full plan of a cell. No Modal game of
                either model converged, and no critical-mass group of GLM 4.7 Flash flipped: the same picture as the
                partial Workers AI cells in <TabRef id="summary" />.
              </p>
            </div>
          }
        >
          <ModalTable labelledby="caption-table-modal" />
        </TableBlock>
      </section>

      <section aria-labelledby="appendix-sonnet">
        <Heading id="appendix-sonnet" />
        <p className="justify">
          Claude Sonnet 5.5 is reported with its fallbacks and left out of the headline counts. It often returns a reply
          the parser cannot read twice, and the game then uses the newest remembered name, which biases it toward
          persistence. By file the fallback share is 1 to 14 percent of its decisions (the history prompt is at the high
          end); every other Perplexity model is at or below 0.02 percent. Its table rows read, memory prompt:{' '}
          {c.sonnet[0].rounds_2015.join(' / ')} rounds at 2015 <i>N</i> = 24, 48, 96 and critical mass {c.sonnet[0].cm};
          history prompt (preliminary, 2 games per rounds cell): {c.sonnet[1].rounds_2015.join(' / ')} rounds and
          critical mass {c.sonnet[1].cm}. Four to eight games per cell with the memory prompt, one or two with the
          history prompt.
        </p>
      </section>

      <section aria-labelledby="appendix-panels">
        <Heading id="appendix-panels" />
        <p className="justify">
          All three panels of the paper&rsquo;s Fig. 3, one model at a time. (A) accuracy by memory size (models at{' '}
          <i>M</i> = 12 and, for the Workers AI models, <i>M</i> = 8 to 20); (B) round by round for rounds 2 to 12, the
          share of the name distribution outside the three most frequent names next to the share of memory slots they
          hold and what people did (only where the API saves early-round log-probabilities); (C) accuracy by round at{' '}
          <i>M</i> = 12. Open markers and dashes: history prompt. Small crosses: the model on the rows where the
          threshold agent predicts.
        </p>
        <p className="print-note">The panels are in the web version of this article and are not reproduced in print.</p>
        {models.map((m, i) => {
          const panelCaption = (() => {
            if (m.label === 'glm-5.3' || m.label === 'inkling-2-small') {
              return `Fig. 3 of the paper for ${m.name}, temperature 0, memory prompt only (no log-probabilities).`
            }
            if (m.label === 'gpt-6-luna-reason') {
              return `Fig. 3 of the paper for ${m.name}: no temperature-0 replay (API requires temperature 1 with reasoning enabled); rule agents shown for reference.`
            }
            if (m.label === 'glm-4.7-flash') {
              return `Fig. 3 of the paper for ${m.name}, temperature 0, both prompts (Panel B shows memory-prompt early-round log-probabilities only).`
            }
            if (m.label === 'llama-3.1-8b-fp8') {
              return `Fig. 3 of the paper for ${m.name}, temperature 0, both prompts (no early-round log-probabilities saved for Panel B).`
            }
            if (m.label === 'qwen2.5-coder-32b') {
              return `Fig. 3 of the paper for ${m.name}, temperature 0, both prompts (no log-probabilities saved for Panel B; Table 2 P(top name) uses 20 temperature-1 samples).`
            }
            return `Fig. 3 of the paper for ${m.name}, temperature 0, both prompts.`
          })()
          return (
            <Figure
              key={m.label}
              id={`figure-panel-${m.label}`}
              className="screen-only"
              number={`C${i + 1}`}
              caption={panelCaption}
              source={`Source: results/three_experiments/figures/fig5_${m.label}.png.`}
              plates={[
                plate(
                  `fig5_${m.label}.png`,
                  `Three panels for ${m.name}: next-choice accuracy by memory size, the share of names outside the top three by round, and accuracy by round, each next to the four rule agents.`,
                ),
              ]}
            />
          )
        })}
      </section>

      <section aria-labelledby="references">
        <Heading id="references" />
        <ol className="refs">
          {REFERENCES.map((r) => (
            <li key={r.id} id={`ref-${r.id}`}>
              {curly(r.authors)} ({r.year}). {r.title}. <i>{r.venue}</i> {r.detail.replaceAll('-', '\u2011')}.{' '}
              <a className="doi" href={`https://doi.org/${r.doi}`}>
                https://doi.org/{r.doi}
              </a>
            </li>
          ))}
        </ol>
      </section>
    </main>
  )
}
