import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { resolve as path } from 'node:path'
import { setTimeout as wait } from 'node:timers/promises'
import { JSDOM } from 'jsdom'
import { link, resolve } from '../src/router/index.ts'
import { dialogue } from '../src/components/logs/steps.ts'

const config = 'a & b'
const run = {
  models: { INFERENCE_LLM: 'model-a', EMBEDDER: 'model-b' },
  preset: 'Example', config_name: config, config, judge: 'Luna', judge_description: 'openai/gpt-6-luna', description: 'First line\nSecond line', mean: 0.5, index_done: true, index: { requests: 0 },
  cells: {
    0: { has_answer: true, score: null },
    1: { has_answer: true, score: { actual: 0, maximum: 2 }, has_log: true },
    2: { has_answer: true, score: { actual: 1, maximum: 1 } },
  },
}
const tooltipLines = ['Preset: Example', 'Generation: model-a', 'Embedder: model-b',
  'Config: ' + config, ...run.description.split('\n'), 'Judged by ' + run.judge_description]
const data = { schema_version: 2,
  tooltip_labels: { preset: 'Preset', config: 'Config', judge: 'Judged by', INFERENCE_LLM: 'Generation', EMBEDDER: 'Embedder' }, dataset: 'Example', question_count: 3, rubric_questions: [0, 1], questions: [0,1,2],
  config_groups: { Dense: [config], Graph: ['second'] }, runs: [
  run, { ...run, config: 'second', description: null, cells: { 1: run.cells[1] } },
] }

test('round trip, sparse results and invalid selections', () => {
  assert.deepEqual(resolve(data, link('results', run, 0)), { tab: 'results', run, question: 0 })
  assert.equal(resolve({ ...data, questions: [] }, '').tab, 'indexing')
  assert.equal(resolve(data, '#/results?config=second').question, 1)
  for (const invalid of ['results?question=-1', 'results?config=other', 'results?config=second&question=0',
    'results?question=99', 'indexing?question=1', 'unknown']) {
    assert.ok(resolve(data, '#/' + invalid).error, invalid)
  }
})

function mount(root, hash, load, setup = () => {}) {
  const read = file => readFileSync(path(root, file), 'utf8')
  const dom = new JSDOM(read('index.html'), {
    url: 'https://example.test/bench/' + hash, runScripts: 'outside-only',
  })
  const { window } = dom
  window.HTMLDialogElement.prototype.showModal = function () { this.open = true }
  window.HTMLDialogElement.prototype.close = function () { this.open = false }
  const requests = []
  window.fetch = async (file, options) => {
    requests.push(file)
    return { ok: true, json: () => load(file, options.signal), text: () => load(file) }
  }
  setup(window)
  window.eval(read(window.document.querySelector('script').getAttribute('src')))
  return { window, requests, find: selector => window.document.querySelector(selector) }
}

async function checkConfigHelp(window, icon) {
  const tooltip = () => window.document.querySelector('[role=tooltip]')
  assert.equal(icon.title, '')
  icon.dispatchEvent(new window.MouseEvent('mouseenter'))
  await Promise.resolve()
  assert.deepEqual(Array.from(tooltip().querySelectorAll('strong'), el => el.textContent), ['Example', config])
  assert.equal(tooltip().querySelector('hr + p strong').textContent, config)
  const lines = tooltipLines
  assert.equal(tooltip().querySelector('hr + p > em').textContent, lines.at(-1))
  assert.deepEqual(Array.from(tooltip().querySelectorAll('p'), p => p.textContent), lines)
  icon.dispatchEvent(new window.MouseEvent('mouseleave'))
  await wait(20)
  tooltip().dispatchEvent(new window.MouseEvent('mouseenter'))
  await wait(250)
  const selection = window.getSelection()
  selection.selectAllChildren(tooltip())
  assert.equal(selection.toString(), lines.join(''))
  tooltip().dispatchEvent(new window.MouseEvent('mouseleave'))
  await wait(250)
  assert.equal(tooltip(), null)
}

test('built app renders cells, rejects stale responses and escapes HTML', async () => {
  let release
  const slow = new Promise(done => { release = done })
  const question = { text: 'Question', metadata: { comment: 'Note' }, reference_answers: [],
    rules: {
      a: { rubric: 'Rule', score: -2, comment: 'Penalty' },
      b: { rubric: 'Rule', score: -1 }, c: { rubric: 'Rule', score: 2 }, d: { rubric: 'Rule', score: 1 },
      e: { rubric: 'Optional rule', score: 0 }, f: { rubric: 'Optional rule', score: 0 },
    } }
  const answer = { answer: 'Part', unevaluated_tail: ' tail', prompt: 'Prompt',
    timing: { first_token_offset_ms: 1500 }, usage: { input_tokens: 4321, output_tokens: 0 },
    verdicts: {
      a: { decision: true, confidence: 'high', reasoning: 'Reason' },
      b: { decision: false }, c: { decision: true }, d: { decision: false },
      e: { decision: true }, f: { decision: false },
    } }
  const { window, requests, find } = mount('../static', '', file => {
    if (file === 'api/summary.json') return data
    if (file.includes('questions/')) return question
    if (file.endsWith('/2.json')) return slow
    if (file.endsWith('/1.txt')) return '<img src=x>\nlog'
    if (file.endsWith('/1.json')) return answer
    return { answer: '**hello** <img src=x onerror=alert()>', verdicts: null }
  })
  await wait(10)
  assert.deepEqual(requests, ['api/summary.json', 'api/questions/0.json', 'api/runs/a%20%26%20b/0.json'])
  assert.equal(find('.stack:last-child .markdown strong').textContent, 'hello')
  assert.equal(find('img'), null)
  assert.match(find('.stack:last-child').textContent, /No evaluation/)
  assert.deepEqual(Array.from(window.document.querySelectorAll('.matrix .run-type'), el => el.textContent), ['Dense', 'Graph'])
  assert.equal(find('td.mean').style.backgroundColor, 'rgb(255, 193, 7)')
  assert.equal(find('td.missing a'), null)
  assert.equal(find('[aria-current=true]').textContent.trim(), '—')
  assert.equal(find('a[href$="question=2"]').parentElement.style.backgroundColor, 'rgb(76, 175, 80)')
  find('a[href$="question=2"]').click()
  await wait(20)
  find('a[href$="question=1"]').click()
  await wait(20)
  release({ answer: 'stale' })
  await wait(10)
  assert.equal(find('[aria-current=true]').textContent.trim(), '0/2')
  assert.equal(find('[aria-current=true]').parentElement.style.backgroundColor, 'rgb(244, 67, 54)')
  assert.equal(find('.tail').textContent, ' tail')
  assert.deepEqual(Array.from(window.document.querySelectorAll('.badge'), el =>
    [el.textContent, el.classList.contains('pass'), el.classList.contains('neutral')]), [
    ['Yes', false, false], ['No', true, false], ['Yes', true, false], ['No', false, false],
    ['Yes', false, true], ['No', false, true],
  ])
  assert.equal(find('.timings').previousElementSibling.textContent, 'Generated answer')
  assert.match(find('.ttft').textContent, /End-to-End TTFT:/)
  assert.equal(find('.ttft strong').textContent, '1.500 s')
  assert.deepEqual(Array.from(find('.timings').querySelectorAll('button'), el => el.textContent.trim()),
    ['Waterfall', 'Logs'])
  assert.ok(find('[data-stage=evaluation]'))
  const logButton = find('.timings > button:last-of-type')
  logButton.click()
  await wait(20)
  assert.equal(find('dialog[open] .engine-log').textContent, '<img src=x>\nlog')
  assert.equal(find('dialog img'), null)
  find('dialog button').click()
  await wait(10)
  assert.equal(find('dialog'), null)
  assert.equal(window.document.activeElement, logButton)
  assert.match(find('.rules').textContent, /Penalty/)
  assert.equal(question.metadata.comment, 'Note')
  find('.matrix tbody:last-child tr:last-child a').click()
  await wait(20)
  assert.equal(window.location.hash, link('results', data.runs[1], 1))
  assert.equal(find('.matrix tbody:last-child tr:last-child [aria-current=true]').textContent.trim(), '0/2')
  assert.ok(requests.includes('api/runs/second/1.json'))
  find('nav a').click()
  await wait(20)
  assert.equal(window.location.hash, link('indexing', data.runs[1]))
  find('.index-table tbody tr:first-child a').click()
  await wait(20)
  assert.equal(window.location.hash, link('indexing', run))
  assert.equal(find('.current th a').textContent, config)
  await checkConfigHelp(window, find('.current th .config-help'))
  assert.equal(find('.index-table tbody tr:last-child .config-help'), null)
  window.location.hash = '#/results?config=missing'
  await wait(20)
  assert.match(find('[role=alert]').textContent, /missing/)
  assert.equal(find('.stack'), null)
  window.close()
})

test('bl_medium API opens a direct link', { skip: !process.env.DASHBOARD_URL }, async () => {
  const runId = 'Qwen 3.6 35B/dense'
  const encoded = encodeURIComponent(runId)
  let summary, selectedTTFT
  const { window, requests, find } = mount('../static', '#/results?config=' + encoded + '&question=33',
    async file => {
      const response = await fetch(new URL(file, process.env.DASHBOARD_URL))
      if (file.endsWith('.txt')) return response.text()
      const payload = await response.json()
      if (file === 'api/summary.json') summary = payload
      if (file === 'api/runs/' + encoded + '/33.json') {
        selectedTTFT = payload.timing?.first_token_offset_ms
      }
      return payload
    })
  for (let i = 0; i < 200 && !find('.ttft'); i++) await wait(25)
  assert.equal(find('h1').textContent, 'bl_medium')
  const selectedRun = summary.runs.find(run => run.config === runId)
  const score = selectedRun.cells[33].score
  const runs = new Map(summary.runs.map(run => [run.config, run]))
  const cells = Object.values(summary.config_groups).flat().flatMap(id => Object.values(runs.get(id).cells))
  assert.equal(find('[aria-current=true]').closest('tr').querySelector('.mean').textContent.trim(), selectedRun.mean?.toFixed(3) ?? '—')
  assert.equal(find('[aria-current=true]').textContent.trim(), score ? score.actual + '/' + score.maximum : '—')
  assert.equal(window.document.querySelectorAll('.matrix tbody a').length, cells.length)
  assert.equal(window.document.querySelectorAll('.matrix td.unrated').length, cells.filter(cell => !cell.score).length)
  assert.equal(find('[data-stage=evaluation]').disabled, !selectedRun.cells[33].evaluation)
  for (let i = 0; i < 100 && !find('.index-requests'); i++) await wait(20)
  assert.equal(requests.length, 4)
  assert.match(find('.ttft strong').textContent, /^(—|.*s)$/)
  assert.equal(find('.index-requests tbody').rows.length, selectedRun.cells[33].inference)
  find('.timings > button:last-of-type').click()
  for (let i = 0; i < 100 && !find('.engine-log'); i++) await wait(20)
  assert.match(find('dialog[open] .engine-log').textContent, /started/)
  find('dialog[open] button').click()
  await wait(10)
  find('.index-requests button').click()
  for (let i = 0; i < 100 && !find('dialog .steps'); i++) await wait(20)
  assert.match(find('.toolbar').textContent, /Qwen.*TTFT.*Full duration/)
  assert.deepEqual(Array.from(window.document.querySelectorAll('.role'), el => el.textContent),
    ['system', 'user', 'assistant'])
  assert.deepEqual(requests.slice(5), ['inference/1.json']
    .map(file => 'api/runs/' + encoded + '/33/' + file))
  find('dialog[open] button').click()
  await wait(10)
  find('.table-switch button:last-child').click()
  for (let i = 0; i < 200 && !find('.timing-matrix'); i++) await wait(25)
  const activeTiming = find('.timing-matrix [aria-current=true]')
  assert.equal(activeTiming.textContent.trim(), selectedTTFT == null ? '—' : selectedTTFT > 99000 ? 'X' : String(Math.round(selectedTTFT / 1000)))
  assert.equal(activeTiming.parentElement.title, selectedTTFT == null ? 'No timing' : Number((selectedTTFT / 1000).toFixed(6)) + ' s')
  assert.ok(find('.timing-matrix .index-time'))
  find('nav a').click()
  for (let i = 0; i < 100 && !find('.index-details'); i++) await wait(20)
  assert.equal(find('.requests-heading .number').textContent, runId)
  assert.match(find('.index-details').textContent, /No recorded requests/)
  find('.index-table .current button').click()
  for (let i = 0; i < 100 && !find('dialog .engine-log'); i++) await wait(20)
  assert.match(find('dialog .engine-log').textContent, /index started/)
  find('dialog button').click()
  await wait(20)
  window.location.hash = '#/results?config=None%2Freference_answer%40astra_6_3&question=33'
  for (let i = 0; i < 200 && !find('.rules'); i++) await wait(25)
  const referenceAnswerScore = runs.get('None/reference_answer@astra_6_3').cells[33].score
  assert.equal(find('[aria-current=true]').textContent.trim(), referenceAnswerScore.actual + '/' + referenceAnswerScore.maximum)
  assert.ok(find('.rules tbody tr'))
  find('[data-stage=evaluation]').click()
  for (let i = 0; i < 100 && !find('dialog[open] .steps'); i++) await wait(20)
  assert.doesNotMatch(find('dialog[open]').textContent, /Duration/)
  assert.match(find('dialog .toolbar').textContent, /gpt-/)
  assert.equal(find('dialog select'), null)
  assert.deepEqual(Array.from(window.document.querySelectorAll('.steps .role'), el => el.textContent), ['system', 'user', 'assistant'])
  assert.match(find('.steps button:last-child').textContent, /assistant.*Reply/)
  find('dialog[open] button').click()
  await wait(10)
  assert.deepEqual(requests.slice(-2), ['evaluation.json', 'evaluation/1.json']
    .map(file => 'api/runs/None%2Freference_answer%40astra_6_3/33/' + file))
  window.close()
})

test('JSON dialogue steps toggle between original text and indented JSON', async () => {
  const hash = link('indexing', run) + '&logs=index&request=1&message=4'
  const snapshot = { ...data, runs: [{ ...run, index: { requests: 1 } }] }
  const raw = '{"items":[1,2]}'
  const fenced = '```json\n[1,2]\n```'
  const { window, find } = mount('../static', hash, file => {
    if (file === 'api/summary.json') return snapshot
    if (file.endsWith('/index/pages/0.json')) return { requests: [{}] }
    if (file.endsWith('/index/1.json')) return {
      messages: [{ role: 'tool', content: raw }, { role: 'assistant', content: '{invalid}' },
        { role: 'assistant', content: fenced }],
      choices: 1, reply: { role: 'assistant', content: raw },
    }
    throw new Error(file)
  })
  await wait(20)
  const button = () => find('article button')
  assert.equal(find('article pre').textContent, raw)
  assert.equal(button().textContent, 'Pretty JSON')
  button().click()
  await wait(0)
  assert.equal(find('article pre').textContent, JSON.stringify({ items: [1, 2] }, null, 2))
  assert.equal(button().textContent, 'Original')
  button().click()
  await wait(0)
  assert.equal(find('article pre').textContent, raw)
  button().click()
  await wait(0)
  find('.steps button:nth-child(3)').click()
  await wait(0)
  assert.equal(find('article pre').textContent, fenced)
  button().click()
  await wait(0)
  assert.equal(find('article pre').textContent, JSON.stringify([1, 2], null, 2))
  find('.steps button:nth-child(1)').click()
  await wait(0)
  assert.equal(find('article pre').textContent, raw)
  button().click()
  await wait(0)
  assert.equal(find('article pre').textContent, JSON.stringify({ items: [1, 2] }, null, 2))
  find('.steps button:nth-child(2)').click()
  await wait(0)
  assert.equal(button(), null)
  window.close()
})

test('index-only runs, missing times and recorded requests', async () => {
  const snapshot = { ...data, questions: [], config_groups: { Dense: [config, 'next'] }, runs: [
    { ...run, cells: {}, index: { requests: 0, graph: { nodes: 42, edges: 0 } } },
    { ...run, config: 'next', cells: {}, index_done: false,
      index: { requests: 2, status: 'error', has_log: true, duration_ms: 0,
        started_at: '2026-01-02T03:04:05+03:00', finished_at: null } },
  ] }
  const { window, find, requests } = mount('../static', '', file => {
    if (file === 'api/summary.json') return snapshot
    if (file === 'api/runs/next/index.txt') return '<img src=x>\nend'
    if (file === 'api/runs/next/index/pages/0.json') return { requests: [
      { model: 'test', duration_ms: 1500, ttft_ms: 250, full_duration_ms: 1350, status: 200, input_tokens: 123, output_tokens: 0,
        previews: [{ role: 'system', text: 'System instructions' }, { role: 'user', text: '<img src=x>' },
          { role: 'assistant', text: 'Reply' }, { role: 'tool', text: 'Result' }] }, { unreadable: true },
    ] }
    if (file.endsWith('/index/1.json')) return { messages: [{ role: 'user', content: 'Index this' }],
      choices: 1, reply: { role: 'assistant', content: 'OK' } }
    throw new Error(file)
  })
  await wait(20)
  assert.match(find('.index-details').textContent, /No recorded requests/)
  assert.equal(find('.index-details dl'), null)
  assert.equal(find('.index-details h2'), null)
  assert.equal(find('.requests-heading .number').textContent, run.config)
  assert.ok(find('.index-table button').disabled)
  assert.deepEqual(Array.from(window.document.querySelectorAll(".index-table tbody tr"), row =>
    Array.from(row.querySelectorAll('td')).slice(2, 4).map(cell => cell.textContent)), [["42", "0"], ["—", "—"]])
  assert.equal(requests.length, 1)
  find('.index-table tbody tr:last-child a').click()
  await wait(25)
  assert.equal(window.location.hash, '#/indexing?config=next')
  assert.deepEqual(Array.from(window.document.querySelectorAll('.index-requests .tokens'), el => el.textContent), ['123', '0'])
  assert.deepEqual(Array.from(window.document.querySelectorAll('.role-letter'), el => el.textContent.trim()), ['S', 'U', 'A', 'T'])
  assert.equal(find('.index-requests img'), null)
  assert.equal(find('.request-range'), null)
  find('.index-table .current button').click()
  await wait(20)
  assert.match(find('.current').textContent, /error.*Unconfirmed/)
  assert.match(find('.current').textContent, /0 ms/)
  assert.doesNotMatch(find('.index-details').textContent, /Started|Finished|Duration/)
  assert.equal(find('.engine-log').textContent, '<img src=x>\nend')
  assert.equal(find('.engine-log img'), null)
  find('dialog button').click()
  await wait(10)
  assert.equal(find('dialog'), null)
  find('.index-requests button[data-request="2"]').click()
  await wait(20)
  assert.equal(window.location.hash, '#/indexing?config=next&logs=index&request=2&message=1')
  assert.match(find('dialog [role=alert]').textContent, /Cannot read request 2/)
  const picker = find('dialog select')
  picker.value = '1'
  picker.dispatchEvent(new window.Event('change'))
  await wait(20)
  assert.match(find('.toolbar').textContent, /TTFT 250 ms/)
  assert.match(find('.toolbar').textContent, /Full duration 1.350 s/)
  assert.doesNotMatch(find('.toolbar').textContent, /1.500 s/)
  assert.equal(find('article pre').textContent, 'Index this')
  const select = find('dialog select')
  select.value = '2'
  select.dispatchEvent(new window.Event('change'))
  await wait(10)
  assert.match(find('dialog [role=alert]').textContent, /Cannot read request 2/)
  assert.equal(find('article'), null)
  assert.ok(!requests.some(file => file.endsWith('/index/2.json')))
  assert.equal(requests.filter(file => file.endsWith('/index/pages/0.json')).length, 1)
  window.close()
})

test('thinking fields are displayed before the associated message and tool calls', () => {
  const details = [{ type: 'reasoning.summary', summary: 'Summary' }]
  const steps = dialogue({
    messages: [
      { role: 'assistant', reasoning_content: 'Analysis', content: null,
        tool_calls: [{ id: 'a', name: 'lookup', arguments: {} }] },
      { role: 'tool', content: 'Result', tool_call_id: 'a' },
    ],
    reply: { role: 'assistant', reasoning: 'Reason', thinking: 'Thought',
      reasoning_details: details, content: 'Answer' },
    choices: 1,
  })
  assert.deepEqual(steps.map(step => [step.role, step.name, step.text, step.reply]), [
    ['thinking', 'reasoning_content', 'Analysis', false],
    ['tool call', 'lookup', '{}', false],
    ['tool', 'lookup', 'Result', false],
    ['thinking', 'reasoning', 'Reason', true],
    ['thinking', 'thinking', 'Thought', true],
    ['thinking', 'reasoning_details', JSON.stringify(details, null, 2), true],
    ['assistant', undefined, 'Answer', true],
  ])
  assert.deepEqual(dialogue({ messages: [], choices: 1,
    reply: { role: 'assistant', reasoning: '', reasoning_content: null,
      thinking: null, reasoning_details: [], content: 'Answer' },
  }).map(step => step.role), ['assistant'])
})

test('retry history, tools, stale attempts and non-chat requests', async () => {
  const snapshot = { ...data, runs: [{ ...run, cells: { 0: { ...run.cells[0], inference: 4 } } }] }
  const base = 'api/runs/a%20%26%20b/0/inference'
  let release, pending
  const tools = [{ type: 'function', function: {
    name: 'lookup', description: 'Find a document',
    parameters: { type: 'object', properties: { id: { type: 'integer' } } },
  } }]
  const { window, find, requests } = mount('../static', '', (file, signal) => {
    if (file === 'api/summary.json') return snapshot
    if (file.includes('questions/')) return { text: 'Q', metadata: {}, reference_answers: [], rules: {} }
    if (file.endsWith('/0.json')) return { answer: 'A', verdicts: null, started_at_ms: 10000, timing: { first_token_offset_ms: 2000 } }
    if (file === base + '.json') return { requests: [
      { status: 503, failed: true, archive_name: '000001-first.json.gz', input_tokens: 6000, output_tokens: 0, waterfall: { start_ms: 10500, duration_ms: 1000, ttft_ms: 250 }, previews: [
        { role: 'system', text: 'System' }, { role: 'user', text: '<img src=x>' },
        { role: 'assistant', text: 'Reply' }, { role: 'tool', text: 'Fourth' },
      ] }, { status: 200, archive_name: '000002-second.json.gz', waterfall: { start_ms: 11500, duration_ms: 1000, ttft_ms: null } },
      { status: 200, ttft_ms: 400, full_duration_ms: 2400 }, { status: 200 },
    ] }
    if (file === base + '/1.json') return {
      messages: [{ role: 'developer', content: 'retry me' }], tools, reply: null, choices: 0,
    }
    if (file === base + '/2.json') {
      pending = signal
      return new Promise(done => { release = done })
    }
    if (file === base + '/3.json') return {
      messages: [
        { role: 'custom', content: '<img src=x>\ntext' },
        { role: 'assistant', content: null, tool_calls: [
          { id: 'a', name: 'lookup', arguments: '{"id":7}' },
          { id: 'b', name: 'save', arguments: 'partial{' },
        ] },
        { role: 'tool', tool_call_id: 'a', content: 'result' },
      ],
      reply: { role: 'assistant', content: 'Answer', tool_calls: [
        { id: 'c', name: 'end', arguments: { done: true } },
      ] }, choices: 2,
    }
    if (file === base + '/4.json') return { messages: [], reply: null, choices: 0 }
    throw new Error(file)
  })
  await wait(20)
  assert.equal(requests.length, 4)
  assert.deepEqual(Array.from(find('.index-requests').querySelectorAll('th'), el => el.textContent),
    ['Request', 'Input', 'Output', 'Message 1', 'Message 2', 'Message 3'])
  assert.equal(find('.index-requests tbody').rows.length, 4)
  assert.deepEqual(Array.from(find('.index-requests tbody tr').querySelectorAll('.tokens'), el => el.textContent), ['6000', '0'])
  assert.equal(find('.index-requests .high-tokens').textContent, '6000')
  assert.equal(find('.index-requests img'), null)
  assert.doesNotMatch(find('.index-requests').textContent, /Fourth/)

  const toggle = find('.waterfall-toggle')
  toggle.click()
  await wait(10)
  assert.equal(toggle.getAttribute('aria-pressed'), 'true')
  assert.equal(find('.index-requests'), null)
  assert.equal(find('canvas'), null)
  assert.equal(find('.request-waterfall .request-labels').children.length, 4)
  assert.equal(find('.request-waterfall .bar').style.left, '20%')
  assert.equal(find('.request-waterfall .bar .waiting').style.flexGrow, '250')
  assert.equal(find('.request-waterfall .e2e-marker').style.left, '80%')
  assert.equal(find('.request-waterfall .missing').textContent, 'Timing unavailable')
  toggle.click()
  await wait(10)
  assert.equal(find('.request-waterfall'), null)
  assert.equal(requests.length, 4)
  find('.index-requests button').click()
  await wait(10)
  assert.equal(requests.filter(file => file === base + '.json').length, 1)
  assert.equal(requests.at(-1), base + '/1.json')
  assert.match(find('.toolbar').textContent, /503 Failed/)
  assert.match(find('.toolbar').textContent, /TTFT —\s*Full duration —/)
  assert.equal(find('article pre').textContent, 'retry me')
  assert.deepEqual(Array.from(window.document.querySelectorAll('.steps .role'), el => el.textContent),
    ['developer', 'tools'])
  find('.steps button:last-child').click()
  await wait(5)
  assert.equal(find('article pre').textContent, JSON.stringify(tools, null, 2))
  let copied
  window.document.execCommand = command => {
    assert.equal(command, 'copy')
    copied = find('dialog textarea').value
    return true
  }
  find('.toolbar button[title$=".json.gz"]').click()
  await wait(5)
  assert.equal(copied, 'generated/Example/a & b/requests/infer/0/raw/000001-first.json.gz')
  async function choose(number) {
    const select = find('dialog select')
    select.value = String(number)
    select.dispatchEvent(new window.Event('change'))
    await wait(10)
  }
  const length = window.history.length
  await choose(2)
  assert.equal(find('article'), null)
  assert.equal(find('.toolbar button[title$=".json.gz"]').textContent, 'Copy path')
  find('.toolbar button[title$=".json.gz"]').click()
  await wait(5)
  assert.equal(copied, 'generated/Example/a & b/requests/infer/0/raw/000002-second.json.gz')
  await choose(3)
  assert.match(find('.toolbar').textContent, /TTFT 400 ms/)
  assert.match(find('.toolbar').textContent, /Full duration 2.400 s/)
  assert.ok(pending.aborted)
  release({ messages: [{ role: 'user', content: 'stale' }], choices: 0 })
  await wait(10)
  assert.match(find('dialog').textContent, /first of 2/)
  assert.equal(find('article pre').textContent, '<img src=x>\ntext')
  assert.equal(find('dialog img'), null)
  assert.deepEqual(Array.from(window.document.querySelectorAll('.role'), el => el.textContent),
    ['custom', 'tool call', 'tool call', 'tool', 'assistant', 'tool call'])
  const buttons = window.document.querySelectorAll('.steps button')
  for (const [i, expected] of [[1, '{\n  "id": 7\n}'], [2, 'partial{'], [3, 'result'],
    [4, 'Answer'], [5, '{\n  "done": true\n}']]) {
    buttons[i].click()
    await wait(5)
    assert.equal(find('article pre').textContent, expected)
    if (i === 3) assert.match(find('article').textContent, /lookup.*ID · a/)
    if (i >= 4) assert.match(find('article h3').textContent, /Reply/)
  }
  assert.equal(window.history.length, length)
  assert.equal(window.location.hash, link('results', run, 0) + '&logs=inference&request=3&message=6')
  assert.equal(requests.length, 7)
  await choose(4)
  assert.match(find('dialog').textContent, /No conversation messages/)
  await choose(3)
  assert.equal(find('.steps [aria-current]'), find('.steps button'))
  assert.equal(window.location.hash, link('results', run, 0) + '&logs=inference&request=3&message=1')
  find('.steps button:last-child').click()
  await wait(10)
  window.history.back()
  await wait(30)
  assert.equal(window.location.hash, link('results', run, 0))
  assert.equal(find('dialog'), null)
  assert.equal(window.document.activeElement, find('.index-requests button[data-request="3"]'))
  window.history.forward()
  await wait(30)
  assert.match(find('article h3').textContent, /6.*Reply/)
  assert.equal(requests.filter(path => path.includes('questions/')).length, 1)
  find('dialog').click()
  await wait(30)
  assert.equal(find('dialog'), null)
  window.close()
})

test('log routes validate stage, request count and one-based positions', () => {
  const pipeline = { ...run, index: { requests: 2 }, cells: { 0: { inference: 2, evaluation: 0 } } }
  const snapshot = { ...data, runs: [pipeline] }
  const base = link('results', pipeline, 0)
  const route = { config, question: 0, stage: 'inference', request: 2, message: 3 }
  assert.deepEqual(resolve(snapshot, link('results', pipeline, 0, route)).logs, route)
  assert.deepEqual(resolve(snapshot, base + '&logs=inference').logs, { ...route, request: 1, message: 1 })
  assert.equal(resolve(snapshot, '#/indexing?logs=index&request=2').logs.request, 2)
  for (const suffix of ['logs=index', 'logs=evaluation', 'logs=unknown', 'message=1',
    'logs=inference&request=0', 'logs=inference&request=3', 'logs=inference&message=0',
    'logs=inference&message=1.5', 'logs=inference&request=-1']) {
    const selection = resolve(snapshot, base + '&' + suffix)
    assert.ok(selection.error, suffix)
    assert.equal(selection.logs, undefined)
    assert.equal(selection.question, 0)
  }
  assert.ok(resolve(snapshot, '#/indexing?logs=inference').error)
})

test('direct links fetch only the requested attempt and preserve the result on close', async () => {
  const base = link('indexing', run)
  const deep = base + '&logs=index&request=2&message='
  const snapshot = { ...data, runs: [{ ...run, index: { requests: 2 } }] }
  const { window, find, requests } = mount('../static', deep + '2', file => {
    if (file === 'api/summary.json') return snapshot
    if (file.endsWith('/index/pages/0.json')) return { requests: [{}, { archive_name: '000009-retry.json.gz' }] }
    if (file.endsWith('/index/2.json')) return { messages: [{ role: 'user', content: 'Q' }],
      choices: 1, reply: { role: 'assistant', content: 'A' } }
    throw new Error(file)
  })
  await wait(20)
  assert.equal(find('article pre').textContent, 'A')
  let copied
  Object.defineProperty(window.navigator, 'clipboard', { value: { writeText: async path => { copied = path } } })
  find('.toolbar button[title$=".json.gz"]').click()
  await wait(5)
  assert.equal(copied, 'generated/Example/a & b/requests/index/raw/000009-retry.json.gz')
  assert.equal(find('.toolbar button[title$=".json.gz"]').textContent, 'Copied')
  assert.deepEqual(requests, ['api/summary.json', 'api/runs/a%20%26%20b/index/pages/0.json',
    'api/runs/a%20%26%20b/index/2.json'])
  window.location.hash = deep + '9'
  await wait(20)
  assert.match(find('dialog [role=alert]').textContent, /Message 9/)
  assert.equal(find('article pre'), null)
  find('.steps button').click()
  await wait(10)
  assert.equal(window.location.hash, deep + '1')
  assert.equal(requests.length, 3)
  const length = window.history.length
  find('[aria-label=Close]').click()
  await wait(10)
  assert.equal(window.history.length, length)
  assert.equal(window.location.hash, base)
  assert.equal(find('dialog'), null)
  assert.equal(window.document.activeElement, find('.index-requests button[data-request="2"]'))
  window.close()
})

test('indexing paginates requests and opens the correct attempt on later pages', async () => {
  const snapshot = { ...data, questions: [], runs: [{ ...run, index: { requests: 2001 } }] }
  const base = link('indexing', run)
  const { window, find, requests } = mount('../static', base, file => {
    if (file === 'api/summary.json') return snapshot
    const page = file.match(/\/index\/pages\/(\d+)\.json$/)
    if (page) {
      const offset = Number(page[1])
      return { requests: Array.from({ length: Math.min(1000, 2001 - offset) }, (_, i) =>
        ({ input_tokens: 5000 + offset + i, output_tokens: 5001 - i,
          previews: [{ role: 'user', text: 'Message ' + (offset + i) }] })) }
    }
    const detail = file.match(/\/index\/(\d+)\.json$/)
    if (detail) return { messages: [{ role: 'user', content: 'Request ' + detail[1] }], choices: 0 }
    throw new Error(file)
  })
  const tableRows = () => window.document.querySelectorAll('.index-requests tbody tr')
  await wait(100)
  assert.equal(tableRows().length, 1000)
  assert.deepEqual(Array.from(tableRows()[0].querySelectorAll('.tokens'), cell => cell.classList.contains('high-tokens')), [false, true])
  assert.deepEqual(Array.from(tableRows()[1].querySelectorAll('.tokens'), cell => cell.classList.contains('high-tokens')), [true, false])
  assert.deepEqual(Array.from(find('.request-range select').options, option => option.textContent.trim()),
    ['0–999', '1000–1999', '2000–2000'])
  const range = find('.request-range select')
  range.value = '1000'
  range.dispatchEvent(new window.Event('change'))
  await wait(100)
  assert.equal(tableRows().length, 1000)
  assert.equal(find('.index-requests button').dataset.request, '1001')
  assert.equal(find('.message-text').textContent, 'Message 1000')
  find('.index-requests button').click()
  await wait(100)
  assert.equal(window.location.hash, base + '&logs=index&request=1001&message=1')
  assert.equal(find('dialog article pre').textContent, 'Request 1001')
  assert.equal(find('dialog select[aria-label="Select request"]').options.length, 1000)
  const modalRange = find('dialog .request-range select')
  modalRange.value = '2000'
  modalRange.dispatchEvent(new window.Event('change'))
  await wait(100)
  assert.equal(find('dialog article pre').textContent, 'Request 2001')
  assert.equal(tableRows().length, 1)
  find('dialog button').click()
  await wait(50)
  assert.equal(find('.request-range select').value, '2000')
  assert.equal(find('.index-requests button').dataset.request, '2001')
  assert.deepEqual(requests.filter(file => file.includes('/pages/')).map(file => file.split('/').pop()),
    ['0.json', '1000.json', '2000.json'])
  window.location.hash = base + '&logs=index&request=2&message=1'
  await wait(100)
  assert.equal(find('dialog article pre').textContent, 'Request 2')
  assert.equal(find('.request-range select').value, '0')
  window.close()
})

test('timings table shows TTFT, medians and an independent index duration scale', async () => {
  const snapshot = { ...data, config_groups: { ...data.config_groups, Other: ['third'], Comparison: ['third', config] }, runs: [
    { ...run, index: { requests: 0, duration_ms: 99_000 } },
    { ...run, config: 'third', description: 'Third description', judge: 'Astra', judge_description: 'openai/gpt-6.3-astra' },
    { ...data.runs[1], index: { requests: 0, duration_ms: 1_234_567.89 } },
  ] }
  const { window, find, requests } = mount('../static', '', file => {
    if (file === 'api/summary.json') return snapshot
    if (file === 'api/timings.json') return { runs: {
      [config]: { 0: 400, 1: 2600, 2: null },
      second: { 1: 100999 },
      third: { 0: 12000, 1: 400, 2: 2600 },
    } }
    if (file.includes('questions/')) return { text: 'Q', metadata: {}, reference_answers: [], rules: {} }
    return { answer: 'A', verdicts: null, timing: { first_token_offset_ms: 0 } }
  })
  await wait(20)
  const [first, next] = window.document.querySelectorAll('.matrix .config-help')
  first.dispatchEvent(new window.MouseEvent('mouseenter'))
  await Promise.resolve()
  assert.equal(find('[role=tooltip] strong').textContent, 'Example')
  first.dispatchEvent(new window.MouseEvent('mouseleave'))
  next.dispatchEvent(new window.MouseEvent('mouseenter'))
  await Promise.resolve()
  assert.equal(window.document.querySelectorAll('[role=tooltip]').length, 1)
  assert.equal(find('[role=tooltip] hr + p > em').textContent, 'Judged by openai/gpt-6.3-astra')
  await wait(250)
  assert.equal(find('[role=tooltip] hr + p > em').textContent, 'Judged by openai/gpt-6.3-astra')
  await checkConfigHelp(window, first)
  assert.equal(requests.includes('api/timings.json'), false)
  find('.table-switch button:last-child').click()
  await wait(30)
  const headers = Array.from(window.document.querySelectorAll('.matrix th'), el => el.textContent.trim())
  assert.deepEqual(headers.slice(0, 5), ['Preset', 'Type', 'Config', 'Index', 'Median'])
  const rows = window.document.querySelectorAll('.matrix tbody tr')
  assert.equal(rows.length, 5)
  await checkConfigHelp(window, rows[0].querySelector('.config-help'))
  assert.equal(rows[3].querySelector('.pipeline').outerHTML, rows[2].querySelector('.pipeline').outerHTML)
  assert.equal(rows[4].querySelector('.pipeline').outerHTML, rows[0].querySelector('.pipeline').outerHTML)
  assert.equal(rows[0].querySelector('.mean').textContent.trim(), '1.50')
  assert.equal(rows[0].querySelector('.mean').title, '1.5 s')
  assert.equal(rows[1].querySelector('.mean').textContent.trim(), '—')
  assert.equal(rows[2].querySelector('.mean').textContent.trim(), '6.20')
  assert.equal(rows[0].querySelector('.index-time').textContent.trim(), '99')
  assert.equal(rows[0].querySelector('.index-time').title, '99 s')
  assert.equal(rows[1].querySelector('.index-time').textContent.trim(), '1235')
  assert.equal(rows[1].querySelector('.index-time').title, '1234.56789 s')
  assert.equal(find('.timing-matrix col.question-column').span, 3)
  assert.equal(rows[0].querySelector('.index-time').style.backgroundColor, 'rgb(76, 175, 80)')
  assert.equal(rows[1].querySelector('.index-time').style.backgroundColor, 'rgb(244, 67, 54)')
  assert.equal(rows[0].querySelector('a').textContent.trim(), '0')
  assert.equal(rows[0].querySelector('a').parentElement.title, '0.4 s')
  assert.equal(rows[0].querySelector('a[href$="question=1"]').textContent.trim(), '3')
  assert.match(rows[0].querySelector('a[href$="question=1"]').title, /2\.6 s$/)
  assert.equal(rows[0].querySelector('a').parentElement.style.backgroundColor, 'rgb(76, 175, 80)')
  assert.equal(rows[1].querySelector('a').parentElement.style.backgroundColor, 'rgb(244, 67, 54)')
  assert.equal(rows[1].querySelector('a').parentElement.title, '100.999 s')
  assert.equal(rows[0].querySelector('a[href$="question=2"]').parentElement.className, 'unrated')
  rows[1].querySelector('a').click()
  await wait(20)
  assert.equal(find('[aria-current=true]').textContent.trim(), 'X')
  find('.table-switch button:first-child').click()
  await wait(10)
  assert.equal(find('.index-time'), null)
  assert.equal(find('[aria-current=true]').textContent.trim(), '0/2')
  const qualityRows = window.document.querySelectorAll('.matrix tbody tr')
  assert.equal(qualityRows.length, 5)
  assert.equal(qualityRows[3].querySelector('.pipeline').outerHTML, qualityRows[2].querySelector('.pipeline').outerHTML)
  assert.equal(qualityRows[4].querySelector('.pipeline').outerHTML, qualityRows[0].querySelector('.pipeline').outerHTML)
  find('.table-switch button:last-child').click()
  await wait(10)
  assert.equal(requests.filter(file => file === 'api/timings.json').length, 1)
  window.close()
})


test('median TTFT allows up to ten percent missing rubric timings', async () => {
  const questions = Array.from({ length: 11 }, (_, i) => i)
  const snapshot = { ...data, questions, question_count: questions.length,
    rubric_questions: questions.slice(0, 10) }
  const { window, find } = mount('../static', '', file => {
    if (file === 'api/summary.json') return snapshot
    if (file === 'api/timings.json') return { runs: {
      [config]: [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, null],
      second: [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000],
    } }
    if (file.includes('questions/')) return { text: 'Q', metadata: {}, reference_answers: [], rules: {} }
    return { answer: 'A', verdicts: null }
  })
  await wait(20)
  find('.table-switch button:last-child').click()
  await wait(30)
  assert.deepEqual(Array.from(window.document.querySelectorAll('.matrix td.mean'),
    cell => cell.textContent.trim()), ['4.00', '—'])
  window.location.hash = '#/pareto'
  await wait(30)
  const dots = window.document.querySelectorAll('svg circle')
  assert.equal(dots.length, 1)
  assert.equal(dots[0].parentElement.getAttribute('href'), link('results', run))
  window.close()
})

test('inference requests tab lists questions and returns from the log viewer', async () => {
  const snapshot = { ...data, runs: [{ ...run, cells: {
    0: { inference: 1 }, 1: { inference: 2 },
  } }] }
  const base = link('indexing', run)
  const { window, find } = mount('../static', base, file => {
    if (file === 'api/summary.json') return snapshot
    if (file.endsWith('/inference/pages/0.json')) return { requests: [
      { question: 0, number: 1, input_tokens: 10 },
      { question: 1, number: 1, input_tokens: 20 },
      { question: 1, number: 2, output_tokens: 30 },
    ] }
    if (file.endsWith('/1/inference.json')) return { requests: [{}, {}] }
    if (file.endsWith('/1/inference/2.json')) return {
      messages: [{ role: 'user', content: 'Second request' }], choices: 0,
    }
    throw new Error(file)
  })
  await wait(20)
  find('.request-tabs a[href$="requests=inference"]').click()
  await wait(25)
  assert.equal(find('.request-tabs a[aria-current]').textContent, 'Inference LLM requests')
  assert.deepEqual(Array.from(window.document.querySelectorAll('.index-requests tbody tr td:first-child'),
    cell => cell.textContent), ['0', '1', '1'])
  find('button[data-question="1"][data-request="2"]').click()
  await wait(25)
  assert.equal(find('dialog article pre').textContent, 'Second request')
  assert.equal(window.location.hash, base + '&requests=inference&question=1&logs=inference&request=2&message=1')
  find('dialog button').click()
  await wait(25)
  assert.equal(window.location.hash, base + '&requests=inference')
  assert.equal(find('dialog'), null)
  assert.equal(window.document.activeElement, find('button[data-question="1"][data-request="2"]'))
  window.close()
})


test('indexing waterfall uses elapsed time, draws TTFT and handles missing timing', async () => {
  const snapshot = { ...data, runs: [{ ...run, index: { requests: 2001 } }] }
  const base = link('indexing', run, undefined, undefined, 'waterfall')
  let plotTop = 0
  let plotWidth = 100
  const rectangles = []
  const { window, find, requests } = mount('../static', base, file => {
    if (file === 'api/summary.json') return snapshot
    if (file.endsWith('/index/waterfall.json')) return { requests: [
      { number: 2, start_ms: 0, duration_ms: 1000, ttft_ms: 250 },
      { number: 1, start_ms: 500, duration_ms: 500, ttft_ms: null },
      ...Array.from({ length: 1998 }, (_, index) =>
        ({ number: index + 3, start_ms: 900, duration_ms: 100, ttft_ms: null })),
    ], skipped: 1 }
    throw new Error(file)
  }, window => {
    window.innerHeight = 100
    window.requestAnimationFrame = draw => window.setTimeout(draw, 0)
    window.cancelAnimationFrame = frame => window.clearTimeout(frame)
    window.ResizeObserver = class { observe() {} disconnect() {} }
    window.HTMLElement.prototype.getBoundingClientRect = () => ({ top: plotTop })
    Object.defineProperty(window.HTMLElement.prototype, 'clientWidth', { get: () => plotWidth })
    window.HTMLCanvasElement.prototype.getContext = () => ({
      fillStyle: '',
      clearRect() { rectangles.length = 0 },
      setTransform() {},
      fillRect(...rect) { rectangles.push([this.fillStyle, ...rect]) },
    })
  })
  for (let i = 0; i < 100 && !rectangles.length; i++) await wait(10)
  assert.equal(find('.request-tabs a[aria-current]').textContent, 'Indexing waterfall')
  assert.deepEqual(requests, ['api/summary.json', 'api/runs/a%20%26%20b/index/waterfall.json'])
  const plot = find('.waterfall-rows')
  const canvas = plot.querySelector('canvas')
  assert.deepEqual(Array.from(plot.children), [canvas])
  assert.equal(plot.style.height, '4000px')
  assert.equal(canvas.height, 200)
  assert.deepEqual(rectangles.slice(0, 3), [
    ['#e6a23c', 0, 0, 25, 2],
    ['#3478c8', 25, 0, 75, 2],
    ['#a0aab6', 50, 2, 50, 2],
  ])
  plotTop = -3900
  window.dispatchEvent(new window.Event('scroll'))
  await wait(10)
  assert.equal(canvas.style.top, '3800px')
  assert.equal(rectangles.length, 100)
  assert.deepEqual(rectangles.at(-1), ['#a0aab6', 90, 198, 10, 2])
  plotWidth = 200
  window.dispatchEvent(new window.Event('resize'))
  await wait(10)
  assert.equal(canvas.width, 200)
  assert.deepEqual(rectangles.at(-1), ['#a0aab6', 180, 198, 20, 2])
  assert.match(find('.index-details .muted').textContent, /1 requests have no valid timing/)
  assert.equal(find('.waterfall-chart button'), null)
  assert.equal(find('.request-range'), null)
  window.close()
})

test('corpus opens on a source, preserves plain text and restores direct links', async () => {
  const id = 'A/B & C'
  const load = file => {
    if (file === 'api/summary.json') return data
    if (file === 'api/corpus.json') return { documents: ['First', id] }
    if (file === 'api/corpus/1/0.json') return { id, parts: [
      { before: '<img>\n', match: 'word' }, { before: ' ', match: 'word' },
    ], tail: '!', missing: [] }
    if (file === 'api/corpus/0.json' || file === 'api/corpus/0/0.json')
      return { id: 'First', parts: [], tail: '# Title', missing: [] }
    if (file.includes('questions/')) return { text: 'Question', rules: {}, metadata: {}, reference_answers: [],
      relevant: [{ doc_id: id, loc: ['word'] }] }
    return { answer: 'Answer', verdicts: null }
  }
  const { window, find } = mount('../static', '', load)
  await wait(20)
  find('.card li button').click()
  await wait(20)
  const hash = window.location.hash
  assert.match(hash, /logs=corpus&doc=A%2FB\+%26\+C&highlight=1/)
  assert.equal(find('dialog pre').textContent, '<img>\nword word!')
  assert.equal(find('dialog img'), null)
  assert.equal(window.document.querySelectorAll('mark').length, 2)
  find('aside button').click()
  await wait(20)
  assert.equal(find('dialog pre').textContent, '# Title')
  find('dialog [aria-label=Close]').click()
  await wait(20)
  assert.equal(find('dialog[open]'), null)
  find('h1 a').click()
  await wait(20)
  assert.match(window.location.hash, /logs=corpus&doc=First$/)
  window.close()

  const direct = mount('../static', hash, load)
  await wait(20)
  assert.equal(direct.find('mark').textContent, 'word')
  direct.find('dialog [aria-label=Close]').click()
  await wait(20)
  assert.equal(direct.window.location.hash, link('results', run, 0))
  direct.window.close()
})

test('Pareto selects the first allowed group, uses rubric medians and connects only improvements', async () => {
  const snapshot = { ...data,
    pareto_excluded_groups: ['Excluded'],
    pareto_group_colors: { Dense: '#102d70', Graph: '#16a34a' },
    config_groups: { Excluded: [config, 'reference_answer'], Dense: [config, 'slow'], Graph: [config, 'second', 'tie', 'missing', 'unrated'] },
    runs: [...data.runs, ...['reference_answer', 'slow', 'tie', 'missing', 'unrated'].map(name =>
      ({ ...run, config: name, mean: name === 'unrated' ? null : name === 'tie' ? 0.8 : 0.5 }))],
  }
  const { window, find, requests } = mount('../static', '#/pareto', file => {
    if (file === 'api/summary.json') return snapshot
    return { runs: {
      [config]: [0, 3000, 90000], second: [2000, 2000], tie: [2000, 2000],
      slow: [3000, 3000], reference_answer: [0, 0], missing: [1000, null], unrated: [1000, 1000],
    } }
  })
  await wait(20)
  assert.deepEqual(requests, ['api/summary.json', 'api/timings.json'])
  assert.equal(find('nav [aria-current]').textContent, 'Pareto')
  const dots = [...window.document.querySelectorAll('svg circle')]
  assert.equal(dots.length, 4)
  assert.equal(dots[0].parentElement.getAttribute('href'), link('results', run))
  const point = dots[0].parentElement
  assert.equal(point.querySelector('title'), null)
  point.dispatchEvent(new window.MouseEvent('mouseenter'))
  await wait(10)
  assert.equal(find('aside p').textContent, 'a & b\nDense\nMean 0.500\nMedian TTFT 1.50 s')
  assert.deepEqual(Array.from(window.document.querySelectorAll('[role=tooltip] p'), el => el.textContent),
    tooltipLines)
  point.dispatchEvent(new window.MouseEvent('mouseleave'))
  dots[2].parentElement.dispatchEvent(new window.MouseEvent('mouseenter'))
  await wait(10)
  assert.equal(find('[role=tooltip]'), null)
  assert.match(find('aside p').textContent, /^second\nGraph\n/)
  assert.equal(dots[0].getAttribute('fill'), dots[1].getAttribute('fill'))
  assert.equal(dots[0].getAttribute('fill'), '#102d70')
  assert.equal(dots[2].getAttribute('fill'), '#16a34a')
  assert.equal(find('aside div i').style.backgroundColor, 'rgb(16, 45, 112)')
  const coords = dot => [dot.getAttribute('cx'), dot.getAttribute('cy')].join(',')
  assert.equal(find('polyline').getAttribute('points'), [coords(dots[0]), coords(dots[3])].join(' '))
  assert.doesNotMatch(find('aside').textContent, /Excluded/)
  window.close()
})

test('Pareto handles an empty dataset', async () => {
  const { window, find } = mount('../static', '#/pareto', file =>
    file === 'api/summary.json' ? { ...data, runs: [], questions: [] } : { runs: {} })
  await wait(20)
  assert.match(find('main').textContent, /No eligible pipelines/)
  window.close()
})

test('Pareto uses interpolated quantile bounds before hiding outliers', async () => {
  const runs = [0, 0.5, 0.6, 0.7, 0.8, 1].map((mean, i) => ({ ...run, config: 'p' + i, mean }))
  const snapshot = { ...data, runs, config_groups: { Dense: runs.map(r => r.config) } }
  const times = [1, 0, 2, 3, 4, 20].map(t => [t * 1000, t * 1000])
  const { window, find } = mount('../static', '#/pareto', file => file === 'api/summary.json'
    ? snapshot : { runs: Object.fromEntries(runs.map((r, i) => [r.config, times[i]])) })
  await wait(20)
  const ticks = selector => Array.from(window.document.querySelectorAll(selector), el => Number(el.textContent))
  const x = ticks('svg g:has(line[y1]) text')
  const y = ticks('svg g:has(line[x1]) text')
  assert.deepEqual([x[0], x.at(-1), y[0], y.at(-1)], [0, 12.5, 0.2, 1.05])
  assert.equal(find('aside strong').textContent, '4 of 6 pipelines')
  assert.equal(find('svg circle').getAttribute('cx'), find('svg g line[x1]').getAttribute('x1'))
  assert.equal(find('polyline').getAttribute('points').split(' ').length, 4)
  window.close()
})

test('merge visible rows within presets and isolate Pareto points and links', async () => {
  const snapshot = { ...data, config_groups: { Dense: ['A/x', 'A/y', 'A/z', 'B/x'] },
    runs: ['A/x', 'A/y', 'A/z', 'B/x'].map(config => ({
      ...run, config, preset: config[0], config_name: config[2],
      cells: config === 'A/z' ? {} : run.cells, mean: config === 'A/z' ? null : run.mean,
    })) }
  const { window, find } = mount('../static', '', file => {
    if (file === 'api/summary.json') return snapshot
    if (file === 'api/timings.json') return { runs: { 'A/x': [100, 100], 'A/y': [200, 200], 'B/x': [300, 300] } }
    if (file.includes('questions/')) return { text: 'Q', metadata: {}, reference_answers: [], rules: {} }
    return { answer: 'A', verdicts: null, timing: null }
  })
  await wait(20)
  const spans = selector => Array.from(window.document.querySelectorAll(selector), el => el.rowSpan)
  assert.deepEqual(spans('.matrix .preset'), [2, 1])
  assert.deepEqual(spans('.matrix .run-type'), [2, 1])
  assert.equal(window.document.querySelectorAll('.matrix tbody tr').length, 3)
  assert.ok(find('.matrix a[href*="B%2Fx"]'))
  window.location.hash = '#/indexing'
  await wait(20)
  assert.deepEqual(spans('.index-table .preset'), [3, 1])
  window.location.hash = '#/pareto'
  await wait(20)
  assert.equal(window.document.querySelectorAll('circle').length, 2)
  find('select').value = 'B'
  find('select').dispatchEvent(new window.Event('change'))
  await wait(10)
  assert.equal(window.document.querySelectorAll('circle').length, 1)
  assert.equal(find('svg a').getAttribute('href'), '#/results?config=B%2Fx')
  window.close()
})

test('judge variants have separate links and only custom judges have italic labels', async () => {
  const base = 'Example/agentB dense tools'
  const variant = base + '@qwen_3_6_35b'
  const snapshot = { ...data, config_groups: { Agent: [base, variant] },
    runs: [base, variant].map(config => ({
      ...run, config, run_path: base, config_name: 'agentB dense tools',
      custom_judge: config === variant, judge: config === variant ? 'Qwen 3.6 35B' : 'Haiku 5.5',
      judge_description: config === variant ? 'Qwen 3.6 35B' : 'Haiku 5.5 (reasoning: medium)',
      judge_preset: config === variant ? 'qwen_3_6_35b' : 'haiku_5_5',
    })) }
  const { window, find } = mount('../static', '', file => {
    if (file === 'api/summary.json') return snapshot
    if (file === 'api/timings.json') return { runs: { [base]: [100, 100], [variant]: [100, 100] } }
    if (file.includes('questions/')) return { text: 'Q', metadata: {}, reference_answers: [], rules: {} }
    return { answer: 'A', verdicts: null, timing: null }
  })
  await wait(30)
  const style = window.document.createElement('style')
  style.textContent = readFileSync(path('../static', find('link[rel=stylesheet]').getAttribute('href')), 'utf8')
  window.document.head.append(style)
  const checkRows = selector => {
    const rows = window.document.querySelectorAll(selector + ' tbody tr')
    assert.equal(rows.length, 2)
    assert.equal(rows[0].querySelector('em'), null)
    const label = rows[1].querySelector('em')
    assert.equal(label.textContent.trim(), '[judge: Qwen 3.6 35B]')
    assert.equal(window.getComputedStyle(label).fontStyle, 'italic')
    assert.equal(window.getComputedStyle(label).fontWeight, '400')
    assert.ok(rows[1].querySelector('a').href.includes('%40qwen_3_6_35b'))
    assert.doesNotMatch(rows[1].textContent, /qwen_3_6_35b/)
  }
  checkRows('.matrix')
  find('.matrix .config-help').dispatchEvent(new window.MouseEvent('mouseenter'))
  await Promise.resolve()
  assert.equal(find('[role=tooltip] em').textContent, 'Judged by Haiku 5.5 (reasoning: medium)')
  find('.table-switch button:last-child').click()
  await wait(30)
  checkRows('.timing-matrix')
  window.location.hash = '#/indexing'
  await wait(30)
  checkRows('.index-table')
  window.location.hash = '#/pareto'
  await wait(30)
  assert.equal(window.document.querySelectorAll('circle').length, 1)
  window.close()
})
