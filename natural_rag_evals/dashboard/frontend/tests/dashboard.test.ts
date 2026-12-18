import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { resolve as path } from 'node:path'
import { setTimeout as wait } from 'node:timers/promises'
import { JSDOM } from 'jsdom'
import { link, resolve } from '../src/router/index.ts'

const config = 'a & b'
const run = {
  config, mean: 0.5, index_done: true, index: { requests: 0 },
  cells: {
    0: { has_answer: true, score: null },
    1: { has_answer: true, score: { actual: -2, maximum: 2 } },
    2: { has_answer: true, score: { actual: 1, maximum: 1 } },
  },
}
const data = { schema_version: 2, dataset: 'Example', questions: [0,1,2], runs: [
  run, { ...run, config: 'second', cells: { 1: run.cells[1] } },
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

function mount(root, hash, load) {
  const read = file => readFileSync(path(root, file), 'utf8')
  const dom = new JSDOM(read('index.html'), {
    url: 'https://example.test/bench/' + hash, runScripts: 'outside-only',
  })
  const { window } = dom
  window.HTMLDialogElement.prototype.showModal = function () { this.open = true }
  window.HTMLDialogElement.prototype.close = function () { this.open = false }
  const requests = []
  window.fetch = async file => {
    requests.push(file)
    return { ok: true, json: () => load(file), text: () => load(file) }
  }
  window.eval(read(window.document.querySelector('script').getAttribute('src')))
  return { window, requests, find: selector => window.document.querySelector(selector) }
}

test('built app renders cells, rejects stale responses and escapes HTML', async () => {
  let release
  const slow = new Promise(done => { release = done })
  const question = { text: 'Question', metadata: { comment: 'Note' }, reference_answers: [],
    rules: { a: { rubric: 'Rule', score: -2, comment: 'Penalty' } } }
  const answer = { answer: 'Part', unevaluated_tail: ' tail', prompt: 'Prompt',
    verdicts: { a: { decision: true, confidence: 'high', reasoning: 'Reason' } } }
  const { window, requests, find } = mount('../static', '', file => {
    if (file === 'api/summary.json') return data
    if (file.includes('questions/')) return question
    if (file.endsWith('/2.json')) return slow
    if (file.endsWith('/1.json')) return answer
    return { answer: '**hello** <img src=x onerror=alert()>', verdicts: null }
  })
  await wait(10)
  assert.deepEqual(requests, ['api/summary.json', 'api/questions/0.json', 'api/runs/a%20%26%20b/0.json'])
  assert.equal(find('.stack:last-child strong').textContent, 'hello')
  assert.equal(find('img'), null)
  assert.match(find('.stack:last-child').textContent, /No evaluation/)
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
  assert.equal(find('[aria-current=true]').textContent.trim(), '-2/2')
  assert.equal(find('[aria-current=true]').parentElement.style.backgroundColor, 'rgb(244, 67, 54)')
  assert.equal(find('.tail').textContent, ' tail')
  assert.equal(find('.badge').textContent, 'PASS')
  assert.match(find('.rules').textContent, /Penalty/)
  assert.equal(question.metadata.comment, 'Note')
  find('nav a').click()
  await wait(20)
  assert.equal(window.location.hash, link('indexing', run))
  assert.equal(find('.current th').textContent, config)
  window.location.hash = '#/results?config=missing'
  await wait(20)
  assert.match(find('[role=alert]').textContent, /missing/)
  assert.equal(find('.stack'), null)
  window.close()
})

test('bl_medium API opens a direct link', { skip: !process.env.DASHBOARD_URL }, async () => {
  const { window, requests, find } = mount('../static', '#/results?config=dense_512&question=33',
    async file => {
      const response = await fetch(new URL(file, process.env.DASHBOARD_URL))
      return file.endsWith('.txt') ? response.text() : response.json()
    })
  for (let i = 0; i < 200 && !find('.rules'); i++) await wait(25)
  assert.equal(find('h1').textContent, 'bl_medium')
  assert.equal(find('td.mean').textContent.trim(), '0.456')
  assert.equal(find('[aria-current=true]').textContent.trim(), '-2/2')
  assert.equal(window.document.querySelectorAll('.matrix tbody a').length, 38)
  assert.equal(window.document.querySelectorAll('.matrix td.unrated').length, 3)
  assert.ok(find('.rules tbody tr'))
  assert.equal(requests.length, 3)
  assert.match(find('.timings dd').textContent, /s$/)
  find('.timings summary').click()
  for (let i = 0; i < 100 && !find('.engine-log'); i++) await wait(20)
  assert.match(find('.engine-log').textContent, /started/)
  find('.actions .log-action:last-child button').click()
  for (let i = 0; i < 100 && !find('dialog[open] tbody'); i++) await wait(20)
  assert.doesNotMatch(find('dialog[open]').textContent, /Duration/)
  assert.match(find('dialog[open] tbody').textContent, /gpt-/)
  find('dialog[open] button').click()
  find('nav a').click()
  for (let i = 0; i < 100 && !find('.index-details pre'); i++) await wait(20)
  assert.match(find('.index-details').textContent, /UTC/)
  assert.match(find('.index-details pre').textContent, /index started/)
  assert.ok(find('.index-table button').disabled)
  window.close()
})

test('index-only runs, missing times and recorded requests', async () => {
  const snapshot = { ...data, questions: [], runs: [
    { ...run, cells: {}, index: { requests: 0 } },
    { ...run, config: 'next', cells: {}, index_done: false,
      index: { requests: 2, status: 'error', has_log: true, duration_ms: 0,
        started_at: '2026-01-02T03:04:05+03:00', finished_at: null } },
  ] }
  const { window, find, requests } = mount('../static', '', file => {
    if (file === 'api/summary.json') return snapshot
    if (file === 'api/runs/next/index.txt') return '<img src=x>\nend'
    if (file === 'api/runs/next/index.json') return { requests: [
      { model: 'test', duration_ms: 1500, status: 200 }, { unreadable: true },
    ] }
    throw new Error(file)
  })
  await wait(20)
  assert.match(find('.index-details').textContent, /No index.log/)
  assert.equal(find('.index-details dd').textContent, '—')
  assert.ok(find('.index-table button').disabled)
  assert.equal(requests.length, 1)
  find('.index-table tbody tr:last-child button').click()
  await wait(25)
  assert.equal(window.location.hash, '#/indexing?config=next')
  assert.match(find('.current').textContent, /error.*Unconfirmed/)
  assert.match(find('.index-details').textContent, /00:04:05.000 UTC/)
  assert.match(find('.index-details').textContent, /0 ms/)
  assert.equal(find('.engine-log').textContent, '<img src=x>\nend')
  assert.equal(find('.engine-log img'), null)
  assert.match(find('dialog[open]').textContent, /1.500 s/)
  assert.match(find('dialog[open]').textContent, /Cannot read request/)
  window.close()
})
