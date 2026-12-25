import type { Summary, Run, LogContext } from '../types'

export function runLabel(run: Run) {
  if (!run.custom_judge) return run.config
  const prefix = run.preset === 'Legacy' ? '' : run.preset + '/'
  return prefix + run.config_name + ' [judge: ' + run.judge + ']'
}

export const INDEX_PAGE_SIZE = 1000

export type Tab = 'results' | 'indexing' | 'pareto'
export interface LogRoute extends LogContext { request: number; message: number }
export type RequestStage = 'index' | 'inference' | 'waterfall'
export interface CorpusRoute { doc?: string; highlight: boolean }
export interface Selection { corpus?: CorpusRoute; tab: Tab; requestStage?: RequestStage; run?: Run; question?: number; error?: string; logs?: LogRoute }

export function link(tab: Tab, run?: Pick<Run, 'config'>, question?: number, logs?: LogRoute, requestStage?: RequestStage) {
  const params = new URLSearchParams()
  if (run) params.set('config', run.config)
  if (tab === 'indexing') {
    if (requestStage === 'inference' || logs?.stage === 'inference') params.set('requests', 'inference')
    else if (requestStage === 'waterfall') params.set('requests', 'waterfall')
  }
  if ((tab === 'results' || logs?.stage === 'inference') && question !== undefined) params.set('question', String(question))
  if (logs) {
    params.set('logs', logs.stage)
    params.set('request', String(logs.request))
    params.set('message', String(logs.message))
  }
  return '#/' + tab + (params.size ? '?' + params : '')
}

export function corpusLink(selection: Selection, doc?: string, highlight = false) {
  const { tab, run, question, requestStage } = selection
  const base = link(tab, run, question, undefined, requestStage)
  const params = new URLSearchParams({ logs: 'corpus' })
  if (doc !== undefined) params.set('doc', doc)
  if (highlight) params.set('highlight', '1')
  return base + (base.includes('?') ? '&' : '?') + params
}

export function resolve(data: Summary, hash: string): Selection {
  const [path, ...query] = hash.slice(1).split('?')
  const params = new URLSearchParams(query.join('?'))
  if (params.get('logs') !== 'corpus') return resolvePage(data, path, params)
  params.delete('logs')
  const page = resolvePage(data, path, params)
  return { ...page, corpus: { doc: params.get('doc') ?? undefined, highlight: params.get('highlight') === '1' } }
}

function resolvePage(data: Summary, path: string, params: URLSearchParams): Selection {
  if (path === '/pareto') return { tab: 'pareto' }
  const pathname = path || '/'
  const tab = pathname === '/indexing' || (pathname === '/' && !data.questions.length)
    ? 'indexing' : 'results'
  const fail = (error: string): Selection => ({ tab, error })
  if (!['/', '/indexing', '/results'].includes(pathname)) return fail('Unknown dashboard tab.')
  const config = params.get('config')
  const raw = params.get('question')
  const inference = tab === 'indexing' && params.get('requests') === 'inference'
  if (tab === 'indexing' && raw !== null && !(inference && params.get('logs') === 'inference')) return fail('Indexing has no question selection.')
  if (raw !== null && (!/^\d+$/.test(raw) || !data.questions.includes(Number(raw)))) {
    return fail('Question ' + raw + ' is unavailable.')
  }
  const run = config !== null ? data.runs.find(r => r.config === config)
    : tab === 'indexing' ? data.runs[0]
    : data.runs.find(r => raw === null ? Object.keys(r.cells).length : r.cells[Number(raw)])
  const hasLogs = ['logs', 'request', 'message'].some(key => params.has(key))
  if (!run) {
    if (config !== null) return fail('Pipeline “' + config + '” is unavailable.')
    return hasLogs ? fail('No pipeline available for these logs.') : { tab }
  }
  if (tab === 'indexing') {
    const requestStage = inference ? 'inference' : params.get('requests') === 'waterfall' ? 'waterfall' : 'index'
    const base: Selection & { run: Run } = { tab, run, requestStage }
    if (requestStage === 'waterfall') {
      return hasLogs ? { ...base, error: 'Logs are unavailable on the waterfall tab.' } : base
    }
    if (inference && hasLogs) {
      if (raw === null || !run.cells[Number(raw)] || params.get('logs') !== 'inference')
        return { ...base, error: 'Inference logs require a question with recorded requests.' }
      return withLogs({ ...base, question: Number(raw) }, params)
    }
    return hasLogs ? withLogs(base, params) : base
  }
  const question = raw === null ? data.questions.find(i => run.cells[i]) : Number(raw)
  if (question === undefined) return fail('No results for ' + runLabel(run) + '.')
  if (!run.cells[question]) return fail('Question ' + question + ' is unavailable for ' + runLabel(run) + '.')
  return hasLogs ? withLogs({ tab, run, question }, params) : { tab, run, question }
}

function withLogs(base: Selection & { run: Run }, params: URLSearchParams): Selection {
  const { run, question } = base
  const fail = (error: string) => ({ ...base, error })
  const stage = params.get('logs')
  if (!stage) return fail('Missing log stage.')
  if (stage !== 'index' && stage !== 'inference' && stage !== 'evaluation') {
    return fail('Unknown log stage “' + stage + '”.')
  }
  if ((stage === 'index') !== (question === undefined)) {
    return fail('Logs for ' + stage + ' are unavailable on this tab.')
  }
  const count = stage === 'index' ? run.index.requests : run.cells[question!][stage]
  if (!count) return fail('No recorded requests for ' + stage + '.')
  const request = params.get('request') ?? '1'
  const message = params.get('message') ?? '1'
  if (!/^[1-9]\d*$/.test(request) || Number(request) > count) {
    return fail('Request “' + request + '” is unavailable. Choose 1–' + count + '.')
  }
  if (!/^[1-9]\d*$/.test(message) || !Number.isSafeInteger(Number(message))) {
    return fail('Invalid message number “' + message + '”.')
  }
  return { ...base, logs: { config: run.config, stage, question, request: Number(request), message: Number(message) } }
}
