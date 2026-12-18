import type { Summary, Run } from '../types'

export type Tab = 'results' | 'indexing'
export interface Selection { tab: Tab; run?: Run; question?: number; error?: string }

export function link(tab: Tab, run?: Run, question?: number) {
  const params = new URLSearchParams()
  if (run) params.set('config', run.config)
  if (tab === 'results' && question !== undefined) params.set('question', String(question))
  return '#/' + tab + (params.size ? '?' + params : '')
}

export function resolve(data: Summary, hash: string): Selection {
  const [path, ...query] = hash.slice(1).split('?')
  const pathname = path || '/'
  const tab = pathname === '/indexing' || (pathname === '/' && !data.questions.length)
    ? 'indexing' : 'results'
  const fail = (error: string): Selection => ({ tab, error })
  if (!['/', '/indexing', '/results'].includes(pathname)) return fail('Unknown dashboard tab.')
  const params = new URLSearchParams(query.join('?'))
  const config = params.get('config')
  const raw = params.get('question')
  if (params.has('logs')) return fail('Request details are not available in this build.')
  if (tab === 'indexing' && raw !== null) return fail('Indexing has no question selection.')
  if (raw !== null && (!/^\d+$/.test(raw) || !data.questions.includes(Number(raw)))) {
    return fail('Question ' + raw + ' is unavailable.')
  }
  const run = config !== null ? data.runs.find(r => r.config === config)
    : tab === 'indexing' ? data.runs[0]
    : data.runs.find(r => raw === null ? Object.keys(r.cells).length : r.cells[Number(raw)])
  if (!run) return config !== null ? fail('Pipeline “' + config + '” is unavailable.') : { tab }
  if (tab === 'indexing') return { tab, run }
  const question = raw === null ? data.questions.find(i => run.cells[i]) : Number(raw)
  if (question === undefined) return fail('No results for ' + run.config + '.')
  if (!run.cells[question]) return fail('Question ' + question + ' is unavailable for ' + run.config + '.')
  return { tab, run, question }
}
