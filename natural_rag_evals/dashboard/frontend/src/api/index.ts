import type { Summary, Answer, Question, LogContext, RequestInfo, Attempt, TimingSummary, Waterfall } from '../types'

async function read<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(path, { signal })
  if (!response.ok) throw new Error('Could not load ' + path + ' (' + response.status + '). Reload the page.')
  return response.json()
}

export async function summary() {
  const result = await read<Summary>('api/summary.json')
  if (result.schema_version !== 2) {
    throw new Error('Unsupported dashboard API version. Reload the page.')
  }
  return result
}

export function timings(signal: AbortSignal) {
  return read<TimingSummary>('api/timings.json', signal)
}

export function details(config: string, question: number, signal: AbortSignal) {
  return Promise.all([
    read<Question>('api/questions/' + question + '.json', signal),
    read<Answer>('api/runs/' + encodeURIComponent(config) + '/' + question + '.json', signal),
  ])
}

export async function engineLog(config: string, question: number | undefined, signal: AbortSignal) {
  const path = 'api/runs/' + encodeURIComponent(config) + '/' + (question ?? 'index') + '.txt'
  const response = await fetch(path, { signal })
  if (!response.ok) throw new Error('Cannot load engine log (' + response.status + ').')
  return response.text()
}

function logPath({ config, stage, question }: LogContext) {
  if (stage === 'analysis') return 'api/bl_analysis/' + question
  const base = 'api/runs/' + encodeURIComponent(config) + '/'
  return base + (stage === 'index' ? 'index' : question + '/' + stage)
}

export function requests(context: LogContext, signal: AbortSignal) {
  return read<{ requests: RequestInfo[] }>(logPath(context) + '.json', signal)
}

export function indexRequests(config: string, offset: number, signal: AbortSignal) {
  return read<{ requests: RequestInfo[] }>(
    logPath({ config, stage: 'index' }) + '/pages/' + offset + '.json', signal)
}

export function inferenceRequests(config: string, offset: number, signal: AbortSignal) {
  return read<{ requests: RequestInfo[] }>(
    'api/runs/' + encodeURIComponent(config) + '/inference/pages/' + offset + '.json', signal)
}

export function attempt(context: LogContext, number: number, signal: AbortSignal) {
  return read<Attempt>(logPath(context) + '/' + number + '.json', signal)
}

export function indexWaterfall(config: string, signal: AbortSignal) {
  return read<Waterfall>(logPath({ config, stage: 'index' }) + '/waterfall.json', signal)
}

export function corpus(signal: AbortSignal) {
  return read<{ documents: string[] }>('api/corpus.json', signal)
}

export interface DocumentCard {
  id: string
  parts: { before: string; match: string }[]
  tail: string
  missing: (string | [number, number])[]
}

export function documentCard(index: number, question: number | undefined, signal: AbortSignal) {
  const path = 'api/corpus/' + index + (question === undefined ? '' : '/' + question)
  return read<DocumentCard>(path + '.json', signal)
}
