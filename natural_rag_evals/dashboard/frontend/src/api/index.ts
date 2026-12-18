import type { Summary, Answer, Question, Stage, RequestInfo } from '../types'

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

export function requests(config: string, stage: Stage, question: number | undefined, signal: AbortSignal) {
  const base = 'api/runs/' + encodeURIComponent(config) + '/'
  const context = stage === 'index' ? 'index' : question + '/' + stage
  return read<{ requests: RequestInfo[] }>(base + context + '.json', signal)
}
