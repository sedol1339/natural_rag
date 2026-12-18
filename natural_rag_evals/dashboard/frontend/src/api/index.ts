import type { Summary, Answer, Question } from '../types'

async function read<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(path, { signal })
  if (!response.ok) throw new Error('Could not load ' + path + ' (' + response.status + '). Reload the page.')
  return response.json()
}

export async function summary() {
  const result = await read<Summary>('summary.json')
  if (result.schema_version !== 1 || !/^[a-f0-9]{32}$/.test(result.build)) {
    throw new Error('Unsupported dashboard snapshot. Rebuild the dashboard.')
  }
  return result
}

export function details(build: string, row: number, question: number, signal: AbortSignal) {
  return Promise.all([
    read<Question>(build + '/questions/' + question + '.json', signal),
    read<Answer>(build + '/runs/' + row + '/' + question + '.json', signal),
  ])
}
