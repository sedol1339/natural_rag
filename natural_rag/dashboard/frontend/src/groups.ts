import type { Run, Summary } from './types'

interface Row {
  run: Run
  type: string
  presetSpan: number
  typeSpan: number
}

// Compute spans after filtering. A comparison group may repeat a config.
export function groupedRows(data: Summary, runs: Run[]) {
  const rows: Row[] = []
  const byId = new Map(runs.map(run => [run.config, run]))
  const groups = data.config_groups ?? { Other: [...byId.keys()] }
  for (const preset of new Set(runs.map(run => run.preset))) {
    const start = rows.length
    for (const [type, members] of Object.entries(groups)) {
      const first = rows.length
      for (const id of members) {
        const run = byId.get(id)
        if (run && run.preset === preset) rows.push({ run, type, presetSpan: 0, typeSpan: 0 })
      }
      if (rows.length > first) rows[first].typeSpan = rows.length - first
    }
    if (rows.length > start) rows[start].presetSpan = rows.length - start
  }
  return rows
}
