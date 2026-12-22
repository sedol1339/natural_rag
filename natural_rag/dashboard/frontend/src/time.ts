export function duration(ms?: number | null) {
  if (ms == null || !Number.isFinite(ms) || ms < 0) return '—'
  if (ms < 1000) return Number(ms.toFixed(2)) + ' ms'
  const seconds = Math.round(ms) / 1000
  if (seconds < 60) return seconds.toFixed(3) + ' s'
  const hours = Math.floor(seconds / 3600)
  return (hours ? hours + ' h ' : '') + Math.floor(seconds / 60) % 60 + ' min ' +
    (seconds % 60).toFixed(3) + ' s'
}

export function utc(stamp: string | null) {
  if (!stamp || !Number.isFinite(Date.parse(stamp))) return '—'
  return new Date(stamp).toISOString().replace('T', ' ').replace('Z', ' UTC')
}
