import { ref, shallowRef, watch } from 'vue'
import { timings } from './api'
import type { TimingSummary } from './types'

export function useTimings(enabled = () => true) {
  const timingData = shallowRef<TimingSummary>()
  const timingError = ref('')

  watch(enabled, async (show, _, cleanup) => {
    if (!show || timingData.value) return
    const controller = new AbortController()
    cleanup(() => controller.abort())
    timingError.value = ''
    try {
      const result = await timings(controller.signal)
      if (!controller.signal.aborted) timingData.value = result
    } catch (e) {
      if (!controller.signal.aborted) timingError.value = String(e)
    }
  }, { immediate: true })
  return { timingData, timingError }
}

export function medianTTFT(data: TimingSummary | undefined, config: string, questions: number[]) {
  const times = data?.runs[config]
  if (!times || !questions.length) return null
  const values = questions.map(i => times[i]).filter(value => value != null)
  if (values.length < questions.length * 0.9) return null
  values.sort((a, b) => a - b)
  const middle = Math.floor(values.length / 2)
  return values.length % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2
}
