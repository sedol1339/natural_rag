<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue'
import { indexWaterfall } from '../api'
import type { Waterfall } from '../types'

const props = defineProps<{ config: string; count: number }>()
const data = shallowRef<Waterfall>()
const error = ref('')
watch([() => props.config, () => props.count], async ([config, count], _, cleanup) => {
  data.value = undefined
  error.value = ''
  if (!count) {
    data.value = { requests: [], skipped: 0 }
    return
  }
  const controller = new AbortController()
  cleanup(() => controller.abort())
  try {
    const result = await indexWaterfall(config, controller.signal)
    if (!controller.signal.aborted) data.value = result
  } catch (e) {
    if (!controller.signal.aborted) error.value = String(e)
  }
}, { immediate: true })

const endMs = computed(() => (data.value?.requests ?? []).reduce(
  (end, row) => Math.max(end, row.start_ms + row.duration_ms), 0))
const unit = computed(() => endMs.value >= 3600000 ? 3600000 : endMs.value >= 60000 ? 60000 : endMs.value >= 1000 ? 1000 : 1)
const unitLabel = computed(() => ({ 1: 'ms', 1000: 's', 60000: 'min', 3600000: 'h' })[unit.value])
const step = computed(() => {
  const ideal = Math.max(endMs.value / unit.value / 6, 0.000001)
  const magnitude = 10 ** Math.floor(Math.log10(ideal))
  return ([1, 2, 5, 10].find(n => n * magnitude >= ideal) ?? 10) * magnitude
})
const tickCount = computed(() => Math.max(1, Math.ceil(endMs.value / unit.value / step.value)))
const axisEnd = computed(() => tickCount.value * step.value * unit.value)
function percent(ms: number) {
  return 100 * ms / axisEnd.value + '%'
}
</script>

<template>
  <p v-if="error" role="alert">{{ error }}</p>
  <p v-else-if="!data" class="muted">Loading request timings…</p>
  <template v-else>
    <p v-if="data.skipped" class="muted">{{ data.skipped }} requests have no valid timing.</p>
    <p v-if="!data.requests.length" class="muted">No recorded request timings.</p>
    <template v-else>
      <div class="waterfall-legend">
        <span><i class="waiting"></i>Before first token</span>
        <span><i class="generating"></i>After first token</span>
        <span><i class="unknown"></i>TTFT unavailable</span>
        <span class="time-label">Time since first request ({{ unitLabel }})</span>
      </div>
      <div class="waterfall-scroll" role="img" aria-label="Indexing request waterfall">
        <div class="waterfall-axis">
          <span>Request</span>
          <div class="axis-ticks">
            <span v-for="i in tickCount + 1" :key="i" :style="{ left: percent((i - 1) * step * unit) }">
              {{ Number(((i - 1) * step).toPrecision(8)) }}
            </span>
          </div>
        </div>
        <div class="waterfall-rows" :style="{ '--grid-step': 100 / tickCount + '%' }">
          <div v-for="row in data.requests" :key="row.number" class="waterfall-row">
            <span class="request-number">{{ row.number }}</span>
            <div class="track">
              <div class="bar" :class="row.ttft_ms === null ? 'unknown' : 'generating'"
                   :style="{ left: percent(row.start_ms), width: percent(row.duration_ms) }">
                <div v-if="row.ttft_ms !== null" class="waiting"
                     :style="{ width: (row.duration_ms > 0 ? 100 * row.ttft_ms / row.duration_ms : 0) + '%' }"></div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </template>
  </template>
</template>

<style scoped>
.waterfall-legend { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 18px; margin: 8px 0; color: var(--muted); font-size: 12px }
.waterfall-legend span { display: inline-flex; align-items: center; gap: 6px }
.waterfall-legend i { width: 14px; height: 8px; border-radius: 2px }
.time-label { margin-left: auto }
.waiting { background: #e6a23c }
.generating { background: #3478c8 }
.unknown { background: #a0aab6 }
.waterfall-scroll { max-height: 65vh; overflow: auto; border: 1px solid var(--line); border-radius: 5px }
.waterfall-axis, .waterfall-row { display: grid; grid-template-columns: 58px minmax(0, 1fr); align-items: center; padding-right: 24px }
.waterfall-axis { position: sticky; top: 0; z-index: 1; background: #f2f5f8; border-bottom: 1px solid var(--line); height: 30px; font-size: 11px; color: var(--muted) }
.waterfall-axis > span, .request-number { padding-left: 6px }
.axis-ticks { position: relative; height: 100% }
.axis-ticks span { position: absolute; top: 6px; transform: translateX(-50%); white-space: nowrap; font-variant-numeric: tabular-nums }
.waterfall-row { height: 12px; font-size: 10px; line-height: 12px }
.request-number { color: var(--muted); font-variant-numeric: tabular-nums }
.track { position: relative; height: 100%; background-image: repeating-linear-gradient(to right, var(--line) 0, var(--line) 1px, transparent 1px, transparent var(--grid-step)); border-right: 1px solid var(--line) }
.bar { position: absolute; top: 2px; height: 8px; min-width: 1px; border-radius: 1px; overflow: hidden }
.bar .waiting { height: 100% }
</style>
