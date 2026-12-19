<script setup lang="ts">
import { computed } from 'vue'
import { duration } from '../../time'
import type { Answer, RequestInfo } from '../../types'

const props = defineProps<{ rows?: RequestInfo[]; error: string; answer: Answer }>()
defineEmits<{ open: [row: RequestInfo, number: number] }>()

const origin = computed(() => props.answer.started_at_ms ??
  Math.min(...(props.rows ?? []).flatMap(row => row.waterfall ? [row.waterfall.start_ms] : [])))
const endToEnd = computed(() => props.answer.timing?.first_token_offset_ms ?? null)
const entries = computed(() => (props.rows ?? []).map((row, i) => ({
  row, number: row.number ?? i + 1,
  timing: row.waterfall ? { ...row.waterfall, start_ms: row.waterfall.start_ms - origin.value } : null,
})))
const start = computed(() => Math.min(0, ...entries.value.flatMap(row => row.timing ? [row.timing.start_ms] : [])))
const end = computed(() => Math.max(0, endToEnd.value ?? 0,
  ...entries.value.flatMap(row => row.timing ? [row.timing.start_ms + row.timing.duration_ms] : [])))
const unit = computed(() => end.value - start.value >= 1000 ? 1000 : 1)
const step = computed(() => {
  const ideal = Math.max((end.value - start.value) / unit.value / 6, 0.001)
  const magnitude = 10 ** Math.floor(Math.log10(ideal))
  return ([1, 2, 5, 10].find(n => n * magnitude >= ideal) ?? 10) * magnitude * unit.value
})
const axisStart = computed(() => Math.floor(start.value / step.value) * step.value)
const tickCount = computed(() => Math.max(1, Math.ceil((end.value - axisStart.value) / step.value)))
const axisSpan = computed(() => tickCount.value * step.value)
function width(ms: number) { return 100 * ms / axisSpan.value + '%' }
function left(ms: number) { return width(ms - axisStart.value) }
</script>

<template>
  <p v-if="error" role="alert">{{ error }}</p>
  <p v-else-if="!rows" class="muted">Loading requests…</p>
  <p v-else-if="!rows.length" class="muted">No recorded requests.</p>
  <template v-else>
    <div class="legend">
      <span><i class="waiting"></i>Before first token</span>
      <span><i class="generating"></i>After first token</span>
      <span><i class="unknown"></i>TTFT unavailable</span>
      <span><i class="marker-key"></i>E2E TTFT: {{ duration(endToEnd) }}</span>
    </div>
    <div class="request-waterfall">
      <div class="axis-label">Request</div>
      <div class="axis">
        <div class="axis-title">Time since {{ answer.started_at_ms != null ? 'question start' : 'first request' }} ({{ unit === 1000 ? 's' : 'ms' }})</div>
        <span v-for="i in tickCount + 1" :key="i" :style="{ left: width((i - 1) * step) }">
          {{ Number(((axisStart + (i - 1) * step) / unit).toPrecision(8)) }}
        </span>
      </div>
      <div class="request-labels">
        <div v-for="entry in entries" :key="entry.number" class="waterfall-row">
          <button type="button" aria-haspopup="dialog" :data-request="entry.number" @click="$emit('open', entry.row, entry.number)">View #{{ entry.number }}</button>
        </div>
      </div>
      <div class="tracks" :style="{ '--grid-step': 100 / tickCount + '%' }">
        <div v-for="entry in entries" :key="entry.number" class="waterfall-row track">
          <div v-if="entry.timing" class="bar" :style="{ left: left(entry.timing.start_ms), width: width(entry.timing.duration_ms) }"
               :title="'Start: ' + duration(entry.timing.start_ms) + ' · Duration: ' + duration(entry.timing.duration_ms) + ' · TTFT: ' + duration(entry.timing.ttft_ms)">
            <div v-if="entry.timing.ttft_ms === null" class="unknown" style="flex: 1"></div>
            <template v-else>
              <div class="waiting" :style="{ flexGrow: entry.timing.ttft_ms }"></div>
              <div class="generating" :style="{ flexGrow: entry.timing.duration_ms - entry.timing.ttft_ms }"></div>
            </template>
          </div>
          <span v-else class="muted missing">Timing unavailable</span>
        </div>
        <div v-if="endToEnd !== null && answer.started_at_ms != null" class="e2e-marker" :style="{ left: left(endToEnd) }"
             :title="'E2E TTFT: ' + duration(endToEnd)"></div>
      </div>
    </div>
  </template>
</template>

<style scoped>
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; margin: 8px 0; font-size: 12px; color: var(--muted) }
.legend span { display: inline-flex; gap: 6px; align-items: center }
.legend i { width: 14px; height: 8px; border-radius: 2px }
.waiting { background: #e6a23c }
.generating { background: #3478c8 }
.unknown { background: #a0aab6 }
.marker-key { background: #9333a3 }
.request-waterfall { display: grid; grid-template-columns: 90px minmax(0, 1fr); border: 1px solid var(--line); border-radius: 5px; padding-right: 22px }
.axis-label, .axis { background: #f2f5f8; height: 42px; font-size: 11px; color: var(--muted) }
.axis-label { display: flex; align-items: end; padding: 0 6px 5px }
.axis { position: relative; }
.axis-title { text-align: center; padding-top: 3px }
.axis span { position: absolute; bottom: 4px; transform: translateX(-50%); white-space: nowrap; font-variant-numeric: tabular-nums }
.waterfall-row { height: 26px; display: flex; align-items: center; border-top: 1px solid var(--line) }
.request-labels .waterfall-row { padding: 0 5px }
.request-labels button { height: 20px; padding: 0 6px; line-height: 18px; white-space: nowrap }
.tracks { position: relative; background: repeating-linear-gradient(to right, var(--line) 0, var(--line) 1px, transparent 1px, transparent var(--grid-step)); border-right: 1px solid var(--line) }
.track { position: relative }
.bar { position: absolute; display: flex; height: 16px; min-width: 1px; border-radius: 2px; overflow: hidden }
.bar > div { flex-basis: 0 }
.missing { font-size: 12px; padding-left: 6px }
.e2e-marker { position: absolute; top: 0; bottom: 0; border-left: 2px dashed #9333a3; z-index: 1 }
</style>
