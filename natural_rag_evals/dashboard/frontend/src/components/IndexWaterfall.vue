<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue'
import { indexWaterfall } from '../api'
import type { Waterfall } from '../types'

const props = defineProps<{ config: string; count: number }>()
const data = shallowRef<Waterfall>()
const error = ref('')
const plot = ref<HTMLDivElement>()
const canvas = ref<HTMLCanvasElement>()
const rowHeight = 2
const overscan = 100
const colors = { waiting: '#e6a23c', generating: '#3478c8', unknown: '#a0aab6' }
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

watch([plot, canvas], ([element, surface], _, cleanup) => {
  if (!element || !surface) return
  const context = surface.getContext('2d')
  if (!context) return
  let frame: number | undefined

  const draw = (rows: Waterfall['requests'], plotTop: number, width: number) => {
    // Keep the scroll height of the full plot, but allocate pixels only near the viewport.
    const first = Math.max(0, Math.floor((-plotTop - overscan) / rowHeight))
    const end = Math.min(rows.length, Math.ceil((window.innerHeight - plotTop + overscan) / rowHeight))
    if (end <= first || width < 1) return
    const height = (end - first) * rowHeight
    const density = Math.min(window.devicePixelRatio, 4096 / Math.max(width, height))
    const pixelWidth = Math.ceil(width * density)
    const pixelHeight = Math.ceil(height * density)
    surface.style.top = first * rowHeight + 'px'
    surface.style.height = height + 'px'
    if (surface.width !== pixelWidth) surface.width = pixelWidth
    if (surface.height !== pixelHeight) surface.height = pixelHeight
    context.setTransform(pixelWidth / width, 0, 0, pixelHeight / height, 0, 0)
    context.clearRect(0, 0, width, height)
    const scale = width / axisEnd.value
    for (let index = first; index < end; index++) {
      const row = rows[index]
      const x = Math.min(width - 1, row.start_ms * scale)
      const y = (index - first) * rowHeight
      const length = Math.max(1, row.duration_ms * scale)
      if (row.ttft_ms === null) {
        context.fillStyle = colors.unknown
        context.fillRect(x, y, length, rowHeight)
      } else {
        const waiting = row.duration_ms > 0 ? length * row.ttft_ms / row.duration_ms : 0
        context.fillStyle = colors.waiting
        context.fillRect(x, y, waiting, rowHeight)
        context.fillStyle = colors.generating
        context.fillRect(x + waiting, y, length - waiting, rowHeight)
      }
    }
  }

  const schedule = () => {
    frame ??= window.requestAnimationFrame(() => {
      frame = undefined
      if (data.value) draw(data.value.requests, element.getBoundingClientRect().top, element.clientWidth)
    })
  }

  const observer = new ResizeObserver(schedule)
  observer.observe(element)
  window.addEventListener('scroll', schedule, { passive: true })
  window.addEventListener('resize', schedule)
  cleanup(() => {
    observer.disconnect()
    window.removeEventListener('scroll', schedule)
    window.removeEventListener('resize', schedule)
    if (frame !== undefined) window.cancelAnimationFrame(frame)
  })
  schedule()
}, { flush: 'post' })
</script>

<template>
  <p v-if="error" role="alert">{{ error }}</p>
  <p v-else-if="!data" class="muted">Loading request timings…</p>
  <template v-else>
    <p v-if="data.skipped" class="muted">{{ data.skipped }} requests have no valid timing.</p>
    <p v-if="!data.requests.length" class="muted">No recorded request timings.</p>
    <template v-else>
      <div class="waterfall-legend">
        <span><i :style="{ backgroundColor: colors.waiting }"></i>Before first token</span>
        <span><i :style="{ backgroundColor: colors.generating }"></i>After first token</span>
        <span><i :style="{ backgroundColor: colors.unknown }"></i>TTFT unavailable</span>
        <span class="time-label">Time since first request ({{ unitLabel }})</span>
      </div>
      <div class="waterfall-chart" role="img" aria-label="Indexing request waterfall">
        <div class="waterfall-axis">
          <div class="axis-ticks">
            <span v-for="i in tickCount + 1" :key="i" :style="{ left: percent((i - 1) * step * unit) }">
              {{ Number(((i - 1) * step).toPrecision(8)) }}
            </span>
          </div>
        </div>
        <div ref="plot" class="waterfall-rows"
             :style="{ '--grid-step': 100 / tickCount + '%', height: data.requests.length * rowHeight + 'px' }">
          <canvas ref="canvas" aria-hidden="true"></canvas>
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
.waterfall-chart { border: 1px solid var(--line); border-radius: 5px }
.waterfall-axis { position: sticky; top: 0; z-index: 1; background: #f2f5f8; border-bottom: 1px solid var(--line); height: 30px; padding: 0 24px; font-size: 11px; color: var(--muted) }
.axis-ticks { position: relative; height: 100% }
.axis-ticks span { position: absolute; top: 6px; transform: translateX(-50%); white-space: nowrap; font-variant-numeric: tabular-nums }
.waterfall-rows { position: relative; margin: 0 24px; background-image: repeating-linear-gradient(to right, var(--line) 0, var(--line) 1px, transparent 1px, transparent var(--grid-step)); border-right: 1px solid var(--line) }
.waterfall-rows canvas { position: absolute; top: 0; left: 0; width: 100%; height: 0; pointer-events: none }
</style>
