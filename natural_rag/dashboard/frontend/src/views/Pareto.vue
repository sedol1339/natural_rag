<script setup lang="ts">
import { computed, ref } from 'vue'
import { link } from '../router'
import { medianTTFT, useTimings } from '../timings'
import ConfigTooltip from '../components/ConfigTooltip.vue'
import type { Run, Summary } from '../types'

const props = defineProps<{ data: Summary }>()
const { timingData, timingError } = useTimings()
const tooltip = ref<InstanceType<typeof ConfigTooltip>>()

interface Point extends Pick<Run, 'config' | 'description' | 'judge'> {
  group: string
  color: string
  seconds: number
  quality: number
}

const points = computed(() => {
  const { config_groups, runs, rubric_questions, pareto_excluded_groups } = props.data
  const remaining = new Map(runs.map(run => [run.config, run]))
  const groups = config_groups ?? { Ungrouped: [...remaining.keys()] }
  const result: Point[] = []
  Object.entries(groups).forEach(([group, members], index) => {
    if (pareto_excluded_groups?.includes(group)) return
    const color = props.data.pareto_group_colors?.[group] ?? 'hsl(' + (index * 137.5 % 360) + ' 60% 40%)'
    for (const config of members) {
      const run = remaining.get(config)
      remaining.delete(config)
      if (run?.mean == null) continue
      const median = medianTTFT(timingData.value, config, rubric_questions)
      if (median != null) result.push({
        config, description: run.description, judge: run.judge,
        group, color, seconds: median / 1000, quality: run.mean,
      })
    }
  })
  return result
})
function quantile(values: number[], q: number) {
  values.sort((a, b) => a - b)
  const position = (values.length - 1) * q
  const i = Math.floor(position)
  return values[i] + (values[Math.ceil(position)] - values[i]) * (position - i)
}

function axis(min: number, max: number, start: number, end: number) {
  const ticks = Array.from({ length: 7 }, (_, i) => min + (max - min) * i / 6)
  const scale = (value: number) => start + (value - min) / (max - min) * (end - start)
  return { min, max, ticks, scale }
}

const x = computed(() => axis(0, quantile(points.value.map(p => p.seconds), 0.95) + 2, 84, 824))
const y = computed(() => {
  const scores = points.value.map(p => p.quality)
  return axis(quantile(scores, 0.1) - 0.05, Math.max(...scores) + 0.05, 430, 24)
})
const visible = computed(() => points.value.filter(p =>
  p.seconds >= x.value.min && p.seconds <= x.value.max && p.quality >= y.value.min && p.quality <= y.value.max))

const legend = computed(() => new Map(visible.value.map(p => [p.group, p.color])))
const selected = ref<Point>()
const frontier = computed(() => {
  // At equal latency only the highest score can improve the frontier.
  const sorted = [...visible.value].sort((a, b) => a.seconds - b.seconds || b.quality - a.quality)
  const best: Point[] = []
  for (const point of sorted) {
    if (!best.length || point.quality > best[best.length - 1].quality) best.push(point)
  }
  return best
})

const line = computed(() => frontier.value.map(p => [x.value.scale(p.seconds), y.value.scale(p.quality)].join(',')).join(' '))

function show(event: Event, point: Point) {
  selected.value = point
  tooltip.value?.show(event, point)
}

function leave() {
  selected.value = undefined
  tooltip.value?.scheduleHide()
}

function label(p: Point) {
  return [p.config, p.group, 'Mean ' + p.quality.toFixed(3), 'Median TTFT ' + p.seconds.toFixed(2) + ' s'].join('\n')
}
</script>

<template>
  <h2>Mean quality vs. median inference TTFT</h2>
  <p v-if="timingError" role="alert">{{ timingError }}</p>
  <p v-else-if="!timingData" class="muted">Loading timings…</p>
  <p v-else-if="!points.length" class="muted">No eligible pipelines with both mean quality and median TTFT.</p>
  <section v-else class="panel pareto">
    <div class="scroll">
      <svg viewBox="0 0 850 500" aria-label="Mean quality by median inference TTFT">
        <g v-for="tick in x.ticks" :key="'x' + tick" :transform="'translate(' + x.scale(tick) + ',0)'">
          <line y1="24" y2="430" />
          <text y="452">{{ Number(tick.toFixed(3)) }}</text>
        </g>
        <g v-for="tick in y.ticks" :key="'y' + tick" :transform="'translate(0,' + y.scale(tick) + ')'">
          <line x1="84" x2="824" />
          <text x="74" y="5" text-anchor="end">{{ Number(tick.toFixed(3)) }}</text>
        </g>
        <text x="454" y="485">Median inference TTFT (s)</text>
        <text transform="translate(18,227) rotate(-90)">Mean quality</text>
        <polyline :points="line" fill="none" stroke="#334155" stroke-width="2" stroke-dasharray="6 4" />
        <a v-for="p in visible" :key="p.config" :href="link('results', p)" :aria-label="label(p)"
           @mouseenter="show($event, p)" @mouseleave="leave"
           @focus="show($event, p)" @blur="leave">
          <circle :cx="x.scale(p.seconds)" :cy="y.scale(p.quality)" :fill="p.color" r="6" />
        </a>
      </svg>
    </div>
    <ConfigTooltip ref="tooltip" />
    <aside>
      <strong>{{ visible.length }} of {{ points.length }} pipelines</strong>
      <div v-for="[group, color] in legend" :key="group"><i :style="{ background: color }"></i>{{ group }}</div>
      <div><i class="frontier"></i>Pareto frontier</div>
      <p v-if="selected">{{ label(selected) }}</p>
      <p v-else class="muted">Hover or focus a point for details. Select it to open inference results.</p>
    </aside>
  </section>
</template>

<style scoped>
.pareto { display: grid; grid-template-columns: minmax(0, 1fr) minmax(300px, max-content); padding: 18px; gap: 20px; align-items: start }
svg { display: block; width: 100%; min-width: 640px; max-width: 1150px; margin: auto; text-anchor: middle; fill: var(--muted); font-size: 14px }
line { stroke: var(--line) }
circle { stroke: white; stroke-width: 1.5 }
a:hover circle, a:focus circle { stroke: #162231; stroke-width: 3 }
aside { font-size: 14px; overflow-x: auto }
aside div { display: flex; white-space: nowrap; align-items: center; gap: 10px; margin-top: 10px }
i { flex: none; width: 12px; height: 12px; border-radius: 50% }
.frontier { width: 24px; height: 0; border-top: 2px dashed #334155; border-radius: 0 }
aside p { white-space: pre-line; contain: inline-size; overflow-wrap: anywhere; border-top: 1px solid var(--line); padding-top: 14px }
@media (max-width: 1140px) { .pareto { grid-template-columns: minmax(0, 1fr) } }
</style>
