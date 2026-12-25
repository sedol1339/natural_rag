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

const presets = computed(() => [...new Set(props.data.runs.map(run => run.preset))])
const preset = ref(presets.value[0])
const points = computed(() => {
  const { config_groups, runs, rubric_questions, pareto_excluded_groups } = props.data
  const remaining = new Map(runs.filter(run => run.preset === preset.value).map(run => [run.config, run]))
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

const x = computed(() => axis(0, quantile(points.value.map(p => p.seconds), 0.9) + 0.5, 65, 470))
const y = computed(() => {
  const scores = points.value.map(p => p.quality)
  return axis(quantile(scores, 0.1) - 0.05, Math.max(...scores) + 0.05, 285, 18)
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
  <label v-if="presets.length">Preset
    <select v-model="preset" @change="leave">
      <option v-for="name in presets" :key="name" :value="name">{{ name }}</option>
    </select>
  </label>
  <p v-if="timingError" role="alert">{{ timingError }}</p>
  <p v-else-if="!timingData" class="muted">Loading timings…</p>
  <p v-else-if="!points.length" class="muted">No eligible pipelines with both mean quality and median TTFT.</p>
  <section v-else class="panel pareto">
    <div class="chart">
      <svg viewBox="0 0 500 338" aria-label="Mean quality by median inference TTFT">
        <g v-for="tick in x.ticks" :key="'x' + tick" :transform="'translate(' + x.scale(tick) + ',0)'">
          <line y1="18" y2="285" />
          <text y="305">{{ Number(tick.toFixed(3)) }}</text>
        </g>
        <g v-for="tick in y.ticks" :key="'y' + tick" :transform="'translate(0,' + y.scale(tick) + ')'">
          <line x1="65" x2="470" />
          <text x="57" y="4" text-anchor="end">{{ Number(tick.toFixed(3)) }}</text>
        </g>
        <text x="267.5" y="329">Median inference TTFT (s)</text>
        <text transform="translate(14,151.5) rotate(-90)">Mean quality</text>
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
h2 { text-align: center }
label { display: flex; justify-content: center; align-items: center; gap: 10px; margin-bottom: 16px }
select { font: inherit; background: white; border: 1px solid var(--line); padding: 5px 10px; border-radius: 6px }
.pareto { display: flex; flex-wrap: wrap; align-items: flex-start; max-width: 720px; margin-inline: auto; padding: 14px; gap: 14px }
.chart { flex: 3 1 440px; min-width: 0 }
svg { display: block; width: 100%; text-anchor: middle; fill: var(--muted); font-size: 12px }
line { stroke: var(--line) }
circle { stroke: white; stroke-width: 1.5 }
a:hover circle, a:focus circle { stroke: #162231; stroke-width: 3 }
aside { flex: 1 1 160px; min-width: 0; font-size: 14px; overflow-wrap: anywhere }
aside div { display: flex; align-items: center; gap: 8px; margin-top: 8px }
i { flex: none; width: 12px; height: 12px; border-radius: 50% }
.frontier { width: 24px; height: 0; border-top: 2px dashed #334155; border-radius: 0 }
aside p { white-space: pre-line; border-top: 1px solid var(--line); padding-top: 10px }
</style>
