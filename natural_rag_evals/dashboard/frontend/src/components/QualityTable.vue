<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue'
import { analysisLink, link, type Selection } from '../router'
import type { Summary, Score, Run, TimingSummary } from '../types'
import { timings } from '../api'

const props = defineProps<{ data: Summary; selection: Selection }>()
const viewport = ref<HTMLElement>()
const showTimings = ref(false)
const timingData = shallowRef<TimingSummary>()
const timingError = ref('')
const visibleRuns = computed(() => props.data.runs.filter(run => Object.keys(run.cells).length))

const groups = computed(() => {
  const configs = props.data.config_groups ?? { Other: visibleRuns.value.map(run => run.config) }
  const runsByConfig = new Map(visibleRuns.value.map(run => [run.config, run]))
  return Object.entries(configs).map(([name, members]) => ({
    name, runs: members.map(config => runsByConfig.get(config)).filter(run => run !== undefined),
  })).filter(group => group.runs.length)
})

watch(showTimings, async (show, _, cleanup) => {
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
})

function ttft(run: Run, question: number) {
  return timingData.value?.runs[run.config]?.[question] ?? null
}

function measurements(run: Run) {
  return props.data.questions.map(i => ttft(run, i)).filter(value => value !== null)
}

function timeRange(values: number[]) {
  if (!values.length) return null
  return values.reduce(([min, max], value) =>
    [Math.min(min, value), Math.max(max, value)], [values[0], values[0]])
}

const timingMedians = computed(() => Object.fromEntries(visibleRuns.value.map(run => {
  const values = measurements(run).sort((a, b) => a - b)
  if (!values.length) return [run.config, null]
  const middle = Math.floor(values.length / 2)
  return [run.config, values.length % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2]
})))
const ttftRange = computed(() => timeRange(visibleRuns.value.flatMap(measurements)))
const indexRange = computed(() => timeRange(visibleRuns.value
  .map(run => run.index.duration_ms).filter(value => value != null)))

const colors = [[244, 67, 54], [255, 193, 7], [76, 175, 80]]
function colorRatio(value: number) {
  const ratio = Math.min(1, Math.max(0, value))
  const segment = ratio <= .5 ? 0 : 1
  const rgb = colors[segment].map((low, i) => {
    const value = low + (colors[segment + 1][i] - low) * (ratio * 2 - segment)
    // Python round() resolves half-way cases to the even integer.
    return value % 1 === .5 ? 2 * Math.round(Math.floor(value) / 2) : Math.round(value)
  })
  return 'rgb(' + rgb.join(',') + ')'
}

function color(score?: Score | null) {
  if (!score || score.maximum <= 0) return
  return colorRatio(score.actual / score.maximum)
}

function timeColor(value: number | null | undefined, range: number[] | null) {
  if (value == null || !range) return
  const [min, max] = range
  return colorRatio(max === min ? 1 : (max - value) / (max - min))
}

function roundedSeconds(value: number) {
  return Math.round(value / 1000)
}

function timeCell(value: number | null | undefined) {
  if (value == null) return '—'
  return value > 99000 ? 'X' : String(roundedSeconds(value))
}

function summaryTime(value: number | null | undefined, digits: number) {
  return value == null ? '—' : (value / 1000).toFixed(digits)
}

function timeTitle(value: number | null | undefined) {
  if (value == null) return 'No timing'
  return Number((value / 1000).toFixed(6)) + ' s'
}

function cellText(run: Run, question: number) {
  if (showTimings.value) return timeCell(ttft(run, question))
  const score = run.cells[question]?.score
  return score ? score.actual + '/' + score.maximum : '—'
}

function cellColor(run: Run, question: number) {
  return showTimings.value ? timeColor(ttft(run, question), ttftRange.value) : color(run.cells[question]?.score)
}

function cellTitle(run: Run, question: number) {
  const title = run.config + ' · Question ' + question
  if (showTimings.value) return title + ' · ' + timeTitle(ttft(run, question))
  return title + (run.cells[question]?.score ? '' : ' · No evaluation')
}

function noMeasurement(run: Run, question: number) {
  return showTimings.value ? ttft(run, question) === null : !run.cells[question]?.score
}

watch([viewport, showTimings], ([box, timing], _, cleanup) => {
  if (!box || timing) return
  const pipeline = box.querySelector<HTMLElement>('thead th')!
  const updateOffset = () => {
    box.style.setProperty('--quality-pipeline-width', `${pipeline.getBoundingClientRect().width}px`)
  }
  updateOffset()
  if (typeof ResizeObserver !== 'undefined') {
    const observer = new ResizeObserver(updateOffset)
    observer.observe(pipeline, { box: 'border-box' })
    cleanup(() => observer.disconnect())
  }
}, { flush: 'post' })

watch([() => props.selection.run, () => props.selection.question, viewport, showTimings], () => {
  if (props.selection.question === undefined || !viewport.value) return
  const box = viewport.value
  const active = box.querySelector<HTMLElement>('[aria-current="true"]')
  if (!active) return
  const rect = active.getBoundingClientRect()
  const bounds = box.getBoundingClientRect()
  const mean = box.querySelector<HTMLElement>('thead .mean')!
  const sticky = getComputedStyle(mean).left !== 'auto' && getComputedStyle(mean).position === 'sticky' ? mean : box.querySelector('thead th')!
  const left = sticky.getBoundingClientRect().right
  const top = box.querySelector('thead')!.getBoundingClientRect().bottom
  if (rect.left < left) box.scrollLeft += rect.left - left
  else if (rect.right > bounds.left + box.clientWidth) box.scrollLeft += rect.right - bounds.left - box.clientWidth
  if (rect.top < top) box.scrollTop += rect.top - top
  else if (rect.bottom > bounds.top + box.clientHeight) box.scrollTop += rect.bottom - bounds.top - box.clientHeight
}, { flush: 'post' })
</script>

<template>
  <div class="heading">
    <div class="matrix-heading">
      <h2>{{ showTimings ? 'Timings by question (s)' : 'Quality by question' }}</h2>
      <div class="table-switch" aria-label="Select results table">
        <button type="button" :aria-pressed="!showTimings" @click="showTimings = false">Quality</button>
        <button type="button" :aria-pressed="showTimings" @click="showTimings = true">Timings</button>
      </div>
    </div>
    <div class="legend">
      <span><i class="missing"></i>No answer</span>
      <span><i class="unrated"></i>{{ showTimings ? 'No timing' : 'No evaluation' }}</span>
      <template v-if="showTimings && timingData">
        <span>Question TTFT &gt;99 s = X</span>
        <span v-if="ttftRange">TTFT {{ roundedSeconds(ttftRange[0]) }} s <i class="time-gradient"></i> {{ roundedSeconds(ttftRange[1]) }} s</span>
        <span v-if="indexRange">Index {{ roundedSeconds(indexRange[0]) }} s <i class="time-gradient"></i> {{ roundedSeconds(indexRange[1]) }} s</span>
      </template>
    </div>
  </div>
  <p v-if="showTimings && timingError" role="alert">{{ timingError }}</p>
  <p v-else-if="showTimings && !timingData" class="muted">Loading timings…</p>
  <div v-else ref="viewport" class="panel scroll matrix" :class="{ 'timing-matrix': showTimings }"
       :style="{ '--question-count': data.questions.length }">
    <table :aria-label="showTimings ? 'Timings by question (s)' : 'Quality by question'">
      <colgroup v-if="showTimings">
        <col class="pipeline-column" />
        <col class="index-column" />
        <col class="mean-column" />
        <col class="question-column" :span="data.questions.length" />
      </colgroup>
      <thead><tr>
        <th>Pipeline</th>
        <th v-if="showTimings" class="index-time">Index</th>
        <th class="mean">{{ showTimings ? 'Median' : 'Mean' }}</th>
        <th v-for="i in data.questions" :key="i">
          <a v-if="!showTimings && data.bl_analysis?.includes(i)" :href="analysisLink(selection, i)"
             aria-haspopup="dialog" :title="`Open BL analysis for question #${i}`">{{ i }}</a>
          <template v-else>{{ i }}</template>
        </th>
      </tr></thead>
      <tbody v-for="group in groups" :key="group.name">
        <tr class="group-heading">
          <th scope="rowgroup">{{ group.name }}</th>
          <td :colspan="data.questions.length + (showTimings ? 2 : 1)"></td>
        </tr>
        <template v-for="run in group.runs" :key="run.config">
          <tr>
            <th scope="row" :title="run.config">{{ run.config }}</th>
            <td v-if="showTimings" class="index-time"
                :class="{ unrated: run.index.duration_ms == null }"
                :style="{ backgroundColor: timeColor(run.index.duration_ms, indexRange) }"
                :title="timeTitle(run.index.duration_ms)">
              {{ summaryTime(run.index.duration_ms, 0) }}
            </td>
            <td v-if="showTimings" class="mean" :class="{ unrated: timingMedians[run.config] == null }"
                :style="{ backgroundColor: timeColor(timingMedians[run.config], ttftRange) }"
                :title="timeTitle(timingMedians[run.config])">
              {{ summaryTime(timingMedians[run.config], 2) }}
            </td>
            <td v-else class="mean" :style="{ backgroundColor: color(run.mean === null ? null : { actual: run.mean, maximum: 1 }) }">
              {{ run.mean?.toFixed(3) ?? '—' }}
            </td>
            <td v-for="i in data.questions" :key="i" :class="{ missing: !run.cells[i], unrated: run.cells[i] && noMeasurement(run, i) }"
                :style="{ backgroundColor: cellColor(run, i) }"
                :title="showTimings && run.cells[i] ? timeTitle(ttft(run, i)) : undefined">
              <a v-if="run.cells[i]" :href="link('results', run, i)"
                 :aria-current="selection.run === run && selection.question === i ? 'true' : undefined"
                 :title="cellTitle(run, i)">
                {{ cellText(run, i) }}
              </a>
              <span v-else title="No answer">·</span>
            </td>
          </tr>
        </template>
      </tbody>
    </table>
  </div>
</template>


<style scoped>
.matrix thead a { color: #1556a2; text-decoration: underline; text-underline-offset: 2px }
.matrix-heading, .table-switch { display: flex; align-items: center; flex-wrap: wrap; gap: 12px }
.table-switch { gap: 4px }
.table-switch button[aria-pressed=true] { background: #dceaff; border-color: #709bdb }
.legend { flex-wrap: wrap }
.legend .time-gradient { width: 44px; margin: 0 5px; background: linear-gradient(to right, #4caf50, #ffc107, #f44336) }
.matrix .group-heading > * { background: #e2e8f0; border-top: 1px solid #bac5d2; border-bottom: 1px solid #bac5d2 }
.matrix .group-heading th { padding-block: 4px; font-weight: 750; color: #334155 }
.matrix .group-heading td { border-left: 0 }
.matrix tbody:not(:last-child) tr:last-child > * { border-bottom: 1px solid var(--line) }
.matrix:not(.timing-matrix) table { width: max-content }
.matrix:not(.timing-matrix) tr > :first-child {
  width: auto; min-width: 20px; max-width: none; padding-inline: 10px;
}
.matrix:not(.timing-matrix) .mean {
  left: var(--quality-pipeline-width, 0px); min-width: 20px; padding-inline: 10px;
}
.timing-matrix { --index-width: 90px; --mean-width: 92px; --question-width: 30px }
.timing-matrix table {
  table-layout: fixed;
  width: calc(var(--pipeline) + var(--index-width) + var(--mean-width) + var(--question-count) * var(--question-width));
}
.timing-matrix .pipeline-column { width: var(--pipeline) }
.timing-matrix .index-column { width: var(--index-width) }
.timing-matrix .mean-column { width: var(--mean-width) }
.timing-matrix .question-column { width: var(--question-width) }
.timing-matrix tr > :nth-child(n+4) {
  width: var(--question-width); min-width: var(--question-width); max-width: var(--question-width);
  overflow: hidden; text-overflow: ellipsis;
}
.timing-matrix .index-time {
  position: sticky; left: var(--pipeline); width: var(--index-width);
  min-width: var(--index-width); max-width: var(--index-width);
  background: #f8f9fa; z-index: 1; font-weight: 650;
}
.timing-matrix .mean {
  left: calc(var(--pipeline) + var(--index-width)); width: var(--mean-width);
  min-width: var(--mean-width); max-width: var(--mean-width);
}
.timing-matrix thead .index-time { z-index: 3 }
.timing-matrix .index-time.unrated, .timing-matrix .mean.unrated { background: #dbe3ee }
.timing-matrix td:not(:first-child) { padding: 0 }
@media (max-width: 700px) {
  .timing-matrix .index-time, .timing-matrix .mean { position: static }
  .timing-matrix thead .index-time, .timing-matrix thead .mean { position: sticky; left: auto; z-index: 2 }
}
</style>
