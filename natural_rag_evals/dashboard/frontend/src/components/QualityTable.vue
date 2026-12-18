<script setup lang="ts">
import { ref, watch } from 'vue'
import { link, type Selection } from '../router'
import type { Summary, Score } from '../types'

const props = defineProps<{ data: Summary; selection: Selection }>()
const viewport = ref<HTMLElement>()
const colors = [[244, 67, 54], [255, 193, 7], [76, 175, 80]]
function color(score?: Score | null) {
  if (!score || score.maximum <= 0) return
  const ratio = Math.min(1, Math.max(0, score.actual / score.maximum))
  const segment = ratio <= .5 ? 0 : 1
  const rgb = colors[segment].map((low, i) => {
    const value = low + (colors[segment + 1][i] - low) * (ratio * 2 - segment)
    // Python round() resolves half-way cases to the even integer.
    return value % 1 === .5 ? 2 * Math.round(Math.floor(value) / 2) : Math.round(value)
  })
  return 'rgb(' + rgb.join(',') + ')'
}

watch([() => props.selection.run, () => props.selection.question, viewport], () => {
  if (props.selection.question === undefined || !viewport.value) return
  const box = viewport.value
  const active = box.querySelector<HTMLElement>('[aria-current="true"]')
  if (!active) return
  const rect = active.getBoundingClientRect()
  const bounds = box.getBoundingClientRect()
  const left = box.querySelector('thead .mean')!.getBoundingClientRect().right
  const top = box.querySelector('thead')!.getBoundingClientRect().bottom
  if (rect.left < left) box.scrollLeft += rect.left - left
  else if (rect.right > bounds.left + box.clientWidth) box.scrollLeft += rect.right - bounds.left - box.clientWidth
  if (rect.top < top) box.scrollTop += rect.top - top
  else if (rect.bottom > bounds.top + box.clientHeight) box.scrollTop += rect.bottom - bounds.top - box.clientHeight
}, { flush: 'post' })
</script>

<template>
  <div class="heading">
    <h2>Quality by question</h2>
    <div class="legend"><span><i class="missing"></i>No answer</span><span><i class="unrated"></i>No evaluation</span></div>
  </div>
  <div ref="viewport" class="panel scroll matrix">
    <table aria-label="Quality by question">
      <thead><tr><th>Pipeline</th><th class="mean">Mean</th><th v-for="i in data.questions" :key="i">{{ i }}</th></tr></thead>
      <tbody>
        <template v-for="run in data.runs" :key="run.config">
          <tr v-if="Object.keys(run.cells).length">
            <th scope="row" :title="run.config">{{ run.config }}</th>
            <td class="mean" :style="{ backgroundColor: color(run.mean === null ? null : { actual: run.mean, maximum: 1 }) }">
              {{ run.mean?.toFixed(3) ?? '—' }}
            </td>
            <td v-for="i in data.questions" :key="i" :class="{ missing: !run.cells[i], unrated: run.cells[i] && !run.cells[i].score }"
                :style="{ backgroundColor: color(run.cells[i]?.score) }">
              <a v-if="run.cells[i]" :href="link('results', run, i)"
                 :aria-current="selection.run === run && selection.question === i ? 'true' : undefined"
                 :title="run.config + ' · Question ' + i + (run.cells[i].score ? '' : ' · No evaluation')">
                {{ run.cells[i].score ? run.cells[i].score!.actual + '/' + run.cells[i].score!.maximum : '—' }}
              </a>
              <span v-else title="No answer">·</span>
            </td>
          </tr>
        </template>
      </tbody>
    </table>
  </div>
</template>
