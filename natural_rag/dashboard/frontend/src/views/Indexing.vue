<script setup lang="ts">
import { computed } from 'vue'
import type { LogContext, Summary, Run, RequestInfo } from '../types'
import { link, runLabel, type Selection } from '../router'
import { duration } from '../time'
import { groupedRows } from '../groups'
import GroupCells from '../components/GroupCells.vue'
import ConfigName from '../components/ConfigName.vue'
import ConfigHelp from '../components/ConfigHelp.vue'
import ConsoleLogButton from '../components/ConsoleLogButton.vue'
import RequestRange from '../components/logs/RequestRange.vue'
import RequestTable from '../components/logs/RequestTable.vue'
import IndexWaterfall from '../components/IndexWaterfall.vue'

const props = defineProps<{ data: Summary; selection: Selection; rows?: RequestInfo[]; error: string; inferenceCount: number }>()
const rowsByPreset = computed(() => groupedRows(props.data, props.data.runs))
const offset = defineModel<number>('offset', { required: true })
const inferenceOffset = defineModel<number>('inferenceOffset', { required: true })
const waterfall = computed(() => props.selection.requestStage === 'waterfall')
const inference = computed(() => props.selection.requestStage === 'inference')
const pageOffset = computed({
  get: () => inference.value ? inferenceOffset.value : offset.value,
  set: value => { if (inference.value) inferenceOffset.value = value; else offset.value = value },
})
const emit = defineEmits<{ logs: [context: LogContext, request: number] }>()
function open(row: RequestInfo, number: number) {
  emit('logs', { config: props.selection.run!.config, stage: inference.value ? 'inference' : 'index',
    question: row.question }, number)
}
function select(run: Run) {
  location.hash = link('indexing', run, undefined, undefined, props.selection.requestStage)
}
</script>

<template>
  <h2>Indexing</h2>
  <p v-if="!data.runs.length">No pipelines found.</p>
  <div v-else class="panel scroll index-configs">
    <table class="index-table">
      <thead><tr><th>Preset</th><th>Type</th><th>Config</th><th>Status</th><th>Duration</th><th>Nodes</th><th title="Includes parallel edges">Edges</th><th>Recorded requests</th><th>Console logs</th></tr></thead>
      <tbody>
        <tr v-for="{ run, type, presetSpan, typeSpan } in rowsByPreset" :key="type + '/' + run.config" :class="{ current: selection.run === run }" @click="select(run)">
          <GroupCells :preset="run.preset" :type :preset-span :type-span />
          <th>
            <ConfigHelp :run :labels="data.tooltip_labels" />
            <a :href="link('indexing', run, undefined, undefined, selection.requestStage)" @click.stop><ConfigName :run /></a>
          </th>
          <td>
            {{ run.index.status ?? '—' }}
            <span class="completion" :class="{ done: run.index_done }">{{ run.index_done ? 'Complete' : 'Unconfirmed' }}</span>
          </td>
          <td>{{ duration(run.index.duration_ms) }}</td>
          <td>{{ run.index.graph?.nodes ?? "—" }}</td>
          <td>{{ run.index.graph?.edges ?? "—" }}</td>
          <td>{{ run.index.requests }}</td>
          <td><ConsoleLogButton :config="run.config" :available="run.index.has_log" /></td>
        </tr>
      </tbody>
    </table>
  </div>
  <section v-if="selection.run" class="panel card index-details">
    <div class="requests-heading">
      <nav class="request-tabs" aria-label="LLM request stages">
        <a :href="link('indexing', selection.run)" :aria-current="!inference && !waterfall ? 'page' : undefined">Indexing LLM requests</a>
        <a :href="link('indexing', selection.run, undefined, undefined, 'inference')" :aria-current="inference ? 'page' : undefined">Inference LLM requests</a>
        <a :href="link('indexing', selection.run, undefined, undefined, 'waterfall')" :aria-current="waterfall ? 'page' : undefined">Indexing waterfall</a>
      </nav>
      <RequestRange v-if="!waterfall" v-model="pageOffset" :count="inference ? inferenceCount : selection.run.index.requests" />
      <span class="number">{{ runLabel(selection.run) }}</span>
    </div>
    <IndexWaterfall v-if="waterfall" :config="selection.run.config" :count="selection.run.index.requests" />
    <RequestTable v-else :rows :error :offset="pageOffset" :show-question="inference" @open="open" />
  </section>
</template>


<style scoped>
.requests-heading { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin: 0 0 6px }
.requests-heading .number { margin-left: auto }
.request-tabs { margin-left: 0; width: auto; gap: 20px; flex-wrap: wrap }
.request-tabs a { padding: 6px 0 }
</style>
