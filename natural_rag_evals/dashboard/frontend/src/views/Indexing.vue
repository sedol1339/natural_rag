<script setup lang="ts">
import { computed } from 'vue'
import type { LogContext, Summary, Run, RequestInfo } from '../types'
import { link, type Selection } from '../router'
import { duration } from '../time'
import ConsoleLogButton from '../components/ConsoleLogButton.vue'
import RequestRange from '../components/logs/RequestRange.vue'
import IndexWaterfall from '../components/IndexWaterfall.vue'

const props = defineProps<{ data: Summary; selection: Selection; rows?: RequestInfo[]; error: string; inferenceCount: number }>()
const offset = defineModel<number>('offset', { required: true })
const inferenceOffset = defineModel<number>('inferenceOffset', { required: true })
const waterfall = computed(() => props.selection.requestStage === 'waterfall')
const inference = computed(() => props.selection.requestStage === 'inference')
const pageOffset = computed({
  get: () => inference.value ? inferenceOffset.value : offset.value,
  set: value => { if (inference.value) inferenceOffset.value = value; else offset.value = value },
})
const emit = defineEmits<{ logs: [context: LogContext, request: number] }>()
function open(row: RequestInfo, i: number) {
  emit('logs', { config: props.selection.run!.config, stage: inference.value ? 'inference' : 'index',
    question: row.question }, row.number ?? offset.value + i + 1)
}
function select(run: Run) {
  location.hash = link('indexing', run, undefined, undefined, props.selection.requestStage)
}
function roleLetter(role: string) {
  return role === 'unknown' ? '?' : role.charAt(0).toUpperCase() || '?'
}
</script>

<template>
  <h2>Indexing</h2>
  <p v-if="!data.runs.length">No pipelines found.</p>
  <div v-else class="panel scroll">
    <table class="index-table">
      <thead><tr><th>Pipeline</th><th>Status</th><th>Duration</th><th>Recorded requests</th><th>Console logs</th></tr></thead>
      <tbody>
        <tr v-for="run in data.runs" :key="run.config" :class="{ current: selection.run === run }" @click="select(run)">
          <th><a :href="link('indexing', run, undefined, undefined, selection.requestStage)" @click.stop>{{ run.config }}</a></th>
          <td>
            {{ run.index.status ?? '—' }}
            <span class="completion" :class="{ done: run.index_done }">{{ run.index_done ? 'Complete' : 'Unconfirmed' }}</span>
          </td>
          <td>{{ duration(run.index.duration_ms) }}</td>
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
      <span class="number">{{ selection.run.config }}</span>
    </div>
    <IndexWaterfall v-if="waterfall" :config="selection.run.config" :count="selection.run.index.requests" />
    <p v-else-if="error" role="alert">{{ error }}</p>
    <p v-else-if="!rows" class="muted">Loading requests…</p>
    <p v-else-if="!rows.length" class="muted">No recorded requests.</p>
    <div v-else class="scroll">
      <table class="index-requests">
        <colgroup>
          <col v-if="inference" class="question-column" />
          <col class="request-column" />
          <col class="token-column" span="2" />
          <col span="4" />
        </colgroup>
        <thead><tr>
          <th v-if="inference">Question</th><th>Request</th><th>Input</th><th>Output</th>
          <th v-for="i in 4" :key="i">Message {{ i }}</th>
        </tr></thead>
        <tbody>
          <tr v-for="(row, i) in rows" :key="pageOffset + i">
            <td v-if="inference">{{ row.question }}</td>
            <td>
              <button type="button" aria-haspopup="dialog" :data-request="row.number ?? offset + i + 1" :data-question="row.question"
                      @click="open(row, i)">
                View #{{ row.number ?? offset + i + 1 }}
              </button>
            </td>
            <template v-if="row.unreadable">
              <td colspan="6" class="muted">Cannot read request</td>
            </template>
            <template v-else>
              <td class="tokens" :class="{ 'high-tokens': (row.input_tokens ?? 0) > 5000 }">{{ row.input_tokens ?? '—' }}</td>
              <td class="tokens" :class="{ 'high-tokens': (row.output_tokens ?? 0) > 5000 }">{{ row.output_tokens ?? '—' }}</td>
              <td v-for="n in 4" :key="n" class="message-cell">
                <div v-if="row.previews?.[n - 1]" class="message-preview">
                  <span class="role-letter" :data-role="row.previews[n - 1].role" :title="row.previews[n - 1].role">
                    {{ roleLetter(row.previews[n - 1].role) }}
                  </span>
                  <span class="message-text">{{ row.previews[n - 1].text }}</span>
                </div>
              </td>
            </template>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>


<style scoped>
.requests-heading { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin: 0 0 6px }
.requests-heading .number { margin-left: auto }
.request-tabs { margin-left: 0; width: auto; gap: 20px; flex-wrap: wrap }
.request-tabs a { padding: 6px 0 }
.question-column { width: 90px }
.index-requests { table-layout: fixed; min-width: 810px }
.request-column { width: 150px }
.index-requests button { display: block; height: 20px; padding: 0 12px; line-height: 18px; white-space: nowrap }
.token-column { width: 76px }
.index-requests th, .index-requests td { vertical-align: middle; height: 22px; padding: 0 9px; line-height: 20px }
.index-requests th { white-space: nowrap }
.index-requests td { height: 26px }
.tokens { text-align: right; font-variant-numeric: tabular-nums }
.high-tokens { background: #ffe4c4 }
.message-preview { display: flex; align-items: center; gap: 6px; min-width: 0 }
.message-text { min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis }
.role-letter { flex: 0 0 22px; text-align: center; font-weight: 700; font-size: 12px; border-radius: 4px; background: #e4e9ef; color: #384354 }
.role-letter[data-role=system] { background: #eadfff; color: #5a308a }
.role-letter[data-role=user] { background: #d3e6ff; color: #124e97 }
.role-letter[data-role=assistant] { background: #cff3e1; color: #10623f }
.role-letter[data-role=tool] { background: #ffebc5; color: #804300 }
.role-letter[data-role=developer] { background: #f9dbe9; color: #8b2759 }
.role-letter[data-role=function] { background: #ccefee; color: #155e63 }
</style>
