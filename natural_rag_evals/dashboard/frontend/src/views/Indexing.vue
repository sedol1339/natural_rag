<script setup lang="ts">
import type { LogContext, Summary, Run, RequestInfo } from '../types'
import { link, type Selection } from '../router'
import { duration, utc } from '../time'
import ConsoleLogButton from '../components/ConsoleLogButton.vue'
import RequestRange from '../components/logs/RequestRange.vue'

defineProps<{ data: Summary; selection: Selection; rows?: RequestInfo[]; error: string }>()
const offset = defineModel<number>('offset', { required: true })
defineEmits<{ logs: [context: LogContext, request: number] }>()
function select(run: Run) {
  location.hash = link('indexing', run)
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
          <th><a :href="link('indexing', run)" @click.stop>{{ run.config }}</a></th>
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
    <div class="heading"><h2>Indexing details</h2><span class="number">{{ selection.run.config }}</span></div>
    <dl>
      <div><dt>Started</dt><dd>{{ utc(selection.run.index.started_at) }}</dd></div>
      <div><dt>Finished</dt><dd>{{ utc(selection.run.index.finished_at) }}</dd></div>
      <div><dt>Duration</dt><dd>{{ duration(selection.run.index.duration_ms) }}</dd></div>
    </dl>
    <div class="requests-heading">
      <h3>LLM requests</h3>
      <RequestRange v-model="offset" :count="selection.run.index.requests" />
    </div>
    <p v-if="error" role="alert">{{ error }}</p>
    <p v-else-if="!rows" class="muted">Loading requests…</p>
    <p v-else-if="!rows.length" class="muted">No recorded requests.</p>
    <div v-else class="scroll">
      <table class="index-requests">
        <colgroup>
          <col class="request-column" />
          <col class="token-column" span="2" />
          <col span="4" />
        </colgroup>
        <thead><tr>
          <th>Request</th><th>Input tokens</th><th>Output tokens</th>
          <th v-for="i in 4" :key="i">Message {{ i }}</th>
        </tr></thead>
        <tbody>
          <tr v-for="(row, i) in rows" :key="offset + i">
            <td>
              <button type="button" aria-haspopup="dialog" :data-request="offset + i + 1"
                      @click="$emit('logs', { config: selection.run.config, stage: 'index' }, offset + i + 1)">
                View #{{ offset + i + 1 }}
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
.requests-heading { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin: 22px 0 6px }
.requests-heading h3 { margin: 0 }
.index-requests { table-layout: fixed; min-width: 810px }
.request-column { width: 150px }
.index-requests button { white-space: nowrap }
.token-column { width: 106px }
.index-requests th, .index-requests td { vertical-align: middle; padding: 6px 9px }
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
