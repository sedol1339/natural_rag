<script setup lang="ts">
import type { LogContext, Summary, Run } from '../types'
import { link, type Selection } from '../router'
import { duration, utc } from '../time'
import EngineLog from '../components/EngineLog.vue'
import LogButton from '../components/LogButton.vue'

defineProps<{ data: Summary; selection: Selection }>()
defineEmits<{ logs: [context: LogContext] }>()
function select(run: Run) {
  location.hash = link('indexing', run)
}
</script>

<template>
  <h2>Indexing</h2>
  <p v-if="!data.runs.length">No pipelines found.</p>
  <div v-else class="panel scroll">
    <table class="index-table">
      <thead><tr><th>Pipeline</th><th>Status</th><th>Duration</th><th>Recorded requests</th><th>LLM requests</th></tr></thead>
      <tbody>
        <tr v-for="run in data.runs" :key="run.config" :class="{ current: selection.run === run }" @click="select(run)">
          <th><a :href="link('indexing', run)" @click.stop>{{ run.config }}</a></th>
          <td>
            {{ run.index.status ?? '—' }}
            <span class="completion" :class="{ done: run.index_done }">{{ run.index_done ? 'Complete' : 'Unconfirmed' }}</span>
          </td>
          <td>{{ duration(run.index.duration_ms) }}</td>
          <td>{{ run.index.requests }}</td>
          <td><LogButton @logs="$emit('logs', $event)" :config="run.config" stage="index" :count="run.index.requests" /></td>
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
    <h3>index.log</h3>
    <EngineLog :config="selection.run.config" :available="selection.run.index.has_log" />
  </section>
</template>
