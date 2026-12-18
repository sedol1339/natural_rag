<script setup lang="ts">
import type { Summary } from '../types'
import { link, type Selection } from '../router'
defineProps<{ data: Summary; selection: Selection }>()
</script>

<template>
  <h2>Indexing</h2>
  <p v-if="!data.runs.length">No pipelines found.</p>
  <div v-else class="panel scroll">
    <table>
      <thead><tr><th>Pipeline</th><th>Status</th><th>Recorded requests</th></tr></thead>
      <tbody>
        <tr v-for="run in data.runs" :key="run.config" :class="{ current: selection.run === run }">
          <th><a :href="link('indexing', run)">{{ run.config }}</a></th>
          <td>{{ run.index_done ? 'Complete' : run.index.status ?? 'Unconfirmed' }}</td>
          <td>{{ run.index.requests }}</td>
        </tr>
      </tbody>
    </table>
  </div>
</template>
