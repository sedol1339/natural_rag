<script setup lang="ts">
import { ref } from 'vue'
import { duration } from '../time'
import type { LogContext, Answer, Cell } from '../types'
import EngineLog from './EngineLog.vue'
import LogButton from './LogButton.vue'
defineProps<{ config: string; question: number; cell: Cell; timing: Answer['timing'] }>()
defineEmits<{ logs: [context: LogContext] }>()
const expanded = ref(false)
</script>

<template>
  <section class="panel card timings">
    <h2>Timings</h2>
    <dl>
      <dt>Inference</dt><dd>{{ duration(timing?.duration_ms) }}</dd>
      <dt title="From CLI request start through retrieval to the first generated token of the final response">End-to-end TTFT</dt>
      <dd>{{ duration(timing?.first_token_offset_ms) }}</dd>
      <dt title="From CLI request start to answer readiness on the engine, including retrieval and generation">Time to answer ready</dt>
      <dd>{{ duration(timing?.answer_ready_offset_ms) }}</dd>
    </dl>
    <div class="actions">
      <LogButton @logs="$emit('logs', $event)" :config :question stage="inference" :count="cell.inference" />
      <LogButton @logs="$emit('logs', $event)" :config :question stage="evaluation" :count="cell.evaluation" />
    </div>
    <details v-if="cell.has_log" @toggle="expanded = ($event.target as HTMLDetailsElement).open">
      <summary>infer.log</summary>
      <EngineLog v-if="expanded" :config :question available />
    </details>
    <p v-else class="muted">No infer.log available.</p>
  </section>
</template>
