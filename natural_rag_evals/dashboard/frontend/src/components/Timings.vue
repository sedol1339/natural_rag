<script setup lang="ts">
import { duration } from '../time'
import type { LogContext, Answer, Cell } from '../types'
import ConsoleLogButton from './ConsoleLogButton.vue'
import LogButton from './LogButton.vue'

defineProps<{ config: string; question: number; cell: Cell; timing: Answer['timing']; usage?: Answer['usage'] }>()
defineEmits<{ logs: [context: LogContext] }>()
</script>

<template>
  <div class="actions timings">
    <span class="ttft" title="From CLI request start through retrieval to the first generated token of the final response">
      TTFT <strong>{{ duration(timing?.first_token_offset_ms) }}</strong>
    </span>
    <span class="token-usage" title="Token counts of the final inference request">
      Prompt tokens <strong>{{ usage?.input_tokens ?? '—' }}</strong> · Generation <strong>{{ usage?.output_tokens ?? '—' }}</strong>
    </span>
    <LogButton @logs="$emit('logs', $event)" :config :question stage="inference" :count="cell.inference" />
    <LogButton @logs="$emit('logs', $event)" :config :question stage="evaluation" :count="cell.evaluation" />
    <ConsoleLogButton :config :question :available="cell.has_log" />
  </div>
</template>

<style scoped>
.ttft, .token-usage { white-space: nowrap; font-size: 14px; color: var(--muted) }
.ttft strong, .token-usage strong { color: #202b39; font-variant-numeric: tabular-nums }
</style>
