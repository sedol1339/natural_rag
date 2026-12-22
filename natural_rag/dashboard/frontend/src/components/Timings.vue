<script setup lang="ts">
import { duration } from '../time'
import type { Answer } from '../types'
import ConsoleLogButton from './ConsoleLogButton.vue'

defineProps<{ config: string; question: number; hasLog: boolean; timing: Answer['timing'] }>()
</script>

<template>
  <div class="timings">
    <span class="ttft" title="From CLI request start through retrieval to the first generated token of the final response">
      End-to-End TTFT: <strong>{{ duration(timing?.first_token_offset_ms) }}</strong>
    </span>
    <slot />
    <ConsoleLogButton :config :question :available="hasLog" />
  </div>
</template>

<style scoped>
.timings { display: flex; align-items: center; gap: 12px; flex-wrap: wrap }
.ttft { white-space: nowrap; font-size: 14px; color: var(--muted) }
.ttft strong { color: #202b39; font-variant-numeric: tabular-nums }
</style>
