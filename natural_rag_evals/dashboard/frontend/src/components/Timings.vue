<script setup lang="ts">
import { nextTick, onBeforeUnmount, ref } from 'vue'
import { duration } from '../time'
import type { LogContext, Answer, Cell } from '../types'
import EngineLog from './EngineLog.vue'
import LogButton from './LogButton.vue'

defineProps<{ config: string; question: number; cell: Cell; timing: Answer['timing'] }>()
defineEmits<{ logs: [context: LogContext] }>()
const expanded = ref(false)
const modal = ref<HTMLDialogElement>()
const trigger = ref<HTMLButtonElement>()

async function openLog() {
  expanded.value = true
  await nextTick()
  modal.value?.showModal()
}

function closeLog() {
  modal.value?.close()
  expanded.value = false
  trigger.value?.focus()
}

onBeforeUnmount(() => modal.value?.close())
</script>

<template>
  <div class="actions timings">
    <span class="ttft" title="From CLI request start through retrieval to the first generated token of the final response">
      TTFT <strong>{{ duration(timing?.first_token_offset_ms) }}</strong>
    </span>
    <LogButton @logs="$emit('logs', $event)" :config :question stage="inference" :count="cell.inference" />
    <LogButton @logs="$emit('logs', $event)" :config :question stage="evaluation" :count="cell.evaluation" />
    <button ref="trigger" type="button" aria-haspopup="dialog" :disabled="!cell.has_log"
            :title="cell.has_log ? 'infer.log' : 'No infer.log available'" @click="openLog">Logs</button>
    <dialog v-if="expanded" ref="modal" class="text-log" aria-labelledby="infer-log-title" @cancel.prevent="closeLog" @click.self="closeLog">
      <section class="log-viewer">
        <div class="heading">
          <h2 id="infer-log-title">{{ config }} · Question #{{ question }} · infer.log</h2>
          <button type="button" aria-label="Close" autofocus @click="closeLog">×</button>
        </div>
        <EngineLog :config :question available />
      </section>
    </dialog>
  </div>
</template>

<style scoped>
.ttft { white-space: nowrap; font-size: 14px; color: var(--muted) }
.ttft strong { color: #202b39; font-variant-numeric: tabular-nums }
.log-viewer { display: flex; flex-direction: column; height: 100%; padding: 18px }
.log-viewer :deep(.engine-log) { flex: 1; max-height: none; margin: 0 }
</style>
