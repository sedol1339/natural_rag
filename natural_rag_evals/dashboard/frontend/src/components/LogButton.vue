<script setup lang="ts">
import { onUnmounted, ref, shallowRef } from 'vue'
import { requests } from '../api'
import { duration } from '../time'
import type { RequestInfo, Stage } from '../types'

const props = defineProps<{ config: string; stage: Stage; count: number; question?: number }>()
const labels = { index: 'View logs', inference: 'Inference logs', evaluation: 'Evaluation logs' }
const modal = ref<HTMLDialogElement>()
const rows = shallowRef<RequestInfo[]>()
const error = ref('')
let active: AbortController | undefined
function close() {
  active?.abort()
  modal.value?.close()
}
onUnmounted(() => active?.abort())

async function open() {
  const controller = new AbortController()
  active = controller
  rows.value = undefined
  error.value = ''
  modal.value?.showModal()
  try {
    const result = await requests(props.config, props.stage, props.question, controller.signal)
    if (!controller.signal.aborted) rows.value = result.requests
  } catch (e) {
    if (!controller.signal.aborted) error.value = String(e)
  }
}
</script>

<template>
  <div class="log-action">
    <button type="button" :disabled="!count" aria-haspopup="dialog" @click="open">
      {{ labels[stage] }}<span v-if="stage !== 'index' && count"> ({{ count }})</span>
    </button>
    <small v-if="!count" class="muted">No recorded requests</small>
  </div>
  <Teleport to="body">
    <dialog v-if="count" ref="modal" aria-label="Recorded requests" @cancel="close" @click.self="close">
      <section class="card">
        <div class="heading">
          <h2>{{ config }} · {{ stage }}<template v-if="question !== undefined"> · Question #{{ question }}</template></h2>
          <button type="button" aria-label="Close" @click="close">×</button>
        </div>
        <p v-if="error" role="alert">{{ error }}</p>
        <p v-else-if="!rows">Loading requests…</p>
        <p v-else-if="!rows.length">No recorded requests</p>
        <div v-else class="scroll">
          <table>
            <thead><tr><th>Request</th><th>Model</th><th>Status</th><th v-if="stage !== 'evaluation'">Duration</th></tr></thead>
            <tbody><tr v-for="(row, i) in rows" :key="i">
              <td>{{ i + 1 }}</td>
              <td v-if="row.unreadable" :colspan="stage === 'evaluation' ? 2 : 3">Cannot read request</td>
              <template v-else>
                <td>{{ row.model ?? '—' }}</td>
                <td>{{ row.status ?? '—' }} {{ row.failed ? 'Failed' : '' }}</td>
                <td v-if="stage !== 'evaluation'">{{ duration(row.duration_ms) }}</td>
              </template>
            </tr></tbody>
          </table>
        </div>
      </section>
    </dialog>
  </Teleport>
</template>
