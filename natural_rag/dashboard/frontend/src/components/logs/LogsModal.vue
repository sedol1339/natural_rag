<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { attempt, requests } from '../../api'
import { duration } from '../../time'
import type { Attempt, RequestInfo, Run } from '../../types'
import { runLabel, type LogRoute } from '../../router'
import Dialogue from './Dialogue.vue'
import RequestRange from './RequestRange.vue'

const props = defineProps<{ run: Run; context: LogRoute; dataset: string; indexRows?: RequestInfo[]; indexError: string; indexOffset: number; indexCount: number;
  sharedInference: boolean; inferenceRows?: RequestInfo[]; inferenceError: string }>()
const emit = defineEmits<{ close: []; update: [route: LogRoute] }>()
const modal = ref<HTMLDialogElement>()
const fetchedRows = shallowRef<RequestInfo[]>()
const rows = computed(() => props.context.stage === 'index' ? props.indexRows : props.sharedInference ? props.inferenceRows : fetchedRows.value)
const number = computed({
  get: () => props.context.request,
  set: request => emit('update', { ...props.context, request, message: 1 }),
})
const offset = computed(() => props.context.stage === 'index' ? props.indexOffset : 0)
const count = computed(() => props.context.stage === 'index' ? props.indexCount : rows.value?.length ?? 0)
const range = computed({
  get: () => offset.value,
  set: start => { number.value = start + 1 },
})
const current = computed(() => rows.value?.[number.value - offset.value - 1])
const archivePath = computed(() => {
  const filename = current.value?.archive_name
  if (!filename) return ''
  const { config, stage, question } = props.context
  const folder = props.run.judge_preset ? 'evaluate/' + props.run.judge_preset : 'evaluate'
  const directory = stage === 'index' ? 'index' : `${stage === 'inference' ? 'infer' : folder}/${question}`
  return `generated/${props.dataset}/${props.run.run_path ?? config}/requests/${directory}/raw/${filename}`
})
const copiedPath = ref('')
watch(archivePath, () => { copiedPath.value = '' })

async function copyPath() {
  const path = archivePath.value
  if (!path) return
  try {
    await navigator.clipboard.writeText(path)
    copiedPath.value = path
    return
  } catch {
    // The dashboard may be served over plain HTTP, where Clipboard API is unavailable.
    const active = document.activeElement as HTMLElement | null
    const field = document.createElement('textarea')
    field.value = path
    field.style.position = 'fixed'
    field.style.opacity = '0'
    modal.value?.append(field)
    field.select()
    try {
      if (document.execCommand('copy')) {
        copiedPath.value = path
        return
      }
    } catch {
      // Offer manual copying if the browser blocks clipboard access.
    } finally {
      field.remove()
      active?.focus()
    }
    window.prompt('Copy file path', path)
  }
}
const detail = shallowRef<Attempt>()
const error = ref('')
const listError = ref('')
const loadError = computed(() => props.context.stage === 'index' ? props.indexError : props.sharedInference ? props.inferenceError : listError.value)
const listController = new AbortController()

onMounted(async () => {
  modal.value?.showModal()
  if (props.context.stage === 'index' || props.sharedInference) return
  const { signal } = listController
  try {
    const result = await requests(props.context, signal)
    if (!signal.aborted) fetchedRows.value = result.requests
  } catch (e) {
    if (!signal.aborted) listError.value = String(e)
  }
})
onBeforeUnmount(() => {
  listController.abort()
  modal.value?.close()
})

watch(current, async (row, _, cleanup) => {
  detail.value = undefined
  error.value = ''
  if (!row || row.unreadable) return
  const controller = new AbortController()
  cleanup(() => controller.abort())
  try {
    const result = await attempt(props.context, number.value, controller.signal)
    if (!controller.signal.aborted) detail.value = result
  } catch (e) {
    if (!controller.signal.aborted) error.value = String(e)
  }
}, { immediate: true })

function status(row: RequestInfo) {
  const failed = row.failed || (row.status ?? 0) >= 400
  return [row.status, failed ? 'Failed' : ''].join(' ').trim() || '—'
}
</script>

<template>
  <dialog ref="modal" aria-labelledby="log-title" @cancel.prevent="$emit('close')" @click.self="$emit('close')">
    <section class="viewer">
      <div class="heading">
        <h2 id="log-title">{{ runLabel(run) }} · {{ context.stage }}<template v-if="context.question !== undefined"> · Question #{{ context.question }}</template></h2>
        <button type="button" aria-label="Close" autofocus @click="$emit('close')">×</button>
      </div>
      <div v-if="rows && current" class="toolbar">
        <strong>Request {{ number }} of {{ count }}</strong>
        <RequestRange v-if="context.stage === 'index'" v-model="range" :count />
        <select v-if="rows.length > 1" v-model="number" aria-label="Select request">
          <option v-for="(row, i) of rows" :key="offset + i" :value="offset + i + 1">
            {{ offset + i + 1 }} · {{ row.unreadable ? 'Cannot read request' : (row.model ?? '—') + ' · ' + status(row) }}
          </option>
        </select>
        <template v-if="!current.unreadable">
          <strong>{{ current.model ?? '—' }}</strong>
          <span>Status {{ status(current) }}</span>
          <template v-if="context.stage !== 'evaluation'">
            <span>TTFT {{ duration(current.ttft_ms) }}</span>
            <span>Full duration {{ duration(current.full_duration_ms) }}</span>
          </template>
        </template>
        <button v-if="archivePath" type="button" :title="archivePath" @click="copyPath">{{ copiedPath === archivePath ? 'Copied' : 'Copy path' }}</button>
      </div>
      <p v-if="loadError || error" role="alert">{{ loadError || error }}</p>
      <p v-else-if="!rows">Loading requests…</p>
      <p v-else-if="!current" role="alert">Request {{ number }} is no longer available. Reload the page.</p>
      <p v-else-if="current.unreadable" role="alert">Cannot read request {{ number }}.</p>
      <Dialogue v-else-if="detail" :key="number" :detail :number="context.message"
                @select="emit('update', { ...context, message: $event })" />
      <p v-else>Loading conversation…</p>
    </section>
  </dialog>
</template>

<style scoped>
.viewer { display: flex; flex-direction: column; height: 100%; padding: 18px; overflow: auto; overflow-wrap: anywhere }
.heading { justify-content: space-between; gap: 12px }
.heading h2 { margin: 0 }
.heading button { font-size: 20px; padding: 1px 10px }
.toolbar { display: flex; align-items: center; flex-wrap: wrap; gap: 8px 20px; padding: 12px 0; font-size: 14px }
select { font: inherit; max-width: min(100%, 28rem); padding: 6px; border: 1px solid var(--line); border-radius: 6px }
</style>
