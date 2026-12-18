<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, shallowRef, watch } from 'vue'
import { indexRequests, summary } from './api'
import { INDEX_PAGE_SIZE, link, resolve, type LogRoute } from './router'
import LogsModal from './components/logs/LogsModal.vue'
import type { LogContext, RequestInfo, Summary } from './types'
import Results from './views/Results.vue'
import Indexing from './views/Indexing.vue'

const data = shallowRef<Summary>()
const error = ref('')
const hash = ref(location.hash)
const selection = computed(() => data.value && resolve(data.value, hash.value))
const logs = computed(() => selection.value?.logs)
const contextKey = computed(() => {
  const route = logs.value
  return route && JSON.stringify([route.config, route.question, route.stage])
})

const indexRun = computed(() => selection.value?.tab === 'indexing' ? selection.value.run : undefined)
const indexOffset = ref(0)
watch([indexRun, () => logs.value?.stage === 'index' ? logs.value.request : undefined],
  ([run, request], [previousRun]) => {
    if (request !== undefined) indexOffset.value = Math.floor((request - 1) / INDEX_PAGE_SIZE) * INDEX_PAGE_SIZE
    else if (run !== previousRun) indexOffset.value = 0
  })
const indexRows = shallowRef<RequestInfo[]>()
const indexError = ref('')
watch([indexRun, indexOffset], async ([run, offset], _, cleanup) => {
  indexRows.value = undefined
  indexError.value = ''
  if (!run) return
  if (!run.index.requests) {
    indexRows.value = []
    return
  }
  const controller = new AbortController()
  cleanup(() => controller.abort())
  try {
    const result = await indexRequests(run.config, offset, controller.signal)
    if (!controller.signal.aborted) indexRows.value = result.requests
  } catch (e) {
    if (!controller.signal.aborted) indexError.value = String(e)
  }
}, { immediate: true })

function openLogs(context: LogContext, request = 1) {
  const tab = context.stage === 'index' ? 'indexing' : 'results'
  const base = link(tab, context, context.question)
  // Back should return to the row whose button opened the dialog.
  if (location.hash !== base) history.replaceState(null, '', base)
  const route = { ...context, request, message: 1 }
  history.pushState({ openedLogs: true }, '', link(tab, context, context.question, route))
  navigate()
}

function updateLogs(route: LogRoute) {
  const tab = route.stage === 'index' ? 'indexing' : 'results'
  history.replaceState(history.state, '', link(tab, route, route.question, route))
  navigate()
}

function closeLogs() {
  if (history.state?.openedLogs) {
    history.back()
    return
  }
  const current = selection.value!
  history.replaceState(null, '', link(current.tab, current.run, current.question))
  navigate()
}

watch(logs, (route, previous) => {
  const current = selection.value
  if (route || !previous || previous.config !== current?.run?.config || previous.question !== current.question) return
  const selector = previous.stage === 'index'
    ? '.index-requests button[data-request="' + previous.request + '"]'
    : '.timings button[data-stage="' + previous.stage + '"]'
  document.querySelector<HTMLButtonElement>(selector)
    ?.focus({ preventScroll: true })
}, { flush: 'post' })

function navigate() { hash.value = location.hash }
onMounted(async () => {
  window.addEventListener('hashchange', navigate)
  try {
    data.value = await summary()
    document.title = data.value.dataset + ' · Natural RAG'
  } catch (e) { error.value = String(e) }
})
onUnmounted(() => window.removeEventListener('hashchange', navigate))
</script>

<template>
  <header>
    <div class="brand"><span class="mark" aria-hidden="true"><i></i><i></i><i></i></span>Natural RAG</div>
    <h1 v-if="data">{{ data.dataset }}</h1>
    <nav v-if="selection" aria-label="Results by stage">
      <a :href="link('indexing', selection.run)" :aria-current="selection.tab === 'indexing' ? 'page' : undefined">Indexing</a>
      <a :href="link('results', selection.run && Object.keys(selection.run.cells).length ? selection.run : undefined, selection.question)"
         :aria-current="selection.tab === 'results' ? 'page' : undefined">Inference &amp; Evaluation</a>
    </nav>
  </header>
  <main>
    <p v-if="error" role="alert">{{ error }}</p>
    <template v-else-if="data && selection">
      <p v-if="selection.error" role="alert">{{ selection.error }} <a v-if="selection.run" :href="link(selection.tab, selection.run, selection.question)">Return to result</a>
        <a v-else href="#/">Reset selection</a></p>
      <Indexing v-if="selection.tab === 'indexing'" :data :selection :rows="indexRows" :error="indexError" v-model:offset="indexOffset" @logs="openLogs" />
      <Results v-else :data :selection @logs="openLogs" />
    </template>
    <p v-else>Loading results…</p>
  </main>
  <LogsModal v-if="logs" :key="contextKey" :context="logs" :index-rows="indexRows" :index-error="indexError" :index-offset="indexOffset" :index-count="indexRun?.index.requests ?? 0" @update="updateLogs" @close="closeLogs" />
</template>
