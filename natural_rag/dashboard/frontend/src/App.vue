<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, shallowRef, watch } from 'vue'
import { indexRequests, inferenceRequests, requests, summary } from './api'
import { INDEX_PAGE_SIZE, corpusLink, link, resolve, type LogRoute } from './router'
import CorpusModal from './components/CorpusModal.vue'
import LogsModal from './components/logs/LogsModal.vue'
import type { LogContext, RequestInfo, Summary } from './types'
import Pareto from './views/Pareto.vue'
import Results from './views/Results.vue'
import Indexing from './views/Indexing.vue'

const data = shallowRef<Summary>()
const error = ref('')
const hash = ref(location.hash)
const selection = computed(() => data.value && resolve(data.value, hash.value))
const logs = computed(() => selection.value?.logs)
const contextKey = computed(() => {
  const route = logs.value
  return route && JSON.stringify([selection.value?.tab, route.config, route.question, route.stage])
})

const detailRun = computed(() => selection.value?.tab === 'indexing' ? selection.value.run : undefined)
const inferenceRun = computed(() => selection.value?.requestStage === 'inference' ? detailRun.value : undefined)
const indexRun = computed(() => selection.value?.requestStage === 'index' ? detailRun.value : undefined)
const resultRun = computed(() => selection.value?.tab === 'results' ? selection.value.run : undefined)
const resultQuestion = computed(() => resultRun.value ? selection.value?.question : undefined)
const resultRows = shallowRef<RequestInfo[]>()
const resultError = ref('')
watch([resultRun, resultQuestion], async ([run, question], _, cleanup) => {
  resultRows.value = undefined
  resultError.value = ''
  if (!run || question === undefined) return
  if (!run.cells[question].inference) {
    resultRows.value = []
    return
  }
  const controller = new AbortController()
  cleanup(() => controller.abort())
  try {
    const result = await requests({ config: run.config, stage: 'inference', question }, controller.signal)
    if (!controller.signal.aborted) resultRows.value = result.requests
  } catch (e) {
    if (!controller.signal.aborted) resultError.value = String(e)
  }
}, { immediate: true })
const inferenceCount = computed(() => Object.values(inferenceRun.value?.cells ?? {}).reduce((sum, cell) => sum + cell.inference, 0))
const inferenceOffset = ref(0)
const inferenceRows = shallowRef<RequestInfo[]>()
const inferenceError = ref('')
watch([inferenceRun, logs], ([run, route], [previousRun]) => {
  if (run && route?.stage === 'inference' && route.question !== undefined) {
    const before = Object.entries(run.cells).reduce((sum, [question, cell]) =>
      Number(question) < route.question! ? sum + cell.inference : sum, 0)
    inferenceOffset.value = Math.floor((before + route.request - 1) / INDEX_PAGE_SIZE) * INDEX_PAGE_SIZE
  } else if (run !== previousRun) inferenceOffset.value = 0
})
watch([inferenceRun, inferenceOffset], async ([run, offset], _, cleanup) => {
  inferenceRows.value = undefined
  inferenceError.value = ''
  if (!run) return
  if (!inferenceCount.value) {
    inferenceRows.value = []
    return
  }
  const controller = new AbortController()
  cleanup(() => controller.abort())
  try {
    const result = await inferenceRequests(run.config, offset, controller.signal)
    if (!controller.signal.aborted) inferenceRows.value = result.requests
  } catch (e) {
    if (!controller.signal.aborted) inferenceError.value = String(e)
  }
}, { immediate: true })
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
  const tab = selection.value?.tab ?? 'results'
  const base = link(tab, context, context.question, undefined, selection.value?.requestStage)
  // Back should return to the row whose button opened the dialog.
  if (location.hash !== base) history.replaceState(null, '', base)
  const route = { ...context, request, message: 1 }
  history.pushState({ openedModal: true }, '', link(tab, context, context.question, route))
  navigate()
}

function updateLogs(route: LogRoute) {
  const tab = selection.value?.tab ?? 'results'
  history.replaceState(history.state, '', link(tab, route, route.question, route))
  navigate()
}

function openCorpus(doc?: string) {
  history.pushState({ openedModal: true }, '', corpusLink(selection.value!, doc, doc !== undefined))
  navigate()
}

function changeDocument(doc: string) {
  const current = selection.value!
  history.replaceState(history.state, '', corpusLink(current, doc, current.corpus?.highlight))
  navigate()
}

function closeModal() {
  if (history.state?.openedModal) {
    history.back()
    return
  }
  const current = selection.value!
  history.replaceState(null, '', link(current.tab, current.run, current.question, undefined, current.requestStage))
  navigate()
}

watch(logs, (route, previous) => {
  const current = selection.value
  if (route || !previous || previous.config !== current?.run?.config || (current.tab === 'results' && previous.question !== current.question)) return
  const selector = current.tab === 'indexing' || previous.stage === 'inference'
    ? '.index-requests button[data-request="' + previous.request + '"]' +
      (previous.question === undefined ? '' : '[data-question="' + previous.question + '"]')
    : 'button[data-stage="' + previous.stage + '"]'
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
    <h1 v-if="data && selection"><a :href="corpusLink(selection)" aria-haspopup="dialog" @click.exact.prevent="openCorpus()">{{ data.dataset }}</a></h1>
    <nav v-if="selection" aria-label="Results by stage">
      <a :href="link('indexing', selection.run)" :aria-current="selection.tab === 'indexing' ? 'page' : undefined">Indexing</a>
      <a :href="link('results', selection.run && Object.keys(selection.run.cells).length ? selection.run : undefined, selection.question)"
         :aria-current="selection.tab === 'results' ? 'page' : undefined">Inference &amp; Evaluation</a>
      <a :href="link('pareto')" :aria-current="selection.tab === 'pareto' ? 'page' : undefined">Pareto</a>
    </nav>
  </header>
  <main>
    <p v-if="error" role="alert">{{ error }}</p>
    <template v-else-if="data && selection">
      <p v-if="selection.error" role="alert">{{ selection.error }} <a v-if="selection.run" :href="link(selection.tab, selection.run, selection.question, undefined, selection.requestStage)">Return to result</a>
        <a v-else href="#/">Reset selection</a></p>
      <Indexing v-if="selection.tab === 'indexing'" :data :selection :rows="inferenceRun ? inferenceRows : indexRows" :error="inferenceRun ? inferenceError : indexError" :inference-count="inferenceCount" v-model:offset="indexOffset" v-model:inference-offset="inferenceOffset" @logs="openLogs" />
      <Pareto v-else-if="selection.tab === 'pareto'" :data />
      <Results v-else @source="openCorpus" :data :selection :rows="resultRows" :request-error="resultError" @logs="openLogs" />
    </template>
    <p v-else>Loading results…</p>
  </main>
  <CorpusModal v-if="selection?.corpus && data" :dataset="data.dataset" :doc="selection.corpus.doc"
               :question="selection.corpus.highlight ? selection.question : undefined" @select="changeDocument" @close="closeModal" />
  <LogsModal v-if="logs && data && selection?.run" :run="selection.run" :key="contextKey" :context="logs" :dataset="data.dataset" :index-rows="indexRows" :index-error="indexError" :index-offset="indexOffset" :index-count="indexRun?.index.requests ?? 0" :shared-inference="selection?.tab === 'results' && logs.stage === 'inference'" :inference-rows="resultRows" :inference-error="resultError" @update="updateLogs" @close="closeModal" />
</template>
