<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, shallowRef } from 'vue'
import { summary } from './api'
import { link, resolve } from './router'
import LogsModal from './components/logs/LogsModal.vue'
import type { LogContext, Summary } from './types'
import Results from './views/Results.vue'
import Indexing from './views/Indexing.vue'

const logs = shallowRef<LogContext>()
const data = shallowRef<Summary>()
const error = ref('')
const hash = ref(location.hash)
const selection = computed(() => data.value && resolve(data.value, hash.value))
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
      <p v-if="selection.error" role="alert">{{ selection.error }} <a href="#/">Reset selection</a></p>
      <Indexing v-if="selection.tab === 'indexing'" :data :selection @logs="logs = $event" />
      <Results v-else :data :selection @logs="logs = $event" />
    </template>
    <p v-else>Loading results…</p>
  </main>
  <LogsModal v-if="logs" :context="logs" @close="logs = undefined" />
</template>
