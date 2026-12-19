<script setup lang="ts">
import { ref, shallowRef, watch } from 'vue'
import { details } from '../api'
import type { Selection } from '../router'
import type { LogContext, Summary, Question, Answer, RequestInfo } from '../types'
import Timings from '../components/Timings.vue'
import QualityTable from '../components/QualityTable.vue'
import QuestionCard from '../components/QuestionCard.vue'
import AnswerCard from '../components/AnswerCard.vue'
import RubricsTable from '../components/RubricsTable.vue'
import RequestWaterfall from '../components/logs/RequestWaterfall.vue'
import RequestTable from '../components/logs/RequestTable.vue'
import LogButton from '../components/LogButton.vue'

const props = defineProps<{ data: Summary; selection: Selection; rows?: RequestInfo[]; requestError: string }>()
const emit = defineEmits<{ source: [doc: string]; logs: [context: LogContext, request?: number] }>()
function openRequest(_row: RequestInfo, number: number) {
  emit('logs', { config: props.selection.run!.config, question: props.selection.question, stage: 'inference' }, number)
}
const waterfall = ref(false)
const cards = shallowRef<[Question, Answer]>()
const error = ref('')
watch([() => props.selection.run, () => props.selection.question], async ([run, question], _, cleanup) => {
  cards.value = undefined
  error.value = ''
  if (!run || question === undefined) return
  const controller = new AbortController()
  cleanup(() => controller.abort())
  try {
    const result = await details(run.config, question, controller.signal)
    if (!controller.signal.aborted) cards.value = result
  } catch (e) {
    if (!controller.signal.aborted) error.value = String(e)
  }
}, { immediate: true })
</script>

<template>
  <p v-if="!data.questions.length">No answers or evaluations available.</p>
  <QualityTable v-else :data :selection />
  <template v-if="selection.run && selection.question !== undefined">
    <p v-if="error" role="alert">{{ error }}</p>
    <div v-else-if="cards" class="columns">
      <div class="stack">
        <QuestionCard @source="$emit('source', $event)" :question="cards[0]" :index="selection.question" />
      </div>
      <div class="stack">
        <AnswerCard :answer="cards[1]" :has-answer="selection.run.cells[selection.question].has_answer">
          <template #heading>
            <Timings :config="selection.run.config" :question="selection.question"
                     :has-log="selection.run.cells[selection.question].has_log" :timing="cards[1].timing">
              <button type="button" class="waterfall-toggle" :aria-pressed="waterfall" @click="waterfall = !waterfall">Waterfall</button>
            </Timings>
          </template>
          <div class="answer-requests">
            <RequestWaterfall v-if="waterfall" :rows :error="requestError" :answer="cards[1]" @open="openRequest" />
            <RequestTable v-else :rows :error="requestError" :question="selection.question" :message-count="3" @open="openRequest" />
          </div>
        </AnswerCard>
        <RubricsTable :answer="cards[1]" :question="cards[0]" :score="selection.run.cells[selection.question].score">
          <template #heading>
            <LogButton :config="selection.run.config" :question="selection.question" stage="evaluation"
                       :count="selection.run.cells[selection.question].evaluation" @logs="$emit('logs', $event)" />
          </template>
        </RubricsTable>
      </div>
    </div>
    <p v-else>Loading question {{ selection.question }}…</p>
  </template>
</template>

<style scoped>
.waterfall-toggle[aria-pressed=true] { background: #d3e6ff; border-color: var(--accent) }
.answer-requests { margin-bottom: 14px }
</style>
