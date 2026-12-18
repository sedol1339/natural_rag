<script setup lang="ts">
import { ref, shallowRef, watch } from 'vue'
import { details } from '../api'
import type { Selection } from '../router'
import type { LogContext, Summary, Question, Answer } from '../types'
import Timings from '../components/Timings.vue'
import QualityTable from '../components/QualityTable.vue'
import QuestionCard from '../components/QuestionCard.vue'
import AnswerCard from '../components/AnswerCard.vue'
import RubricsTable from '../components/RubricsTable.vue'

const props = defineProps<{ data: Summary; selection: Selection }>()
defineEmits<{ logs: [context: LogContext] }>()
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
        <QuestionCard :question="cards[0]" :index="selection.question" />
      </div>
      <div class="stack">
        <AnswerCard :answer="cards[1]" :config="selection.run.config" :has-answer="selection.run.cells[selection.question].has_answer">
          <Timings @logs="$emit('logs', $event)" :config="selection.run.config" :question="selection.question"
                   :cell="selection.run.cells[selection.question]" :timing="cards[1].timing" :usage="cards[1].usage" />
        </AnswerCard>
        <RubricsTable :answer="cards[1]" :question="cards[0]" :score="selection.run.cells[selection.question].score" />
      </div>
    </div>
    <p v-else>Loading question {{ selection.question }}…</p>
  </template>
</template>
