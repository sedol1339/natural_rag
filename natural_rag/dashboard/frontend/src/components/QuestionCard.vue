<script setup lang="ts">
import { computed } from 'vue'
import type { Question } from '../types'
import Markdown from './Markdown.vue'
defineEmits<{ source: [doc: string] }>()
const props = defineProps<{ question: Question; index: number }>()
const metadata = computed(() => Object.fromEntries(
  Object.entries(props.question.metadata).filter(([key]) => key !== 'comment')
))
</script>

<template>
  <section class="panel card">
    <h2>Question <span class="number">#{{ index }}</span></h2>
    <p class="preserve">{{ question.text }}</p>
    <p v-if="question.metadata.comment" class="comment">{{ question.metadata.comment }}</p>
    <template v-if="question.reference_answers.length">
      <h3>Reference answers</h3>
      <ul><li v-for="(answer, i) in question.reference_answers" :key="i"><Markdown :text="answer" /></li></ul>
    </template>
    <template v-if="question.relevant?.length">
      <h3>Relevant sources</h3>
      <ul><li v-for="(source, i) in question.relevant" :key="i">
        <button type="button" aria-haspopup="dialog" @click="$emit('source', source.doc_id)">{{ source.doc_id }}</button>
        <div v-for="(loc, j) in source.loc" :key="j" class="muted">{{ Array.isArray(loc) ? loc.join('–') : loc }}</div>
      </li></ul>
    </template>
    <template v-if="Object.keys(metadata).length">
      <h3>Metadata</h3><pre>{{ JSON.stringify(metadata, null, 2) }}</pre>
    </template>
  </section>
</template>
