<script setup lang="ts">
import Markdown from './Markdown.vue'
import type { Answer } from '../types'
defineProps<{ answer: Answer; config: string; hasAnswer: boolean }>()
</script>

<template>
  <section class="panel card">
    <div class="heading"><h2>Generated answer</h2><span class="number">{{ config }}</span></div>
    <slot />
    <p v-if="!hasAnswer" class="muted">Original answer unavailable. Showing the evaluated text.</p>
    <details v-if="answer.prompt"><summary>Prompt</summary><pre>{{ answer.prompt }}</pre></details>
    <template v-if="answer.answer">
      <div v-if="answer.unevaluated_tail" class="preserve">{{ answer.answer }}<span class="tail" title="Not seen by the judge">{{ answer.unevaluated_tail }}</span></div>
      <Markdown v-else :text="answer.answer" />
    </template>
    <p v-else class="muted">Empty answer.</p>
  </section>
</template>
