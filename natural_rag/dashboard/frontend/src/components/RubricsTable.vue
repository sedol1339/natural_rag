<script setup lang="ts">
import type { Answer, Question, Score } from '../types'
defineProps<{ answer: Answer; question: Question; score: Score | null }>()
</script>

<template>
  <section class="panel card">
    <div class="heading">
      <h2>Evaluation rubrics</h2>
      <strong v-if="score">Score: {{ score.actual }} / {{ score.maximum }}</strong>
      <slot name="heading" />
    </div>
    <p v-if="!answer.verdicts" class="muted">No evaluation for this answer.</p>
    <div v-else class="scroll">
      <table class="rules">
        <thead><tr><th>ID</th><th>Rule</th><th>Score</th><th>Result</th><th>Confidence</th><th>Reasoning</th></tr></thead>
        <tbody>
          <tr v-for="(result, id) in answer.verdicts" :key="id">
            <td>{{ id }}</td>
            <td>{{ question.rules[id].rubric }}
              <div v-if="question.rules[id].comment" class="comment">{{ question.rules[id].comment }}</div>
            </td>
            <td>{{ question.rules[id].score }}</td>
            <td>
              <span class="badge" :class="question.rules[id].score === 0 ? 'neutral' : {
                pass: question.rules[id].score < 0 ? !result.decision : result.decision,
              }">{{ result.decision ? 'Yes' : 'No' }}</span>
            </td>
            <td>{{ result.confidence }}</td><td>{{ result.reasoning }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
