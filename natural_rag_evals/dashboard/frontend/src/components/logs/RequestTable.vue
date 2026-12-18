<script setup lang="ts">
import type { RequestInfo } from '../../types'

withDefaults(defineProps<{ rows?: RequestInfo[]; error: string; offset?: number; question?: number; showQuestion?: boolean; messageCount?: number }>(), {
  offset: 0, messageCount: 4,
})
defineEmits<{ open: [row: RequestInfo, number: number] }>()
function roleLetter(role: string) {
  return role === 'unknown' ? '?' : role.charAt(0).toUpperCase() || '?'
}
</script>

<template>
  <p v-if="error" role="alert">{{ error }}</p>
  <p v-else-if="!rows" class="muted">Loading requests…</p>
  <p v-else-if="!rows.length" class="muted">No recorded requests.</p>
  <div v-else class="scroll">
    <table class="index-requests" :class="{ 'three-messages': messageCount === 3 }">
      <colgroup>
        <col v-if="showQuestion" class="question-column" />
        <col class="request-column" />
        <col class="token-column" span="2" />
        <col :span="messageCount" />
      </colgroup>
      <thead><tr>
        <th v-if="showQuestion">Question</th><th>Request</th><th>Input</th><th>Output</th>
        <th v-for="i in messageCount" :key="i">Message {{ i }}</th>
      </tr></thead>
      <tbody>
        <tr v-for="(row, i) in rows" :key="offset + i">
          <td v-if="showQuestion">{{ row.question }}</td>
          <td>
            <button type="button" aria-haspopup="dialog" :data-request="row.number ?? offset + i + 1" :data-question="row.question ?? question"
                    @click="$emit('open', row, row.number ?? offset + i + 1)">
              View #{{ row.number ?? offset + i + 1 }}
            </button>
          </td>
          <template v-if="row.unreadable">
            <td :colspan="2 + messageCount" class="muted">Cannot read request</td>
          </template>
          <template v-else>
            <td class="tokens" :class="{ 'high-tokens': (row.input_tokens ?? 0) > 5000 }">{{ row.input_tokens ?? '—' }}</td>
            <td class="tokens" :class="{ 'high-tokens': (row.output_tokens ?? 0) > 5000 }">{{ row.output_tokens ?? '—' }}</td>
            <td v-for="n in messageCount" :key="n" class="message-cell">
              <div v-if="row.previews?.[n - 1]" class="message-preview">
                <span class="role-letter" :data-role="row.previews[n - 1].role" :title="row.previews[n - 1].role">
                  {{ roleLetter(row.previews[n - 1].role) }}
                </span>
                <span class="message-text">{{ row.previews[n - 1].text }}</span>
              </div>
            </td>
          </template>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<style scoped>
.question-column { width: 70px }
.index-requests { table-layout: fixed; min-width: 810px }
.index-requests.three-messages { min-width: 670px }
.request-column { width: 110px }
.index-requests button { display: block; height: 20px; padding: 0 6px; line-height: 18px; white-space: nowrap }
.token-column { width: 66px }
.index-requests th, .index-requests td { vertical-align: middle; height: 22px; padding: 0 5px; line-height: 20px }
.index-requests th { white-space: nowrap }
.index-requests td { height: 26px }
.tokens { text-align: right; font-variant-numeric: tabular-nums }
.high-tokens { background: #ffe4c4 }
.message-preview { display: flex; align-items: center; gap: 6px; min-width: 0 }
.message-text { min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis }
.role-letter { flex: 0 0 22px; text-align: center; font-weight: 700; font-size: 12px; border-radius: 4px; background: #e4e9ef; color: #384354 }
.role-letter[data-role=system] { background: #eadfff; color: #5a308a }
.role-letter[data-role=user] { background: #d3e6ff; color: #124e97 }
.role-letter[data-role=assistant] { background: #cff3e1; color: #10623f }
.role-letter[data-role=tool] { background: #ffebc5; color: #804300 }
.role-letter[data-role=developer] { background: #f9dbe9; color: #8b2759 }
.role-letter[data-role=function] { background: #ccefee; color: #155e63 }
</style>
