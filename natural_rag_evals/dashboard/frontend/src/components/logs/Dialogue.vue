<script setup lang="ts">
import { computed, ref, watch, watchPostEffect } from 'vue'
import type { Attempt } from '../../types'
import { dialogue, prettyJson } from './steps'

const props = defineProps<{ detail: Attempt; number: number }>()
defineEmits<{ select: [number: number] }>()
const steps = computed(() => dialogue(props.detail))
const list = ref<HTMLElement>()
const selected = computed(() => steps.value[props.number - 1])
const showPretty = ref(false)
const formatted = computed(() => {
  const step = selected.value
  if (step?.role !== 'assistant') return null
  const text = step.text.trim()
  const fenced = /^`{3}(?:json)?([\s\S]*)`{3}$/i.exec(text)
  const json = fenced?.[1].trim() ?? text
  return json.startsWith('{') || json.startsWith('[') ? prettyJson(json) : null
})
watch(selected, () => { showPretty.value = false })

watchPostEffect(() => {
  if (!selected.value || !list.value) return
  const box = list.value
  const active = box.querySelector('[aria-current]')
  if (!active) return
  const bounds = box.getBoundingClientRect()
  const rect = active.getBoundingClientRect()
  if (rect.top < bounds.top) box.scrollTop += rect.top - bounds.top
  else if (rect.bottom > bounds.bottom) box.scrollTop += rect.bottom - bounds.bottom
})
</script>

<template>
  <p v-if="detail.choices > 1" class="muted">Showing the first of {{ detail.choices }} response choices.</p>
  <div v-if="steps.length" class="conversation">
    <div ref="list" class="steps" aria-label="Conversation steps">
      <button v-for="(step, i) of steps" :key="i" type="button"
              :aria-current="number === i + 1 ? 'step' : undefined" @click="$emit('select', i + 1)">
        {{ i + 1 }} <span class="role" :data-role="step.role">{{ step.role }}</span>
        {{ step.name }} {{ step.reply ? '· Reply' : '' }}
        <span class="preview">{{ step.text.slice(0, 180) || 'Empty message' }}</span>
      </button>
    </div>
    <article v-if="selected" :key="number">
      <div class="step-heading">
        <h3>{{ number }} · {{ selected.role }} {{ selected.name }} {{ selected.reply ? '· Reply' : '' }}</h3>
        <button v-if="formatted !== null" type="button" @click="showPretty = !showPretty">
          {{ showPretty ? 'Original' : 'Pretty JSON' }}
        </button>
      </div>
      <p v-if="selected.id" class="muted">Tool call ID · {{ selected.id }}</p>
      <pre v-if="selected.text">{{ showPretty ? formatted : selected.text }}</pre>
      <p v-else class="muted">Empty message</p>
    </article>
    <article v-else role="alert">Message {{ number }} is unavailable. Choose a step from 1 to {{ steps.length }}.</article>
  </div>
  <p v-else>No conversation messages recorded for this request.</p>
</template>

<style scoped>
.conversation { flex: 1; min-height: 160px; display: grid; grid-template-columns: minmax(210px, 28%) minmax(0, 1fr); grid-template-rows: 100%; border: 1px solid var(--line); border-radius: 8px; overflow: hidden }
.steps, article { overflow: auto; overscroll-behavior: contain }
.steps { background: #f6f8fa; border-right: 1px solid var(--line) }
.steps button { display: block; width: 100%; text-align: left; padding: 12px; color: inherit; background: transparent; border: 0; border-bottom: 1px solid var(--line); border-radius: 0; outline-offset: -3px }
.steps button[aria-current] { background: #e2edff; box-shadow: inset 3px 0 var(--accent) }
.role { display: inline-block; padding: 2px 6px; margin: 0 4px; background: #e4e9ef; color: #384354; border-radius: 4px }
[data-role=user] { background: #d3e6ff; color: #124e97 }
[data-role=assistant] { background: #cff3e1; color: #10623f }
[data-role=system], [data-role=developer], [data-role=thinking] { background: #eadfff; color: #5a308a }
[data-role=tools], [data-role=tool], [data-role="tool call"] { background: #ffebc5; color: #804300 }
.preview { display: block; margin-top: 5px; font-weight: 400; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--muted) }
article { padding: 16px }
.step-heading { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 6px }
.step-heading h3 { margin: 0 }
article pre { max-height: none; overflow: visible; background: transparent; padding: 0; font: 14px/1.6 monospace }
@media (max-width: 650px) {
  .conversation { grid-template-columns: 100%; grid-template-rows: 35% 65%; min-height: 270px }
  .steps { border-right: none; border-bottom: 1px solid var(--line) }
}
</style>
