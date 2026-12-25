<script lang="ts">
let closeActive: (() => void) | undefined
</script>

<script setup lang="ts">
import { nextTick, onUnmounted, ref, shallowRef } from 'vue'
import type { Run } from '../types'

defineProps<{ labels: Record<string, string> }>()
const details = shallowRef<Run>()
const tooltip = ref<HTMLElement>()

let hideTimer: number | undefined

function cancelHide() {
  window.clearTimeout(hideTimer)
}

function hide() {
  cancelHide()
  details.value = undefined
  if (closeActive === hide) closeActive = undefined
}

function scheduleHide() {
  cancelHide()
  hideTimer = window.setTimeout(hide, 200)
}

onUnmounted(hide)

defineExpose({ show, scheduleHide })

async function show(event: Event, run: Run) {
  if (!run.description) {
    closeActive?.()
    return
  }
  cancelHide()
  if (closeActive !== hide) closeActive?.()
  closeActive = hide
  const anchor = (event.currentTarget as Element).getBoundingClientRect()
  details.value = run
  await nextTick()
  const box = tooltip.value
  if (!box) return
  const gap = 8
  const left = Math.min(anchor.right + gap, window.innerWidth - box.offsetWidth - gap)
  const top = Math.min(anchor.top, window.innerHeight - box.offsetHeight - gap)
  box.style.left = Math.max(gap, left) + 'px'
  box.style.top = Math.max(gap, top) + 'px'
}
</script>

<template>
  <Teleport v-if="details?.description" to="body">
    <div ref="tooltip" class="config-tooltip" role="tooltip"
         @mouseenter="cancelHide" @mouseleave="scheduleHide">
      <p>{{ labels.preset }}: <strong>{{ details.preset }}</strong></p>
      <p v-for="(model, role) in details.models" :key="role">{{ labels[role] ?? role }}: {{ model }}</p>
      <hr>
      <p>{{ labels.config }}: <strong>{{ details.config_name }}</strong></p>
      <p v-for="(line, index) in details.description.split(/\r?\n/)" :key="index">{{ line }}</p>
      <template v-if="details.judge_description">
        <hr>
        <p><em>{{ labels.judge }} {{ details.judge_description }}</em></p>
      </template>
    </div>
  </Teleport>
</template>

<style scoped>
.config-tooltip {
  position: fixed;
  z-index: 10;
  user-select: text;
  cursor: text;
  box-sizing: border-box;
  max-width: min(32rem, 100vw - 16px);
  max-height: calc(100dvh - 16px);
  overflow-y: auto;
  padding: 10px 14px;
  border-radius: 6px;
  border: 1px solid #dce2e8;
  background: white;
  color: black;
  box-shadow: 0 3px 12px #17233933;
  font: 14px/1.45 system-ui, sans-serif;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.config-tooltip hr {
  margin: 0.6em 0;
  border: 0;
  border-top: 1px solid #dce2e8;
}
.config-tooltip p {
  margin: 0;
}
.config-tooltip p + p {
  margin-top: 0.6em;
}
/* Keep the gap between the trigger and the tooltip hoverable. */
.config-tooltip::before {
  content: '';
  position: absolute;
  inset: 0 100% 0 -8px;
  cursor: default;
}
</style>
