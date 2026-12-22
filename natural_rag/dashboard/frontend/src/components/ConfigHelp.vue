<script lang="ts">
let closeActive: (() => void) | undefined
</script>

<script setup lang="ts">
import { nextTick, onUnmounted, ref } from 'vue'

defineProps<{ config: string; description: string | null; judge: string | null }>()
const visible = ref(false)
const tooltip = ref<HTMLElement>()

let hideTimer: number | undefined

function cancelHide() {
  window.clearTimeout(hideTimer)
}

function hide() {
  cancelHide()
  visible.value = false
  if (closeActive === hide) closeActive = undefined
}

function scheduleHide() {
  cancelHide()
  hideTimer = window.setTimeout(hide, 200)
}

onUnmounted(hide)

async function show(event: MouseEvent) {
  cancelHide()
  if (closeActive !== hide) closeActive?.()
  closeActive = hide
  const anchor = (event.currentTarget as HTMLElement).getBoundingClientRect()
  visible.value = true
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
  <span v-if="description" class="config-help" title="" :aria-label="description"
        @mouseenter="show" @mouseleave="scheduleHide" @click.stop>?</span>
  <Teleport v-if="visible && description" to="body">
    <div ref="tooltip" class="config-tooltip" role="tooltip"
         @mouseenter="cancelHide" @mouseleave="scheduleHide">
      <p><strong>{{ config }}</strong></p>
      <p v-for="(line, index) in description.split(/\r?\n/)" :key="index">{{ line }}</p>
      <template v-if="judge">
        <hr>
        <p><em>Judged by {{ judge }}</em></p>
      </template>
    </div>
  </Teleport>
</template>

<style scoped>
.config-help {
  display: inline-block;
  margin-right: 0.4em;
  width: 1.25em;
  line-height: 1.25;
  border: 1px solid currentColor;
  border-radius: 50%;
  font-size: 0.85em;
  text-align: center;
  cursor: help;
}
.config-tooltip {
  position: fixed;
  z-index: 10;
  user-select: text;
  cursor: text;
  box-sizing: border-box;
  max-width: min(32rem, 100vw - 16px);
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
/* Keep the gap between the icon and the tooltip hoverable. */
.config-tooltip::before {
  content: '';
  position: absolute;
  inset: 0 100% 0 -8px;
  cursor: default;
}
</style>
