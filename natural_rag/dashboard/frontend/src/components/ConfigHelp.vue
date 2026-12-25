<script setup lang="ts">
import { ref } from 'vue'
import type { Run } from '../types'
import ConfigTooltip from './ConfigTooltip.vue'

defineProps<{ run: Run; labels: Record<string, string> }>()
const tooltip = ref<InstanceType<typeof ConfigTooltip>>()
</script>

<template>
  <span v-if="run.description" class="config-help" title="" :aria-label="run.description"
        @mouseenter="tooltip?.show($event, run)" @mouseleave="tooltip?.scheduleHide()" @click.stop>?</span>
  <ConfigTooltip v-if="run.description" ref="tooltip" :labels />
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
</style>
