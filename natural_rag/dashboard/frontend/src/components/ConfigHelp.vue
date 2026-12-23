<script setup lang="ts">
import { ref } from 'vue'
import type { Run } from '../types'
import ConfigTooltip from './ConfigTooltip.vue'

const props = defineProps<Pick<Run, 'config' | 'description' | 'judge'>>()
const tooltip = ref<InstanceType<typeof ConfigTooltip>>()
</script>

<template>
  <span v-if="description" class="config-help" title="" :aria-label="description"
        @mouseenter="tooltip?.show($event, props)" @mouseleave="tooltip?.scheduleHide()" @click.stop>?</span>
  <ConfigTooltip v-if="description" ref="tooltip" />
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
