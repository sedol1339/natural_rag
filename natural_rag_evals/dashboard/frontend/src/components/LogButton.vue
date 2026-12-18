<script setup lang="ts">
import type { LogContext } from '../types'

defineProps<LogContext & { count: number }>()
defineEmits<{ logs: [context: LogContext] }>()
const labels = { index: 'View logs', inference: 'Inference logs', evaluation: 'Evaluation logs' }
</script>

<template>
  <div class="log-action">
    <button type="button" :disabled="!count" aria-haspopup="dialog" :data-stage="stage" @click.stop="$emit('logs', { config, stage, question })">
      {{ labels[stage] }}<span v-if="stage !== 'index' && count"> ({{ count }})</span>
    </button>
    <small v-if="!count" class="muted">No recorded requests</small>
  </div>
</template>
