<script setup lang="ts">
import type { LogContext } from '../types'

defineProps<LogContext & { count: number }>()
defineEmits<{ logs: [context: LogContext] }>()
const labels = { analysis: 'Analysis', index: 'View logs', inference: 'Inference', evaluation: 'Evaluation' }
</script>

<template>
  <div class="log-action">
    <button type="button" :disabled="!count" aria-haspopup="dialog" :title="!count ? 'No recorded requests' : undefined" :data-stage="stage" @click.stop="$emit('logs', { config, stage, question })">
      {{ labels[stage] }}<span v-if="stage !== 'index' && count"> ({{ count }})</span>
    </button>
    <small v-if="!count && stage === 'index'" class="muted">No recorded requests</small>
  </div>
</template>
