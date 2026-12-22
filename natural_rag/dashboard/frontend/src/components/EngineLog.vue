<script setup lang="ts">
import { ref, watch } from 'vue'
import { engineLog } from '../api'

const props = defineProps<{ config: string; question?: number; available: boolean }>()
const text = ref<string>()
const error = ref('')
watch(() => [props.config, props.question, props.available], async (_, __, cleanup) => {
  text.value = undefined
  error.value = ''
  if (!props.available) return
  const controller = new AbortController()
  cleanup(() => controller.abort())
  try {
    const result = await engineLog(props.config, props.question, controller.signal)
    if (!controller.signal.aborted) text.value = result
  } catch (e) {
    if (!controller.signal.aborted) error.value = String(e)
  }
}, { immediate: true })
</script>

<template>
  <p v-if="!available" class="muted">No {{ question === undefined ? 'index.log' : 'infer.log' }} available.</p>
  <p v-else-if="error" role="alert">{{ error }}</p>
  <p v-else-if="text === undefined" class="muted">Loading log…</p>
  <pre v-else class="engine-log" tabindex="0">{{ text || 'Empty log.' }}</pre>
</template>
