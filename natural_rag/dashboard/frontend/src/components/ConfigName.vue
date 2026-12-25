<script setup lang="ts">
import type { Run } from '../types'

defineProps<{ run: Run }>()
</script>

<template>
  {{ run.config_name }}<em v-if="run.custom_judge"> [judge: {{ run.judge }}]</em>
</template>

<style scoped>
em { font-style: italic; font-weight: normal }
</style>
