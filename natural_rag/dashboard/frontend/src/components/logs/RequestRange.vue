<script setup lang="ts">
import { computed } from 'vue'
import { INDEX_PAGE_SIZE } from '../../router'

const props = defineProps<{ count: number }>()
const offset = defineModel<number>({ required: true })
const ranges = computed(() => Array.from(
  { length: Math.ceil(props.count / INDEX_PAGE_SIZE) },
  (_, i) => i * INDEX_PAGE_SIZE,
))
</script>

<template>
  <label v-if="count > INDEX_PAGE_SIZE" class="request-range">
    Request offsets
    <select v-model="offset">
      <option v-for="start in ranges" :key="start" :value="start">
        {{ start }}–{{ Math.min(start + INDEX_PAGE_SIZE, count) - 1 }}
      </option>
    </select>
  </label>
</template>

<style scoped>
.request-range { display: inline-flex; gap: 8px; align-items: center; font-size: 14px; color: var(--muted) }
select { font: inherit; padding: 6px; border: 1px solid var(--line); border-radius: 6px; color: #202b39; background: white }
</style>
