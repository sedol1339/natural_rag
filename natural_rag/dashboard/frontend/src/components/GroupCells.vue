<script setup lang="ts">
defineProps<{ preset: string; type: string; presetSpan: number; typeSpan: number }>()
</script>

<template>
  <th v-if="presetSpan" class="preset" :rowspan="presetSpan" @click.stop><span>{{ preset }}</span></th>
  <th v-if="typeSpan" class="run-type" :rowspan="typeSpan" @click.stop><span>{{ type }}</span></th>
</template>
