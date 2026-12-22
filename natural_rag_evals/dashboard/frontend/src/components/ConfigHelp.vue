<script setup lang="ts">
defineProps<{ description: string | null }>()
</script>

<template>
  <span v-if="description" class="config-help" :title="description" @click.stop>?</span>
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
