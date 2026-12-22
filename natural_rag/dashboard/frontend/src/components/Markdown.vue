<script lang="ts">
import MarkdownIt from 'markdown-it'
const markdown = new MarkdownIt({ html: false })
markdown.disable('image')
</script>

<script setup lang="ts">
defineProps<{ text: string }>()
</script>

<template>
  <div class="markdown" v-html="markdown.render(text)" />
</template>
