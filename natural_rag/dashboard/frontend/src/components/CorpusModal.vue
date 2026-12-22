<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { corpus, documentCard, type DocumentCard } from '../api'

const props = defineProps<{ dataset: string; doc?: string; question?: number }>()
const emit = defineEmits<{ select: [doc: string]; close: [] }>()
const dialog = ref<HTMLDialogElement>()
const content = ref<HTMLElement>()
const documents = shallowRef<string[]>()
const selected = computed(() => props.doc ?? documents.value?.[0])
const card = shallowRef<DocumentCard>()
const error = ref('')
const listing = new AbortController()

onMounted(async () => {
  dialog.value!.showModal()
  try {
    const result = await corpus(listing.signal)
    if (listing.signal.aborted) return
    documents.value = result.documents
    if (props.doc === undefined && result.documents.length) emit('select', result.documents[0])
  } catch (e) { error.value = String(e) }
})
onBeforeUnmount(() => {
  listing.abort()
  dialog.value?.close()
})

watch([documents, selected, () => props.question], async ([ids, id, question], _, cleanup) => {
  if (!ids || id === undefined) return
  card.value = undefined
  error.value = ''
  const index = ids.indexOf(id)
  if (index < 0) {
    error.value = 'Unknown document “' + id + '”.'
    return
  }
  dialog.value?.querySelector('[aria-current]')?.scrollIntoView?.({ block: 'nearest' })
  const controller = new AbortController()
  cleanup(() => controller.abort())
  try {
    const result = await documentCard(index, question, controller.signal)
    if (controller.signal.aborted) return
    if (result.id !== id) throw new Error('Document list changed. Reload the page.')
    card.value = result
    await nextTick()
    content.value?.querySelector('mark')?.scrollIntoView?.({ block: 'center' })
  } catch (e) {
    if (!controller.signal.aborted) error.value = String(e)
  }
}, { flush: 'post' })
</script>

<template>
  <dialog ref="dialog" aria-labelledby="corpus-title" @cancel.prevent="emit('close')" @click.self="emit('close')">
    <section class="corpus">
      <div class="heading">
        <h2 id="corpus-title">{{ dataset }} · {{ selected ?? 'Documents' }}</h2>
        <button type="button" aria-label="Close" autofocus @click="emit('close')">×</button>
      </div>
      <aside aria-label="Documents">
        <button v-for="id in documents" :key="id" type="button" :aria-current="id === selected || undefined"
                @click="emit('select', id)">{{ id }}</button>
      </aside>
      <div ref="content" class="content" tabindex="0">
        <p v-if="error" role="alert">{{ error }}</p>
        <p v-else-if="documents?.length === 0">No documents.</p>
        <p v-else-if="!card">Loading…</p>
        <template v-else>
          <p v-if="card.missing.length" class="muted">Not found in this text: {{ card.missing.join(' · ') }}</p>
          <pre><template v-for="(part, i) in card.parts" :key="i">{{ part.before }}<mark>{{ part.match }}</mark></template>{{ card.tail }}</pre>
        </template>
      </div>
    </section>
  </dialog>
</template>

<style scoped>
.corpus { display: grid; height: 100%; grid-template-columns: min(30%, 320px) minmax(0, 1fr); grid-template-rows: auto minmax(0, 1fr); overflow-wrap: anywhere }
.heading { grid-column: 1 / -1; padding: 12px 18px; border-bottom: 1px solid var(--line); flex-wrap: nowrap }
aside, .content { overflow: auto; overscroll-behavior: contain }
aside { padding: 8px; border-right: 1px solid var(--line); background: #f5f7fa }
aside button { display: block; width: 100%; text-align: left; background: transparent; border: 0; padding: 8px; color: inherit; overflow-wrap: anywhere }
aside button[aria-current] { color: white; background: var(--accent) }
.content { padding: 16px }
pre { margin: 0; padding: 0; max-height: none; overflow: visible; white-space: pre-wrap; background: transparent; font: 14px/1.6 monospace }
mark { background-color: #ffe486; color: inherit }
</style>
