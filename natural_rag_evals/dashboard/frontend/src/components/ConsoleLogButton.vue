<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, useId } from 'vue'
import EngineLog from './EngineLog.vue'

const props = defineProps<{ config: string; question?: number; available: boolean }>()
const id = useId()
const filename = computed(() => props.question === undefined ? 'index.log' : 'infer.log')
const expanded = ref(false)
const modal = ref<HTMLDialogElement>()
const trigger = ref<HTMLButtonElement>()

async function openLog() {
  expanded.value = true
  await nextTick()
  modal.value?.showModal()
}

function closeLog() {
  modal.value?.close()
  expanded.value = false
  trigger.value?.focus()
}

onBeforeUnmount(() => modal.value?.close())
</script>

<template>
    <button ref="trigger" type="button" aria-haspopup="dialog" :disabled="!available"
            :title="available ? filename : 'No ' + filename + ' available'" @click.stop="openLog">Logs</button>
    <dialog v-if="expanded" ref="modal" class="text-log" :aria-labelledby="id" @cancel.prevent="closeLog" @click.stop.self="closeLog">
      <section class="log-viewer">
        <div class="heading">
          <h2 :id="id">{{ config }}<template v-if="question !== undefined"> · Question #{{ question }}</template> · {{ filename }}</h2>
          <button type="button" aria-label="Close" autofocus @click="closeLog">×</button>
        </div>
        <EngineLog :config :question available />
      </section>
    </dialog>
</template>

<style scoped>
.log-viewer { display: flex; flex-direction: column; height: 100%; padding: 18px }
.log-viewer :deep(.engine-log) { flex: 1; max-height: none; margin: 0 }
</style>
