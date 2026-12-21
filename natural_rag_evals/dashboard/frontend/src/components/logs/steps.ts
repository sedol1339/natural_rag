import type { Attempt, Message } from '../../types'

export interface Step {
  role: string
  text: string
  reply: boolean
  name?: string
  id?: string
}

function format(value: unknown) {
  return typeof value === 'string' ? value : value == null ? '' : JSON.stringify(value, null, 2)
}

export function prettyJson(text: string): string | null {
  try {
    return JSON.stringify(JSON.parse(text), null, 2)
  } catch {
    return null
  }
}

function formatArguments(value: unknown) {
  return typeof value === 'string' ? prettyJson(value) ?? value : format(value)
}

export function dialogue(attempt: Attempt) {
  const steps: Step[] = []
  const names = new Map<string, string>()
  function append(message: Message, reply: boolean) {
    const text = format(message.content)
    const id = message.tool_call_id
    const start = steps.length
    for (const field of ['reasoning_content', 'reasoning', 'thinking', 'reasoning_details'] as const) {
      const value = message[field]
      if (Array.isArray(value) && !value.length) continue
      const reasoning = format(value)
      if (reasoning.trim()) steps.push({ role: 'thinking', name: field, text: reasoning, reply })
    }
    if (text.trim() || (!message.tool_calls?.length && steps.length === start)) {
      steps.push({
        role: message.role || (reply ? 'assistant' : 'unknown'),
        name: (id && names.get(id)) || message.name, id, text, reply,
      })
    }
    for (const call of message.tool_calls ?? []) {
      if (call.id && call.name) names.set(call.id, call.name)
      steps.push({
        role: 'tool call', id: call.id ?? undefined, name: call.name ?? undefined,
        text: formatArguments(call.arguments), reply,
      })
    }
  }
  for (const message of attempt.messages) append(message, false)
  if (attempt.tools?.length) {
    const firstMessage = steps.findIndex(step => step.role !== 'system' && step.role !== 'developer')
    steps.splice(firstMessage === -1 ? steps.length : firstMessage, 0, {
      role: 'tools', text: format(attempt.tools), reply: false,
    })
  }
  if (attempt.reply) append(attempt.reply, true)
  return steps
}
