/**
 * Provider/model allow-lists (issue #8).
 *
 * The guard used to wrap every agent-loop `llm/stream` request. A deployment
 * that mixes models wants the guard only on the routes that actually loop, and
 * every other request passed through untouched — no wrapper, no detector state.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { markAgentLoopRequest } from '@deepseek-ai/dsh-llm'
import * as plugin from '../lib/index.js'

/** Cross-call judgement only; the mid-stream breakers are switched off. */
const CONFIG = {
  maxThinkingSteps: 3,
  minReasoningChars: 2048,
  similarityThreshold: 0.8,
  escalate: 'steer',
  maxFires: 4,
  cancelCause: 'thinking-loop',
  maxRepeatedText: 0,
  maxRepeatedCycleChars: 0,
  minRepeatedCycleChars: 512,
  maxRepeatedReasoningCycleChars: 0,
  minRepeatedReasoningCycleChars: 512,
  maxRepeatedReasoningLineChars: 0,
  minRepeatedReasoningLineCoverage: 0.6,
  minRepeatedReasoningLineConcentration: 4,
  maxRepeatedTextLineChars: 0,
  minRepeatedTextLineCoverage: 0.6,
  minRepeatedTextLineConcentration: 4,
  breakCode: 'REPETITIVE_OUTPUT',
  breakCorrection: true,
  resumeAfterBreak: false,
  providers: [],
  models: [],
}

/** A host that captures what the plugin does to a live stream. */
function host(overrides = {}) {
  const steered = []
  let agentsGetCalls = 0
  const agent = {
    inject: () => {},
    steer: (m) => steered.push(m),
    cancel: () => {},
  }
  let stream = null
  const ctx = {
    logger: { warn: () => {}, debug: () => {}, info: () => {}, error: () => {} },
    agents: { get: () => { agentsGetCalls += 1; return agent } },
    on: (event, listener) => { if (event === 'llm/stream') stream = listener },
  }
  plugin.apply(ctx, { ...CONFIG, ...overrides })
  assert.equal(typeof stream, 'function')
  return { stream, steered, agentsGetCalls: () => agentsGetCalls }
}

/** An agent-loop request carrying the route fields the allow-lists inspect. */
function optionsFor(provider, model) {
  const options = { sessionId: 's1' }
  if (provider !== undefined) options.provider = provider
  if (model !== undefined) options.model = model
  return markAgentLoopRequest(options)
}

/** A reasoning-only call long enough to trip the cross-call threshold. */
function reasoningOnlyCall(reasoning) {
  return [
    { type: 'block-start', index: 0, blockType: 'reasoning' },
    ...(reasoning.match(/[\s\S]{1,64}/g) || []).map((t) => ({ type: 'reasoning-delta', index: 0, text: t })),
    { type: 'block-end', index: 0, block: { type: 'reasoning', text: reasoning } },
    { type: 'finish', reason: { kind: 'stop' } },
  ]
}

/** A reasoning stream whose verbatim cycle trips the reasoning-cycle rule. */
function bleedingChunks() {
  return reasoningOnlyCall('Let me check the parser state.\n'.repeat(40))
}

/** Drive the waterfall once, recording whether the listener returned `next()` itself. */
async function drive(stream, options, chunks) {
  const source = async function* next() { for (const c of chunks) yield c }
  let passthrough
  const result = stream(options, () => {
    passthrough = source()
    return passthrough
  })
  const out = []
  for await (const c of result) out.push(c)
  return { out, result, passthrough }
}

/* -------------------------------------------------------------------------- */
/* schema                                                                     */
/* -------------------------------------------------------------------------- */

test('the schema defaults both allow-lists to empty and keeps configured values', () => {
  const shipped = plugin.Config({})
  assert.deepEqual(shipped.providers, [])
  assert.deepEqual(shipped.models, [])
  const narrowed = plugin.Config({ providers: ['deepseek'], models: ['deepseek-chat'] })
  assert.deepEqual(narrowed.providers, ['deepseek'])
  assert.deepEqual(narrowed.models, ['deepseek-chat'])
  assert.throws(() => plugin.Config({ providers: 'deepseek' }))
})

/* -------------------------------------------------------------------------- */
/* matching                                                                   */
/* -------------------------------------------------------------------------- */

test('a request outside the provider allow-list is passed through unwrapped', async () => {
  const { stream, steered, agentsGetCalls } = host({ providers: ['deepseek'], maxRepeatedReasoningCycleChars: 512 })
  const chunks = bleedingChunks()
  const { out, result, passthrough } = await drive(stream, optionsFor('openai', 'm'), chunks)

  // Returning `next()` itself is the zero-wrapping contract: a wrapper that
  // filters chunks after starting would still be a wrapper.
  assert.equal(result, passthrough, 'an allow-list miss must return next() itself')
  assert.equal(agentsGetCalls(), 0, 'a skipped request must not look up the agent')
  assert.equal(steered.length, 0)
  assert.deepEqual(out, chunks)
})

test('a request inside the provider allow-list is guarded', async () => {
  const { stream, steered } = host({ providers: ['deepseek'], maxRepeatedReasoningCycleChars: 512 })
  const chunks = bleedingChunks()
  const { out } = await drive(stream, optionsFor('deepseek', 'm'), chunks)

  assert.equal(steered.length, 1)
  const total = chunks.filter((c) => c.type === 'reasoning-delta').reduce((n, c) => n + c.text.length, 0)
  const emitted = out.filter((c) => c.type === 'reasoning-delta').reduce((n, c) => n + c.text.length, 0)
  assert.ok(emitted < total, `the guarded stream must be cut, emitted ${emitted} of ${total} chars`)
})

test('the model allow-list guards only the listed models', async () => {
  const chunks = bleedingChunks()
  for (const [model, guarded] of [['deepseek-chat', true], ['deepseek-reasoner', false]]) {
    const { stream, steered } = host({ models: ['deepseek-chat'], maxRepeatedReasoningCycleChars: 512 })
    await drive(stream, optionsFor('deepseek', model), chunks)
    assert.equal(steered.length, guarded ? 1 : 0, `model ${model}`)
  }
})

test('allow-list matching is exact and case-sensitive, and OR within one list', async () => {
  const chunks = bleedingChunks()
  const cases = [
    { providers: ['deepseek', 'moonshot'], provider: 'moonshot', guarded: true },
    { providers: ['DeepSeek'], provider: 'deepseek', guarded: false },
    { providers: ['deep'], provider: 'deepseek', guarded: false },
  ]
  for (const { providers, provider, guarded } of cases) {
    const { stream, steered } = host({ providers, maxRepeatedReasoningCycleChars: 512 })
    await drive(stream, optionsFor(provider, 'm'), chunks)
    assert.equal(steered.length, guarded ? 1 : 0, `${providers.join(',')} vs ${provider}`)
  }
})

test('provider and model allow-lists combine with AND', async () => {
  const chunks = bleedingChunks()
  const config = { providers: ['deepseek'], models: ['deepseek-chat'], maxRepeatedReasoningCycleChars: 512 }
  const cases = [
    ['deepseek', 'deepseek-chat', true],
    ['deepseek', 'deepseek-reasoner', false],
    ['openai', 'deepseek-chat', false],
  ]
  for (const [provider, model, guarded] of cases) {
    const { stream, steered } = host(config)
    await drive(stream, optionsFor(provider, model), chunks)
    assert.equal(steered.length, guarded ? 1 : 0, `${provider}/${model}`)
  }
})

test('a request missing an allow-listed field never matches', async () => {
  const chunks = bleedingChunks()
  const { stream, steered, agentsGetCalls } = host({ providers: ['deepseek'], maxRepeatedReasoningCycleChars: 512 })
  const { result, passthrough } = await drive(stream, optionsFor(undefined, 'deepseek-chat'), chunks)
  assert.equal(result, passthrough)
  assert.equal(steered.length, 0)
  assert.equal(agentsGetCalls(), 0)

  // Without an allow-list the request is still guarded, as before.
  const shipped = host({ maxRepeatedReasoningCycleChars: 512 })
  const { out } = await drive(shipped.stream, optionsFor(undefined, undefined), chunks)
  assert.equal(shipped.steered.length, 1)
  assert.ok(out.length < chunks.length, 'the default configuration must still cut the stream')
})

/* -------------------------------------------------------------------------- */
/* state isolation                                                            */
/* -------------------------------------------------------------------------- */

test('pass-through requests do not feed the stall counter', async () => {
  const { stream, steered } = host({ providers: ['deepseek'] })
  const call = reasoningOnlyCall('x'.repeat(4096))

  for (let i = 0; i < 2; i++) await drive(stream, optionsFor('deepseek', 'm'), call)
  assert.equal(steered.length, 0, 'two stalled calls are below maxThinkingSteps=3')

  // If skipped requests reached the detector, the third of these would fire.
  for (let i = 0; i < 3; i++) await drive(stream, optionsFor('openai', 'm'), call)
  assert.equal(steered.length, 0, 'pass-through calls must not count toward the threshold')

  await drive(stream, optionsFor('deepseek', 'm'), call)
  assert.equal(steered.length, 1, 'the third guarded stalled call must fire')
})
