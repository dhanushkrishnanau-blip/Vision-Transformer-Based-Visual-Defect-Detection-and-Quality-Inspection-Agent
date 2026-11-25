import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { inspectLiveFrame, uploadInspection } from './api.js'

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function stubFetch() {
  let captured = null
  vi.stubGlobal(
    'fetch',
    vi.fn(async (_path, options) => {
      captured = options?.body ?? null
      return { ok: true, json: async () => ({}) }
    }),
  )
  return { get body() { return captured } }
}

// ---------------------------------------------------------------------------
// inspectLiveFrame — roi_bbox FormData behaviour
// ---------------------------------------------------------------------------

describe('inspectLiveFrame', () => {
  let spy

  beforeEach(() => { spy = stubFetch() })
  afterEach(() => { vi.unstubAllGlobals() })

  it('does NOT include roi_bbox when roiBBox is null (auto-detect mode)', async () => {
    const file = new File(['x'], 'frame.jpg', { type: 'image/jpeg' })
    await inspectLiveFrame(file, undefined, null)
    expect(spy.body.has('roi_bbox')).toBe(false)
  })

  it('does NOT include roi_bbox when roiBBox is undefined', async () => {
    const file = new File(['x'], 'frame.jpg', { type: 'image/jpeg' })
    await inspectLiveFrame(file, undefined, undefined)
    expect(spy.body.has('roi_bbox')).toBe(false)
  })

  it('includes roi_bbox with correctly serialized coordinates when a valid ROI is supplied', async () => {
    const file = new File(['x'], 'frame.jpg', { type: 'image/jpeg' })
    const roi = { x1: 0.1, y1: 0.2, x2: 0.8, y2: 0.9 }
    await inspectLiveFrame(file, undefined, roi)
    expect(spy.body.has('roi_bbox')).toBe(true)
    expect(JSON.parse(spy.body.get('roi_bbox'))).toEqual(roi)
  })

  it('always includes the image file', async () => {
    const file = new File(['x'], 'camera-frame.jpg', { type: 'image/jpeg' })
    await inspectLiveFrame(file, undefined, null)
    expect(spy.body.has('file')).toBe(true)
  })

  it('renames the file entry to live-frame.jpg regardless of the source name', async () => {
    const file = new File(['x'], 'original-name.jpg', { type: 'image/jpeg' })
    await inspectLiveFrame(file, undefined, null)
    expect(spy.body.get('file').name).toBe('live-frame.jpg')
  })

  it('includes roi_bbox when ROI has zero-valued coordinates', async () => {
    // A box that starts at the image origin is a valid ROI.
    // Note: { x1:0, ... } is falsy in JS only when the entire object is falsy,
    // but an object is always truthy — this confirms the conditional works correctly.
    const file = new File(['x'], 'frame.jpg', { type: 'image/jpeg' })
    const roi = { x1: 0.0, y1: 0.0, x2: 0.5, y2: 0.5 }
    await inspectLiveFrame(file, undefined, roi)
    expect(spy.body.has('roi_bbox')).toBe(true)
    expect(JSON.parse(spy.body.get('roi_bbox'))).toEqual(roi)
  })

  it('passes the AbortSignal through to fetch', async () => {
    const controller = new AbortController()
    const file = new File(['x'], 'frame.jpg', { type: 'image/jpeg' })
    await inspectLiveFrame(file, controller.signal, null)
    const fetchCall = vi.mocked(globalThis.fetch).mock.calls[0]
    expect(fetchCall[1].signal).toBe(controller.signal)
  })
})

// ---------------------------------------------------------------------------
// uploadInspection — roi_bbox and detector FormData behaviour
// ---------------------------------------------------------------------------

describe('uploadInspection', () => {
  let spy

  beforeEach(() => { spy = stubFetch() })
  afterEach(() => { vi.unstubAllGlobals() })

  it('does NOT include roi_bbox when roiBBox is null', async () => {
    const file = new File(['x'], 'bottle.png', { type: 'image/png' })
    await uploadInspection(file, null)
    expect(spy.body.has('roi_bbox')).toBe(false)
  })

  it('includes roi_bbox when a valid ROI is supplied', async () => {
    const file = new File(['x'], 'bottle.png', { type: 'image/png' })
    const roi = { x1: 0.0, y1: 0.0, x2: 1.0, y2: 1.0 }
    await uploadInspection(file, roi)
    expect(spy.body.has('roi_bbox')).toBe(true)
    expect(JSON.parse(spy.body.get('roi_bbox'))).toEqual(roi)
  })

  it('defaults detector to dinov2 when no detector is supplied', async () => {
    const file = new File(['x'], 'bottle.png', { type: 'image/png' })
    await uploadInspection(file, null)
    expect(spy.body.get('detector')).toBe('dinov2')
  })

  it('sends the requested detector when explicitly supplied', async () => {
    const file = new File(['x'], 'bottle.png', { type: 'image/png' })
    await uploadInspection(file, null, 'patchcore')
    expect(spy.body.get('detector')).toBe('patchcore')
  })

  it('always includes the detector field', async () => {
    const file = new File(['x'], 'bottle.png', { type: 'image/png' })
    await uploadInspection(file, null, 'dinov2')
    expect(spy.body.has('detector')).toBe(true)
  })
})
