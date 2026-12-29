import { describe, expect, it } from 'vitest'

import { getPlatform, getRuntime } from '../runtime'

describe('runtime', () => {
  it('返回浏览器运行时信息', () => {
    expect(getRuntime()).toEqual({
      kind: 'browser',
      userAgent: navigator.userAgent,
      source: 'fallback',
    })
  })

  it('平台固定返回 browser', () => {
    expect(getPlatform()).toBe('browser')
  })
})
