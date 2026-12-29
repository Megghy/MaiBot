import { afterEach, describe, expect, it, vi } from 'vitest'

const originalLocation = window.location

function stubLocation(overrides: { host?: string; protocol?: string }): void {
  Object.defineProperty(window, 'location', {
    configurable: true,
    writable: true,
    value: {
      protocol: overrides.protocol ?? 'http:',
      host: overrides.host ?? 'localhost:5173',
    },
  })
}

function restoreLocation(): void {
  Object.defineProperty(window, 'location', {
    configurable: true,
    writable: true,
    value: originalLocation,
  })
}

describe('api-base', () => {
  afterEach(() => {
    restoreLocation()
  })

  it('浏览器环境下 HTTP 基址为空，路径原样返回', async () => {
    const { getApiBaseUrl, resolveApiPath } = await import('./api-base')

    await expect(getApiBaseUrl()).resolves.toBe('')
    await expect(resolveApiPath('/api/webui/status')).resolves.toBe('/api/webui/status')
  })

  it('按当前页面协议构造同源 WS 地址', async () => {
    const { getWsBaseUrl } = await import('./api-base')

    stubLocation({ protocol: 'http:', host: 'localhost:5173' })
    await expect(getWsBaseUrl()).resolves.toBe('ws://localhost:5173')

    stubLocation({ protocol: 'https:', host: 'prod.example.com' })
    await expect(getWsBaseUrl()).resolves.toBe('wss://prod.example.com')
  })

  it('订阅后端地址变化为空操作', async () => {
    const { onBackendUrlChanged } = await import('./api-base')
    const callback = vi.fn()

    const unsubscribe = onBackendUrlChanged(callback)
    expect(typeof unsubscribe).toBe('function')
    expect(callback).not.toHaveBeenCalled()
    expect(() => unsubscribe()).not.toThrow()
  })
})
