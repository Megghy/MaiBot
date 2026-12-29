import { afterEach, describe, expect, it, vi } from 'vitest'

import { ApiError } from '../errors'
import { authApi, backendApi } from '../instances'

function jsonResponse(data: unknown, init: ResponseInit = {}): Response {
  return new Response(JSON.stringify(data), { status: 200, ...init })
}

function mockFetch(response: Response): ReturnType<typeof vi.fn> {
  const fn = vi.fn(() => Promise.resolve(response.clone()))
  vi.stubGlobal('fetch', fn)
  return fn
}

function stubLocation(href = 'http://localhost/dashboard'): { href: string } {
  const locationStub = { href }
  vi.stubGlobal('location', locationStub)
  return locationStub
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('http instances', () => {
  it('导出 backendApi 与 authApi 两个客户端实例', () => {
    for (const client of [backendApi, authApi]) {
      expect(client).toEqual(
        expect.objectContaining({
          request: expect.any(Function),
          get: expect.any(Function),
          post: expect.any(Function),
          put: expect.any(Function),
          patch: expect.any(Function),
          delete: expect.any(Function),
        })
      )
    }
  })

  it('backendApi 遇到 401 时把 location 设到 /auth 并抛出认证错误', async () => {
    mockFetch(new Response('', { status: 401 }))
    const locationStub = stubLocation()

    const error = await backendApi.get('/api/webui/status').then(
      () => {
        throw new Error('预期抛出 ApiError，但请求成功了')
      },
      (reason: unknown) => reason
    )

    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({
      message: '认证失败，请重新登录',
      status: 401,
    })
    expect(locationStub.href).toBe('/auth')
  })

  it('authApi 遇到 401 不跳转登录页，透传后端错误信息', async () => {
    mockFetch(jsonResponse({ detail: 'Token 无效' }, { status: 401 }))
    const locationStub = stubLocation('http://localhost/auth')

    await expect(authApi.get('/api/webui/auth/check')).rejects.toMatchObject({
      message: 'Token 无效',
      status: 401,
    })
    expect(locationStub.href).toBe('http://localhost/auth')
  })
})
