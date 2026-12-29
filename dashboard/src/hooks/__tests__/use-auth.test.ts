import { renderHook, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

const { navigateMock, getAuthStatusMock } = vi.hoisted(() => ({
  navigateMock: vi.fn(),
  getAuthStatusMock: vi.fn(),
}))

vi.mock('@tanstack/react-router', () => ({
  useNavigate: () => navigateMock,
}))

vi.mock('@/lib/auth', () => ({
  getAuthStatus: getAuthStatusMock,
}))

async function loadUseAuth() {
  vi.resetModules()
  return await import('../use-auth')
}

describe('useAuthGuard', () => {
  it('未认证时跳转到 /auth 并结束检查态', async () => {
    getAuthStatusMock.mockResolvedValue({ authenticated: false })
    const { useAuthGuard } = await loadUseAuth()

    const { result } = renderHook(() => useAuthGuard())
    expect(result.current.checking).toBe(true)

    await waitFor(() => expect(result.current.checking).toBe(false))
    expect(navigateMock).toHaveBeenCalledWith({ to: '/auth' })
  })

  it('已认证时不发生跳转', async () => {
    getAuthStatusMock.mockResolvedValue({ authenticated: true })
    const { useAuthGuard } = await loadUseAuth()

    const { result } = renderHook(() => useAuthGuard())
    await waitFor(() => expect(result.current.checking).toBe(false))
    expect(navigateMock).not.toHaveBeenCalled()
  })

  it('认证状态请求抛错时按未认证处理，跳转到 /auth', async () => {
    getAuthStatusMock.mockRejectedValue(new Error('网络错误'))
    const { useAuthGuard } = await loadUseAuth()

    const { result } = renderHook(() => useAuthGuard())
    await waitFor(() => expect(result.current.checking).toBe(false))
    expect(navigateMock).toHaveBeenCalledWith({ to: '/auth' })
  })

  it('30 秒内命中缓存时不重复请求认证状态', async () => {
    getAuthStatusMock.mockResolvedValue({ authenticated: true })
    const { useAuthGuard } = await loadUseAuth()

    const first = renderHook(() => useAuthGuard())
    await waitFor(() => expect(first.result.current.checking).toBe(false))
    expect(getAuthStatusMock).toHaveBeenCalledTimes(1)
    first.unmount()

    const second = renderHook(() => useAuthGuard())
    expect(second.result.current.checking).toBe(false)
    expect(getAuthStatusMock).toHaveBeenCalledTimes(1)
    expect(navigateMock).not.toHaveBeenCalled()
  })

  it('缓存超过 30 秒后失效，重新请求认证状态', async () => {
    const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(1_000)
    getAuthStatusMock.mockResolvedValue({ authenticated: true })
    const { useAuthGuard } = await loadUseAuth()

    const first = renderHook(() => useAuthGuard())
    await waitFor(() => expect(first.result.current.checking).toBe(false))
    first.unmount()

    nowSpy.mockReturnValue(32_001)
    const second = renderHook(() => useAuthGuard())
    expect(second.result.current.checking).toBe(true)
    await waitFor(() => expect(second.result.current.checking).toBe(false))
    expect(getAuthStatusMock).toHaveBeenCalledTimes(2)
  })
})

describe('checkAuth', () => {
  it('返回认证状态中的 authenticated 字段', async () => {
    const { checkAuth } = await loadUseAuth()

    getAuthStatusMock.mockResolvedValue({ authenticated: true })
    await expect(checkAuth()).resolves.toBe(true)

    getAuthStatusMock.mockResolvedValue({ authenticated: false })
    await expect(checkAuth()).resolves.toBe(false)
  })
})
