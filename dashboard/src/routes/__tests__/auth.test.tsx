import { cleanup, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { AuthPage } from '../auth'
import * as authLib from '@/lib/auth'
import { authApi } from '@/lib/http'

const { navigateMock, setThemeMock } = vi.hoisted(() => ({
  navigateMock: vi.fn(),
  setThemeMock: vi.fn(),
}))

vi.mock('react-i18next', () => {
  const t = (key: string) => key
  return { useTranslation: () => ({ t }) }
})

vi.mock('@tanstack/react-router', () => ({
  useNavigate: () => navigateMock,
}))

vi.mock('@/components/use-theme', () => ({
  useTheme: () => ({
    theme: 'light',
    setTheme: setThemeMock,
    themeConfig: { dashboardStyle: 'default' },
  }),
}))

vi.mock('@/lib/auth', () => ({
  checkAuthStatus: vi.fn(),
}))

vi.mock('@/lib/http', () => ({
  authApi: { post: vi.fn() },
}))

const checkAuthStatusMock = vi.mocked(authLib.checkAuthStatus)
const postMock = vi.mocked(authApi.post)

beforeEach(() => {
  checkAuthStatusMock.mockResolvedValue(false)
  window.history.replaceState(null, '', '/auth')
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  window.history.replaceState(null, '', '/')
})

function getTokenInput(): HTMLInputElement {
  return screen.getByLabelText('Access Token')
}

describe('AuthPage 认证状态检查', () => {
  it('认证状态检查未完成时显示加载文案', () => {
    checkAuthStatusMock.mockReturnValue(new Promise<boolean>(() => {}))
    render(<AuthPage />)
    expect(screen.getByText('auth.checkingAuth')).toBeInTheDocument()
    expect(screen.queryByLabelText('Access Token')).not.toBeInTheDocument()
  })

  it('已认证时直接跳转首页，并清理 URL 中残留的 token', async () => {
    window.history.replaceState(null, '', '/auth?token=leftover')
    checkAuthStatusMock.mockResolvedValue(true)
    render(<AuthPage />)

    await waitFor(() => expect(navigateMock).toHaveBeenCalledWith({ to: '/' }))
    expect(window.location.search).toBe('')
    expect(postMock).not.toHaveBeenCalled()
  })

  it('未认证时渲染登录表单', async () => {
    render(<AuthPage />)

    expect(await screen.findByText('auth.welcome')).toBeInTheDocument()
    expect(getTokenInput()).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'auth.verifyEnter' })).toBeEnabled()
    expect(navigateMock).not.toHaveBeenCalled()
  })
})

describe('AuthPage 手动提交登录', () => {
  it('空 token 提交时显示必填错误且不发请求', async () => {
    const user = userEvent.setup()
    render(<AuthPage />)
    await screen.findByText('auth.welcome')

    await user.click(screen.getByRole('button', { name: 'auth.verifyEnter' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('auth.tokenRequired')
    expect(postMock).not.toHaveBeenCalled()
  })

  it('验证成功时请求后端并跳转首页', async () => {
    postMock.mockResolvedValue({ valid: true })
    const user = userEvent.setup()
    render(<AuthPage />)
    await screen.findByText('auth.welcome')

    await user.type(getTokenInput(), 'secret-token')
    await user.click(screen.getByRole('button', { name: 'auth.verifyEnter' }))

    await waitFor(() =>
      expect(postMock).toHaveBeenCalledWith('/api/webui/auth/verify', {
        body: { token: 'secret-token' },
        errorMessage: 'auth.verifyFailed',
      })
    )
    await waitFor(() => expect(navigateMock).toHaveBeenCalledWith({ to: '/' }))
    expect(checkAuthStatusMock).toHaveBeenCalledTimes(2)
  })

  it('后端返回 valid=false 时展示后端 message 且不跳转', async () => {
    postMock.mockResolvedValue({ valid: false, message: 'Token 无效' })
    const user = userEvent.setup()
    render(<AuthPage />)
    await screen.findByText('auth.welcome')

    await user.type(getTokenInput(), 'wrong-token')
    await user.click(screen.getByRole('button', { name: 'auth.verifyEnter' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Token 无效')
    expect(navigateMock).not.toHaveBeenCalled()
  })

  it('请求抛出 Error 时展示 err.message', async () => {
    postMock.mockRejectedValue(new Error('后端连接失败'))
    const user = userEvent.setup()
    render(<AuthPage />)
    await screen.findByText('auth.welcome')

    await user.type(getTokenInput(), 'any-token')
    await user.click(screen.getByRole('button', { name: 'auth.verifyEnter' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('后端连接失败')
    expect(navigateMock).not.toHaveBeenCalled()
  })

  it('请求抛出非 Error 值时回退到连接失败文案', async () => {
    postMock.mockRejectedValue('boom')
    const user = userEvent.setup()
    render(<AuthPage />)
    await screen.findByText('auth.welcome')

    await user.type(getTokenInput(), 'any-token')
    await user.click(screen.getByRole('button', { name: 'auth.verifyEnter' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('auth.connFailed')
  })
})

describe('AuthPage URL token 自动登录', () => {
  it('query 中的 token 触发自动登录并从 URL 剥离', async () => {
    window.history.replaceState(null, '', '/auth?token=url-query-token')
    postMock.mockResolvedValue({ valid: true })
    render(<AuthPage />)

    await waitFor(() =>
      expect(postMock).toHaveBeenCalledWith('/api/webui/auth/verify', {
        body: { token: 'url-query-token' },
        errorMessage: 'auth.verifyFailed',
      })
    )
    await waitFor(() => expect(navigateMock).toHaveBeenCalledWith({ to: '/' }))
    expect(window.location.search).toBe('')
  })

  it('hash 路径中的 token 也能识别，剥离后保留 hash 路径', async () => {
    window.history.replaceState(null, '', '/auth#/login?token=hash-token')
    postMock.mockResolvedValue({ valid: true })
    render(<AuthPage />)

    await waitFor(() =>
      expect(postMock).toHaveBeenCalledWith('/api/webui/auth/verify', {
        body: { token: 'hash-token' },
        errorMessage: 'auth.verifyFailed',
      })
    )
    expect(window.location.hash).toBe('#/login')
  })

  it('URL token 验证失败时错误上屏，token 保留在输入框供修正', async () => {
    window.history.replaceState(null, '', '/auth?token=bad-url-token')
    postMock.mockResolvedValue({ valid: false, message: '自动登录失败' })
    render(<AuthPage />)

    expect(await screen.findByRole('alert')).toHaveTextContent('自动登录失败')
    expect(getTokenInput().value).toBe('bad-url-token')
    expect(window.location.search).toBe('')
    expect(navigateMock).not.toHaveBeenCalled()
  })
})

describe('AuthPage 主题切换与帮助弹窗', () => {
  it('浅色主题下点击切换按钮调用 setTheme(dark)', async () => {
    const user = userEvent.setup()
    render(<AuthPage />)
    await screen.findByText('auth.welcome')

    await user.click(screen.getByTitle('auth.switchToDark'))
    expect(setThemeMock).toHaveBeenCalledWith('dark')
  })

  it('点击帮助链接打开获取 Token 说明弹窗', async () => {
    const user = userEvent.setup()
    render(<AuthPage />)
    await screen.findByText('auth.welcome')

    await user.click(screen.getByRole('button', { name: /auth\.helpLink/ }))

    expect(await screen.findByText('auth.helpTitle')).toBeInTheDocument()
    expect(screen.getByText('auth.method1Title')).toBeInTheDocument()
    expect(screen.getByText('auth.method2Title')).toBeInTheDocument()
  })
})
