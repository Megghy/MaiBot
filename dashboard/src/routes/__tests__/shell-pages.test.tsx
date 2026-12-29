import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { NotFoundPage } from '../404'
import { PlannerMonitorPage } from '../monitor'

const { navigateMock } = vi.hoisted(() => ({
  navigateMock: vi.fn(),
}))

vi.mock('@tanstack/react-router', () => ({
  useNavigate: () => navigateMock,
}))

vi.mock('../monitor/maisaka-monitor', () => ({
  MaisakaMonitor: () => <div>监控主体</div>,
}))

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('基础路由页面', () => {
  it('404 页面可以返回首页或调用浏览器后退', async () => {
    const user = userEvent.setup()
    const backSpy = vi.spyOn(window.history, 'back').mockImplementation(() => {})
    render(<NotFoundPage />)

    expect(screen.getByRole('heading', { name: '页面未找到' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: '返回首页' }))
    expect(navigateMock).toHaveBeenCalledWith({ to: '/' })

    await user.click(screen.getByRole('button', { name: '返回上一页' }))
    expect(backSpy).toHaveBeenCalledOnce()
  })

  it('监控入口渲染监控主体', () => {
    render(<PlannerMonitorPage />)
    expect(screen.getByText('监控主体')).toBeInTheDocument()
  })
})
