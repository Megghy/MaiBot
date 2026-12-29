import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { AboutTab } from '../AboutTab'
import { SettingsPage } from '../index'

const { navigateMock, routerState } = vi.hoisted(() => ({
  navigateMock: vi.fn(),
  routerState: { searchStr: '', hash: '' },
}))
vi.mock('@tanstack/react-router', () => ({
  useNavigate: () => navigateMock,
  useRouterState: ({
    select,
  }: {
    select: (state: { location: { searchStr: string; hash: string } }) => string
  }) => select({ location: routerState }),
}))
vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }))
vi.mock('../GeneralTab', () => ({ GeneralTab: () => <div>常规页内容</div> }))
vi.mock('../AppearanceTab', () => ({ AppearanceTab: () => <div>外观页内容</div> }))
vi.mock('../SecurityTab', () => ({ SecurityTab: () => <div>安全页内容</div> }))
vi.mock('../OtherTab', () => ({ OtherTab: () => <div>其他页内容</div> }))

beforeEach(() => {
  routerState.searchStr = ''
  routerState.hash = ''
})
afterEach(cleanup)

describe('独立 WebUI 设置页与关于页', () => {
  it('读取路由查询参数，切换时保留其他参数并移除旧版 mode 参数', async () => {
    routerState.searchStr = '?mode=webui&tab=security&extra=keep'
    const view = render(<SettingsPage />)
    expect(screen.getByText('安全页内容')).toBeInTheDocument()
    await userEvent.setup().click(screen.getByRole('tab', { name: 'settings.tabs.other' }))
    expect(navigateMock).toHaveBeenCalledWith({
      href: '/settings?tab=other&extra=keep',
      replace: true,
    })
    routerState.searchStr = '?tab=other&extra=keep'
    view.rerender(<SettingsPage />)
    expect(screen.getByText('其他页内容')).toBeInTheDocument()
  })

  it('缺省或未知标签显示常规页', () => {
    const view = render(<SettingsPage />)
    expect(screen.getByText('常规页内容')).toBeInTheDocument()
    routerState.searchStr = '?tab=unknown'
    view.rerender(<SettingsPage />)
    expect(screen.getByText('常规页内容')).toBeInTheDocument()
  })

  it('切回常规页删除 tab 与旧版 mode 参数', async () => {
    routerState.searchStr = '?tab=about&mode=webui'
    render(<SettingsPage />)
    await userEvent.setup().click(screen.getByRole('tab', { name: 'settings.tabs.general' }))
    expect(navigateMock).toHaveBeenCalledWith({ href: '/settings', replace: true })
  })

  it('关于页展示精简后的版本、许可证和外部仓库链接', () => {
    render(<AboutTab />)
    expect(screen.getByText(/MaiBot Dashboard/)).toBeInTheDocument()
    expect(screen.getByText('GPLv3')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /settings\.about\.visitGitHub/ })).toHaveAttribute(
      'href',
      'https://github.com/Mai-with-u/MaiBot'
    )
  })
})
