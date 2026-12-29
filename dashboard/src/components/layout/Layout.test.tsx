import { forwardRef, type HTMLAttributes, type ReactNode } from 'react'

import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { Layout } from './Layout'

const routerMocks = vi.hoisted(() => ({
  navigate: vi.fn(() => Promise.resolve()),
  pathname: '/',
  status: 'idle' as 'idle' | 'pending',
  subscribe: vi.fn((_event?: string, _callback?: () => void) => () => {}),
}))

const layoutMocks = vi.hoisted(() => {
  const t = (key: string, options?: { page?: string }) =>
    options?.page ? `${key}:${options.page}` : key

  return {
    t,
    announce: vi.fn(),
    checking: false,
    theme: 'light' as 'light' | 'dark' | 'system',
    pageBgType: 'none' as string,
    menuSections: [] as Array<{
      title: string
      items: Array<{ path: string; label: string }>
    }>,
  }
})

vi.mock('@tanstack/react-router', () => ({
  useRouter: () => ({
    navigate: routerMocks.navigate,
    get state() {
      return { location: { pathname: routerMocks.pathname } }
    },
    subscribe: routerMocks.subscribe,
  }),
  useRouterState: ({
    select,
  }: {
    select: (state: {
      location: { pathname: string }
      status: 'idle' | 'pending'
    }) => unknown
  }) =>
    select({
      location: { pathname: routerMocks.pathname },
      status: routerMocks.status,
    }),
}))
vi.mock('motion/react', () => {
  const MotionDiv = forwardRef<
    HTMLDivElement,
    HTMLAttributes<HTMLDivElement> & {
      animate?: unknown
      initial?: unknown
      layout?: boolean | 'position' | 'size'
      transition?: unknown
      variants?: unknown
    }
  >(({ animate, initial, layout, transition, variants, ...props }, ref) => (
    <div
      ref={ref}
      data-motion-layout={layout === false ? 'false' : layout}
      data-motion-configured={
        [animate, initial, layout, transition, variants].some(Boolean) ? 'true' : undefined
      }
      {...props}
    />
  ))
  MotionDiv.displayName = 'MotionDiv'

  return {
    AnimatePresence: ({ children }: { children: ReactNode }) => children,
    motion: { div: MotionDiv },
  }
})
vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: layoutMocks.t }),
}))

vi.mock('@/components/background-layer', () => ({
  BackgroundLayer: () => null,
}))
vi.mock('@/components/back-to-top', () => ({
  BackToTop: () => <div data-testid="back-to-top">BackToTop</div>,
}))
vi.mock('@/components/http-warning-banner', () => ({
  HttpWarningBanner: () => null,
}))
vi.mock('@/components/ui/announcer-context', () => ({
  useAnnounce: () => layoutMocks.announce,
}))
vi.mock('@/components/ui/skip-nav', () => ({
  SkipNav: () => null,
}))
vi.mock('@/components/ui/tooltip', () => ({
  TooltipProvider: ({ children }: { children: ReactNode }) => children,
}))
vi.mock('@/components/use-theme', () => ({
  useTheme: () => ({
    setTheme: vi.fn(),
    theme: layoutMocks.theme,
    themeConfig: { dashboardStyle: 'default' },
  }),
}))
vi.mock('@/lib/plugin-webui', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/plugin-webui')>()),
  usePluginWebUI: () => ({
    extensions: [],
    loading: false,
    error: null,
    preferences: { hidden: [], order: [] },
  }),
}))
vi.mock('@/hooks/use-auth', () => ({
  useAuthGuard: () => ({ checking: layoutMocks.checking }),
}))
vi.mock('@/hooks/use-background', () => ({
  useBackground: () => ({ config: { type: layoutMocks.pageBgType } }),
}))
vi.mock('./Header', () => ({
  Header: ({
    actualTheme,
    onSidebarToggle,
    onTopbarToggle,
    onWorkspaceNavigate,
    sidebarOpen,
    topbarCollapsed,
    workspaceMode,
  }: {
    actualTheme: 'light' | 'dark'
    onSidebarToggle: () => void
    onTopbarToggle: () => void
    onWorkspaceNavigate: (to: '/' | '/chat' | '/logs') => void
    sidebarOpen: boolean
    topbarCollapsed: boolean
    workspaceMode: 'settings' | 'chat' | 'logs'
  }) => (
    <div
      data-testid="header"
      data-actual-theme={actualTheme}
      data-sidebar-open={String(sidebarOpen)}
      data-topbar-collapsed={String(topbarCollapsed)}
      data-workspace-mode={workspaceMode}
    >
      <button type="button" onClick={onSidebarToggle}>
        切换侧栏模式
      </button>
      <button type="button" onClick={onTopbarToggle}>
        切换顶栏
      </button>
      <button type="button" onClick={() => onWorkspaceNavigate('/chat')}>
        切换到麦麦聊天
      </button>
      <button type="button" onClick={() => onWorkspaceNavigate('/logs')}>
        切换到日志
      </button>
      <button type="button" onClick={() => onWorkspaceNavigate('/')}>
        切换到设置
      </button>
    </div>
  ),
}))
vi.mock('./MobileRouteHeader', () => ({
  MobileRouteHeader: () => null,
}))
vi.mock('./MobileTabBar', () => ({
  MobileTabBar: () => <nav data-testid="mobile-tabbar" />,
}))
vi.mock('./Sidebar', () => ({
  Sidebar: ({
    menuSections,
    onSidebarFix,
    sidebarOpen,
  }: {
    menuSections: Array<{ title: string }>
    onSidebarFix: () => void
    sidebarOpen: boolean
  }) => (
    <div
      data-testid="sidebar"
      data-sidebar-open={String(sidebarOpen)}
      data-section-titles={menuSections.map((section) => section.title).join(',')}
    >
      <button type="button" onClick={onSidebarFix}>
        切换为固定模式
      </button>
    </div>
  ),
}))
vi.mock('./use-menu-sections', () => ({
  useMenuSections: () => layoutMocks.menuSections,
}))

function getHeader() {
  return screen.getByTestId('header')
}

function getWorkspaceContent(container: HTMLElement) {
  return container.querySelector('[data-dashboard-workspace-content="true"]')
}

function getMain() {
  return document.querySelector('[data-dashboard-main="true"]')
}

describe('Layout 工作区切换与壳层', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.clearAllMocks()
    localStorage.clear()
    routerMocks.pathname = '/'
    routerMocks.status = 'idle'
    routerMocks.navigate.mockImplementation(() => Promise.resolve())
    layoutMocks.checking = false
    layoutMocks.theme = 'light'
    layoutMocks.pageBgType = 'none'
    layoutMocks.menuSections = []
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation((callback) => {
      return window.setTimeout(() => callback(0), 0)
    })
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation((frameId) => {
      window.clearTimeout(frameId)
    })
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('认证检查中只展示校验文案，不挂载壳层', () => {
    layoutMocks.checking = true
    render(
      <Layout>
        <div>首页内容</div>
      </Layout>
    )

    expect(screen.getByText('layout.verifyingLogin')).toBeInTheDocument()
    expect(document.querySelector('[data-dashboard-shell="true"]')).not.toBeInTheDocument()
  })

  it('目标 workspace 提交新 Outlet 前保持隐藏，避免旧首页闪现', () => {
    const view = render(
      <Layout>
        <div>首页内容</div>
      </Layout>
    )

    fireEvent.click(screen.getByRole('button', { name: '切换到日志' }))
    act(() => {
      vi.advanceTimersByTime(280 + 180)
    })
    expect(routerMocks.navigate).toHaveBeenCalledWith({ to: '/logs' })

    routerMocks.pathname = '/logs'
    routerMocks.status = 'pending'
    view.rerender(
      <Layout>
        <div>首页内容</div>
      </Layout>
    )

    const workspaceContent = getWorkspaceContent(view.container)
    expect(workspaceContent).toHaveClass('invisible')

    routerMocks.status = 'idle'
    view.rerender(
      <Layout>
        <div>日志内容</div>
      </Layout>
    )
    act(() => {
      vi.advanceTimersByTime(0)
    })

    expect(workspaceContent).not.toHaveClass('invisible')
    expect(screen.getByText('日志内容')).toBeInTheDocument()
  })

  it('侧栏宽度与顶栏折叠状态会持久化到 localStorage', () => {
    localStorage.setItem('maibot-layout-sidebar-open', 'maybe')
    localStorage.setItem('maibot-layout-topbar-collapsed', 'maybe')
    render(
      <Layout>
        <div>首页内容</div>
      </Layout>
    )

    expect(getHeader()).toHaveAttribute('data-sidebar-open', 'true')
    expect(getHeader()).toHaveAttribute('data-topbar-collapsed', 'false')

    fireEvent.click(screen.getByRole('button', { name: '切换顶栏' }))
    expect(getHeader()).toHaveAttribute('data-topbar-collapsed', 'true')
    expect(localStorage.getItem('maibot-layout-topbar-collapsed')).toBe('true')
  })

  it.each([
    ['/chat', 'settings', false],
    ['/logs', 'logs', false],
    ['/statistics', 'logs', false],
    ['/reasoning-process/detail', 'logs', false],
    ['/planner-monitor', 'settings', false],
    ['/config/bot', 'settings', true],
  ] as const)('路径 %s 映射工作区 %s，返回顶部=%s', (pathname, workspace, showBackToTop) => {
    routerMocks.pathname = pathname
    layoutMocks.menuSections = [
      {
        title: 'sidebar.groups.coreConfig',
        items: [{ path: '/config/bot', label: 'sidebar.menu.botMainConfig' }],
      },
    ]
    render(
      <Layout>
        <div>页面内容</div>
      </Layout>
    )

    expect(getHeader()).toHaveAttribute('data-workspace-mode', workspace)
    expect(Boolean(screen.queryByTestId('back-to-top'))).toBe(showBackToTop)
    if (workspace === 'settings') {
      expect(screen.getAllByTestId('sidebar').length).toBeGreaterThan(0)
    } else {
      expect(screen.queryByTestId('sidebar')).not.toBeInTheDocument()
      expect(screen.getByTestId('mobile-tabbar')).toBeInTheDocument()
    }
  })

  it('路由解析后更新标题、播报并在主区外时回收焦点', () => {
    let onResolved: (() => void) | undefined
    const unsubscribe = vi.fn()
    layoutMocks.menuSections = [
      {
        title: 'sidebar.groups.coreConfig',
        items: [{ path: '/config/bot', label: 'sidebar.menu.botMainConfig' }],
      },
    ]
    routerMocks.subscribe.mockImplementation((_event?: string, callback?: () => void) => {
      onResolved = callback
      return unsubscribe
    })

    const { unmount } = render(
      <Layout>
        <button type="button">内部按钮</button>
      </Layout>
    )

    const main = getMain() as HTMLElement
    const focusSpy = vi.spyOn(main, 'focus')
    document.body.tabIndex = -1
    document.body.focus()

    routerMocks.pathname = '/config/bot'
    act(() => {
      onResolved?.()
      vi.advanceTimersByTime(0)
    })
    expect(document.title).toBe('sidebar.menu.botMainConfig — MaiBot Dashboard')
    expect(layoutMocks.announce).toHaveBeenCalledWith(
      'a11y.navigatedTo:sidebar.menu.botMainConfig',
      'polite'
    )
    expect(focusSpy).toHaveBeenCalledWith({ preventScroll: true })

    unmount()
    expect(unsubscribe).toHaveBeenCalled()
  })
})
