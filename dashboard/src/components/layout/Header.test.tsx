import type {
  AnchorHTMLAttributes,
  HTMLAttributes,
  MouseEvent as ReactMouseEvent,
  ReactElement,
  ReactNode,
} from 'react'

import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { Header } from './Header'
import type { WebUIExtension } from '@/lib/plugin-webui'

const mocks = vi.hoisted(() => ({
  pathname: '/',
  inheritedFrom: 'header',
  t: vi.fn((key: string) => key),
  toggleTheme: vi.fn(),
}))

vi.mock('@tanstack/react-router', () => ({
  Link: ({
    to,
    children,
    onClick,
    ...props
  }: { to: string; children: ReactNode } & AnchorHTMLAttributes<HTMLAnchorElement>) => (
    <a
      href={to}
      {...props}
      onClick={(event) => {
        event.preventDefault()
        onClick?.(event)
      }}
    >
      {children}
    </a>
  ),
  useRouterState: ({
    select,
  }: {
    select: (state: { location: { pathname: string } }) => unknown
  }) => select({ location: { pathname: mocks.pathname } }),
}))

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: mocks.t,
    i18n: { language: 'zh' },
  }),
}))

vi.mock('motion/react', async () => {
  const { forwardRef } = await import('react')

  const MotionHeader = forwardRef<
    HTMLElement,
    HTMLAttributes<HTMLElement> & {
      animate?: unknown
      initial?: unknown
      transition?: unknown
    }
  >(({ animate, initial, transition, ...props }, ref) => (
    <header
      ref={ref}
      data-motion={animate || initial || transition ? 'true' : undefined}
      {...props}
    />
  ))
  MotionHeader.displayName = 'MotionHeader'

  const MotionDiv = ({
    animate: _animate,
    initial: _initial,
    transition: _transition,
    onAnimationComplete: _onAnimationComplete,
    ...props
  }: HTMLAttributes<HTMLDivElement> & {
    onAnimationComplete?: unknown
    animate?: unknown
    initial?: unknown
    transition?: unknown
  }) => <div {...props} />

  const MotionSpan = ({
    children,
    layoutId,
    transition,
    ...props
  }: HTMLAttributes<HTMLSpanElement> & {
    layoutId?: string
    transition?: unknown
  }) => (
    <span data-layout-id={layoutId} data-transition={transition ? 'true' : undefined} {...props}>
      {children}
    </span>
  )

  return {
    LayoutGroup: ({ children }: { children: ReactNode }) => <>{children}</>,
    motion: {
      div: MotionDiv,
      header: MotionHeader,
      span: MotionSpan,
    },
  }
})

vi.mock('@/components/background-layer', () => ({
  BackgroundLayer: ({ layerId }: { layerId: string }) => (
    <div data-testid={`background-${layerId}`} />
  ),
}))

vi.mock('@/components/ui/dropdown-menu', () => ({
  DropdownMenu: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  DropdownMenuTrigger: ({ children }: { children: ReactNode }) => <>{children}</>,
  DropdownMenuContent: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  DropdownMenuItem: ({
    children,
    onClick,
  }: {
    children: ReactNode
    onClick?: (event: ReactMouseEvent<HTMLButtonElement>) => void
  }) => (
    <button type="button" onClick={onClick}>
      {children}
    </button>
  ),
}))

vi.mock('@/components/ui/tabs', async () => {
  const { cloneElement, forwardRef } = await import('react')
  const TabsList = forwardRef<HTMLDivElement, HTMLAttributes<HTMLDivElement>>((props, ref) => (
    <div ref={ref} {...props} />
  ))
  TabsList.displayName = 'TabsList'

  return {
    Tabs: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    TabsList,
    TabsTrigger: ({
      asChild,
      children,
      value,
      ...props
    }: HTMLAttributes<HTMLDivElement> & { asChild?: boolean; value?: string }) =>
      asChild ? (
        cloneElement(children as ReactElement<Record<string, unknown>>, {
          ...props,
          role: 'tab',
          'data-workspace-tab': value,
        })
      ) : (
        <div role="tab" data-workspace-tab={value} {...props}>
          {children}
        </div>
      ),
  }
})

vi.mock('@/components/use-theme', () => ({
  toggleThemeWithTransition: mocks.toggleTheme,
}))

vi.mock('@/hooks/use-background', () => ({
  useBackground: () => ({
    config: { type: 'color', color: '#123456' },
    inheritedFrom: mocks.inheritedFrom,
  }),
}))

function makeProps(
  overrides: Partial<Parameters<typeof Header>[0]> = {}
): Parameters<typeof Header>[0] {
  return {
    sidebarOpen: true,
    actualTheme: 'dark',
    onSidebarToggle: vi.fn(),
    onThemeChange: vi.fn(),
    onTopbarToggle: vi.fn(),
    onWorkspaceNavigate: vi.fn(),
    topbarCollapsed: false,
    workspaceMode: 'settings',
    ...overrides,
  }
}

describe('Header', () => {
  beforeEach(() => {
    mocks.pathname = '/'
    mocks.inheritedFrom = 'header'
  })

  afterEach(() => {
    document.querySelectorAll('[data-log-viewer-switcher="true"]').forEach((node) => node.remove())
    cleanup()
    vi.clearAllMocks()
    vi.restoreAllMocks()
    vi.useRealTimers()
  })

  it('插件顶部标签保留原始标题并通过宿主工作区切换导航', () => {
    const extension: WebUIExtension = {
      schema_version: 2,
      plugin_id: 'test.plugin',
      workspace_title: '消息统计',
      pages: [
        {
          id: 'overview',
          mode: 'declarative',
          title: '概览',
          description: '',
          placement: 'workspace',
          icon: 'chart',
          queries: {},
          actions: {},
          content: [],
        },
      ],
    }
    const props = makeProps({ extensions: [extension] })
    render(<Header {...props} />)
    fireEvent.click(screen.getByRole('tab', { name: '消息统计' }))
    expect(props.onWorkspaceNavigate).toHaveBeenCalledWith('/extensions/test.plugin/overview')
    expect(mocks.t).not.toHaveBeenCalledWith('消息统计')
  })

  it('最多展示两个插件工作区，当前工作区保持可见，其余进入更多菜单', () => {
    const extensions: WebUIExtension[] = ['first', 'second', 'third'].map((plugin_id) => ({
      schema_version: 2,
      plugin_id,
      workspace_title: plugin_id,
      pages: [
        {
          id: 'overview',
          mode: 'declarative',
          title: 'Overview',
          description: '',
          placement: 'workspace',
          icon: 'puzzle',
          queries: {},
          actions: {},
          content: [],
        },
      ],
    }))
    render(<Header {...makeProps({ extensions, workspaceMode: 'plugin:third' })} />)
    expect(screen.getByRole('tab', { name: 'first' })).toBeInTheDocument()
    expect(screen.getByRole('tab', { name: 'third' })).toBeInTheDocument()
    expect(screen.queryByRole('tab', { name: 'second' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'pluginWebUI.more' })).toBeInTheDocument()
  })

  it('触发顶栏主要操作与工作区切换，且不包含已移除的搜索框与外链文档按钮', () => {
    const props = makeProps()
    render(<Header {...props} />)

    expect(screen.getByTestId('background-header')).toBeInTheDocument()
    expect(screen.queryByRole('search')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'header.viewDocs' })).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'header.switchSidebarToHover' }))
    fireEvent.click(screen.getAllByRole('button', { name: 'header.collapseTopbar' })[0])
    fireEvent.click(screen.getAllByRole('button', { name: 'header.switchToLight' })[0])
    fireEvent.click(screen.getByRole('tab', { name: 'workspace.logs' }))

    expect(props.onSidebarToggle).toHaveBeenCalledOnce()
    expect(props.onTopbarToggle).toHaveBeenCalledOnce()
    expect(mocks.toggleTheme).toHaveBeenCalledWith('light', props.onThemeChange, expect.anything())
    expect(props.onWorkspaceNavigate).toHaveBeenCalledWith('/logs')
  })

  it('折叠顶栏且继承页面背景时不渲染独立顶栏背景层', () => {
    mocks.inheritedFrom = 'page'
    const props = makeProps({ topbarCollapsed: true, sidebarOpen: false })
    const { container } = render(<Header {...props} />)

    expect(container.querySelector('[data-dashboard-header-collapsed="true"]')).toBeInTheDocument()
    expect(screen.queryByTestId('background-header')).not.toBeInTheDocument()
    fireEvent.click(screen.getAllByRole('button', { name: 'header.expandTopbar' })[0])
    expect(props.onTopbarToggle).toHaveBeenCalledOnce()
  })

  it('日志工作区隐藏侧栏切换，日志槽位可见', () => {
    render(<Header {...makeProps({ workspaceMode: 'logs', sidebarOpen: true })} />)
    expect(screen.getByRole('button', { name: 'header.switchSidebarToHover' })).toHaveClass(
      'lg:hidden'
    )
    expect(document.getElementById('log-viewer-topbar-tabs')).toHaveClass('sm:flex')
  })

  it('当前工作区标签的普通点击不导航，修饰键点击也不拦截切换', () => {
    const props = makeProps({ workspaceMode: 'settings' })
    render(<Header {...props} />)

    fireEvent.click(screen.getByRole('tab', { name: 'workspace.settings' }))
    fireEvent.click(screen.getByRole('tab', { name: 'workspace.logs' }), { metaKey: true })
    fireEvent.click(screen.getByRole('tab', { name: 'workspace.logs' }), { button: 1 })
    expect(props.onWorkspaceNavigate).not.toHaveBeenCalled()
  })

  it('顶栏操作悬停会清掉工作区高亮，离开后延迟消失', () => {
    vi.useFakeTimers()
    render(<Header {...makeProps()} />)

    const logsTab = screen.getByRole('tab', { name: 'workspace.logs' })
    const themeButton = screen.getAllByRole('button', { name: 'header.switchToLight' })[0]

    fireEvent.pointerEnter(logsTab)
    fireEvent.pointerEnter(themeButton)
    expect(themeButton).toHaveAttribute('data-header-action-highlighted', 'true')
    expect(logsTab.querySelector('[data-layout-id="topbar-selection-pill"]')).not.toBeInTheDocument()

    fireEvent.pointerLeave(themeButton)
    act(() => {
      vi.advanceTimersByTime(600)
    })
    expect(themeButton).toHaveAttribute('data-header-action-highlighted', 'false')
  })
})
