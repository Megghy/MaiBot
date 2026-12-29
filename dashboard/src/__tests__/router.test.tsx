import { isRedirect, Outlet } from '@tanstack/react-router'
import { cleanup, render, screen } from '@testing-library/react'
import { isValidElement, type ReactElement, type ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { checkAuth } from '@/hooks/use-auth'
import { registeredRoutePaths, router } from '@/router'
import { NotFoundPage } from '@/routes/404'

const { StubPage } = vi.hoisted(() => ({
  StubPage: function StubPage() {
    return null
  },
}))

vi.mock('@/routes/404', () => ({
  NotFoundPage: () => <div>页面不存在</div>,
}))
vi.mock('@/components/layout', () => ({
  Layout: ({ children }: { children?: ReactNode }) => <div>{children}</div>,
}))
vi.mock('@/components/route-pending-fallback', () => ({
  RoutePendingFallback: () => <div>加载中</div>,
}))
vi.mock('@/components/error-boundary', () => ({
  RouteErrorBoundary: () => <div>路由错误</div>,
}))
vi.mock('@/hooks/use-auth', () => ({
  checkAuth: vi.fn(),
}))

vi.mock('@/routes/auth', () => ({ AuthPage: StubPage }))
vi.mock('@/routes/index', () => ({ IndexPage: StubPage }))
vi.mock('@/routes/plugin-webui', () => ({
  PluginWebUIPage: StubPage,
  PluginWebUIManagerPage: StubPage,
}))
vi.mock('@/routes/logs', () => ({
  LogViewerPage: StubPage,
  ReasoningLogViewerPage: StubPage,
  StatisticsLogViewerPage: StubPage,
}))
vi.mock('@/routes/config/bot', () => ({ BotConfigPage: StubPage }))
vi.mock('@/routes/config/model', () => ({ ModelConfigPage: StubPage }))
vi.mock('@/routes/config/prompts', () => ({ PromptManagementPage: StubPage }))
vi.mock('@/routes/resource/emoji', () => ({ EmojiManagementPage: StubPage }))
vi.mock('@/routes/resource/chat-memory', () => ({ ChatMemoryPage: StubPage }))
vi.mock('@/routes/monitor/index.tsx', () => ({ PlannerMonitorPage: StubPage }))
vi.mock('@/routes/chat/index', () => ({ ChatPage: StubPage }))
vi.mock('@/routes/plugin-config', () => ({ PluginConfigPage: StubPage }))
vi.mock('@/routes/data-transfer', () => ({ DataTransferPage: StubPage }))
vi.mock('@/routes/settings/index.tsx', () => ({ SettingsPage: StubPage }))
vi.mock('@/routes/manage', () => ({ ManagePage: StubPage }))

const expectedPaths = [
  '/auth',
  '/',
  '/statistics',
  '/config/bot',
  '/config/model',
  '/config/prompts',
  '/resource/emoji',
  '/resource/chat-memory',
  '/extensions',
  '/extensions/$pluginId/$pageId',
  '/plugin-config',
  '/adapter-management',
  '/data-transfer',
  '/files',
  '/logs',
  '/reasoning-process',
  '/planner-monitor',
  '/chat',
  '/manage',
  '/settings',
]

type BeforeLoadFn = (ctx: { location: { pathname: string } }) => void | Promise<void>

function getRootBeforeLoad(): BeforeLoadFn {
  const beforeLoad = router.routeTree.options.beforeLoad
  expect(typeof beforeLoad).toBe('function')
  return beforeLoad as unknown as BeforeLoadFn
}

type RouteNodeLike = {
  id?: string
  parentRoute?: { id?: string }
  options: {
    id?: string
    beforeLoad?: unknown
    component?: unknown
    errorComponent?: unknown
  }
}

type LazyRouteComponent = {
  (props?: unknown): ReactNode
  preload?: () => Promise<unknown>
}

function getRoutesByPath(): Record<string, RouteNodeLike | undefined> {
  return router.routesByPath as unknown as Record<string, RouteNodeLike | undefined>
}

function getProtectedRoute(): RouteNodeLike {
  const routesById = router.routesById as Record<string, RouteNodeLike>
  const matched = Object.entries(routesById).find(
    ([id, route]) => id === '/protected' || id === 'protected' || route.options.id === 'protected'
  )
  expect(matched).toBeDefined()
  return matched![1]
}

function renderErrorComponent(component: unknown, error: Error): ReturnType<typeof render> {
  expect(typeof component).toBe('function')
  const node = (component as (props: { error: Error }) => ReactNode)({ error })
  expect(isValidElement(node)).toBe(true)
  return render(node as ReactElement)
}

describe('router 路由表', () => {
  afterEach(() => {
    cleanup()
  })

  it('routesByPath 精确注册全部页面路径与通配 404', () => {
    const actualKeys = Object.keys(router.routesByPath as unknown as Record<string, unknown>).sort()
    const expectedKeys = [...expectedPaths, '/*'].sort()
    expect(actualKeys).toEqual(expectedKeys)
  })

  it('旧扩展入口跳转插件扩展页', () => {
    const beforeLoad = getRoutesByPath()['/extensions']?.options.beforeLoad as () => void
    expect(typeof beforeLoad).toBe('function')
    try {
      beforeLoad()
      throw new Error('预期跳转插件扩展页')
    } catch (error) {
      expect(isRedirect(error)).toBe(true)
      if (isRedirect(error)) {
        expect(error.options).toMatchObject({
          to: '/plugin-config',
          hash: 'webui-extensions',
          replace: true,
        })
      }
    }
  })

  it('registeredRoutePaths 包含初始化后的完整路由路径', () => {
    expect(registeredRoutePaths).toEqual(new Set(Object.keys(router.routesByPath)))
    expect(registeredRoutePaths.has('/config/bot')).toBe(true)
  })

  it('路由器全局选项与 404 组件符合预期', () => {
    expect(router.options.defaultNotFoundComponent).toBe(NotFoundPage)
    expect(router.options.defaultPendingMs).toBe(120)
    expect(router.options.defaultPendingMinMs).toBe(120)
    expect(router.options.defaultPreload).toBe('intent')
    expect(router.options.defaultPreloadDelay).toBe(80)
    expect(typeof router.options.defaultErrorComponent).toBe('function')
    expect(typeof router.options.defaultPendingComponent).toBe('function')
  })

  it('非首页导航时 beforeLoad 直接放行且不触发鉴权', () => {
    const beforeLoad = getRootBeforeLoad()
    const result = beforeLoad({ location: { pathname: '/settings' } })
    expect(result).toBeUndefined()
    expect(checkAuth).not.toHaveBeenCalled()
  })

  it('首页导航且鉴权通过时 beforeLoad 正常放行', async () => {
    vi.mocked(checkAuth).mockResolvedValueOnce(true)
    const beforeLoad = getRootBeforeLoad()
    await expect(beforeLoad({ location: { pathname: '/' } })).resolves.toBeUndefined()
    expect(checkAuth).toHaveBeenCalledTimes(1)
  })

  it('首页导航且鉴权失败时 beforeLoad 抛出跳转 /auth 的 redirect', async () => {
    vi.mocked(checkAuth).mockResolvedValueOnce(false)
    const beforeLoad = getRootBeforeLoad()
    const error: unknown = await Promise.resolve(beforeLoad({ location: { pathname: '/' } })).then(
      () => {
        throw new Error('预期 beforeLoad 抛出 redirect')
      },
      (reason: unknown) => reason
    )
    expect(isRedirect(error)).toBe(true)
    if (isRedirect(error)) {
      expect(error.options.to).toBe('/auth')
    }
  })

  it('auth 与通配 404 直挂 root，其余受保护页面挂在 protected 下', () => {
    const protectedRoute = getProtectedRoute()
    const routesByPath = getRoutesByPath()
    for (const path of ['/auth', '/*'] as const) {
      expect(routesByPath[path]?.parentRoute?.id).toBe(router.routeTree.id)
    }
    for (const path of expectedPaths) {
      if (path === '/auth') continue
      expect(routesByPath[path]?.parentRoute?.id).toBe(protectedRoute.id)
    }
  })

  it('根组件直接使用 Outlet', () => {
    expect(router.routeTree.options.component).toBe(Outlet)
  })

  it('错误边界与 404 渲染正常', () => {
    const protectedRoute = getProtectedRoute()
    renderErrorComponent(protectedRoute.options.errorComponent, new Error('protected 失败'))
    expect(screen.getByText('路由错误')).toBeInTheDocument()

    cleanup()
    const NotFound = getRoutesByPath()['/*']?.options.component as () => ReactNode
    render(<NotFound />)
    expect(screen.getByText('页面不存在')).toBeInTheDocument()
  })

  it('所有懒加载页面工厂均可 preload 到桩组件', async () => {
    const routesByPath = getRoutesByPath()
    for (const path of expectedPaths.filter((p) => !['/extensions', '/files'].includes(p))) {
      const component = routesByPath[path]?.options.component as LazyRouteComponent | undefined
      expect(typeof component, `${path} 缺少组件`).toBe('function')
      expect(typeof component?.preload, `${path} 不是懒加载组件`).toBe('function')
      await expect(component!.preload!(), `${path} preload 失败`).resolves.toBeUndefined()
      const Comp = component as () => ReactNode
      const view = render(<Comp />)
      view.unmount()
    }
  })
})
