import {
  createRootRoute,
  createRoute,
  createRouter,
  lazyRouteComponent,
  Outlet,
  redirect,
} from '@tanstack/react-router'
import { NotFoundPage } from './routes/404'
import { Layout } from './components/layout'
import { RoutePendingFallback } from './components/route-pending-fallback'
import { checkAuth } from './hooks/use-auth'
import { RouteErrorBoundary } from './components/error-boundary'

// Root 路由
const rootRoute = createRootRoute({
  component: Outlet,
  beforeLoad: ({ location }) => {
    // 只在目标路由确实是首页时异步鉴权。使用 window.location 会读到导航前的旧路径，
    // 并让离开首页的工作区切换无故进入 pending 状态。
    if (location.pathname !== '/') {
      return
    }

    return checkAuth().then((authenticated) => {
      if (!authenticated) {
        throw redirect({ to: '/auth' })
      }
    })
  },
})

// 认证路由（无 Layout）
const authRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/auth',
  component: lazyRouteComponent(() => import('./routes/auth'), 'AuthPage'),
})

// 受保护的路由 Root（带 Layout）
const protectedRoute = createRoute({
  getParentRoute: () => rootRoute,
  id: 'protected',
  component: () => (
    <Layout>
      <Outlet />
    </Layout>
  ),
  errorComponent: ({ error }) => <RouteErrorBoundary error={error} />,
})

const pluginWebUIRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/extensions/$pluginId/$pageId',
  component: lazyRouteComponent(() => import('./routes/plugin-webui'), 'PluginWebUIPage'),
})

const pluginWebUIManagerRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/extensions',
  beforeLoad: () => {
    throw redirect({ to: '/plugin-config', hash: 'webui-extensions', replace: true })
  },
})

// 首页路由
const indexRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/',
  component: lazyRouteComponent(() => import('./routes/index'), 'IndexPage'),
})

// 详细统计路由
const statisticsRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/statistics',
  component: lazyRouteComponent(() => import('./routes/logs'), 'StatisticsLogViewerPage'),
})

// 配置路由 - 麦麦主程序配置
const botConfigRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/config/bot',
  beforeLoad: ({ location }) => {
    const params = new URLSearchParams(location.searchStr)
    if (params.get('mode') !== 'webui') return
    params.delete('mode')
    const search = params.size ? `?${params.toString()}` : ''
    const hash = location.hash ? `#${location.hash.replace(/^#/, '')}` : ''
    throw redirect({ href: `/settings${search}${hash}`, replace: true })
  },
  component: lazyRouteComponent(() => import('./routes/config/bot'), 'BotConfigPage'),
})

// 配置路由 - 麦麦模型配置
const modelConfigRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/config/model',
  component: lazyRouteComponent(() => import('./routes/config/model'), 'ModelConfigPage'),
})

// 配置路由 - Prompt 管理
const promptManagementRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/config/prompts',
  component: lazyRouteComponent(() => import('./routes/config/prompts'), 'PromptManagementPage'),
})

// 资源管理路由 - 表情包管理
const emojiManagementRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/resource/emoji',
  component: lazyRouteComponent(() => import('./routes/resource/emoji'), 'EmojiManagementPage'),
})

// 资源管理路由 - 群聊记忆（ChatMagicContext）
const chatMemoryRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/resource/chat-memory',
  component: lazyRouteComponent(() => import('./routes/resource/chat-memory'), 'ChatMemoryPage'),
})

// 日志查看器路由
const logsRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/logs',
  component: lazyRouteComponent(() => import('./routes/logs'), 'LogViewerPage'),
})

const reasoningProcessRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/reasoning-process',
  component: lazyRouteComponent(() => import('./routes/logs'), 'ReasoningLogViewerPage'),
})

// MaiSaka 聊天流监控路由
const plannerMonitorRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/planner-monitor',
  component: lazyRouteComponent(() => import('./routes/monitor/index.tsx'), 'PlannerMonitorPage'),
})

const filesRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/files',
  beforeLoad: () => {
    throw redirect({ to: '/data-transfer', search: { tab: 'files' }, replace: true })
  },
})

// 移动端管理页路由：底部标签栏「管理」，汇总侧栏的全部入口
const manageRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/manage',
  component: lazyRouteComponent(() => import('./routes/manage'), 'ManagePage'),
})

// 本地聊天室路由
const chatRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/chat',
  validateSearch: (search: Record<string, unknown>): { observe?: string } => ({
    observe: typeof search.observe === 'string' && search.observe ? search.observe : undefined,
  }),
  component: lazyRouteComponent(() => import('./routes/chat/index'), 'ChatPage'),
})

// 插件配置路由
const pluginConfigRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/plugin-config',
  component: lazyRouteComponent(() => import('./routes/plugin-config'), 'PluginConfigPage'),
})

// 适配器管理路由：复用插件配置页，仅展示 adapter 类型插件
const adapterManagementRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/adapter-management',
  component: lazyRouteComponent(() => import('./routes/plugin-config'), 'PluginConfigPage'),
})

// 数据管理：迁移备份与文件管理共用入口。
const dataTransferRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/data-transfer',
  validateSearch: (search: Record<string, unknown>): { tab?: 'transfer' | 'files' } => ({
    tab: search.tab === 'files' ? 'files' : undefined,
  }),
  component: lazyRouteComponent(() => import('./routes/data-transfer'), 'DataTransferPage'),
})

const settingsRoute = createRoute({
  getParentRoute: () => protectedRoute,
  path: '/settings',
  component: lazyRouteComponent(() => import('./routes/settings/index.tsx'), 'SettingsPage'),
})

// 404 路由
const notFoundRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '*',
  component: NotFoundPage,
})

// 路由树
const routeTree = rootRoute.addChildren([
  authRoute,
  protectedRoute.addChildren([
    pluginWebUIRoute,
    pluginWebUIManagerRoute,
    indexRoute,
    statisticsRoute,
    botConfigRoute,
    modelConfigRoute,
    promptManagementRoute,
    emojiManagementRoute,
    chatMemoryRoute,
    pluginConfigRoute,
    adapterManagementRoute,
    dataTransferRoute,
    logsRoute,
    reasoningProcessRoute,
    plannerMonitorRoute,
    filesRoute,
    chatRoute,
    manageRoute,
    settingsRoute,
  ]),
  notFoundRoute,
])

type RouteNode = {
  fullPath?: string
  children?: RouteNode[]
}

function collectRoutePaths(node: RouteNode): string[] {
  const currentPath = node.fullPath ? [node.fullPath] : []
  const childPaths = node.children?.flatMap(collectRoutePaths) ?? []
  return [...currentPath, ...childPaths]
}

// 创建路由器
export const router = createRouter({
  routeTree,
  defaultNotFoundComponent: NotFoundPage,
  defaultErrorComponent: ({ error }) => <RouteErrorBoundary error={error} />,
  defaultPendingComponent: RoutePendingFallback,
  defaultPendingMs: 120,
  defaultPendingMinMs: 120,
  defaultPreload: 'intent',
  defaultPreloadDelay: 80,
})

export const registeredRoutePaths = new Set(collectRoutePaths(routeTree as RouteNode))

// 类型声明
declare module '@tanstack/react-router' {
  interface Register {
    router: typeof router
  }
}
