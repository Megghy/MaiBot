import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useRouter, useRouterState } from '@tanstack/react-router'
import { motion } from 'motion/react'

import { BackgroundLayer } from '@/components/background-layer'
import { BackToTop } from '@/components/back-to-top'
import { HttpWarningBanner } from '@/components/http-warning-banner'
import { SkipNav } from '@/components/ui/skip-nav'
import { useAnnounce } from '@/components/ui/announcer-context'
import { TooltipProvider } from '@/components/ui/tooltip'
import { useTheme } from '@/components/use-theme'
import { useAuthGuard } from '@/hooks/use-auth'
import { useBackground } from '@/hooks/use-background'

import { cn } from '@/lib/utils'
import {
  extensionIcons,
  extensionPath,
  extensionWorkspace,
  orderedWorkspaceExtensions,
  usePluginWebUI,
  visibleExtensions,
} from '@/lib/plugin-webui'
import { Header } from './Header'
import { MobileNavContext } from './mobile-nav-context'
import { MobileRouteHeader } from './MobileRouteHeader'
import { MobileTabBar } from './MobileTabBar'
import { Sidebar } from './Sidebar'
import type { LayoutProps, MenuSection, WorkspaceMode } from './types'
import { useMenuSections } from './use-menu-sections'

const SIDEBAR_OPEN_STORAGE_KEY = 'maibot-layout-sidebar-open'
const TOPBAR_COLLAPSED_STORAGE_KEY = 'maibot-layout-topbar-collapsed'
const LAYOUT_IMMERSIVE_EVENT = 'maibot-layout-immersive-change'
const PAGE_TRANSITION_DURATION_MS = 280
const SIDEBAR_TRANSITION_DURATION_MS = 180

type WorkspaceTransitionStage =
  'idle' | 'page-exit' | 'sidebar-exit' | 'sidebar-enter' | 'page-enter'

function loadStoredBoolean(key: string, fallback: boolean): boolean {
  if (typeof window === 'undefined') {
    return fallback
  }

  const stored = localStorage.getItem(key)
  if (stored === 'true') return true
  if (stored === 'false') return false
  return fallback
}

export function Layout({ children }: LayoutProps) {
  const { t } = useTranslation()
  const { checking } = useAuthGuard()
  const router = useRouter()
  const pathname = useRouterState({ select: (state) => state.location.pathname })
  const routeStatus = useRouterState({ select: (state) => state.status })
  const announce = useAnnounce()
  const extensionRegistry = usePluginWebUI(!checking)
  const extensions = useMemo(() => visibleExtensions(extensionRegistry), [extensionRegistry])
  const workspaceExtensions = useMemo(
    () =>
      orderedWorkspaceExtensions(
        extensions,
        extensionRegistry.preferences.workspaceOrder ?? extensionRegistry.preferences.order
      ),
    [extensions, extensionRegistry.preferences]
  )
  const workspaceForPath = (path: string): WorkspaceMode => {
    const extension = extensions.find((extension) =>
      extension.pages.some(
        (page) =>
          page.placement === 'workspace' && extensionPath(extension.plugin_id, page.id) === path
      )
    )
    return extension ? extensionWorkspace(extension.plugin_id) : 'settings'
  }
  const isLogsPath =
    pathname === '/logs' || pathname === '/statistics' || pathname.startsWith('/reasoning-process')
  const workspaceMode: WorkspaceMode = isLogsPath ? 'logs' : workspaceForPath(pathname)
  const isSettingsWorkspace = workspaceMode !== 'logs'
  const isScrollablePage =
    isSettingsWorkspace && pathname !== '/chat' && pathname !== '/planner-monitor'
  const showBackToTop = isScrollablePage

  const [sidebarOpen, setSidebarOpen] = useState(() =>
    loadStoredBoolean(SIDEBAR_OPEN_STORAGE_KEY, true)
  )
  const [skipSidebarResizeAnimation, setSkipSidebarResizeAnimation] = useState(false)
  const [mobileTabBarHidden, setMobileTabBarHidden] = useState(false)
  const [mobileHeaderActionsElement, setMobileHeaderActionsElement] = useState<HTMLElement | null>(
    null
  )
  const [mobileTitleOverride, setMobileTitleOverride] = useState<string | null>(null)
  const [topbarCollapsed, setTopbarCollapsed] = useState(() =>
    loadStoredBoolean(TOPBAR_COLLAPSED_STORAGE_KEY, false)
  )
  const [workspaceTransitionStage, setWorkspaceTransitionStage] =
    useState<WorkspaceTransitionStage>('idle')
  const [workspaceTransitionTarget, setWorkspaceTransitionTarget] = useState<WorkspaceMode | null>(
    null
  )
  const workspaceTransitionTimerRef = useRef<number | null>(null)
  const shellStateRef = useRef({ sidebarOpen, topbarCollapsed })
  const immersiveRestoreRef = useRef<{ sidebarOpen: boolean; topbarCollapsed: boolean } | null>(
    null
  )
  const { theme, setTheme, themeConfig } = useTheme()
  const effectiveSidebarOpen = themeConfig.dashboardStyle !== 'millennium' && sidebarOpen
  const builtInMenuSections = useMenuSections()
  const sidebarWorkspaceMode = workspaceMode === 'logs' ? 'settings' : workspaceMode
  const menuSections = useMemo(() => {
    const pluginMenuSections: MenuSection[] = extensions.flatMap((extension) => {
      const pages = extension.pages.filter((page) =>
        page.placement === 'sidebar'
          ? sidebarWorkspaceMode === 'settings'
          : sidebarWorkspaceMode === extensionWorkspace(extension.plugin_id)
      )
      return pages.length
        ? [
            {
              title: extension.workspace_title ?? extension.plugin_id,
              literalTitle: true,
              items: pages.map((page) => ({
                icon: extensionIcons[page.icon],
                label: page.title,
                literalLabel: true,
                path: extensionPath(extension.plugin_id, page.id),
              })),
            },
          ]
        : []
    })
    return sidebarWorkspaceMode === 'settings'
      ? [
          ...builtInMenuSections,
          ...(pluginMenuSections.length
            ? [
                {
                  title: 'pluginWebUI.extensions',
                  items: pluginMenuSections.flatMap((section) => section.items),
                },
              ]
            : []),
        ]
      : pluginMenuSections
  }, [builtInMenuSections, extensions, sidebarWorkspaceMode])

  useEffect(() => {
    shellStateRef.current = { sidebarOpen, topbarCollapsed }
  }, [sidebarOpen, topbarCollapsed])

  useEffect(() => {
    const handleImmersiveChange = (event: Event) => {
      const detail = (event as CustomEvent<{ immersive?: boolean }>).detail
      const immersive = detail?.immersive === true

      if (immersive) {
        immersiveRestoreRef.current ??= shellStateRef.current
        setSkipSidebarResizeAnimation(false)
        setSidebarOpen(false)
        setTopbarCollapsed(true)
        return
      }

      if (immersiveRestoreRef.current) {
        setSkipSidebarResizeAnimation(false)
        setSidebarOpen(immersiveRestoreRef.current.sidebarOpen)
        setTopbarCollapsed(immersiveRestoreRef.current.topbarCollapsed)
        immersiveRestoreRef.current = null
      }
    }

    window.addEventListener(LAYOUT_IMMERSIVE_EVENT, handleImmersiveChange)
    return () => window.removeEventListener(LAYOUT_IMMERSIVE_EVENT, handleImmersiveChange)
  }, [])

  useEffect(() => {
    localStorage.setItem(SIDEBAR_OPEN_STORAGE_KEY, String(sidebarOpen))
  }, [sidebarOpen])

  useEffect(() => {
    localStorage.setItem(TOPBAR_COLLAPSED_STORAGE_KEY, String(topbarCollapsed))
  }, [topbarCollapsed])

  useEffect(() => {
    return () => {
      if (workspaceTransitionTimerRef.current !== null) {
        window.clearTimeout(workspaceTransitionTimerRef.current)
      }
    }
  }, [])

  useEffect(() => {
    const pathToLabel: Record<string, string> = {}
    for (const section of menuSections) {
      for (const item of section.items) {
        pathToLabel[item.path] = item.literalLabel ? item.label : t(item.label)
      }
    }
    pathToLabel['/chat'] = t('sidebar.menu.localChat')
    pathToLabel['/planner-monitor'] = t('sidebar.menu.maisakaMonitor')
    pathToLabel['/logs'] = t('workspace.logs')
    pathToLabel['/reasoning-process'] = t('sidebar.menu.reasoningProcess')
    pathToLabel['/statistics'] = t('sidebar.menu.statistics')

    return router.subscribe('onResolved', () => {
      const pageTitle = pathToLabel[router.state.location.pathname] ?? 'MaiBot Dashboard'
      const fullTitle =
        pageTitle === 'MaiBot Dashboard' ? 'MaiBot Dashboard' : `${pageTitle} — MaiBot Dashboard`

      document.title = fullTitle
      announce(t('a11y.navigatedTo', { page: pageTitle }), 'polite')

      const mainEl = document.getElementById('main-content')
      if (mainEl && !mainEl.contains(document.activeElement)) {
        requestAnimationFrame(() => {
          mainEl.focus({ preventScroll: true })
        })
      }
    })
  }, [router, announce, t, menuSections])

  const getActualTheme = () => {
    if (theme === 'system') {
      return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
    }
    return theme
  }

  const actualTheme = getActualTheme()
  const { config: pageBg } = useBackground('page')

  const scheduleWorkspaceTransition = useCallback((callback: () => void, duration: number) => {
    workspaceTransitionTimerRef.current = window.setTimeout(() => {
      workspaceTransitionTimerRef.current = null
      callback()
    }, duration)
  }, [])

  useEffect(() => {
    if (
      !workspaceTransitionTarget ||
      workspaceMode !== workspaceTransitionTarget ||
      routeStatus !== 'idle'
    ) {
      return
    }

    const frameId = window.requestAnimationFrame(() => {
      if (workspaceTransitionTarget !== 'logs') {
        setWorkspaceTransitionStage('sidebar-enter')
        scheduleWorkspaceTransition(() => {
          setWorkspaceTransitionStage('page-enter')
          scheduleWorkspaceTransition(() => {
            setWorkspaceTransitionStage('idle')
            setWorkspaceTransitionTarget(null)
          }, PAGE_TRANSITION_DURATION_MS)
        }, SIDEBAR_TRANSITION_DURATION_MS)
        return
      }

      setWorkspaceTransitionStage('page-enter')
      scheduleWorkspaceTransition(() => {
        setWorkspaceTransitionStage('idle')
        setWorkspaceTransitionTarget(null)
      }, PAGE_TRANSITION_DURATION_MS)
    })

    return () => window.cancelAnimationFrame(frameId)
  }, [routeStatus, scheduleWorkspaceTransition, workspaceMode, workspaceTransitionTarget])

  const handleWorkspaceNavigate = (to: string) => {
    if (workspaceTransitionStage !== 'idle') {
      return
    }

    setSkipSidebarResizeAnimation(false)
    setWorkspaceTransitionTarget(to === '/logs' ? 'logs' : workspaceForPath(to))

    const enterWorkspace = () => {
      void router.navigate({ to }).catch(() => {
        setWorkspaceTransitionTarget(null)
        setWorkspaceTransitionStage('idle')
      })
    }

    setWorkspaceTransitionStage('page-exit')
    scheduleWorkspaceTransition(() => {
      if (workspaceMode !== 'logs') {
        setWorkspaceTransitionStage('sidebar-exit')
        scheduleWorkspaceTransition(enterWorkspace, SIDEBAR_TRANSITION_DURATION_MS)
        return
      }

      enterWorkspace()
    }, PAGE_TRANSITION_DURATION_MS)
  }

  const pageHidden =
    workspaceTransitionStage === 'page-exit' ||
    workspaceTransitionStage === 'sidebar-exit' ||
    workspaceTransitionStage === 'sidebar-enter'
  const targetWorkspaceWaiting =
    workspaceTransitionTarget === workspaceMode &&
    workspaceTransitionStage !== 'idle' &&
    workspaceTransitionStage !== 'page-enter'
  const sidebarExiting = workspaceTransitionStage === 'sidebar-exit'
  const sidebarKeepsWidth = sidebarExiting && workspaceTransitionTarget === 'logs'
  const sidebarUnderlay =
    isSettingsWorkspace &&
    (themeConfig.dashboardStyle === 'millennium' || sidebarKeepsWidth || targetWorkspaceWaiting)
  const logSwitcherHidden =
    workspaceTransitionStage !== 'idle' && workspaceTransitionStage !== 'page-enter'
  const mobileMenuSections = useMemo<MenuSection[]>(
    () => [
      ...builtInMenuSections,
      ...extensions
        .filter((extension) => extension.pages.length > 0)
        .map((extension) => ({
          title: extension.workspace_title ?? extension.plugin_id,
          literalTitle: true,
          items: extension.pages.map((page) => ({
            icon: extensionIcons[page.icon],
            label: page.title,
            literalLabel: true,
            path: extensionPath(extension.plugin_id, page.id),
          })),
        })),
    ],
    [builtInMenuSections, extensions]
  )
  const mobileNavValue = useMemo(
    () => ({
      menuSections: mobileMenuSections,
      setTabBarHidden: setMobileTabBarHidden,
      headerActionsElement: mobileHeaderActionsElement,
      setTitleOverride: setMobileTitleOverride,
    }),
    [mobileMenuSections, mobileHeaderActionsElement]
  )
  const handleSidebarFix = () => {
    setSkipSidebarResizeAnimation(true)
    setSidebarOpen(true)
  }
  const handleSidebarModeToggle = () => {
    setSkipSidebarResizeAnimation(false)
    setSidebarOpen((currentSidebarOpen) => !currentSidebarOpen)
  }

  if (checking) {
    return (
      <div className="bg-background flex h-screen items-center justify-center">
        <div className="text-muted-foreground">{t('layout.verifyingLogin')}</div>
      </div>
    )
  }

  return (
    <TooltipProvider delayDuration={300}>
      <SkipNav />
      <div
        data-dashboard-shell="true"
        data-dashboard-page-background={pageBg.type}
        className="relative isolate flex h-[100dvh] overflow-hidden overscroll-none"
      >
        <BackgroundLayer config={pageBg} layerId="page" />
        <div className="relative z-10 flex h-full min-h-0 w-full overflow-hidden">
          {isSettingsWorkspace && (
            <motion.div
              key={workspaceMode}
              data-dashboard-sidebar-layout="true"
              data-dashboard-header-underlay={
                sidebarUnderlay && !topbarCollapsed ? 'true' : undefined
              }
              layout={false}
              className={cn(
                'relative z-40 hidden shrink-0 transition-[width] duration-[220ms] ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none lg:block',
                sidebarExiting ? 'overflow-hidden' : 'overflow-visible',
                skipSidebarResizeAnimation && 'transition-none'
              )}
              initial={false}
              style={{
                width:
                  sidebarExiting && !sidebarKeepsWidth
                    ? 0
                    : effectiveSidebarOpen
                      ? 'var(--layout-sidebar-width)'
                      : 'var(--layout-sidebar-collapsed-width)',
              }}
            >
              <motion.div
                className="h-full w-full will-change-transform"
                initial={{ opacity: 0, x: '-100%' }}
                animate={sidebarExiting ? { opacity: 0, x: '-100%' } : { opacity: 1, x: 0 }}
                transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
              >
                <Sidebar
                  menuSections={menuSections}
                  sidebarOpen={effectiveSidebarOpen}
                  mobileMenuOpen={false}
                  topbarCollapsed={topbarCollapsed}
                  onMobileMenuClose={() => {}}
                  onSidebarFix={handleSidebarFix}
                  onSidebarToggle={handleSidebarModeToggle}
                />
              </motion.div>
            </motion.div>
          )}

          <motion.div
            layout={false}
            className={cn(
              'flex min-h-0 min-w-0 flex-1 flex-col',
              sidebarUnderlay ? 'overflow-visible' : 'overflow-hidden'
            )}
          >
            <HttpWarningBanner />

            <Header
              extensions={workspaceExtensions}
              logSwitcherHidden={logSwitcherHidden}
              sidebarUnderlay={sidebarUnderlay}
              sidebarOpen={effectiveSidebarOpen}
              actualTheme={actualTheme}
              onSidebarToggle={handleSidebarModeToggle}
              onThemeChange={setTheme}
              onTopbarToggle={() => setTopbarCollapsed(!topbarCollapsed)}
              onWorkspaceNavigate={handleWorkspaceNavigate}
              topbarCollapsed={topbarCollapsed}
              workspaceMode={workspaceMode}
            />

            <main
              id="main-content"
              data-dashboard-main="true"
              tabIndex={-1}
              className={cn(
                'relative isolate min-h-0 flex-1 outline-none',
                'max-lg:pb-[var(--mobile-dock-height,0px)]',
                'max-lg:pt-[env(safe-area-inset-top)]',
                workspaceTransitionStage !== 'idle'
                  ? 'overflow-hidden'
                  : isSettingsWorkspace
                    ? 'overflow-x-hidden overflow-y-auto overscroll-contain'
                    : 'overflow-hidden',
                pageBg.type === 'none' ? 'bg-background' : 'bg-transparent'
              )}
            >
              <motion.div
                key={workspaceMode}
                data-dashboard-workspace-content="true"
                className={cn(
                  'relative z-10 h-full min-w-0 origin-bottom',
                  'max-lg:flex max-lg:flex-col',
                  isScrollablePage && 'min-h-full max-lg:h-auto',
                  targetWorkspaceWaiting && 'invisible'
                )}
                variants={{
                  initial: { y: '100%', willChange: 'transform' },
                  animate: {
                    y: 0,
                    willChange: 'transform',
                    transitionEnd: { willChange: 'auto' },
                  },
                  exit: { y: '100%', willChange: 'transform' },
                }}
                initial="initial"
                animate={pageHidden ? 'exit' : 'animate'}
                transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
              >
                <MobileNavContext.Provider value={mobileNavValue}>
                  <div className="shrink-0 lg:hidden">
                    <MobileRouteHeader
                      menuSections={mobileMenuSections}
                      actionsRef={setMobileHeaderActionsElement}
                      titleOverride={mobileTitleOverride}
                    />
                  </div>
                  <div
                    className={cn(
                      'lg:contents',
                      isScrollablePage ? 'flex-[1_0_auto]' : 'min-h-0 flex-1'
                    )}
                  >
                    {children}
                  </div>
                </MobileNavContext.Provider>
              </motion.div>
            </main>

            <MobileTabBar hidden={mobileTabBarHidden} />

            {showBackToTop && <BackToTop />}
          </motion.div>
        </div>
      </div>
    </TooltipProvider>
  )
}
