import type { CSSProperties } from 'react'
import { Link } from '@tanstack/react-router'
import {
  AlertCircle,
  ArrowRight,
  Clock,
  Cpu,
  HardDrive,
  RefreshCw,
  Settings,
  SlidersHorizontal,
  Wifi,
  WifiOff,
} from 'lucide-react'
import { motion, useReducedMotion } from 'motion/react'
import { createContext, memo, useCallback, useContext, useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

import { MobilePageHeader } from '@/components/layout/MobilePageHeader'
import { RestartOverlay } from '@/components/restart-overlay'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { CHART_INITIAL_DIMENSION } from '@/components/ui/chart'
import { Checkbox } from '@/components/ui/checkbox'
import {
  Dialog,
  DialogBody,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Progress } from '@/components/ui/progress'
import { ScrollArea } from '@/components/ui/scroll-area'
import { ThinkingIllustration } from '@/components/ui/thinking-illustration'
import type { BotPlatformAccount } from '@/lib/bot-accounts-api'
import { RestartProvider, useRestart } from '@/lib/restart-context'
import { cn } from '@/lib/utils'
import { APP_VERSION } from '@/lib/version'

import { useBotAccounts } from './home/hooks/useBotAccounts'
import { useBotStatus } from './home/hooks/useBotStatus'
import { useDashboardData } from './home/hooks/useDashboardData'
import { useFeatureStatus } from './home/hooks/useFeatureStatus'
import { useLocalCacheMetrics } from './home/hooks/useLocalCacheMetrics'
import { usePluginHomeCards } from './home/hooks/usePluginHomeCards'
import { useQuickShortcuts } from './home/hooks/useQuickShortcuts'
import { HomeCardManager, type HomeCardDefinition } from './home/HomeCardManager'
import {
  CostTrendCard,
  DailyStatisticsCard,
  ModelDetailsCard,
  ModelDistributionCard,
  PromptCacheCard,
  RequestTrendCard,
  StatisticsOverviewCard,
  TokenTrendCard,
} from './home/StatisticsCards'
import type { BotStatus, TimeSeriesData } from './home/types'

const BotRuntimeContext = createContext<{
  botStatus: BotStatus | null
  isBotStatusLoading: boolean
  refreshBotStatus: () => void
}>({
  botStatus: null,
  isBotStatusLoading: true,
  refreshBotStatus: () => {},
})

export function IndexPage() {
  return (
    <RestartProvider>
      <HomeRuntime />
    </RestartProvider>
  )
}

function HomeRuntime() {
  const { botStatus, isBotStatusLoading, fetchBotStatus } = useBotStatus()
  useEffect(() => {
    void fetchBotStatus(true)
  }, [fetchBotStatus])
  const refreshBotStatus = useCallback(() => {
    void fetchBotStatus(true)
  }, [fetchBotStatus])
  const runtime = useMemo(
    () => ({ botStatus, isBotStatusLoading, refreshBotStatus }),
    [botStatus, isBotStatusLoading, refreshBotStatus]
  )
  return (
    <BotRuntimeContext.Provider value={runtime}>
      <IndexPageContent botVersion={botStatus?.version} />
    </BotRuntimeContext.Provider>
  )
}

type BotRuntimeState = 'loading' | 'running' | 'stopped' | 'unknown'

function BotActivityOrbit({ state }: { state: BotRuntimeState }) {
  return (
    <div
      aria-hidden="true"
      data-maibot-activity-orbit="true"
      data-state={state}
      className="relative h-[68px] w-[68px] shrink-0"
    >
      <span />
      <span />
      <span />
    </div>
  )
}

function FeatureStatusLight({
  disabledLabel,
  enabled,
  enabledLabel,
  label,
}: {
  disabledLabel: string
  enabled: boolean
  enabledLabel: string
  label: string
}) {
  return (
    <div
      data-dashboard-feature-status="true"
      data-enabled={enabled ? 'true' : 'false'}
      role="status"
      aria-label={`${label}：${enabled ? enabledLabel : disabledLabel}`}
      className="text-muted-foreground inline-flex min-w-0 items-center gap-2 text-xs font-medium"
    >
      <span
        data-dashboard-feature-status-light="true"
        className={cn(
          'h-2.5 w-2.5 shrink-0 rounded-none border-0 transition-[background-color,opacity]',
          enabled ? 'bg-primary opacity-100' : 'bg-muted-foreground/25 opacity-45'
        )}
      />
      <span className="truncate">{label}</span>
    </div>
  )
}

function formatDuration(seconds: number): string {
  const totalMinutes = Math.max(0, Math.floor(seconds / 60))
  const days = Math.floor(totalMinutes / 1440)
  const hours = Math.floor((totalMinutes % 1440) / 60)
  const minutes = totalMinutes % 60
  if (days > 0) return `${days}d ${hours}h ${minutes}m`
  if (hours > 0) return `${hours}h ${minutes}m`
  return `${minutes}m`
}

function BotStatusFlipCard({
  memoryEnabled,
  onlineData,
  visualEnabled,
}: {
  memoryEnabled: boolean
  onlineData: TimeSeriesData[]
  visualEnabled: boolean
}) {
  const { i18n, t } = useTranslation()
  const prefersReducedMotion = useReducedMotion()
  const [isFlipped, setIsFlipped] = useState(false)
  const [isFlipping, setIsFlipping] = useState(false)
  const { botStatus, isBotStatusLoading } = useContext(BotRuntimeContext)
  const botRuntimeState: BotRuntimeState =
    isBotStatusLoading && !botStatus
      ? 'loading'
      : botStatus?.running === true
        ? 'running'
        : botStatus
          ? 'stopped'
          : 'unknown'
  const botRuntimeLabel = t(`home.botStatus.${botRuntimeState}`)
  const uptime = botStatus
    ? t('home.botStatus.uptime', {
        time: t('home.time.hoursMinutes', {
          hours: Math.floor(botStatus.uptime / 3600),
          minutes: Math.floor((botStatus.uptime % 3600) / 60),
        }),
      })
    : null
  const recentOnlineData = useMemo(() => onlineData.slice(-24), [onlineData])
  const recentOnlineSeconds = recentOnlineData.reduce(
    (total, item) => total + item.online_seconds,
    0
  )
  const formatOnlineTime = (seconds: number) => {
    const totalMinutes = Math.round(seconds / 60)
    const hours = Math.floor(totalMinutes / 60)
    const minutes = totalMinutes % 60
    return t('home.time.hoursMinutes', { hours, minutes })
  }
  const faceClassName =
    'absolute inset-0 isolate h-full overflow-visible rounded-lg [backface-visibility:hidden] [will-change:transform]'
  const cardClassName =
    'relative z-10 h-full overflow-hidden transition-[border-color,background-color,box-shadow] duration-300'

  return (
    <button
      type="button"
      data-maibot-status-flip-card="true"
      aria-label={t(isFlipped ? 'home.botStatus.showStatus' : 'home.botStatus.showRecentOnline')}
      aria-pressed={isFlipped}
      className="group focus-visible:ring-primary/55 focus-visible:ring-offset-background relative isolate block h-full min-h-[136px] w-full overflow-visible rounded-lg text-left [perspective:900px] focus-visible:ring-2 focus-visible:ring-offset-2 focus-visible:outline-none"
      onClick={() => {
        setIsFlipping(!prefersReducedMotion)
        setIsFlipped((current) => !current)
      }}
    >
      <motion.div
        data-maibot-status-rotor="true"
        className="relative z-10 h-full min-h-[136px] w-full [will-change:transform] [transform-style:preserve-3d]"
        animate={{ rotateY: prefersReducedMotion ? 0 : isFlipped ? 180 : 0 }}
        transition={{ duration: prefersReducedMotion ? 0 : 0.46, ease: [0.22, 1, 0.36, 1] }}
        onAnimationComplete={() => setIsFlipping(false)}
      >
        <motion.div
          data-maibot-status-face="front"
          aria-hidden={isFlipped}
          inert={isFlipped || isFlipping}
          className={faceClassName}
          animate={{ opacity: prefersReducedMotion && isFlipped ? 0 : 1 }}
          transition={{ duration: prefersReducedMotion ? 0.12 : 0 }}
        >
          <span
            aria-hidden="true"
            data-maibot-status-glow="true"
            className="pointer-events-none absolute -inset-4 z-0 rounded-[1.5rem]"
          />
          <Card data-maibot-status-surface="true" className={cardClassName}>
            <CardContent
              data-home-titleless-content="true"
              data-maibot-status-card-content="true"
              className="flex h-full flex-col justify-between p-3.5"
            >
              <div data-maibot-runtime-status="true" className="flex items-center gap-2.5">
                <BotActivityOrbit state={botRuntimeState} />
                <div className="flex min-w-0 flex-1 flex-col items-start gap-1.5">
                  <div
                    data-maibot-runtime-label="true"
                    className={cn(
                      'min-w-0 text-[30px] leading-none font-black tracking-[-0.04em] whitespace-nowrap',
                      botRuntimeState === 'running' && 'text-primary',
                      botRuntimeState === 'stopped' && 'text-destructive',
                      botRuntimeState !== 'running' &&
                        botRuntimeState !== 'stopped' &&
                        'text-muted-foreground'
                    )}
                  >
                    {botRuntimeLabel}
                  </div>
                  {uptime && (
                    <div
                      data-maibot-runtime-uptime="true"
                      className="text-muted-foreground shrink-0 text-left text-xs font-semibold tracking-tight whitespace-nowrap tabular-nums"
                    >
                      {uptime}
                    </div>
                  )}
                </div>
              </div>
              <div
                data-maibot-feature-lights="true"
                className="grid grid-cols-2 gap-2 border-t pt-2.5"
              >
                <FeatureStatusLight
                  disabledLabel={t('home.botStatus.disabled')}
                  enabled={visualEnabled}
                  enabledLabel={t('home.botStatus.enabled')}
                  label={t('home.botStatus.visualEnabled')}
                />
                <FeatureStatusLight
                  disabledLabel={t('home.botStatus.disabled')}
                  enabled={memoryEnabled}
                  enabledLabel={t('home.botStatus.enabled')}
                  label={t('home.botStatus.memoryEnabled')}
                />
              </div>
            </CardContent>
          </Card>
        </motion.div>

        <motion.div
          data-maibot-status-face="back"
          aria-hidden={!isFlipped}
          inert={!isFlipped || isFlipping}
          className={faceClassName}
          style={{ transform: prefersReducedMotion ? 'none' : 'rotateY(180deg)' }}
          animate={{ opacity: prefersReducedMotion && !isFlipped ? 0 : 1 }}
          transition={{ duration: prefersReducedMotion ? 0.12 : 0 }}
        >
          <Card data-maibot-status-surface="true" className={cardClassName}>
            <CardContent
              data-home-titleless-content="true"
              className="flex h-full flex-col px-3 pt-2.5 pb-2"
            >
              <div className="flex items-baseline justify-between gap-2">
                <div className="text-sm font-black tracking-tight">
                  {t('home.botStatus.recentOnline')}
                </div>
                <div className="text-muted-foreground text-[10px] font-semibold tracking-wide">
                  {t('home.botStatus.recentOnlineRange')}
                </div>
              </div>
              <div
                role="img"
                aria-label={t('home.botStatus.recentOnlineChart')}
                className="mt-1 min-h-0 flex-1"
              >
                <ResponsiveContainer
                  width="100%"
                  height="100%"
                  initialDimension={CHART_INITIAL_DIMENSION}
                >
                  <BarChart
                    data={recentOnlineData}
                    margin={{ top: 5, right: 0, bottom: 0, left: 0 }}
                  >
                    <XAxis dataKey="timestamp" hide />
                    <YAxis domain={[0, 3600]} hide />
                    {isFlipped && !isFlipping && (
                      <Tooltip
                        cursor={{ fill: 'hsl(var(--muted) / 0.32)' }}
                        contentStyle={{
                          background: 'hsl(var(--popover))',
                          border: '1px solid hsl(var(--border))',
                          borderRadius: 8,
                          color: 'hsl(var(--popover-foreground))',
                          fontSize: 11,
                        }}
                        formatter={(value) => [
                          formatOnlineTime(Number(value)),
                          t('home.botStatus.online'),
                        ]}
                        labelFormatter={(value) =>
                          new Intl.DateTimeFormat(i18n.resolvedLanguage ?? i18n.language, {
                            hour: '2-digit',
                            minute: '2-digit',
                          }).format(new Date(String(value)))
                        }
                      />
                    )}
                    <Bar
                      dataKey="online_seconds"
                      fill="hsl(var(--primary) / 0.68)"
                      maxBarSize={7}
                      radius={[3, 3, 1, 1]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="flex items-center justify-between gap-2 border-t pt-1.5">
                <span className="text-muted-foreground text-[10px]">
                  {t('home.botStatus.clickToReturn')}
                </span>
                <span className="text-xs font-bold tabular-nums">
                  {t('home.botStatus.recentOnlineTotal', {
                    time: formatOnlineTime(recentOnlineSeconds),
                  })}
                </span>
              </div>
            </CardContent>
          </Card>
        </motion.div>
      </motion.div>
    </button>
  )
}

function formatStorageBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return '0 B'
  }
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  const unitIndex = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1)
  const value = bytes / 1024 ** unitIndex
  return `${value.toFixed(value >= 10 || unitIndex === 0 ? 0 : 1)} ${units[unitIndex]}`
}

function AccountStatusBadges({
  accounts,
  loading,
}: {
  accounts: BotPlatformAccount[]
  loading: boolean
}) {
  const activeAccounts = accounts.filter((item) => !item.disabled)
  const onlineAccounts = activeAccounts.filter((item) => item.online)

  if (loading && accounts.length === 0) {
    return (
      <span className="text-muted-foreground inline-flex items-center gap-1.5 text-xs">
        <Wifi className="h-3.5 w-3.5 opacity-60" />
        检测账号
      </span>
    )
  }

  if (activeAccounts.length === 0) {
    return (
      <Link
        to="/adapter-management"
        className="text-muted-foreground hover:text-foreground inline-flex items-center gap-1.5 text-xs transition-colors"
      >
        <WifiOff className="h-3.5 w-3.5" />
        未接入账号
      </Link>
    )
  }

  const primaryOnline = onlineAccounts[0]
  return (
    <Link
      to="/adapter-management"
      className="hover:bg-accent/60 inline-flex items-center gap-2 rounded-md px-2 py-1 text-xs transition-colors"
    >
      <span
        className={cn(
          'h-2 w-2 shrink-0 rounded-full',
          onlineAccounts.length > 0 ? 'bg-emerald-500' : 'bg-muted-foreground/40'
        )}
      />
      <span className="font-medium tabular-nums">
        {primaryOnline
          ? `${primaryOnline.platform.toUpperCase()} ${primaryOnline.account_id}`
          : `${activeAccounts[0].platform.toUpperCase()} ${activeAccounts[0].account_id}`}
      </span>
      <Badge
        variant={onlineAccounts.length > 0 ? 'secondary' : 'outline'}
        className="h-5 px-1.5 text-[11px] tabular-nums"
      >
        {onlineAccounts.length}/{activeAccounts.length} 在线
      </Badge>
    </Link>
  )
}

const IndexPageContent = memo(function IndexPageContent({
  botVersion,
}: {
  botVersion: string | undefined
}) {
  const { i18n, t } = useTranslation()
  const { botStatus, refreshBotStatus } = useContext(BotRuntimeContext)
  const { triggerRestart, isRestarting } = useRestart()

  const {
    dashboardData,
    error: dashboardError,
    loading,
    loadingProgress,
    fetchDashboardData,
  } = useDashboardData()
  const { featureStatus, fetchFeatureStatus } = useFeatureStatus()
  const { localCacheStats, isLocalCacheStatsLoading, fetchLocalCacheStats } = useLocalCacheMetrics()
  const { accounts, loading: accountsLoading, fetchAccounts } = useBotAccounts()
  const { pluginHomeCards } = usePluginHomeCards()

  const [storageDisplayMode, setStorageDisplayMode] = useState<'size' | 'count'>('size')
  const [refreshingAll, setRefreshingAll] = useState(false)

  const handleRestart = useCallback(async () => {
    await triggerRestart()
  }, [triggerRestart])

  const {
    quickShortcutIds,
    quickShortcutDialogOpen,
    setQuickShortcutDialogOpen,
    quickShortcutSearch,
    setQuickShortcutSearch,
    isPluginShortcutsLoading,
    selectedQuickShortcuts,
    filteredQuickShortcutOptions,
    toggleQuickShortcut,
    resetQuickShortcuts,
  } = useQuickShortcuts({
    isRestarting,
    handleRestart,
  })

  useEffect(() => {
    /* eslint-disable react-hooks/set-state-in-effect -- 挂载时拉取仪表盘各数据源 */
    void fetchDashboardData()
    void fetchFeatureStatus()
    void fetchLocalCacheStats()
    void fetchAccounts()
    /* eslint-enable react-hooks/set-state-in-effect */
  }, [fetchDashboardData, fetchFeatureStatus, fetchLocalCacheStats, fetchAccounts])

  const handleRefreshAll = useCallback(async () => {
    setRefreshingAll(true)
    refreshBotStatus()
    await Promise.allSettled([
      fetchDashboardData(true),
      fetchFeatureStatus(),
      fetchLocalCacheStats(),
      fetchAccounts(true),
    ])
    setRefreshingAll(false)
  }, [refreshBotStatus, fetchDashboardData, fetchFeatureStatus, fetchLocalCacheStats, fetchAccounts])

  if (dashboardError && !dashboardData) {
    return (
      <div className="flex h-[calc(100vh-200px)] items-center justify-center px-4">
        <Card className="w-full max-w-md">
          <CardHeader className="text-center">
            <AlertCircle className="text-destructive mx-auto h-10 w-10" />
            <CardTitle>仪表盘加载失败</CardTitle>
            <CardDescription>{dashboardError}</CardDescription>
          </CardHeader>
          <CardContent className="flex justify-center">
            <Button onClick={() => void fetchDashboardData(true)}>
              <RefreshCw className="mr-2 h-4 w-4" />
              重新加载
            </Button>
          </CardContent>
        </Card>
      </div>
    )
  }

  if (loading || !dashboardData) {
    return (
      <div className="flex h-[calc(100vh-200px)] items-center justify-center">
        <div className="w-full max-w-md space-y-6 px-4 text-center">
          <ThinkingIllustration size="lg" className="mx-auto" />
          <div className="space-y-2">
            <Progress value={loadingProgress} className="h-2" />
            <p className="text-muted-foreground text-xs tabular-nums">{loadingProgress}%</p>
          </div>
        </div>
      </div>
    )
  }

  const localCacheDirectories = localCacheStats?.directories ?? []
  const imageCacheDirectory = localCacheDirectories.find((item) => item.key === 'images')
  const emojiCacheDirectory = localCacheDirectories.find((item) => item.key === 'emoji')
  const logCacheDirectory = localCacheDirectories.find((item) => item.key === 'logs')
  const imageCacheSize = imageCacheDirectory?.total_size ?? 0
  const emojiCacheSize = emojiCacheDirectory?.total_size ?? 0
  const logCacheSize = logCacheDirectory?.total_size ?? 0
  const databaseSize = localCacheStats?.database?.total_size ?? 0
  const totalStorageSize =
    localCacheDirectories.reduce((total, item) => total + item.total_size, 0) + databaseSize
  const totalStorageFileCount =
    localCacheDirectories.reduce((total, item) => total + item.file_count, 0) +
    (localCacheStats?.database?.files?.length ?? 0)
  const totalStorageRecordCount = localCacheDirectories.reduce(
    (total, item) => total + item.db_records,
    0
  )
  const totalStorageTableCount = localCacheStats?.database?.tables?.length ?? 0
  const hasLocalCacheStats = localCacheStats !== null
  const cacheHitRate = dashboardData.summary.cache_hit_rate
  const storageDetails = [
    {
      key: 'images',
      label: t('home.storage.images'),
      size: imageCacheSize,
      detail: t('home.storage.files', { count: imageCacheDirectory?.file_count ?? 0 }),
    },
    {
      key: 'emoji',
      label: t('home.storage.emoji'),
      size: emojiCacheSize,
      detail: t('home.storage.filesAndRecords', {
        files: emojiCacheDirectory?.file_count ?? 0,
        records: emojiCacheDirectory?.db_records ?? 0,
      }),
    },
    {
      key: 'logs',
      label: t('home.storage.logs'),
      size: logCacheSize,
      detail: t('home.storage.files', { count: logCacheDirectory?.file_count ?? 0 }),
    },
    {
      key: 'database',
      label: t('home.storage.database'),
      size: databaseSize,
      detail: t('home.storage.databaseDetail', {
        files: localCacheStats?.database?.files?.length ?? 0,
        tables: localCacheStats?.database?.tables?.length ?? 0,
      }),
    },
  ]

  const homeCards: HomeCardDefinition[] = [
    {
      id: 'builtin:bot-status',
      title: t('home.botStatus.title'),
      width: 'small',
      category: 'status',
      source: 'builtin',
      render: () => (
        <BotStatusFlipCard
          memoryEnabled={featureStatus.memoryEnabled}
          onlineData={dashboardData.hourly_data}
          visualEnabled={featureStatus.visualEnabled}
        />
      ),
    },
    {
      id: 'builtin:quick-actions',
      title: t('home.quickActions.title'),
      width: 'medium',
      category: 'status',
      editLabel: t('home.quickActions.customize'),
      onEdit: () => setQuickShortcutDialogOpen(true),
      source: 'builtin',
      render: () => (
        <Card className="h-full">
          <CardContent
            data-home-titleless-content="true"
            className="relative flex h-full flex-col justify-between p-3.5"
          >
            <div className="mb-2 flex items-center justify-between">
              <span className="text-muted-foreground text-xs font-semibold">工作台直达</span>
              <Button
                variant="ghost"
                size="icon"
                className="h-6 w-6"
                aria-label={t('home.quickActions.customize')}
                onClick={() => setQuickShortcutDialogOpen(true)}
              >
                <SlidersHorizontal className="h-3.5 w-3.5" />
              </Button>
            </div>
            {selectedQuickShortcuts.length === 0 ? (
              <div className="text-muted-foreground flex flex-1 items-center justify-between gap-2 rounded-lg border border-dashed px-3 text-xs">
                <span>{t('home.quickActions.empty')}</span>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => setQuickShortcutDialogOpen(true)}
                >
                  {t('home.quickActions.add')}
                </Button>
              </div>
            ) : (
              <div
                data-home-quick-actions-list="true"
                className="grid flex-1 grid-cols-2 content-center gap-2"
              >
                {selectedQuickShortcuts.map((shortcut) => {
                  const Icon = shortcut.icon
                  const content = (
                    <>
                      <Icon
                        className={cn(
                          'h-4 w-4 shrink-0',
                          shortcut.id === 'action:restart' && isRestarting && 'animate-spin'
                        )}
                      />
                      <span className="min-w-0 flex-1 truncate text-left">{shortcut.label}</span>
                    </>
                  )

                  if (shortcut.href) {
                    const internalUrl = new URL(shortcut.href, window.location.origin)
                    return (
                      <Button
                        key={shortcut.id}
                        variant="outline"
                        size="sm"
                        asChild
                        className="h-9 justify-start gap-2 overflow-hidden px-2.5"
                      >
                        <Link
                          to={internalUrl.pathname}
                          search={Object.fromEntries(internalUrl.searchParams)}
                          hash={internalUrl.hash.slice(1)}
                          title={shortcut.label}
                        >
                          {content}
                        </Link>
                      </Button>
                    )
                  }

                  return (
                    <Button
                      key={shortcut.id}
                      variant="outline"
                      size="sm"
                      onClick={shortcut.action}
                      disabled={shortcut.disabled}
                      className="h-9 justify-start gap-2 overflow-hidden px-2.5"
                      title={shortcut.label}
                    >
                      {content}
                    </Button>
                  )
                })}
              </div>
            )}
          </CardContent>
        </Card>
      ),
    },
    {
      id: 'builtin:storage',
      title: t('home.storage.title'),
      width: 'large',
      category: 'status',
      source: 'builtin',
      render: () => (
        <Card className="h-full xl:self-stretch">
          <CardContent
            data-home-titleless-content="true"
            className="relative flex h-full flex-col pt-3.5 pb-3"
          >
            <button
              type="button"
              className="text-muted-foreground/60 hover:text-muted-foreground absolute top-3 right-3.5 flex items-center gap-1 text-[11px] transition-colors"
              aria-label={t('home.storage.switchDisplay')}
              onClick={() => setStorageDisplayMode((mode) => (mode === 'size' ? 'count' : 'size'))}
            >
              <span
                className={cn(
                  'transition-colors',
                  storageDisplayMode === 'size' && 'text-primary font-semibold'
                )}
              >
                {t('home.storage.sizeMode')}
              </span>
              <span aria-hidden="true">/</span>
              <span
                className={cn(
                  'transition-colors',
                  storageDisplayMode === 'count' && 'text-primary font-semibold'
                )}
              >
                {t('home.storage.countMode')}
              </span>
            </button>
            <div className="flex h-full flex-col gap-2.5">
              <div className="pr-20">
                <div
                  className={cn(
                    'font-bold tabular-nums',
                    storageDisplayMode === 'size' ? 'text-2xl leading-tight' : 'text-sm'
                  )}
                >
                  {hasLocalCacheStats
                    ? storageDisplayMode === 'size'
                      ? formatStorageBytes(totalStorageSize)
                      : t('home.storage.countSummary', {
                          files: totalStorageFileCount,
                          records: totalStorageRecordCount,
                          tables: totalStorageTableCount,
                        })
                    : isLocalCacheStatsLoading
                      ? t('home.storage.reading')
                      : '-'}
                </div>
              </div>
              {hasLocalCacheStats && (
                <div
                  data-home-storage-details="true"
                  className="grid flex-1 grid-cols-1 content-center gap-x-6 gap-y-2.5 lg:grid-cols-2"
                >
                  {storageDetails.map((item) => {
                    const percent = totalStorageSize > 0 ? (item.size / totalStorageSize) * 100 : 0
                    const visiblePercent = item.size > 0 ? Math.max(percent, 2) : 0
                    return (
                      <div
                        key={item.key}
                        data-home-storage-row="true"
                        className={cn(
                          'min-w-0 text-xs',
                          storageDisplayMode === 'size'
                            ? 'grid grid-cols-[auto_1fr_auto] items-baseline gap-x-2.5 gap-y-1.5'
                            : 'flex items-baseline justify-between gap-2'
                        )}
                      >
                        <span className="shrink-0 font-semibold">{item.label}</span>
                        {storageDisplayMode === 'size' ? (
                          <>
                            <span className="text-primary text-sm font-bold tabular-nums">
                              {formatStorageBytes(item.size)}
                            </span>
                            <span className="text-muted-foreground shrink-0 text-right font-medium tabular-nums">
                              {percent.toFixed(percent >= 10 ? 0 : 1)}%
                            </span>
                          </>
                        ) : (
                          <span className="text-muted-foreground min-w-0 truncate text-right font-medium tabular-nums">
                            {item.detail}
                          </span>
                        )}
                        {storageDisplayMode === 'size' && (
                          <Progress
                            value={visiblePercent}
                            aria-label={`${item.label}存储占用`}
                            className="col-span-3 h-1.5 min-w-0"
                          />
                        )}
                      </div>
                    )
                  })}
                </div>
              )}
              <div data-home-storage-action="true" className="mt-auto flex justify-end pt-0.5">
                <Link
                  to="/data-transfer"
                  hash="local-cache"
                  className="group text-muted-foreground hover:text-primary inline-flex shrink-0 items-center gap-1 text-xs font-semibold transition-colors"
                >
                  <span>{t('home.storage.manage')}</span>
                  <ArrowRight className="h-3 w-3 transition-transform duration-200 group-hover:translate-x-0.5 motion-reduce:transition-none" />
                </Link>
              </div>
            </div>
          </CardContent>
        </Card>
      ),
    },
    {
      id: 'builtin:stats-overview',
      title: t('home.stats.overviewTitle'),
      width: 'wide',
      allowedWidths: ['large', 'wide', 'full'],
      preferredHeight: 'low',
      category: 'statistics',
      source: 'builtin',
      render: () => <StatisticsOverviewCard />,
    },
    {
      id: 'builtin:prompt-cache',
      title: t('home.cache.title'),
      width: 'medium',
      allowedWidths: ['medium', 'large'],
      preferredHeight: 'low',
      category: 'statistics',
      source: 'builtin',
      render: () => <PromptCacheCard />,
    },
    {
      id: 'builtin:token-trend',
      title: t('home.charts.tokenUsage'),
      width: 'large',
      allowedWidths: ['large', 'wide', 'full'],
      preferredHeight: 'high',
      category: 'statistics',
      source: 'builtin',
      render: () => <TokenTrendCard />,
    },
    {
      id: 'builtin:request-trend',
      title: t('home.charts.requestTrend'),
      width: 'large',
      allowedWidths: ['large', 'wide', 'full'],
      preferredHeight: 'high',
      category: 'statistics',
      source: 'builtin',
      render: () => <RequestTrendCard />,
    },
    {
      id: 'builtin:model-details',
      title: t('home.charts.modelDetails'),
      width: 'full',
      allowedWidths: ['large', 'wide', 'full'],
      preferredHeight: 'high',
      category: 'analysis',
      source: 'builtin',
      render: () => <ModelDetailsCard />,
    },
    {
      id: 'builtin:cost-trend',
      title: t('home.charts.costTrend'),
      width: 'large',
      allowedWidths: ['large', 'wide', 'full'],
      preferredHeight: 'high',
      category: 'statistics',
      source: 'builtin',
      defaultHidden: true,
      render: () => <CostTrendCard />,
    },
    {
      id: 'builtin:model-distribution',
      title: t('home.charts.modelDistribution'),
      width: 'large',
      allowedWidths: ['large', 'wide'],
      preferredHeight: 'high',
      category: 'analysis',
      source: 'builtin',
      defaultHidden: true,
      render: () => <ModelDistributionCard />,
    },
    {
      id: 'builtin:daily-statistics',
      title: t('home.charts.dailyStats'),
      width: 'full',
      allowedWidths: ['wide', 'full'],
      preferredHeight: 'high',
      category: 'analysis',
      source: 'builtin',
      defaultHidden: true,
      render: () => <DailyStatisticsCard />,
    },
  ]

  return (
    <ScrollArea
      className="h-full max-lg:h-auto"
      viewportClassName="max-lg:h-auto max-lg:overscroll-auto"
      scrollbars="vertical"
    >
      <div data-home-page="true" className="space-y-3 p-4 sm:space-y-4 sm:p-6">
        {dashboardError && (
          <Card className="border-destructive/50 bg-destructive/5">
            <CardContent className="flex flex-col gap-3 pt-4 sm:flex-row sm:items-center sm:justify-between">
              <div className="text-destructive flex min-w-0 items-center gap-2 text-sm">
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span className="truncate">{dashboardError}</span>
              </div>
              <Button
                variant="outline"
                size="sm"
                className="shrink-0"
                onClick={() => void fetchDashboardData(true)}
              >
                <RefreshCw className="mr-2 h-4 w-4" />
                重新加载
              </Button>
            </CardContent>
          </Card>
        )}

        <MobilePageHeader
          eyebrow={new Intl.DateTimeFormat(i18n.resolvedLanguage ?? i18n.language, {
            month: 'long',
            day: 'numeric',
            weekday: 'long',
          }).format(new Date())}
          title={t('home.mobile.title')}
          trailing={
            <Link
              to="/settings"
              data-home-avatar-entry="true"
              aria-label={t('home.mobile.openSettings')}
              className="bg-muted text-foreground flex h-11 w-11 shrink-0 items-center justify-center rounded-full"
            >
              <Settings className="h-[22px] w-[22px]" strokeWidth={1.7} aria-hidden="true" />
            </Link>
          }
        />

        {/* 顶部运维遥测状态条：实例在线时长、QQ 账号连接态与核心缓存指标 */}
        <div
          data-home-command-strip="true"
          className="bg-card/80 flex flex-wrap items-center justify-between gap-x-5 gap-y-2 rounded-lg border px-3.5 py-2.5 text-xs"
        >
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
            <div className="inline-flex items-center gap-2">
              <span
                className={cn(
                  'h-2 w-2 shrink-0 rounded-full',
                  botStatus?.running ? 'bg-emerald-500' : 'bg-muted-foreground/40'
                )}
              />
              <span className="font-semibold">
                {botVersion ? `MaiBot v${botVersion}` : 'MaiBot'}
              </span>
              <span className="text-muted-foreground font-mono text-[11px] tabular-nums">
                UI v{APP_VERSION}
              </span>
            </div>

            {botStatus && (
              <div className="text-muted-foreground inline-flex items-center gap-1.5 tabular-nums">
                <Clock className="h-3.5 w-3.5" />
                <span>{formatDuration(botStatus.uptime)}</span>
              </div>
            )}

            <AccountStatusBadges accounts={accounts} loading={accountsLoading} />

            <Link
              to="/data-transfer"
              hash="local-cache"
              className="text-muted-foreground hover:text-foreground inline-flex items-center gap-1.5 tabular-nums transition-colors"
            >
              <HardDrive className="h-3.5 w-3.5" />
              <span>{hasLocalCacheStats ? formatStorageBytes(totalStorageSize) : '-'}</span>
            </Link>

            <div className="text-muted-foreground inline-flex items-center gap-1.5 tabular-nums">
              <Cpu className="h-3.5 w-3.5" />
              <span>
                缓存命中{' '}
                <strong className="text-foreground">
                  {cacheHitRate === null ? 'N/A' : `${(cacheHitRate * 100).toFixed(1)}%`}
                </strong>
              </span>
            </div>
          </div>

          <Button
            variant="ghost"
            size="sm"
            className="h-7 gap-1.5 px-2 text-xs"
            disabled={refreshingAll}
            onClick={() => void handleRefreshAll()}
          >
            <RefreshCw className={cn('h-3.5 w-3.5', refreshingAll && 'animate-spin')} />
            刷新
          </Button>
        </div>

        <HomeCardManager
          cards={homeCards}
          pluginCards={pluginHomeCards}
          controlsPortalId="home-card-controls-bottom"
        />

        <div id="home-card-controls-bottom" className="flex justify-end pt-1" />

        <Dialog open={quickShortcutDialogOpen} onOpenChange={setQuickShortcutDialogOpen}>
          <DialogContent style={{ '--dialog-width': '44rem' } as CSSProperties}>
            <DialogHeader>
              <DialogTitle>{t('home.quickActions.dialog.title')}</DialogTitle>
            </DialogHeader>
            <DialogBody viewportClassName="max-h-[60vh]">
              <div className="space-y-4 pr-1">
                <Input
                  value={quickShortcutSearch}
                  onChange={(event) => setQuickShortcutSearch(event.target.value)}
                  placeholder={t('home.quickActions.dialog.searchPlaceholder')}
                />
                <div className="space-y-2">
                  {filteredQuickShortcutOptions.map((shortcut) => {
                    const Icon = shortcut.icon
                    const checked = quickShortcutIds.includes(shortcut.id)
                    const checkboxId = `quick-shortcut-${shortcut.id}`
                    return (
                      <label
                        key={shortcut.id}
                        htmlFor={checkboxId}
                        className="hover:bg-accent/40 flex cursor-pointer items-center gap-3 rounded-lg border px-3 py-2.5 transition-colors"
                      >
                        <Checkbox
                          id={checkboxId}
                          checked={checked}
                          onCheckedChange={(value) =>
                            toggleQuickShortcut(shortcut.id, value === true)
                          }
                        />
                        <Icon className="text-muted-foreground h-4 w-4 shrink-0" />
                        <span className="min-w-0 flex-1 truncate text-sm font-medium">
                          {shortcut.label}
                        </span>
                        <Badge variant="outline" className="shrink-0 text-[10px]">
                          {t(`home.quickActions.categories.${shortcut.category}`)}
                        </Badge>
                      </label>
                    )
                  })}
                  {filteredQuickShortcutOptions.length === 0 && (
                    <div className="text-muted-foreground rounded-lg border border-dashed p-6 text-center text-sm">
                      {isPluginShortcutsLoading
                        ? t('home.quickActions.dialog.loadingPluginEntries')
                        : t('home.quickActions.dialog.noMatches')}
                    </div>
                  )}
                </div>
              </div>
            </DialogBody>
            <DialogFooter>
              <Button variant="outline" onClick={resetQuickShortcuts}>
                {t('home.quickActions.dialog.restoreDefault')}
              </Button>
              <Button onClick={() => setQuickShortcutDialogOpen(false)}>
                {t('home.quickActions.dialog.done')}
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>

        <RestartOverlay />
      </div>
    </ScrollArea>
  )
})
