import {
  Activity,
  Bot,
  Box,
  BrainCircuit,
  FileText,
  HardDrive,
  MessageSquare,
  MessagesSquare,
  Puzzle,
  RotateCcw,
  Settings,
  Smile,
} from 'lucide-react'
import { useQuery } from '@tanstack/react-query'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import type { TFunction } from 'i18next'

import { getBotConfigSchema } from '@/lib/config-api'
import { buildTabGroupsFromSchema } from '@/lib/config-tab-groups'
import {
  getInstalledPlugins,
  getPluginConfigSchema,
  type InstalledPlugin,
  type PluginConfigSchema,
} from '@/lib/plugin-api'

import type { QuickShortcutDefinition } from '../types'

const QUICK_SHORTCUT_STORAGE_KEY = 'maibot-home-quick-shortcuts-v2'
const DEFAULT_QUICK_SHORTCUT_IDS = [
  'route:chat-memory',
  'route:model-tasks',
  'route:bot-config',
  'route:plugin-config',
  'route:planner-monitor',
  'route:logs',
]

const REMOVED_SHORTCUT_IDS = new Set([
  'route:plugin-market',
  'external:docs',
  'route:person',
  'route:computer',
  'route:agent',
])

function loadQuickShortcutIds(): string[] {
  const fallback = [...DEFAULT_QUICK_SHORTCUT_IDS]
  if (typeof window === 'undefined') {
    return fallback
  }

  const stored = localStorage.getItem(QUICK_SHORTCUT_STORAGE_KEY)
  if (!stored) {
    return fallback
  }

  try {
    const parsed = JSON.parse(stored)
    if (Array.isArray(parsed)) {
      const ids = parsed.filter(
        (item): item is string => typeof item === 'string' && item.length > 0
      )
      const uniqueIds = Array.from(new Set(ids))
      const filteredIds = uniqueIds.filter((id) => !REMOVED_SHORTCUT_IDS.has(id))
      const normalizedIds = filteredIds.length > 0 ? filteredIds : fallback
      if (
        normalizedIds.length !== uniqueIds.length ||
        normalizedIds.some((id, index) => id !== uniqueIds[index])
      ) {
        saveQuickShortcutIds(normalizedIds)
      }
      return normalizedIds
    }
  } catch {
    return fallback
  }

  return fallback
}

function saveQuickShortcutIds(ids: string[]): void {
  localStorage.setItem(QUICK_SHORTCUT_STORAGE_KEY, JSON.stringify(Array.from(new Set(ids))))
}

function getPluginShortcutId(pluginId: string, tabId?: string): string {
  const encodedPluginId = encodeURIComponent(pluginId)
  if (!tabId) {
    return `plugin-config:${encodedPluginId}`
  }
  return `plugin-config:${encodedPluginId}:tab:${encodeURIComponent(tabId)}`
}

function parsePluginShortcutId(id: string): { pluginId: string; tabId?: string } | null {
  if (!id.startsWith('plugin-config:')) {
    return null
  }

  const [, encodedPluginId, marker, encodedTabId] = id.split(':')
  if (!encodedPluginId) {
    return null
  }

  return {
    pluginId: decodeURIComponent(encodedPluginId),
    tabId: marker === 'tab' && encodedTabId ? decodeURIComponent(encodedTabId) : undefined,
  }
}

function getPluginConfigHref(pluginId: string, tabId?: string): string {
  const params = new URLSearchParams({ plugin: pluginId })
  if (tabId) {
    params.set('tab', tabId)
  }
  return `/plugin-config?${params.toString()}`
}

function buildBasePluginShortcut(plugin: InstalledPlugin, t: TFunction): QuickShortcutDefinition {
  const pluginName = plugin.manifest.name || plugin.id
  return {
    id: getPluginShortcutId(plugin.id),
    category: 'plugin',
    label: t('home.pluginShortcuts.baseLabel', { plugin: pluginName }),
    description: t('home.pluginShortcuts.baseDescription', { plugin: pluginName }),
    icon: Puzzle,
    href: getPluginConfigHref(plugin.id),
  }
}

async function loadPluginTabShortcuts(
  plugin: InstalledPlugin,
  t: TFunction,
  selectedTabIds?: Set<string>
): Promise<QuickShortcutDefinition[]> {
  let schema: PluginConfigSchema
  try {
    schema = await getPluginConfigSchema(plugin.id)
  } catch {
    return []
  }

  const pluginName = plugin.manifest.name || plugin.id
  const schemaTabs = schema.layout.type === 'tabs' ? schema.layout.tabs : []
  const tabs = selectedTabIds ? schemaTabs.filter((tab) => selectedTabIds.has(tab.id)) : schemaTabs
  return tabs.map((tab) => ({
    id: getPluginShortcutId(plugin.id, tab.id),
    category: 'plugin' as const,
    label: `${pluginName} / ${tab.title || tab.id}`,
    description: t('home.pluginShortcuts.tabDescription', {
      plugin: pluginName,
      tab: tab.title || tab.id,
    }),
    icon: Puzzle,
    href: getPluginConfigHref(plugin.id, tab.id),
  }))
}

function getSelectedPluginTabIds(ids: string[]): Map<string, Set<string>> {
  const selectedTabs = new Map<string, Set<string>>()
  for (const id of ids) {
    const parsed = parsePluginShortcutId(id)
    if (!parsed?.tabId) {
      continue
    }

    const pluginTabs = selectedTabs.get(parsed.pluginId) ?? new Set<string>()
    pluginTabs.add(parsed.tabId)
    selectedTabs.set(parsed.pluginId, pluginTabs)
  }
  return selectedTabs
}

function getSelectedPluginIds(ids: string[]): Set<string> {
  const selectedPluginIds = new Set<string>()
  for (const id of ids) {
    const parsed = parsePluginShortcutId(id)
    if (parsed) {
      selectedPluginIds.add(parsed.pluginId)
    }
  }
  return selectedPluginIds
}

function getFallbackPluginShortcut(id: string, t: TFunction): QuickShortcutDefinition | null {
  const parsed = parsePluginShortcutId(id)
  if (!parsed) {
    return null
  }

  return {
    id,
    category: 'plugin',
    label: parsed.tabId
      ? t('home.pluginShortcuts.fallbackTabLabel', { plugin: parsed.pluginId, tab: parsed.tabId })
      : t('home.pluginShortcuts.fallbackLabel', { plugin: parsed.pluginId }),
    description: parsed.tabId
      ? t('home.pluginShortcuts.fallbackTabDescription')
      : t('home.pluginShortcuts.fallbackDescription'),
    icon: Puzzle,
    href: getPluginConfigHref(parsed.pluginId, parsed.tabId),
  }
}

interface UseQuickShortcutsParams {
  isRestarting: boolean
  handleRestart: () => void | Promise<void>
}

export function useQuickShortcuts({ isRestarting, handleRestart }: UseQuickShortcutsParams) {
  const { t } = useTranslation()
  const [quickShortcutIds, setQuickShortcutIds] = useState<string[]>(loadQuickShortcutIds)
  const [quickShortcutDialogOpen, setQuickShortcutDialogOpen] = useState(false)
  const [quickShortcutSearch, setQuickShortcutSearch] = useState('')
  const [pluginShortcuts, setPluginShortcuts] = useState<QuickShortcutDefinition[]>([])
  const [isPluginShortcutsLoading, setIsPluginShortcutsLoading] = useState(false)
  const configSchemaQuery = useQuery({
    queryKey: ['bot-config', 'schema'],
    queryFn: getBotConfigSchema,
    staleTime: Infinity,
  })
  const configShortcuts = useMemo<QuickShortcutDefinition[]>(
    () =>
      configSchemaQuery.data
        ? buildTabGroupsFromSchema(configSchemaQuery.data).map((tab) => ({
            id: `route:bot-config:${tab.id}`,
            category: 'config' as const,
            label: tab.label,
            description: t('home.quickActions.descriptions.configSection', { section: tab.label }),
            icon: Settings,
            href: `/config/bot?${new URLSearchParams({ tab: tab.id }).toString()}`,
          }))
        : [],
    [configSchemaQuery.data, t]
  )

  useEffect(() => {
    let cancelled = false

    const loadPluginShortcuts = async () => {
      const selectedPluginIds = getSelectedPluginIds(quickShortcutIds)
      const selectedPluginTabIds = getSelectedPluginTabIds(quickShortcutIds)
      if (!quickShortcutDialogOpen && selectedPluginIds.size === 0) {
        setPluginShortcuts([])
        setIsPluginShortcutsLoading(false)
        return
      }

      setIsPluginShortcutsLoading(true)
      try {
        const installed = await getInstalledPlugins()
        if (cancelled) {
          return
        }

        const enabledPlugins = installed
          .filter((plugin) => plugin.disabled !== true && plugin.enabled !== false)
          .filter((plugin, index, all) => index === all.findIndex((item) => item.id === plugin.id))

        const visiblePlugins = quickShortcutDialogOpen
          ? enabledPlugins
          : enabledPlugins.filter((plugin) => selectedPluginIds.has(plugin.id))
        const baseShortcuts = visiblePlugins.map((plugin) => buildBasePluginShortcut(plugin, t))
        if (!cancelled) {
          setPluginShortcuts(baseShortcuts)
        }

        if (selectedPluginTabIds.size === 0) {
          return
        }

        const enabledPluginMap = new Map(enabledPlugins.map((plugin) => [plugin.id, plugin]))
        const tabShortcuts = (
          await Promise.all(
            Array.from(selectedPluginTabIds.entries()).map(async ([pluginId, selectedTabIds]) => {
              const plugin = enabledPluginMap.get(pluginId)
              if (!plugin) {
                return []
              }

              try {
                return await loadPluginTabShortcuts(plugin, t, selectedTabIds)
              } catch (error) {
                console.warn(`加载插件 ${plugin.id} 已选配置页签快捷入口失败:`, error)
                return []
              }
            })
          )
        ).flat()

        if (!cancelled) {
          setPluginShortcuts([...baseShortcuts, ...tabShortcuts])
        }
      } catch (error) {
        console.error('加载插件快捷入口失败:', error)
      } finally {
        if (!cancelled) {
          setIsPluginShortcutsLoading(false)
        }
      }
    }

    void loadPluginShortcuts()

    return () => {
      cancelled = true
    }
  }, [quickShortcutDialogOpen, quickShortcutIds, t])

  const quickShortcutOptions = useMemo<QuickShortcutDefinition[]>(
    () => [
      {
        id: 'route:chat-memory',
        category: 'resource',
        label: '群聊记忆',
        description: '/resource/chat-memory',
        icon: MessagesSquare,
        href: '/resource/chat-memory',
      },
      {
        id: 'route:model-tasks',
        category: 'config',
        label: '模型路由',
        description: '/config/model?tab=tasks',
        icon: Box,
        href: '/config/model?tab=tasks',
      },
      {
        id: 'route:bot-config',
        category: 'config',
        label: '人设配置',
        description: '/config/bot',
        icon: Bot,
        href: '/config/bot',
      },
      {
        id: 'route:plugin-config',
        category: 'plugin',
        label: '插件配置',
        description: '/plugin-config',
        icon: Puzzle,
        href: '/plugin-config',
      },
      {
        id: 'route:planner-monitor',
        category: 'monitor',
        label: '推理监控',
        description: '/planner-monitor',
        icon: Activity,
        href: '/planner-monitor',
      },
      {
        id: 'route:logs',
        category: 'monitor',
        label: t('home.quickActions.viewLogs'),
        description: '/logs',
        icon: FileText,
        href: '/logs',
      },
      {
        id: 'route:logs:reasoning',
        category: 'monitor',
        label: t('home.quickActions.reasoningLogs'),
        description: '/reasoning-process',
        icon: BrainCircuit,
        href: '/reasoning-process',
      },
      {
        id: 'route:logs:replyer',
        category: 'monitor',
        label: t('home.quickActions.replyerLogs'),
        description: '/reasoning-process?stage=replyer',
        icon: FileText,
        href: '/reasoning-process?stage=replyer',
      },
      {
        id: 'route:logs:planner',
        category: 'monitor',
        label: t('home.quickActions.plannerLogs'),
        description: '/reasoning-process?stage=planner',
        icon: FileText,
        href: '/reasoning-process?stage=planner',
      },
      {
        id: 'route:prompts',
        category: 'config',
        label: 'Prompt 管理',
        description: '/config/prompts',
        icon: FileText,
        href: '/config/prompts',
      },
      {
        id: 'route:model-list',
        category: 'config',
        label: t('home.quickActions.modelList'),
        description: '/config/model?tab=models',
        icon: Box,
        href: '/config/model?tab=models',
      },
      {
        id: 'route:emoji',
        category: 'resource',
        label: '表情库',
        description: '/resource/emoji',
        icon: Smile,
        href: '/resource/emoji',
      },
      {
        id: 'route:chat',
        category: 'system',
        label: t('home.quickActions.chat'),
        description: '/chat',
        icon: MessageSquare,
        href: '/chat',
      },
      {
        id: 'route:data-transfer',
        category: 'resource',
        label: '文件与备份',
        description: '/data-transfer',
        icon: HardDrive,
        href: '/data-transfer',
      },
      {
        id: 'route:settings-appearance',
        category: 'system',
        label: t('home.quickActions.appearanceSettings'),
        description: '/settings?tab=appearance',
        icon: Settings,
        href: '/settings?tab=appearance',
      },
      {
        id: 'action:restart',
        category: 'system',
        label: isRestarting ? t('home.quickActions.restarting') : t('home.quickActions.restart'),
        description: t('home.quickActions.descriptions.restart'),
        icon: RotateCcw,
        action: handleRestart,
        disabled: isRestarting,
      },
      ...configShortcuts,
      ...pluginShortcuts,
    ],
    [configShortcuts, handleRestart, isRestarting, pluginShortcuts, t]
  )

  const quickShortcutMap = useMemo(
    () => new Map(quickShortcutOptions.map((shortcut) => [shortcut.id, shortcut])),
    [quickShortcutOptions]
  )

  const selectedQuickShortcuts = useMemo(
    () =>
      quickShortcutIds
        .map((id) => quickShortcutMap.get(id) ?? getFallbackPluginShortcut(id, t))
        .filter((shortcut): shortcut is QuickShortcutDefinition => Boolean(shortcut)),
    [quickShortcutIds, quickShortcutMap, t]
  )

  const filteredQuickShortcutOptions = useMemo(() => {
    const query = quickShortcutSearch.trim().toLowerCase()
    if (!query) {
      return quickShortcutOptions
    }

    return quickShortcutOptions.filter((shortcut) =>
      `${shortcut.label} ${shortcut.description}`.toLowerCase().includes(query)
    )
  }, [quickShortcutOptions, quickShortcutSearch])

  const updateQuickShortcutIds = useCallback((nextIds: string[]) => {
    const normalizedIds = Array.from(new Set(nextIds))
    setQuickShortcutIds(normalizedIds)
    saveQuickShortcutIds(normalizedIds)
  }, [])

  const toggleQuickShortcut = useCallback(
    (id: string, checked: boolean) => {
      updateQuickShortcutIds(
        checked
          ? [...quickShortcutIds, id]
          : quickShortcutIds.filter((shortcutId) => shortcutId !== id)
      )
    },
    [quickShortcutIds, updateQuickShortcutIds]
  )

  const resetQuickShortcuts = useCallback(() => {
    updateQuickShortcutIds([...DEFAULT_QUICK_SHORTCUT_IDS])
  }, [updateQuickShortcutIds])

  return {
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
  }
}
