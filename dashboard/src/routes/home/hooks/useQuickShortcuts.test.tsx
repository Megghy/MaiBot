import type { ReactNode } from 'react'

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getBotConfigSchema } from '@/lib/config-api'
import { getInstalledPlugins, getPluginConfigSchema } from '@/lib/plugin-api'
import type { InstalledPlugin, PluginConfigSchema } from '@/lib/plugin-api'

import { useQuickShortcuts } from './useQuickShortcuts'

vi.mock('react-i18next', () => {
  const t = (key: string) => key
  return { useTranslation: () => ({ t }) }
})

vi.mock('@/lib/config-api', () => ({
  getBotConfigSchema: vi.fn(),
}))

vi.mock('@/lib/plugin-api', () => ({
  getInstalledPlugins: vi.fn().mockResolvedValue([]),
  getPluginConfigSchema: vi.fn(),
}))

const getBotConfigSchemaMock = vi.mocked(getBotConfigSchema)
const getInstalledPluginsMock = vi.mocked(getInstalledPlugins)
const getPluginConfigSchemaMock = vi.mocked(getPluginConfigSchema)

const STORAGE_KEY = 'maibot-home-quick-shortcuts-v2'
const DEFAULT_IDS = [
  'route:chat-memory',
  'route:model-tasks',
  'route:bot-config',
  'route:plugin-config',
  'route:planner-monitor',
  'route:logs',
]

function createPlugin(
  id: string,
  options?: { name?: string; enabled?: boolean; disabled?: boolean }
): InstalledPlugin {
  return {
    id,
    manifest: {
      manifest_version: 1,
      name: options?.name ?? id,
      version: '1.0.0',
      description: '',
      author: { name: 'tester' },
      license: 'MIT',
      host_application: { min_version: '0.0.0' },
    },
    path: `/plugins/${id}`,
    enabled: options?.enabled,
    disabled: options?.disabled,
  }
}

function createTabsSchema(
  pluginId: string,
  tabs: Array<{ id: string; title?: string }>
): PluginConfigSchema {
  return {
    plugin_id: pluginId,
    plugin_info: {
      name: pluginId,
      version: '1.0.0',
      description: '',
      author: 'tester',
    },
    sections: {},
    layout: {
      type: 'tabs',
      tabs: tabs.map((tab, order) => ({
        id: tab.id,
        title: tab.title ?? '',
        sections: [],
        order,
      })),
    },
  }
}

function makeWrapper() {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  )
}

function renderQuickShortcuts(overrides?: Partial<Parameters<typeof useQuickShortcuts>[0]>) {
  return renderHook((props: Parameters<typeof useQuickShortcuts>[0]) => useQuickShortcuts(props), {
    initialProps: {
      isRestarting: false,
      handleRestart: vi.fn(),
      ...overrides,
    },
    wrapper: makeWrapper(),
  })
}

beforeEach(() => {
  localStorage.clear()
  getInstalledPluginsMock.mockReset()
  getPluginConfigSchemaMock.mockReset()
  getInstalledPluginsMock.mockResolvedValue([])
  getBotConfigSchemaMock.mockResolvedValue({
    className: 'BotConfig',
    classDoc: '',
    fields: [],
    nested: {},
  })
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('useQuickShortcuts', () => {
  it('默认包含群聊记忆、模型路由、人设配置、插件配置、推理监控与运行日志，不含已删除外链与市场入口', () => {
    const { result } = renderQuickShortcuts()

    expect(result.current.quickShortcutIds).toEqual(DEFAULT_IDS)
    const optionIds = result.current.filteredQuickShortcutOptions.map((item) => item.id)
    expect(optionIds).not.toContain('external:docs')
    expect(optionIds).not.toContain('route:plugin-market')
    expect(getInstalledPluginsMock).not.toHaveBeenCalled()
  })

  it('读取存储时自动过滤已移除的入口并回写', () => {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify(['route:plugin-market', 'external:docs', 'route:chat-memory'])
    )

    const { result } = renderQuickShortcuts()
    expect(result.current.quickShortcutIds).toEqual(['route:chat-memory'])
    expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '[]')).toEqual(['route:chat-memory'])
  })

  it('toggle 可增删并去重，reset 恢复默认并写入本地存储', () => {
    const { result } = renderQuickShortcuts()

    act(() => {
      result.current.toggleQuickShortcut('action:restart', true)
    })
    expect(result.current.quickShortcutIds).toEqual([...DEFAULT_IDS, 'action:restart'])

    act(() => {
      result.current.toggleQuickShortcut('route:logs', false)
    })
    expect(result.current.quickShortcutIds).not.toContain('route:logs')

    act(() => {
      result.current.resetQuickShortcuts()
    })
    expect(result.current.quickShortcutIds).toEqual(DEFAULT_IDS)
  })

  it('对话框打开时加载已启用插件快捷入口并支持页签解析', async () => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(['plugin-config:demo:tab:general']))
    getInstalledPluginsMock.mockResolvedValue([
      createPlugin('demo', { name: 'Demo' }),
      createPlugin('off', { enabled: false }),
    ])
    getPluginConfigSchemaMock.mockResolvedValue(
      createTabsSchema('demo', [{ id: 'general', title: '常规' }])
    )

    const { result } = renderQuickShortcuts()

    await waitFor(() => {
      expect(result.current.selectedQuickShortcuts[0]).toMatchObject({
        id: 'plugin-config:demo:tab:general',
        label: 'Demo / 常规',
        href: '/plugin-config?plugin=demo&tab=general',
      })
    })
  })
})
