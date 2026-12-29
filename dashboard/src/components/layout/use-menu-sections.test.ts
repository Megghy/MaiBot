import { renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { getBotConfigCached } from '@/lib/config-api'

import type { MenuSection } from './types'
import { useMenuSections } from './use-menu-sections'

vi.mock('@/lib/config-api', () => ({
  BOT_CONFIG_UPDATED_EVENT: 'maibot:bot-config-updated',
  getBotConfigCached: vi.fn(),
}))

const mockGetBotConfigCached = vi.mocked(getBotConfigCached)

function flattenPaths(sections: MenuSection[]): string[] {
  return sections.flatMap((section) => section.items.map((item) => item.path))
}

describe('useMenuSections', () => {
  it('返回五个有效分组并包含所有核心工作台入口', () => {
    mockGetBotConfigCached.mockResolvedValue({})

    const { result } = renderHook(() => useMenuSections())
    const paths = flattenPaths(result.current)

    expect(result.current).toHaveLength(5)
    expect(paths).toContain('/')
    expect(paths).toContain('/config/bot')
    expect(paths).toContain('/config/model')
    expect(paths).toContain('/config/prompts')
    expect(paths).toContain('/plugin-config')
    expect(paths).toContain('/resource/chat-memory')
    expect(paths).toContain('/resource/emoji')
    expect(paths).toContain('/data-transfer')
    expect(paths).toContain('/planner-monitor')
    expect(paths).toContain('/reasoning-process')
    expect(paths).toContain('/logs')
    expect(paths).toContain('/chat')
    expect(paths).toContain('/settings')
    expect(paths).not.toContain('/plugins')
    expect(paths).not.toContain('/agent')
    expect(paths).not.toContain('/computer')
  })
})
