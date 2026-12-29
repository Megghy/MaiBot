import { describe, expect, it } from 'vitest'

import { menuSections } from './constants'
import type { MenuItem } from './types'

const allItems: MenuItem[] = menuSections.flatMap((section) => section.items)

describe('menuSections 菜单结构', () => {
  it('包含概览/核心配置/记忆与资源/观测与调试/系统五个分组且顺序固定', () => {
    expect(menuSections.map((section) => section.title)).toEqual([
      'sidebar.groups.overview',
      'sidebar.groups.coreConfig',
      'sidebar.groups.memoryResources',
      'sidebar.groups.observability',
      'sidebar.groups.system',
    ])
  })

  it('每个分组至少包含一个菜单项，且所有路径全局唯一以 / 开头', () => {
    const paths = allItems.map((item) => item.path)
    expect(new Set(paths).size).toBe(paths.length)
    for (const section of menuSections) {
      expect(section.items.length).toBeGreaterThan(0)
    }
    for (const path of paths) {
      expect(path.startsWith('/')).toBe(true)
    }
  })

  it('所有菜单项使用 sidebar.menu 文案且图标均可渲染', () => {
    for (const item of allItems) {
      expect(item.label).toMatch(/^sidebar\.menu\./)
      expect(typeof item.icon).toBe('function')
    }
  })

  it('核心配置、记忆与资源、观测与调试及系统分组包含预期路由且无废弃死入口', () => {
    const paths = allItems.map((item) => item.path)
    expect(paths).toEqual([
      '/',
      '/config/bot',
      '/config/model',
      '/config/prompts',
      '/plugin-config',
      '/resource/chat-memory',
      '/resource/emoji',
      '/data-transfer',
      '/planner-monitor',
      '/reasoning-process',
      '/logs',
      '/chat',
      '/settings',
    ])
    for (const deadPath of ['/plugins', '/computer', '/agent', '/setup', '/resource/person']) {
      expect(paths).not.toContain(deadPath)
    }
  })
})
