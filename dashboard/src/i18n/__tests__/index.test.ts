import { describe, expect, it } from 'vitest'

import i18n from '../index'

describe('i18n 单语收敛', () => {
  it('固定初始化为中文资源并设置 document.documentElement.lang', () => {
    expect(i18n.language).toBe('zh')
    expect(document.documentElement.lang).toBe('zh')
    expect(i18n.t('sidebar.menu.home')).toBe('首页')
    expect(i18n.t('sidebar.groups.coreConfig')).toBe('核心配置')
  })
})
