import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError, backendApi } from '@/lib/http'

import {
  buildWebuiAvatarPath,
  isAvatarFetchEnabled,
  uploadWebuiUserAvatar,
  useAvatarFetchEnabled,
  useResolvedAvatarUrl,
} from '../avatar-url'

vi.mock('@/lib/http', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/lib/http')>()
  return {
    ...actual,
    backendApi: {
      request: vi.fn(),
      get: vi.fn(),
      post: vi.fn(),
      put: vi.fn(),
      patch: vi.fn(),
      delete: vi.fn(),
    },
  }
})

const putMock = vi.mocked(backendApi.put)
const AVATAR_FETCH_STORAGE_KEY = 'maibot-enable-avatar-fetch'

beforeEach(() => {
  localStorage.clear()
})

describe('buildWebuiAvatarPath', () => {
  it('用户头像：platform 去空格并转小写，targetId 去空格后拼入 user_id', () => {
    expect(buildWebuiAvatarPath(' QQ ', ' 12345 ')).toBe(
      '/api/webui/avatar?platform=qq&user_id=12345'
    )
  })

  it('群头像：targetType 为 group 时使用 group_id 参数', () => {
    expect(buildWebuiAvatarPath('qq', '67890', 'group')).toBe(
      '/api/webui/avatar?platform=qq&group_id=67890'
    )
  })

  it('提供 version 时追加 v 参数，数字 0 也是有效版本', () => {
    expect(buildWebuiAvatarPath('qq', '1', 'user', 'v1.2')).toBe(
      '/api/webui/avatar?platform=qq&user_id=1&v=v1.2'
    )
    expect(buildWebuiAvatarPath('qq', '1', 'user', 0)).toBe(
      '/api/webui/avatar?platform=qq&user_id=1&v=0'
    )
  })

  it('version 为 undefined 或 null 时不追加 v 参数', () => {
    expect(buildWebuiAvatarPath('qq', '1', 'user', undefined)).toBe(
      '/api/webui/avatar?platform=qq&user_id=1'
    )
    expect(buildWebuiAvatarPath('qq', '1', 'user', null)).toBe(
      '/api/webui/avatar?platform=qq&user_id=1'
    )
  })

  it('特殊字符经 encodeURIComponent 编码', () => {
    expect(buildWebuiAvatarPath('qq', 'a&b=c')).toBe(
      '/api/webui/avatar?platform=qq&user_id=a%26b%3Dc'
    )
  })

  it('platform 或 targetId 缺失（含纯空白）时返回 null', () => {
    expect(buildWebuiAvatarPath(undefined, '123')).toBeNull()
    expect(buildWebuiAvatarPath('qq', null)).toBeNull()
    expect(buildWebuiAvatarPath('   ', '123')).toBeNull()
    expect(buildWebuiAvatarPath('qq', '   ')).toBeNull()
  })
})

describe('isAvatarFetchEnabled', () => {
  it('未设置时默认开启', () => {
    expect(isAvatarFetchEnabled()).toBe(true)
  })

  it('localStorage 中显式关闭后返回 false', () => {
    localStorage.setItem(AVATAR_FETCH_STORAGE_KEY, 'false')
    expect(isAvatarFetchEnabled()).toBe(false)
  })
})

describe('useAvatarFetchEnabled', () => {
  it('初始值从设置中读取并响应设置变更', () => {
    localStorage.setItem(AVATAR_FETCH_STORAGE_KEY, 'false')
    const { result } = renderHook(() => useAvatarFetchEnabled())
    expect(result.current).toBe(false)

    localStorage.removeItem(AVATAR_FETCH_STORAGE_KEY)
    act(() => {
      window.dispatchEvent(new CustomEvent('maibot-settings-reset'))
    })
    expect(result.current).toBe(true)
  })
})

describe('useResolvedAvatarUrl', () => {
  it('浏览器中首帧即返回同源头像路径', () => {
    const { result } = renderHook(() => useResolvedAvatarUrl('QQ', '12345'))
    expect(result.current).toBe('/api/webui/avatar?platform=qq&user_id=12345')
  })

  it('参数不足或开关关闭时返回 undefined', () => {
    expect(renderHook(() => useResolvedAvatarUrl(undefined, '12345')).result.current).toBeUndefined()

    localStorage.setItem(AVATAR_FETCH_STORAGE_KEY, 'false')
    expect(renderHook(() => useResolvedAvatarUrl('qq', '12345')).result.current).toBeUndefined()
  })
})

describe('uploadWebuiUserAvatar', () => {
  it('以 FormData 形式 PUT 用户 ID 与文件到头像上传接口', async () => {
    const response = { success: true, avatar_url: '/api/webui/avatar/webui-user/u1.png' }
    putMock.mockResolvedValue(response)
    const file = new File(['img'], 'avatar.png', { type: 'image/png' })

    await expect(uploadWebuiUserAvatar('u1', file)).resolves.toBe(response)
    expect(putMock).toHaveBeenCalledWith('/api/webui/avatar/webui-user', {
      body: expect.any(FormData),
      errorMessage: '保存用户头像失败',
    })
  })

  it('后端返回错误时向上抛出 ApiError', async () => {
    putMock.mockRejectedValue(new ApiError('保存用户头像失败', { status: 500 }))
    const file = new File(['img'], 'avatar.png', { type: 'image/png' })

    await expect(uploadWebuiUserAvatar('u1', file)).rejects.toMatchObject({
      message: '保存用户头像失败',
      status: 500,
    })
  })
})
