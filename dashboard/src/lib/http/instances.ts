/**
 * 请求客户端适配器实例。
 *
 * - backendApi：主后端（MaiBot 本体 HTTP API），Cookie 认证，401 跳转登录页
 * - authApi：认证流程实例，携带 Cookie 但 401 透传业务错误
 */
import { getApiBaseUrl } from '@/lib/api-base'

import { createApiClient } from './client'

/** 主后端实例：浏览器同源 */
export const backendApi = createApiClient({
  resolveBaseUrl: getApiBaseUrl,
  auth: 'cookie',
  onUnauthorized: () => {
    window.location.href = '/auth'
  },
})

/**
 * 认证流程实例：携带 Cookie 但不配置 onUnauthorized——
 * 登录验证、认证状态探测中 401 是正常业务结果，必须透传后端信息而不是跳转登录页。
 */
export const authApi = createApiClient({
  resolveBaseUrl: getApiBaseUrl,
  auth: 'cookie',
})
