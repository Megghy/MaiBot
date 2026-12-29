/**
 * 浏览器运行时信息
 */

export type RuntimeKind = 'browser'

export interface RuntimeInfo {
  kind: RuntimeKind
  userAgent?: string
  source: 'fallback'
}

export function getRuntime(): RuntimeInfo {
  return {
    kind: 'browser',
    userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : undefined,
    source: 'fallback',
  }
}

export function getPlatform(): string {
  return 'browser'
}
