/**
 * API 与 WebSocket 基址工具（纯浏览器同源部署）
 */

export async function getApiBaseUrl(): Promise<string> {
  return ''
}

export async function getWsBaseUrl(): Promise<string> {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${protocol}//${window.location.host}`
}

export async function resolveApiPath(path: string): Promise<string> {
  return path
}

export function onBackendUrlChanged(_callback: (newUrl: string | null) => void): () => void {
  return () => {}
}
