import { backendApi } from '@/lib/http'
import type {
  ChatMemoryCandidate,
  ChatMemoryCandidateKind,
  ChatMemoryCandidateStatus,
  ChatMemoryCategory,
  ChatMemoryCompartment,
  ChatMemoryDreamResult,
  ChatMemoryLore,
  ChatMemoryLoreKind,
  ChatMemoryPage,
  ChatMemoryPerson,
  ChatMemoryPersonMemory,
  ChatMemoryRecallPreview,
  ChatMemorySession,
  ChatMemoryStatus,
  ChatMemoryStatusValue,
} from '@/types/chat-memory'

const API_BASE = '/api/webui/chat-memory'

interface PageQuery {
  session_id: string
  search?: string
  page?: number
  page_size?: number
}

export function getChatMemoryStatus(): Promise<ChatMemoryStatus> {
  return backendApi.get(`${API_BASE}/status`, { errorMessage: '获取群聊记忆状态失败' })
}

export async function getChatMemorySessions(): Promise<ChatMemorySession[]> {
  const response = await backendApi.get<{ items: ChatMemorySession[] }>(`${API_BASE}/sessions`, {
    errorMessage: '获取群聊列表失败',
  })
  return response.items
}

export function getChatMemoryCompartments(
  params: PageQuery
): Promise<ChatMemoryPage<ChatMemoryCompartment>> {
  return backendApi.get(`${API_BASE}/compartments`, {
    query: { ...params, search: params.search || undefined },
    errorMessage: '获取情景记录失败',
  })
}

export async function getChatMemoryPeople(sessionId: string): Promise<ChatMemoryPerson[]> {
  const response = await backendApi.get<{ items: ChatMemoryPerson[] }>(`${API_BASE}/people`, {
    query: { session_id: sessionId },
    errorMessage: '获取群友列表失败',
  })
  return response.items
}

export function getChatMemoryPersonMemories(
  params: PageQuery & {
    person_id?: string
    category?: ChatMemoryCategory
    status?: ChatMemoryStatusValue
  }
): Promise<ChatMemoryPage<ChatMemoryPersonMemory>> {
  return backendApi.get(`${API_BASE}/person-memories`, {
    query: {
      ...params,
      search: params.search || undefined,
      person_id: params.person_id || undefined,
    },
    errorMessage: '获取群友记忆失败',
  })
}

export function createChatMemoryPersonMemory(body: {
  session_id: string
  person_id: string
  person_name: string
  category: ChatMemoryCategory
  content: string
  importance: number
}): Promise<ChatMemoryPersonMemory> {
  return backendApi.post(`${API_BASE}/person-memories`, { body, errorMessage: '新增记忆失败' })
}

export function updateChatMemoryPersonMemory(
  id: number,
  body: Partial<Pick<ChatMemoryPersonMemory, 'person_name' | 'category' | 'content' | 'importance'>>
): Promise<ChatMemoryPersonMemory> {
  return backendApi.patch(`${API_BASE}/person-memories/${id}`, {
    body,
    errorMessage: '保存记忆失败',
  })
}

export function setChatMemoryPersonMemoryArchived(
  id: number,
  archived: boolean
): Promise<ChatMemoryPersonMemory> {
  return backendApi.post(`${API_BASE}/person-memories/${id}/${archived ? 'archive' : 'restore'}`, {
    errorMessage: archived ? '归档失败' : '恢复失败',
  })
}

export function deleteChatMemoryPersonMemory(id: number): Promise<{ deleted: number }> {
  return backendApi.delete(`${API_BASE}/person-memories/${id}`, { errorMessage: '删除记忆失败' })
}

export function getChatMemoryLore(
  params: PageQuery & { status?: ChatMemoryStatusValue; kind?: ChatMemoryLoreKind }
): Promise<ChatMemoryPage<ChatMemoryLore>> {
  return backendApi.get(`${API_BASE}/lore`, {
    query: { ...params, search: params.search || undefined, kind: params.kind || undefined },
    errorMessage: '获取群梗失败',
  })
}

export function createChatMemoryLore(body: {
  session_id: string
  kind: ChatMemoryLoreKind
  title: string
  origin?: string
  content: string
  aliases?: string[]
  keywords?: string[]
  visual_cues?: string[]
  usage_example?: string
  importance: number
}): Promise<ChatMemoryLore> {
  return backendApi.post(`${API_BASE}/lore`, { body, errorMessage: '新增群梗失败' })
}

export function updateChatMemoryLore(
  id: number,
  body: Partial<
    Pick<
      ChatMemoryLore,
      'kind' | 'title' | 'origin' | 'content' | 'aliases' | 'keywords' | 'visual_cues' | 'usage_example' | 'importance'
    >
  >
): Promise<ChatMemoryLore> {
  return backendApi.patch(`${API_BASE}/lore/${id}`, { body, errorMessage: '保存群梗失败' })
}

export function deleteChatMemoryLoreVisualAsset(
  loreId: number,
  assetId: number
): Promise<{ deleted: number }> {
  return backendApi.delete(`${API_BASE}/lore/${loreId}/visual-assets/${assetId}`, {
    errorMessage: '解除代表图关联失败',
  })
}

export function enrichChatMemoryLore(
  loreId: number
): Promise<{ enriched: boolean; status: string; row: ChatMemoryLore }> {
  return backendApi.post(`${API_BASE}/lore/${loreId}/enrich`, {
    errorMessage: '联网补全失败',
  })
}

export function getChatMemoryMediaUrl(mediaType: 'image' | 'emoji', imageHash: string): string {
  return `${API_BASE}/media/${encodeURIComponent(mediaType)}/${encodeURIComponent(imageHash)}`
}

export function setChatMemoryLoreArchived(id: number, archived: boolean): Promise<ChatMemoryLore> {
  return backendApi.post(`${API_BASE}/lore/${id}/${archived ? 'archive' : 'restore'}`, {
    errorMessage: archived ? '归档失败' : '恢复失败',
  })
}

export function deleteChatMemoryLore(id: number): Promise<{ deleted: number }> {
  return backendApi.delete(`${API_BASE}/lore/${id}`, { errorMessage: '删除群梗失败' })
}

export function updateChatMemoryCompartment(
  id: number,
  body: Partial<Pick<ChatMemoryCompartment, 'title' | 'p1' | 'p2' | 'p4' | 'importance'>>
): Promise<ChatMemoryCompartment> {
  return backendApi.patch(`${API_BASE}/compartments/${id}`, { body, errorMessage: '保存情景失败' })
}

export function deleteChatMemoryCompartment(id: number): Promise<{ deleted: number }> {
  return backendApi.delete(`${API_BASE}/compartments/${id}`, { errorMessage: '删除情景失败' })
}

export function getChatMemoryCandidates(
  params: PageQuery & { kind: ChatMemoryCandidateKind; status: ChatMemoryCandidateStatus }
): Promise<ChatMemoryPage<ChatMemoryCandidate>> {
  return backendApi.get(`${API_BASE}/candidates`, {
    query: { ...params, search: undefined },
    errorMessage: '获取候选失败',
  })
}

export function dropChatMemoryCandidate(
  kind: ChatMemoryCandidateKind,
  id: number
): Promise<ChatMemoryCandidate> {
  return backendApi.post(`${API_BASE}/candidates/${kind}/${id}/drop`, {
    errorMessage: '丢弃候选失败',
  })
}

export function runChatMemoryDream(sessionId: string): Promise<{ result: ChatMemoryDreamResult }> {
  return backendApi.post(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}/dream`, {
    errorMessage: '整理失败',
  })
}

export function flushChatMemorySession(sessionId: string): Promise<{ flushed_messages: number }> {
  return backendApi.post(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}/flush`, {
    errorMessage: '提交缓冲消息失败',
  })
}

export function resetChatMemorySession(sessionId: string): Promise<{ reset: boolean }> {
  return backendApi.delete(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`, {
    errorMessage: '清空失败',
  })
}

export function previewChatMemoryRecall(body: {
  session_id: string
  query: string
}): Promise<ChatMemoryRecallPreview> {
  return backendApi.post(`${API_BASE}/recall-preview`, { body, errorMessage: '召回测试失败' })
}
