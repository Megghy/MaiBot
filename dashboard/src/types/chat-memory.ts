export type ChatMemoryStats = {
  compartments: number
  pending_person_candidates: number
  pending_lore_candidates: number
  pending_candidates: number
  active_core: number
  active_banter: number
  archived_memories: number
  active_lore: number
  embeddings: number
}

export interface ChatMemoryStatus {
  enabled: boolean
  db_path: string
  stats: ChatMemoryStats | Record<string, never>
  config: {
    max_core_per_person: number
    max_banter_per_person: number
    max_group_lore: number
    window_max_messages: number
    dreamer_min_pending_candidates: number
    dreamer_interval_hours: number
  }
}

export interface ChatMemorySessionRuntime {
  buffered_messages: number
  queued_windows: number
  summarizing: boolean
  dreaming: boolean
  window_failures: number
}

export interface ChatMemorySession {
  session_id: string
  chat_name: string
  platform: string | null
  account_id: string | null
  target_id: string | null
  is_group: boolean
  stats: ChatMemoryStats
  people_count: number
  last_dream_at: number
  last_ingested_ts: number
  runtime: ChatMemorySessionRuntime
}

export interface ChatMemoryCompartment {
  id: number
  session_id: string
  seq: number
  start_ts: string
  end_ts: string
  participants: Record<string, string>
  title: string
  p1: string
  p2: string
  p4: string
  importance: number
  msg_count: number
  created_at: number
  candidate_counts: { person: number; lore: number }
}

export interface ChatMemoryPerson {
  person_id: string
  person_name: string
  core: number
  banter: number
  archived: number
  pending: number
  last_seen_at: string | null
}

export type ChatMemoryCategory = 'CORE' | 'BANTER'
export type ChatMemoryStatusValue = 'active' | 'archived'

export interface ChatMemoryPersonMemory {
  id: number
  session_id: string
  person_id: string
  person_name: string
  category: ChatMemoryCategory
  content: string
  importance: number
  seen_count: number
  status: ChatMemoryStatusValue
  first_seen_at: string
  last_seen_at: string
  updated_at: string
  provenance: number[]
}

export type ChatMemoryLoreKind = 'slang' | 'meme' | 'gag'

export interface ChatMemoryLoreVisualAsset {
  id: number
  media_type: 'image' | 'emoji'
  image_hash: string
  caption: string
  source: string
  created_at: number
}

export interface ChatMemoryLore {
  id: number
  session_id: string
  kind: ChatMemoryLoreKind
  title: string
  origin: string
  content: string
  aliases: string[]
  keywords: string[]
  visual_cues: string[]
  usage_example: string
  confidence: number
  enrichment_status: string
  enriched_at: string
  visual_assets: ChatMemoryLoreVisualAsset[]
  importance: number
  seen_count: number
  status: ChatMemoryStatusValue
  last_seen_at: string
  updated_at: string
}

export type ChatMemoryCandidateKind = 'person' | 'lore'
export type ChatMemoryCandidateStatus = 'pending' | 'promoted' | 'dropped'

export interface ChatMemoryPersonCandidate {
  id: number
  kind: 'person'
  person_id: string
  person_name: string
  category: 'core' | 'banter'
  content: string
  tone_tag: 'fact' | 'self_deprecation' | 'joke'
  source_compartment_id: number
  observed_at: string
  status: ChatMemoryCandidateStatus
}

export interface ChatMemoryLoreCandidate {
  id: number
  kind: 'lore'
  lore_kind?: ChatMemoryLoreKind
  aliases?: string[]
  visual_cues?: string[]
  usage_example?: string
  confidence?: number
  title: string
  content: string
  importance: number
  source_compartment_id: number
  observed_at: string
  status: ChatMemoryCandidateStatus
}

export type ChatMemoryCandidate = ChatMemoryPersonCandidate | ChatMemoryLoreCandidate

export interface ChatMemoryPage<T> {
  items: T[]
  total: number
}

export type ChatMemoryTargetType = 'person_memory' | 'group_lore' | 'compartment'

export interface ChatMemoryRecallHit {
  target_type: ChatMemoryTargetType
  id: number
  title: string
  content: string
  status: ChatMemoryStatusValue
  vector_score: number | null
  image_score?: number | null
  fts_rank: number | null
  rerank_score: number | null
  selected: boolean
}

export interface ChatMemoryRecallPreview {
  query: string
  mode: 'rerank' | 'vector' | 'fts'
  hits: ChatMemoryRecallHit[]
  injection: string
}

export type ChatMemoryDreamResult =
  | {
      added: number
      updated: number
      kept: number
      archived: number
      promoted: number
      dropped: number
    }
  | { failed: number }
