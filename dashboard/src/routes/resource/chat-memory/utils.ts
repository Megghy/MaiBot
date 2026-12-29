import { useToast } from '@/hooks/use-toast'
import type { ChatMemoryLoreKind } from '@/types/chat-memory'

export type FormFieldSpec =
  | {
      name: string
      label: string
      kind: 'text' | 'textarea'
      maxLength: number
      rows?: number
      optional?: boolean
      placeholder?: string
      colSpan?: 1 | 2
    }
  | {
      name: string
      label: string
      kind: 'tags'
      maxTags?: number
      maxTagLength?: number
      optional?: boolean
      placeholder?: string
      colSpan?: 1 | 2
    }
  | {
      name: string
      label: string
      kind: 'number'
      min: number
      max: number
      colSpan?: 1 | 2
    }
  | {
      name: string
      label: string
      kind: 'select'
      options: { value: string; label: string }[]
      colSpan?: 1 | 2
    }

export type FormValues = Record<string, string | number | string[]>

export function parseMemoryTags(
  raw: string | number | string[] | undefined,
  maxTags?: number
): string[] {
  const parts = Array.isArray(raw)
    ? raw
    : typeof raw === 'string'
      ? raw.split(/[,，、;；\r\n]+/)
      : []
  const seen = new Set<string>()
  const tags: string[] = []
  for (const part of parts) {
    const clean = String(part).trim()
    if (!clean) continue
    const key = clean.toLowerCase()
    if (seen.has(key)) continue
    seen.add(key)
    tags.push(clean)
    if (maxTags && tags.length >= maxTags) break
  }
  return tags
}

export const LORE_KIND_LABELS: Record<ChatMemoryLoreKind, string> = {
  slang: '黑话',
  meme: '热梗',
  gag: '桥段',
}

export const LORE_KIND_BADGE_CLASS: Record<ChatMemoryLoreKind, string> = {
  slang: 'border-indigo-500/30 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300',
  meme: 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300',
  gag: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
}

export const IMPORTANCE_FIELD: FormFieldSpec = {
  name: 'importance',
  label: '重要度',
  kind: 'number',
  min: 0,
  max: 100,
  colSpan: 1,
}

export const LORE_FIELDS: FormFieldSpec[] = [
  { name: 'title', label: '梗名', kind: 'text', maxLength: 48, colSpan: 1 },
  {
    name: 'kind',
    label: '类型',
    kind: 'select',
    colSpan: 1,
    options: [
      { value: 'slang', label: '黑话' },
      { value: 'meme', label: '热梗' },
      { value: 'gag', label: '桥段' },
    ],
  },
  {
    name: 'origin',
    label: '出处',
    kind: 'text',
    maxLength: 48,
    optional: true,
    placeholder: '游戏 / 作品 / 平台',
    colSpan: 1,
  },
  IMPORTANCE_FIELD,
  {
    name: 'content',
    label: '释义',
    kind: 'textarea',
    maxLength: 180,
    rows: 4,
    placeholder: '简明说明含义、触发场景或群内用法',
    colSpan: 2,
  },
  {
    name: 'aliases',
    label: '别名',
    kind: 'tags',
    maxTags: 12,
    optional: true,
    placeholder: '输入后回车或顿号拆分',
    colSpan: 2,
  },
  {
    name: 'keywords',
    label: '检索词',
    kind: 'tags',
    maxTags: 12,
    optional: true,
    placeholder: '输入后回车或顿号拆分',
    colSpan: 2,
  },
  {
    name: 'visual_cues',
    label: '视觉线索',
    kind: 'tags',
    maxTags: 12,
    optional: true,
    placeholder: '输入画面关键词后回车',
    colSpan: 2,
  },
  {
    name: 'usage_example',
    label: '例句',
    kind: 'text',
    maxLength: 120,
    optional: true,
    placeholder: '可选，典型群聊说法',
    colSpan: 2,
  },
]

const timeFormatter = new Intl.DateTimeFormat('zh-CN', {
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  hour12: false,
})

export function formatMemoryTime(value: string | number | null | undefined): string {
  if (value === null || value === undefined || value === '' || value === 0) return '-'
  const date = typeof value === 'number' ? new Date(value * 1000) : new Date(value)
  return timeFormatter.format(date)
}

export function useMemoryAction() {
  const { toast } = useToast()
  return async <T>(action: () => Promise<T>, success?: string): Promise<T | undefined> => {
    try {
      const result = await action()
      if (success) toast({ title: success })
      return result
    } catch (error) {
      toast({ title: (error as Error).message, variant: 'destructive' })
      return undefined
    }
  }
}
