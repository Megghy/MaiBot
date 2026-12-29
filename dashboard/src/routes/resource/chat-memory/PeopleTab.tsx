import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Archive,
  ArchiveRestore,
  ArrowLeftRight,
  Check,
  Edit,
  Loader2,
  Plus,
  Trash2,
  X,
} from 'lucide-react'
import { useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { DataPagination } from '@/components/ui/data-pagination'
import { Input } from '@/components/ui/input'
import { SelectionListItem } from '@/components/ui/selection-list-item'
import { DataPanel } from '@/components/ui/surface'
import { ThinkingIllustration } from '@/components/ui/thinking-illustration'
import {
  createChatMemoryPersonMemory,
  deleteChatMemoryPersonMemory,
  getChatMemoryPeople,
  getChatMemoryPersonMemories,
  setChatMemoryPersonMemoryArchived,
  updateChatMemoryPersonMemory,
} from '@/lib/chat-memory-api'
import { cn } from '@/lib/utils'
import type { ChatMemoryCategory, ChatMemoryPersonMemory } from '@/types/chat-memory'

import type { ConfirmRequest, FormRequest } from './shared'
import { type FormFieldSpec, IMPORTANCE_FIELD, formatMemoryTime, useMemoryAction } from './utils'

const ALL_PEOPLE = ''
const PAGE_SIZE = 50
const PERSON_MEMORY_MAX_LEN = 60
const CATEGORY_OPTIONS = [
  { value: 'CORE', label: 'CORE 硬背景' },
  { value: 'BANTER', label: 'BANTER 梗素材' },
]

const CATEGORY_BADGE_CLASS: Record<ChatMemoryCategory, string> = {
  CORE: 'border-sky-500/35 bg-sky-500/12 text-sky-700 hover:bg-sky-500/20 dark:text-sky-300',
  BANTER:
    'border-amber-500/35 bg-amber-500/12 text-amber-700 hover:bg-amber-500/20 dark:text-amber-300',
}

function memoryFields(): FormFieldSpec[] {
  return [
    { name: 'category', label: '类别', kind: 'select', options: CATEGORY_OPTIONS, colSpan: 1 },
    IMPORTANCE_FIELD,
    {
      name: 'content',
      label: '内容',
      kind: 'textarea',
      maxLength: PERSON_MEMORY_MAX_LEN,
      rows: 2,
      colSpan: 2,
    },
  ]
}

export function PeopleTab({
  sessionId,
  search,
  onForm,
  onConfirm,
}: {
  sessionId: string
  search: string
  onForm: (request: FormRequest) => void
  onConfirm: (request: ConfirmRequest) => void
}) {
  const queryClient = useQueryClient()
  const run = useMemoryAction()
  const [personId, setPersonId] = useState(ALL_PEOPLE)
  const [page, setPage] = useState(1)
  const [togglingId, setTogglingId] = useState<number | null>(null)
  const [editingId, setEditingId] = useState<number | null>(null)
  const [draftContent, setDraftContent] = useState('')
  const [draftImportance, setDraftImportance] = useState(60)
  const [savingInline, setSavingInline] = useState(false)

  const peopleQuery = useQuery({
    queryKey: ['chat-memory', sessionId, 'people'],
    queryFn: () => getChatMemoryPeople(sessionId),
  })
  const people = peopleQuery.data ?? []
  const keyword = search.trim().toLowerCase()
  const visiblePeople = keyword
    ? people.filter(
        (person) =>
          person.person_name.toLowerCase().includes(keyword) || person.person_id.includes(keyword)
      )
    : people
  const person = people.find((item) => item.person_id === personId)

  const memoriesQuery = useQuery({
    queryKey: ['chat-memory', sessionId, 'person-memories', personId, search, page],
    queryFn: () =>
      getChatMemoryPersonMemories({
        session_id: sessionId,
        person_id: personId,
        search,
        page,
        page_size: PAGE_SIZE,
      }),
  })
  const memories = memoriesQuery.data?.items ?? []
  const refresh = () => queryClient.invalidateQueries({ queryKey: ['chat-memory'] })

  const selectPerson = (id: string) => {
    setPersonId(id)
    setPage(1)
    setEditingId(null)
  }

  const startInlineEdit = (memory: ChatMemoryPersonMemory) => {
    setEditingId(memory.id)
    setDraftContent(memory.content)
    setDraftImportance(memory.importance)
  }

  const cancelInlineEdit = () => {
    setEditingId(null)
  }

  const saveInlineEdit = async (memory: ChatMemoryPersonMemory) => {
    const trimmed = draftContent.trim()
    if (!trimmed) return
    const boundedImportance = Math.min(100, Math.max(0, Math.round(draftImportance || 0)))
    if (trimmed === memory.content && boundedImportance === memory.importance) {
      setEditingId(null)
      return
    }
    setSavingInline(true)
    try {
      const result = await run(
        () =>
          updateChatMemoryPersonMemory(memory.id, {
            content: trimmed,
            importance: boundedImportance,
          }),
        '已保存'
      )
      if (result) {
        setEditingId(null)
        await refresh()
      }
    } finally {
      setSavingInline(false)
    }
  }

  const flipCategory = async (memory: ChatMemoryPersonMemory) => {
    const nextCategory: ChatMemoryCategory = memory.category === 'CORE' ? 'BANTER' : 'CORE'
    setTogglingId(memory.id)
    try {
      const result = await run(
        () => updateChatMemoryPersonMemory(memory.id, { category: nextCategory }),
        `已切换为 ${nextCategory}`
      )
      if (result) await refresh()
    } finally {
      setTogglingId((current) => (current === memory.id ? null : current))
    }
  }

  const addMemory = () => {
    if (!person) return
    onForm({
      title: `为 ${person.person_name} 添加记忆`,
      fields: memoryFields(),
      initial: { category: 'BANTER', content: '', importance: 60 },
      submitLabel: '添加',
      onSubmit: async (values) => {
        const result = await run(
          () =>
            createChatMemoryPersonMemory({
              session_id: sessionId,
              person_id: person.person_id,
              person_name: person.person_name,
              category: values.category as ChatMemoryCategory,
              content: String(values.content).trim(),
              importance: Number(values.importance),
            }),
          '已添加'
        )
        if (result) await refresh()
        return Boolean(result)
      },
    })
  }

  const toggleArchive = async (memory: ChatMemoryPersonMemory) => {
    const archived = memory.status === 'active'
    if (
      await run(
        () => setChatMemoryPersonMemoryArchived(memory.id, archived),
        archived ? '已归档' : '已恢复'
      )
    ) {
      await refresh()
    }
  }

  const removeMemory = (memory: ChatMemoryPersonMemory) =>
    onConfirm({
      title: '删除记忆',
      description: `「${memory.content}」将被永久删除，不再参与召回。`,
      confirmLabel: '删除',
      onConfirm: async () => {
        if (await run(() => deleteChatMemoryPersonMemory(memory.id), '已删除')) await refresh()
      },
    })

  const groups = [
    {
      key: 'CORE',
      label: 'CORE',
      dotClass: 'bg-sky-500',
      items: memories.filter((m) => m.status === 'active' && m.category === 'CORE'),
    },
    {
      key: 'BANTER',
      label: 'BANTER',
      dotClass: 'bg-amber-500',
      items: memories.filter((m) => m.status === 'active' && m.category === 'BANTER'),
    },
    {
      key: 'archived',
      label: '已归档',
      dotClass: 'bg-muted-foreground/50',
      items: memories.filter((m) => m.status === 'archived'),
    },
  ].filter((group) => group.items.length > 0)

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 md:flex-row">
      <DataPanel
        padding="list"
        inset
        className="max-h-56 shrink-0 space-y-1 overflow-y-auto md:max-h-none md:w-60"
        aria-label="群友"
      >
        <SelectionListItem
          type="button"
          density="compact"
          selected={personId === ALL_PEOPLE}
          onClick={() => selectPerson(ALL_PEOPLE)}
        >
          <span className="flex min-w-0 items-center gap-2">
            <span className="min-w-0 flex-1 truncate font-medium">全部群友</span>
            <span className="text-muted-foreground shrink-0 text-xs tabular-nums">
              {people.length}
            </span>
          </span>
        </SelectionListItem>
        {visiblePeople.map((item) => {
          const selected = personId === item.person_id
          return (
            <SelectionListItem
              key={item.person_id}
              type="button"
              density="compact"
              selected={selected}
              onClick={() => selectPerson(item.person_id)}
              title={`${item.person_name} · ${item.person_id}`}
            >
              <span className="flex min-w-0 items-center gap-1.5">
                <span className="min-w-0 flex-1 truncate font-medium">{item.person_name}</span>
                {item.pending > 0 && (
                  <span
                    className="size-1.5 shrink-0 rounded-full bg-amber-500"
                    title={`${item.pending} 条待整理`}
                  />
                )}
                <span className="flex shrink-0 items-center gap-1 text-[11px] tabular-nums">
                  <span
                    title={`CORE ${item.core}`}
                    className={cn(
                      'rounded px-1.5 py-0.5 font-medium',
                      selected
                        ? 'bg-sky-500/25 text-sky-900 dark:text-sky-100'
                        : 'bg-sky-500/12 text-sky-700 dark:text-sky-300'
                    )}
                  >
                    {item.core}
                  </span>
                  <span
                    title={`BANTER ${item.banter}`}
                    className={cn(
                      'rounded px-1.5 py-0.5 font-medium',
                      selected
                        ? 'bg-amber-500/25 text-amber-900 dark:text-amber-100'
                        : 'bg-amber-500/12 text-amber-700 dark:text-amber-300'
                    )}
                  >
                    {item.banter}
                  </span>
                </span>
              </span>
            </SelectionListItem>
          )
        })}
      </DataPanel>

      <DataPanel padding="none" inset className="flex min-h-0 flex-1 flex-col overflow-hidden">
        <div className="flex shrink-0 items-center gap-2 border-b px-3 py-2">
          <div className="min-w-0 flex-1 truncate text-sm font-medium">
            {person ? person.person_name : '全部群友'}
            {person && (
              <span className="text-muted-foreground ml-2 font-mono text-xs font-normal">
                {person.person_id}
              </span>
            )}
          </div>
          {person && (
            <Button size="xs" variant="outline" onClick={addMemory}>
              <Plus className="h-3 w-3" />
              添加
            </Button>
          )}
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto">
          {memoriesQuery.isPending ? (
            <ThinkingIllustration size="sm" className="mx-auto my-10" />
          ) : groups.length === 0 ? (
            <div className="text-muted-foreground py-10 text-center text-sm">暂无记忆</div>
          ) : (
            groups.map((group) => (
              <section key={group.key}>
                <h3 className="bg-muted/40 text-muted-foreground sticky top-0 z-[1] flex items-center gap-2 px-3 py-1 text-xs font-medium backdrop-blur">
                  <span className={cn('size-1.5 rounded-full', group.dotClass)} aria-hidden="true" />
                  <span>{group.label}</span>
                  <span className="tabular-nums opacity-75">{group.items.length}</span>
                </h3>
                <ul className="divide-y">
                  {group.items.map((memory) => {
                    const isEditing = editingId === memory.id
                    const isToggling = togglingId === memory.id
                    const nextCategory = memory.category === 'CORE' ? 'BANTER' : 'CORE'

                    return (
                      <li
                        key={memory.id}
                        className={cn(
                          'group flex items-start gap-3 px-3 py-2.5 text-sm',
                          memory.status === 'archived' && 'text-muted-foreground'
                        )}
                      >
                        <div className="min-w-0 flex-1 space-y-1.5">
                          {isEditing ? (
                            <div className="space-y-2">
                              <div className="flex items-center gap-2">
                                <Input
                                  controlSize="sm"
                                  autoFocus
                                  maxLength={PERSON_MEMORY_MAX_LEN}
                                  value={draftContent}
                                  onChange={(event) => setDraftContent(event.target.value)}
                                  onKeyDown={(event) => {
                                    if (event.key === 'Enter' && !event.nativeEvent.isComposing) {
                                      event.preventDefault()
                                      void saveInlineEdit(memory)
                                    } else if (event.key === 'Escape') {
                                      event.preventDefault()
                                      cancelInlineEdit()
                                    }
                                  }}
                                  aria-label="记忆内容"
                                  className="min-w-0 flex-1"
                                />
                                <span
                                  className={cn(
                                    'shrink-0 text-xs tabular-nums',
                                    draftContent.length >= PERSON_MEMORY_MAX_LEN
                                      ? 'text-destructive font-medium'
                                      : 'text-muted-foreground'
                                  )}
                                >
                                  {draftContent.length}/{PERSON_MEMORY_MAX_LEN}
                                </span>
                              </div>
                              <div className="flex flex-wrap items-center gap-2">
                                <label className="text-muted-foreground flex items-center gap-1.5 text-xs">
                                  <span>重要度</span>
                                  <Input
                                    controlSize="sm"
                                    type="number"
                                    min={0}
                                    max={100}
                                    value={draftImportance}
                                    onChange={(event) =>
                                      setDraftImportance(Number(event.target.value))
                                    }
                                    onKeyDown={(event) => {
                                      if (event.key === 'Enter') {
                                        event.preventDefault()
                                        void saveInlineEdit(memory)
                                      } else if (event.key === 'Escape') {
                                        event.preventDefault()
                                        cancelInlineEdit()
                                      }
                                    }}
                                    className="h-7 w-18 tabular-nums"
                                  />
                                </label>
                                <div className="ml-auto flex items-center gap-1">
                                  <Button
                                    type="button"
                                    size="xs"
                                    variant="ghost"
                                    disabled={savingInline}
                                    onClick={cancelInlineEdit}
                                  >
                                    <X className="h-3.5 w-3.5" />
                                    取消
                                  </Button>
                                  <Button
                                    type="button"
                                    size="xs"
                                    disabled={savingInline || !draftContent.trim()}
                                    onClick={() => void saveInlineEdit(memory)}
                                  >
                                    {savingInline ? (
                                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                                    ) : (
                                      <Check className="h-3.5 w-3.5" />
                                    )}
                                    保存
                                  </Button>
                                </div>
                              </div>
                            </div>
                          ) : (
                            <>
                              <div className="flex items-start gap-2">
                                {memory.status === 'active' ? (
                                  <button
                                    type="button"
                                    disabled={isToggling}
                                    onClick={() => void flipCategory(memory)}
                                    title={`切换为 ${nextCategory}`}
                                    aria-label={`切换类别为 ${nextCategory}`}
                                    className={cn(
                                      'mt-0.5 inline-flex shrink-0 cursor-pointer items-center gap-1 rounded border px-1.5 py-0.5 text-[11px] leading-none font-medium transition-colors disabled:opacity-50',
                                      CATEGORY_BADGE_CLASS[memory.category]
                                    )}
                                  >
                                    {isToggling ? (
                                      <Loader2 className="h-2.5 w-2.5 animate-spin" />
                                    ) : (
                                      <ArrowLeftRight className="h-2.5 w-2.5 opacity-70" />
                                    )}
                                    {memory.category}
                                  </button>
                                ) : (
                                  <Badge variant="outline" className="mt-0.5 shrink-0 text-[11px]">
                                    {memory.category}
                                  </Badge>
                                )}
                                <p
                                  className="min-w-0 flex-1 cursor-text break-words leading-relaxed"
                                  onDoubleClick={() => startInlineEdit(memory)}
                                >
                                  {memory.content}
                                </p>
                              </div>
                              <div className="text-muted-foreground flex flex-wrap items-center gap-x-3 gap-y-1 text-xs tabular-nums">
                                {!person && (
                                  <span className="text-foreground/80 font-medium">
                                    {memory.person_name}
                                  </span>
                                )}
                                <span>重要度 {memory.importance}</span>
                                <span>见过 {memory.seen_count} 次</span>
                                <span title={`首次 ${formatMemoryTime(memory.first_seen_at)}`}>
                                  {formatMemoryTime(memory.last_seen_at)}
                                </span>
                              </div>
                            </>
                          )}
                        </div>
                        {!isEditing && (
                          <div className="flex shrink-0 gap-1 opacity-60 transition-opacity group-hover:opacity-100">
                            <Button
                              variant="ghost"
                              size="icon-xs"
                              title="编辑"
                              aria-label="编辑"
                              onClick={() => startInlineEdit(memory)}
                            >
                              <Edit className="h-4 w-4" />
                            </Button>
                            <Button
                              variant="ghost"
                              size="icon-xs"
                              title={memory.status === 'active' ? '归档' : '恢复'}
                              aria-label={memory.status === 'active' ? '归档' : '恢复'}
                              onClick={() => void toggleArchive(memory)}
                            >
                              {memory.status === 'active' ? (
                                <Archive className="h-4 w-4" />
                              ) : (
                                <ArchiveRestore className="h-4 w-4" />
                              )}
                            </Button>
                            <Button
                              variant="ghost"
                              size="icon-xs"
                              className="hover:text-destructive"
                              title="删除"
                              aria-label="删除"
                              onClick={() => removeMemory(memory)}
                            >
                              <Trash2 className="h-4 w-4" />
                            </Button>
                          </div>
                        )}
                      </li>
                    )
                  })}
                </ul>
              </section>
            ))
          )}
        </div>
        {(memoriesQuery.data?.total ?? 0) > PAGE_SIZE && (
          <DataPagination
            total={memoriesQuery.data?.total ?? 0}
            page={page}
            pageSize={PAGE_SIZE}
            onPageChange={setPage}
            className="shrink-0 border-t"
          />
        )}
      </DataPanel>
    </div>
  )
}
