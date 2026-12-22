import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Archive, ArchiveRestore, Edit, Plus, Trash2 } from 'lucide-react'
import { useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { DataPagination } from '@/components/ui/data-pagination'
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
const CATEGORY_OPTIONS = [
  { value: 'CORE', label: 'CORE 硬背景' },
  { value: 'BANTER', label: 'BANTER 梗素材' },
]

function memoryFields(): FormFieldSpec[] {
  return [
    { name: 'category', label: '类别', kind: 'select', options: CATEGORY_OPTIONS },
    { name: 'content', label: '内容', kind: 'textarea', maxLength: 60, rows: 2 },
    IMPORTANCE_FIELD,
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
  }

  const editMemory = (memory: ChatMemoryPersonMemory) =>
    onForm({
      title: `编辑 ${memory.person_name} 的记忆`,
      fields: memoryFields(),
      initial: {
        category: memory.category,
        content: memory.content,
        importance: memory.importance,
      },
      submitLabel: '保存',
      onSubmit: async (values) => {
        const result = await run(
          () =>
            updateChatMemoryPersonMemory(memory.id, {
              category: values.category as ChatMemoryCategory,
              content: String(values.content).trim(),
              importance: Number(values.importance),
            }),
          '已保存'
        )
        if (result) await refresh()
        return Boolean(result)
      },
    })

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
      items: memories.filter((m) => m.status === 'active' && m.category === 'CORE'),
    },
    {
      key: 'BANTER',
      label: 'BANTER',
      items: memories.filter((m) => m.status === 'active' && m.category === 'BANTER'),
    },
    { key: 'archived', label: '已归档', items: memories.filter((m) => m.status === 'archived') },
  ].filter((group) => group.items.length > 0)

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 md:flex-row">
      <DataPanel
        padding="list"
        inset
        className="max-h-56 shrink-0 space-y-1 overflow-y-auto md:max-h-none md:w-56"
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
            <span className="shrink-0 text-xs tabular-nums opacity-75">{people.length}</span>
          </span>
        </SelectionListItem>
        {visiblePeople.map((item) => (
          <SelectionListItem
            key={item.person_id}
            type="button"
            density="compact"
            selected={personId === item.person_id}
            onClick={() => selectPerson(item.person_id)}
            title={`${item.person_name} · ${item.person_id}`}
          >
            <span className="flex min-w-0 items-center gap-2">
              <span className="min-w-0 flex-1 truncate font-medium">{item.person_name}</span>
              {item.pending > 0 && (
                <span
                  className="size-1.5 shrink-0 rounded-full bg-amber-500"
                  title={`${item.pending} 条待整理`}
                />
              )}
              <span className="shrink-0 text-xs tabular-nums opacity-75">
                {item.core}/{item.banter}
              </span>
            </span>
          </SelectionListItem>
        ))}
      </DataPanel>

      <DataPanel padding="none" inset className="flex min-h-0 flex-1 flex-col overflow-hidden">
        <div className="flex shrink-0 items-center gap-2 border-b px-3 py-2">
          <div className="min-w-0 flex-1 truncate text-sm font-medium">
            {person ? person.person_name : '全部群友'}
            {person && (
              <span className="text-muted-foreground ml-2 text-xs font-normal">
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
                <h3 className="bg-muted/40 text-muted-foreground sticky top-0 z-[1] px-3 py-1 text-xs font-medium backdrop-blur">
                  {group.label} · {group.items.length}
                </h3>
                <ul className="divide-y">
                  {group.items.map((memory) => (
                    <li
                      key={memory.id}
                      className={cn(
                        'group flex items-start gap-3 px-3 py-2 text-sm',
                        memory.status === 'archived' && 'text-muted-foreground'
                      )}
                    >
                      <div className="min-w-0 flex-1 space-y-1">
                        <p className="break-words">{memory.content}</p>
                        <div className="text-muted-foreground flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
                          {!person && (
                            <span className="text-foreground/80">{memory.person_name}</span>
                          )}
                          <span title="重要度">重要度 {memory.importance}</span>
                          <span>见过 {memory.seen_count} 次</span>
                          <span title={`首次 ${formatMemoryTime(memory.first_seen_at)}`}>
                            {formatMemoryTime(memory.last_seen_at)}
                          </span>
                          {memory.status === 'archived' && (
                            <Badge variant="outline">{memory.category}</Badge>
                          )}
                        </div>
                      </div>
                      <div className="flex shrink-0 gap-1 opacity-60 transition-opacity group-hover:opacity-100">
                        <Button
                          variant="ghost"
                          size="icon-xs"
                          title="编辑"
                          aria-label="编辑"
                          onClick={() => editMemory(memory)}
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
                    </li>
                  ))}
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
