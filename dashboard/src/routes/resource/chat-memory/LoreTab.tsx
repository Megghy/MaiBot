import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Archive, ArchiveRestore, Edit, Plus, Trash2 } from 'lucide-react'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { DataPagination } from '@/components/ui/data-pagination'
import { DataPanel } from '@/components/ui/surface'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { ThinkingIllustration } from '@/components/ui/thinking-illustration'
import {
  createChatMemoryLore,
  deleteChatMemoryLore,
  getChatMemoryLore,
  setChatMemoryLoreArchived,
  updateChatMemoryLore,
} from '@/lib/chat-memory-api'
import type { ChatMemoryLore, ChatMemoryStatusValue } from '@/types/chat-memory'

import type { ConfirmRequest, FormRequest } from './shared'
import { SegmentedFilter } from './SegmentedFilter'
import { type FormFieldSpec, IMPORTANCE_FIELD, formatMemoryTime, useMemoryAction } from './utils'

const LORE_FIELDS: FormFieldSpec[] = [
  { name: 'title', label: '梗名', kind: 'text', maxLength: 48 },
  { name: 'content', label: '内容', kind: 'textarea', maxLength: 48, rows: 2 },
  IMPORTANCE_FIELD,
]

export function LoreTab({
  sessionId,
  search,
  maxActive,
  onForm,
  onConfirm,
}: {
  sessionId: string
  search: string
  maxActive: number
  onForm: (request: FormRequest) => void
  onConfirm: (request: ConfirmRequest) => void
}) {
  const queryClient = useQueryClient()
  const run = useMemoryAction()
  const [status, setStatus] = useState<ChatMemoryStatusValue>('active')
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(50)
  const query = useQuery({
    queryKey: ['chat-memory', sessionId, 'lore', status, search, page, pageSize],
    queryFn: () =>
      getChatMemoryLore({ session_id: sessionId, status, search, page, page_size: pageSize }),
  })
  const items = query.data?.items ?? []
  const refresh = () => queryClient.invalidateQueries({ queryKey: ['chat-memory'] })

  const save = (lore?: ChatMemoryLore) =>
    onForm({
      title: lore ? '编辑群梗' : '添加群梗',
      fields: LORE_FIELDS,
      initial: lore
        ? { title: lore.title, content: lore.content, importance: lore.importance }
        : { title: '', content: '', importance: 60 },
      submitLabel: lore ? '保存' : '添加',
      onSubmit: async (values) => {
        const body = {
          title: String(values.title).trim(),
          content: String(values.content).trim(),
          importance: Number(values.importance),
        }
        const result = await run(
          () =>
            lore
              ? updateChatMemoryLore(lore.id, body)
              : createChatMemoryLore({ session_id: sessionId, ...body }),
          lore ? '已保存' : '已添加'
        )
        if (result) await refresh()
        return Boolean(result)
      },
    })

  const toggleArchive = async (lore: ChatMemoryLore) => {
    const archived = lore.status === 'active'
    if (
      await run(() => setChatMemoryLoreArchived(lore.id, archived), archived ? '已归档' : '已恢复')
    )
      await refresh()
  }

  const remove = (lore: ChatMemoryLore) =>
    onConfirm({
      title: '删除群梗',
      description: `「${lore.title}」将被永久删除。`,
      confirmLabel: '删除',
      onConfirm: async () => {
        if (await run(() => deleteChatMemoryLore(lore.id), '已删除')) await refresh()
      },
    })

  return (
    <DataPanel padding="none" inset className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <div className="flex shrink-0 items-center gap-2 border-b px-3 py-2">
        <SegmentedFilter
          value={status}
          onChange={(value) => {
            setStatus(value)
            setPage(1)
          }}
          options={[
            { value: 'active', label: '活跃' },
            { value: 'archived', label: '已归档' },
          ]}
        />
        {status === 'active' && query.data && (
          <span className="text-muted-foreground text-xs tabular-nums">
            {query.data.total}/{maxActive}
          </span>
        )}
        <Button size="xs" variant="outline" className="ml-auto" onClick={() => save()}>
          <Plus className="h-3 w-3" />
          添加
        </Button>
      </div>
      <div className="min-h-0 flex-1 overflow-auto">
        <Table density="compact" className="table-fixed" aria-label="群梗">
          <colgroup>
            <col className="w-[22%]" />
            <col />
            <col className="w-16" />
            <col className="w-14" />
            <col className="w-28" />
            <col className="w-24" />
          </colgroup>
          <TableHeader>
            <TableRow>
              <TableHead>梗名</TableHead>
              <TableHead>内容</TableHead>
              <TableHead className="text-center">重要度</TableHead>
              <TableHead className="text-center">次数</TableHead>
              <TableHead>最近</TableHead>
              <TableHead>
                <span className="sr-only">操作</span>
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {query.isPending ? (
              <TableRow>
                <TableCell colSpan={6}>
                  <ThinkingIllustration size="sm" className="mx-auto my-6" />
                </TableCell>
              </TableRow>
            ) : items.length === 0 ? (
              <TableRow>
                <TableCell colSpan={6} className="text-muted-foreground py-8 text-center">
                  暂无群梗
                </TableCell>
              </TableRow>
            ) : (
              items.map((lore) => (
                <TableRow key={lore.id} className="group">
                  <TableCell className="truncate font-medium" title={lore.title}>
                    {lore.title}
                  </TableCell>
                  <TableCell className="break-words whitespace-normal">{lore.content}</TableCell>
                  <TableCell className="text-center tabular-nums">{lore.importance}</TableCell>
                  <TableCell className="text-center tabular-nums">{lore.seen_count}</TableCell>
                  <TableCell className="text-muted-foreground whitespace-nowrap tabular-nums">
                    {formatMemoryTime(lore.last_seen_at)}
                  </TableCell>
                  <TableCell>
                    <div className="flex justify-end gap-1 opacity-60 group-hover:opacity-100">
                      <Button
                        variant="ghost"
                        size="icon-xs"
                        title="编辑"
                        aria-label="编辑"
                        onClick={() => save(lore)}
                      >
                        <Edit className="h-4 w-4" />
                      </Button>
                      <Button
                        variant="ghost"
                        size="icon-xs"
                        title={lore.status === 'active' ? '归档' : '恢复'}
                        aria-label={lore.status === 'active' ? '归档' : '恢复'}
                        onClick={() => void toggleArchive(lore)}
                      >
                        {lore.status === 'active' ? (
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
                        onClick={() => remove(lore)}
                      >
                        <Trash2 className="h-4 w-4" />
                      </Button>
                    </div>
                  </TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </div>
      {(query.data?.total ?? 0) > pageSize && (
        <DataPagination
          total={query.data?.total ?? 0}
          page={page}
          pageSize={pageSize}
          onPageChange={setPage}
          onPageSizeChange={(size) => {
            setPageSize(size)
            setPage(1)
          }}
          className="shrink-0 border-t"
        />
      )}
    </DataPanel>
  )
}
