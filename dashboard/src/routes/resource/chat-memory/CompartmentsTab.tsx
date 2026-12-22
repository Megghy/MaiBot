import { useQuery, useQueryClient } from '@tanstack/react-query'
import { ChevronDown, Edit, Trash2 } from 'lucide-react'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { DataPagination } from '@/components/ui/data-pagination'
import { DataPanel } from '@/components/ui/surface'
import { ThinkingIllustration } from '@/components/ui/thinking-illustration'
import {
  deleteChatMemoryCompartment,
  getChatMemoryCompartments,
  updateChatMemoryCompartment,
} from '@/lib/chat-memory-api'
import { cn } from '@/lib/utils'
import type { ChatMemoryCompartment } from '@/types/chat-memory'

import type { ConfirmRequest, FormRequest } from './shared'
import { IMPORTANCE_FIELD, formatMemoryTime, useMemoryAction } from './utils'

const PAGE_SIZE = 20

function CompartmentItem({
  item,
  onEdit,
  onDelete,
}: {
  item: ChatMemoryCompartment
  onEdit: () => void
  onDelete: () => void
}) {
  const [expanded, setExpanded] = useState(false)
  const participants = Object.values(item.participants)

  return (
    <li className="group relative py-3 pr-3 pl-7">
      <span className="bg-border absolute top-0 bottom-0 left-3 w-px" aria-hidden="true" />
      <span
        className={cn(
          'border-background absolute top-4.5 left-[7px] size-2.5 rounded-full border-2',
          item.importance >= 70 ? 'bg-primary' : 'bg-muted-foreground/40'
        )}
        aria-hidden="true"
      />
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1 space-y-1">
          <div className="text-muted-foreground flex flex-wrap items-center gap-x-3 gap-y-1 text-xs tabular-nums">
            <span>
              {formatMemoryTime(item.start_ts)} – {formatMemoryTime(item.end_ts)}
            </span>
            <span>#{item.seq}</span>
            <span>{item.msg_count} 条消息</span>
            <span>重要度 {item.importance}</span>
            {item.candidate_counts.person + item.candidate_counts.lore > 0 && (
              <span>
                候选 {item.candidate_counts.person}/{item.candidate_counts.lore}
              </span>
            )}
          </div>
          <h3 className="text-sm font-medium">{item.title}</h3>
          <p className="text-sm">{item.p1}</p>
          {expanded && (
            <dl className="text-muted-foreground space-y-1.5 pt-1 text-sm">
              <div>
                <dt className="text-foreground/70 text-xs">简版</dt>
                <dd>{item.p2}</dd>
              </div>
              <div>
                <dt className="text-foreground/70 text-xs">梗概</dt>
                <dd>{item.p4}</dd>
              </div>
            </dl>
          )}
          <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
            {participants.slice(0, expanded ? undefined : 8).map((name, index) => (
              <span key={`${name}-${index}`} className="bg-muted rounded px-1.5 py-0.5 text-xs">
                {name}
              </span>
            ))}
            {!expanded && participants.length > 8 && (
              <span className="text-muted-foreground text-xs">+{participants.length - 8}</span>
            )}
          </div>
        </div>
        <div className="flex shrink-0 gap-1">
          <Button
            variant="ghost"
            size="icon-xs"
            title={expanded ? '收起' : '展开'}
            aria-label={expanded ? '收起' : '展开'}
            aria-expanded={expanded}
            onClick={() => setExpanded(!expanded)}
          >
            <ChevronDown className={cn('h-4 w-4 transition-transform', expanded && 'rotate-180')} />
          </Button>
          <Button
            variant="ghost"
            size="icon-xs"
            className="opacity-60 group-hover:opacity-100"
            title="编辑"
            aria-label="编辑"
            onClick={onEdit}
          >
            <Edit className="h-4 w-4" />
          </Button>
          <Button
            variant="ghost"
            size="icon-xs"
            className="hover:text-destructive opacity-60 group-hover:opacity-100"
            title="删除"
            aria-label="删除"
            onClick={onDelete}
          >
            <Trash2 className="h-4 w-4" />
          </Button>
        </div>
      </div>
    </li>
  )
}

export function CompartmentsTab({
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
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(PAGE_SIZE)
  const query = useQuery({
    queryKey: ['chat-memory', sessionId, 'compartments', search, page, pageSize],
    queryFn: () =>
      getChatMemoryCompartments({ session_id: sessionId, search, page, page_size: pageSize }),
  })
  const items = query.data?.items ?? []
  const refresh = () => queryClient.invalidateQueries({ queryKey: ['chat-memory'] })

  const edit = (item: ChatMemoryCompartment) =>
    onForm({
      title: '编辑情景',
      fields: [
        { name: 'title', label: '标题', kind: 'text', maxLength: 32 },
        { name: 'p1', label: '详版摘要', kind: 'textarea', maxLength: 400, rows: 4 },
        { name: 'p2', label: '简版摘要', kind: 'textarea', maxLength: 200, rows: 2 },
        { name: 'p4', label: '一句话梗概', kind: 'text', maxLength: 40 },
        IMPORTANCE_FIELD,
      ],
      initial: {
        title: item.title,
        p1: item.p1,
        p2: item.p2,
        p4: item.p4,
        importance: item.importance,
      },
      submitLabel: '保存',
      onSubmit: async (values) => {
        const result = await run(
          () =>
            updateChatMemoryCompartment(item.id, {
              title: String(values.title).trim(),
              p1: String(values.p1).trim(),
              p2: String(values.p2).trim(),
              p4: String(values.p4).trim(),
              importance: Number(values.importance),
            }),
          '已保存'
        )
        if (result) await refresh()
        return Boolean(result)
      },
    })

  const remove = (item: ChatMemoryCompartment) =>
    onConfirm({
      title: '删除情景',
      description: `「${item.title}」将从近期脉络和召回中移除，已提取的候选保留。`,
      confirmLabel: '删除',
      onConfirm: async () => {
        if (await run(() => deleteChatMemoryCompartment(item.id), '已删除')) await refresh()
      },
    })

  return (
    <DataPanel padding="none" inset className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <div className="min-h-0 flex-1 overflow-y-auto">
        {query.isPending ? (
          <ThinkingIllustration size="sm" className="mx-auto my-10" />
        ) : items.length === 0 ? (
          <div className="text-muted-foreground py-10 text-center text-sm">暂无情景</div>
        ) : (
          <ul>
            {items.map((item) => (
              <CompartmentItem
                key={item.id}
                item={item}
                onEdit={() => edit(item)}
                onDelete={() => remove(item)}
              />
            ))}
          </ul>
        )}
      </div>
      <DataPagination
        total={query.data?.total ?? 0}
        page={page}
        pageSize={pageSize}
        onPageChange={setPage}
        onPageSizeChange={(size) => {
          setPageSize(size)
          setPage(1)
        }}
        disabled={query.isFetching}
        className="shrink-0 border-t"
      />
    </DataPanel>
  )
}
