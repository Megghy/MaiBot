import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Plus, X } from 'lucide-react'
import { useState } from 'react'

import { Badge } from '@/components/ui/badge'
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
  dropChatMemoryCandidate,
  getChatMemoryCandidates,
} from '@/lib/chat-memory-api'
import { cn } from '@/lib/utils'
import type {
  ChatMemoryCandidate,
  ChatMemoryCandidateKind,
  ChatMemoryCandidateStatus,
  ChatMemoryLoreCandidate,
  ChatMemoryLoreKind,
} from '@/types/chat-memory'

import type { FormRequest } from './shared'
import { SegmentedFilter } from './SegmentedFilter'
import {
  LORE_FIELDS,
  LORE_KIND_BADGE_CLASS,
  LORE_KIND_LABELS,
  formatMemoryTime,
  parseMemoryTags,
  useMemoryAction,
} from './utils'

const TONE_TEXT = { fact: '事实', self_deprecation: '自嘲', joke: '玩笑' } as const

export function CandidatesTab({
  sessionId,
  onForm,
}: {
  sessionId: string
  onForm?: (request: FormRequest) => void
}) {
  const queryClient = useQueryClient()
  const run = useMemoryAction()
  const [kind, setKind] = useState<ChatMemoryCandidateKind>('person')
  const [status, setStatus] = useState<ChatMemoryCandidateStatus>('pending')
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(50)
  const query = useQuery({
    queryKey: ['chat-memory', sessionId, 'candidates', kind, status, page, pageSize],
    queryFn: () =>
      getChatMemoryCandidates({ session_id: sessionId, kind, status, page, page_size: pageSize }),
  })
  const items = query.data?.items ?? []
  const refresh = () => queryClient.invalidateQueries({ queryKey: ['chat-memory'] })

  const drop = async (candidate: ChatMemoryCandidate) => {
    if (await run(() => dropChatMemoryCandidate(candidate.kind, candidate.id), '已丢弃')) {
      await refresh()
    }
  }

  const adoptLoreCandidate = (candidate: ChatMemoryLoreCandidate) => {
    if (!onForm) return
    onForm({
      title: '编辑并收录为群梗',
      fields: LORE_FIELDS,
      initial: {
        kind: candidate.lore_kind ?? 'slang',
        title: candidate.title,
        origin: '',
        content: candidate.content,
        aliases: candidate.aliases ?? [],
        keywords: [],
        visual_cues: candidate.visual_cues ?? [],
        usage_example: candidate.usage_example ?? '',
        importance: candidate.importance,
      },
      submitLabel: '收录',
      onSubmit: async (values) => {
        const result = await run(
          () =>
            createChatMemoryLore({
              session_id: sessionId,
              kind: String(values.kind) as ChatMemoryLoreKind,
              title: String(values.title).trim(),
              origin: String(values.origin ?? '').trim(),
              content: String(values.content).trim(),
              aliases: parseMemoryTags(values.aliases, 12),
              keywords: parseMemoryTags(values.keywords, 12),
              visual_cues: parseMemoryTags(values.visual_cues, 12),
              usage_example: String(values.usage_example ?? '').trim(),
              importance: Number(values.importance),
            }),
          '已收录为群梗'
        )
        if (result) await refresh()
        return Boolean(result)
      },
    })
  }

  const columns = kind === 'person' ? 6 : 5

  return (
    <DataPanel padding="none" inset className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <div className="flex shrink-0 flex-wrap items-center gap-2 border-b px-3 py-2">
        <SegmentedFilter
          value={kind}
          onChange={(value) => {
            setKind(value)
            setPage(1)
          }}
          options={[
            { value: 'person', label: '群友' },
            { value: 'lore', label: '群梗' },
          ]}
        />
        <SegmentedFilter
          value={status}
          onChange={(value) => {
            setStatus(value)
            setPage(1)
          }}
          options={[
            { value: 'pending', label: '待整理' },
            { value: 'promoted', label: '已采纳' },
            { value: 'dropped', label: '已丢弃' },
          ]}
        />
      </div>
      <div className="min-h-0 flex-1 overflow-auto">
        <Table density="compact" className="table-fixed" aria-label="候选">
          <colgroup>
            {kind === 'person' ? <col className="w-[18%]" /> : <col className="w-[22%]" />}
            <col />
            {kind === 'person' && <col className="w-24" />}
            <col className="w-16" />
            <col className="w-28" />
            <col className="w-20" />
          </colgroup>
          <TableHeader>
            <TableRow>
              <TableHead>{kind === 'person' ? '群友' : '梗名'}</TableHead>
              <TableHead>内容</TableHead>
              {kind === 'person' && <TableHead>类型</TableHead>}
              <TableHead className="text-center">情景</TableHead>
              <TableHead>时间</TableHead>
              <TableHead>
                <span className="sr-only">操作</span>
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {query.isPending ? (
              <TableRow>
                <TableCell colSpan={columns}>
                  <ThinkingIllustration size="sm" className="mx-auto my-6" />
                </TableCell>
              </TableRow>
            ) : items.length === 0 ? (
              <TableRow>
                <TableCell colSpan={columns} className="text-muted-foreground py-8 text-center">
                  暂无候选
                </TableCell>
              </TableRow>
            ) : (
              items.map((candidate) => (
                <TableRow key={`${candidate.kind}-${candidate.id}`} className="group">
                  <TableCell className="truncate align-top font-medium">
                    {candidate.kind === 'person' ? (
                      candidate.person_name
                    ) : (
                      <div className="space-y-1">
                        <div className="flex items-center gap-1.5">
                          {candidate.lore_kind && (
                            <Badge
                              variant="outline"
                              className={cn(
                                'shrink-0 px-1.5 py-0 text-[11px] font-medium',
                                LORE_KIND_BADGE_CLASS[candidate.lore_kind]
                              )}
                            >
                              {LORE_KIND_LABELS[candidate.lore_kind]}
                            </Badge>
                          )}
                          <span className="truncate">{candidate.title}</span>
                        </div>
                        {(candidate.aliases?.length ?? 0) > 0 && (
                          <div className="flex flex-wrap gap-1">
                            {candidate.aliases?.map((alias) => (
                              <span
                                key={alias}
                                className="bg-muted/80 text-muted-foreground rounded px-1.5 py-0.5 text-[11px] leading-none font-normal"
                              >
                                {alias}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </TableCell>
                  <TableCell className="break-words whitespace-normal align-top">
                    <div>{candidate.content}</div>
                    {candidate.kind === 'lore' && (candidate.visual_cues?.length ?? 0) > 0 && (
                      <div className="mt-1 flex flex-wrap gap-1">
                        {candidate.visual_cues?.map((cue) => (
                          <span
                            key={cue}
                            className="border-border/80 bg-muted/50 text-muted-foreground rounded border px-1.5 py-0.5 text-[11px] leading-none"
                          >
                            {cue}
                          </span>
                        ))}
                      </div>
                    )}
                  </TableCell>
                  {candidate.kind === 'person' && (
                    <TableCell className="align-top">
                      <div className="flex flex-wrap gap-1">
                        <Badge
                          variant="outline"
                          className={cn(
                            'px-1.5 py-0 text-[11px]',
                            candidate.category === 'core'
                              ? 'border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300'
                              : 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300'
                          )}
                        >
                          {candidate.category.toUpperCase()}
                        </Badge>
                        {candidate.tone_tag !== 'fact' && (
                          <Badge variant="secondary" className="px-1.5 py-0 text-[11px]">
                            {TONE_TEXT[candidate.tone_tag]}
                          </Badge>
                        )}
                      </div>
                    </TableCell>
                  )}
                  <TableCell className="text-muted-foreground text-center align-top tabular-nums">
                    #{candidate.source_compartment_id}
                  </TableCell>
                  <TableCell className="text-muted-foreground align-top whitespace-nowrap tabular-nums">
                    {formatMemoryTime(candidate.observed_at)}
                  </TableCell>
                  <TableCell className="align-top">
                    {candidate.status === 'pending' && (
                      <div className="flex justify-end gap-1 opacity-60 group-hover:opacity-100">
                        {candidate.kind === 'lore' && onForm && (
                          <Button
                            variant="ghost"
                            size="icon-xs"
                            title="编辑并收录为群梗"
                            aria-label="编辑并收录为群梗"
                            onClick={() => adoptLoreCandidate(candidate)}
                          >
                            <Plus className="h-4 w-4" />
                          </Button>
                        )}
                        <Button
                          variant="ghost"
                          size="icon-xs"
                          className="hover:text-destructive"
                          title="丢弃"
                          aria-label="丢弃"
                          onClick={() => void drop(candidate)}
                        >
                          <X className="h-4 w-4" />
                        </Button>
                      </div>
                    )}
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
