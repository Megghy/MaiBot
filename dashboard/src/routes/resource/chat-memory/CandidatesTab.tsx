import { useQuery, useQueryClient } from '@tanstack/react-query'
import { X } from 'lucide-react'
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
import { dropChatMemoryCandidate, getChatMemoryCandidates } from '@/lib/chat-memory-api'
import type {
  ChatMemoryCandidate,
  ChatMemoryCandidateKind,
  ChatMemoryCandidateStatus,
} from '@/types/chat-memory'

import { SegmentedFilter } from './SegmentedFilter'
import { formatMemoryTime, useMemoryAction } from './utils'

const TONE_TEXT = { fact: '事实', self_deprecation: '自嘲', joke: '玩笑' } as const
const LORE_KIND_LABELS = { slang: '黑话', meme: '热梗', gag: '桥段' } as const

export function CandidatesTab({ sessionId }: { sessionId: string }) {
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

  const drop = async (candidate: ChatMemoryCandidate) => {
    if (await run(() => dropChatMemoryCandidate(candidate.kind, candidate.id), '已丢弃')) {
      await queryClient.invalidateQueries({ queryKey: ['chat-memory'] })
    }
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
            {kind === 'person' && <col className="w-20" />}
            <col className="w-16" />
            <col className="w-28" />
            <col className="w-12" />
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
                  <TableCell className="truncate font-medium">
                    {candidate.kind === 'person' ? (
                      candidate.person_name
                    ) : (
                      <div className="flex items-center gap-1.5">
                        {candidate.lore_kind && (
                          <Badge variant={candidate.lore_kind === 'gag' ? 'outline' : 'secondary'}>
                            {LORE_KIND_LABELS[candidate.lore_kind]}
                          </Badge>
                        )}
                        <span className="truncate">{candidate.title}</span>
                      </div>
                    )}
                  </TableCell>
                  <TableCell className="break-words whitespace-normal">
                    {candidate.content}
                  </TableCell>
                  {candidate.kind === 'person' && (
                    <TableCell>
                      <div className="flex flex-wrap gap-1">
                        <Badge variant="outline">{candidate.category.toUpperCase()}</Badge>
                        {candidate.tone_tag !== 'fact' && (
                          <Badge variant="secondary">{TONE_TEXT[candidate.tone_tag]}</Badge>
                        )}
                      </div>
                    </TableCell>
                  )}
                  <TableCell className="text-muted-foreground text-center tabular-nums">
                    #{candidate.source_compartment_id}
                  </TableCell>
                  <TableCell className="text-muted-foreground whitespace-nowrap tabular-nums">
                    {formatMemoryTime(candidate.observed_at)}
                  </TableCell>
                  <TableCell>
                    {candidate.status === 'pending' && (
                      <Button
                        variant="ghost"
                        size="icon-xs"
                        className="hover:text-destructive opacity-60 group-hover:opacity-100"
                        title="丢弃"
                        aria-label="丢弃"
                        onClick={() => void drop(candidate)}
                      >
                        <X className="h-4 w-4" />
                      </Button>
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
