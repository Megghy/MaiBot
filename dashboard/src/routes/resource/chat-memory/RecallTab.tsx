import { useMutation } from '@tanstack/react-query'
import { Check, Search } from 'lucide-react'
import { useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { DataPanel } from '@/components/ui/surface'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { previewChatMemoryRecall } from '@/lib/chat-memory-api'
import { cn } from '@/lib/utils'
import type { ChatMemoryTargetType } from '@/types/chat-memory'

const TARGET_TEXT: Record<ChatMemoryTargetType, string> = {
  person_memory: '群友',
  group_lore: '群梗',
  compartment: '情景',
}
const MODE_TEXT = { rerank: 'Rerank 精排', vector: '向量阈值', fts: '全文检索' } as const

function score(value: number | null, digits = 3) {
  return value === null ? '-' : value.toFixed(digits)
}

export function RecallTab({ sessionId }: { sessionId: string }) {
  const [query, setQuery] = useState('')
  const preview = useMutation({
    mutationFn: (text: string) => previewChatMemoryRecall({ session_id: sessionId, query: text }),
  })
  const data = preview.data

  return (
    <DataPanel padding="none" inset className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <form
        className="flex shrink-0 items-center gap-2 border-b px-3 py-2"
        onSubmit={(event) => {
          event.preventDefault()
          const text = query.trim()
          if (text) preview.mutate(text)
        }}
      >
        <Input
          controlSize="sm"
          aria-label="召回语句"
          placeholder="输入一句群聊消息"
          maxLength={240}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          className="flex-1"
        />
        <Button type="submit" size="sm" disabled={preview.isPending || !query.trim()}>
          <Search className="h-4 w-4" />
          召回
        </Button>
      </form>
      <div className="min-h-0 flex-1 space-y-3 overflow-auto p-3">
        {preview.isError && <p className="text-destructive text-sm">{preview.error.message}</p>}
        {data && (
          <>
            <div className="flex items-center gap-2 text-xs">
              <Badge variant="outline">{MODE_TEXT[data.mode]}</Badge>
              <span className="text-muted-foreground">
                候选 {data.hits.length} · 注入 {data.hits.filter((hit) => hit.selected).length}
              </span>
            </div>
            <pre className="bg-muted/50 rounded-md p-3 text-xs leading-relaxed whitespace-pre-wrap">
              {data.injection || '无注入'}
            </pre>
            {data.hits.length > 0 && (
              <Table density="compact" className="table-fixed" aria-label="召回候选">
                <colgroup>
                  <col className="w-14" />
                  <col className="w-14" />
                  <col />
                  <col className="w-16" />
                  <col className="w-14" />
                  <col className="w-16" />
                </colgroup>
                <TableHeader>
                  <TableRow>
                    <TableHead className="text-center">注入</TableHead>
                    <TableHead>来源</TableHead>
                    <TableHead>内容</TableHead>
                    <TableHead className="text-right">向量</TableHead>
                    <TableHead className="text-right">全文</TableHead>
                    <TableHead className="text-right">Rerank</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {data.hits.map((hit) => (
                    <TableRow
                      key={`${hit.target_type}-${hit.id}`}
                      className={cn(!hit.selected && 'text-muted-foreground')}
                    >
                      <TableCell className="text-center">
                        {hit.selected && (
                          <Check className="text-primary mx-auto h-4 w-4" aria-label="已注入" />
                        )}
                      </TableCell>
                      <TableCell>
                        {TARGET_TEXT[hit.target_type]}
                        {hit.status === 'archived' && <span className="ml-1 text-xs">旧</span>}
                      </TableCell>
                      <TableCell className="break-words whitespace-normal">
                        {hit.title && !hit.content.startsWith(hit.title) && (
                          <span className="font-medium">{hit.title} · </span>
                        )}
                        {hit.content}
                      </TableCell>
                      <TableCell className="text-right tabular-nums">
                        {score(hit.vector_score)}
                      </TableCell>
                      <TableCell className="text-right tabular-nums">
                        {hit.fts_rank ?? '-'}
                      </TableCell>
                      <TableCell className="text-right tabular-nums">
                        {score(hit.rerank_score)}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </>
        )}
      </div>
    </DataPanel>
  )
}
