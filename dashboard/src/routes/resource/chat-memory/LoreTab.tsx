import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Archive, ArchiveRestore, Edit, Loader2, Plus, Sparkles, Trash2, X } from 'lucide-react'
import { useEffect, useState } from 'react'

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
  deleteChatMemoryLore,
  deleteChatMemoryLoreVisualAsset,
  enrichChatMemoryLore,
  getChatMemoryLore,
  getChatMemoryMediaUrl,
  setChatMemoryLoreArchived,
  updateChatMemoryLore,
} from '@/lib/chat-memory-api'
import { useToast } from '@/hooks/use-toast'
import { backendApi } from '@/lib/http'
import type {
  ChatMemoryLore,
  ChatMemoryLoreKind,
  ChatMemoryLoreVisualAsset,
  ChatMemoryStatusValue,
} from '@/types/chat-memory'

import type { ConfirmRequest, FormRequest } from './shared'
import { SegmentedFilter } from './SegmentedFilter'
import {
  type FormFieldSpec,
  IMPORTANCE_FIELD,
  formatMemoryTime,
  parseMemoryTags,
  useMemoryAction,
} from './utils'

type LoreKindFilter = 'all' | ChatMemoryLoreKind

const LORE_KIND_LABELS: Record<ChatMemoryLoreKind, string> = {
  slang: '黑话',
  meme: '热梗',
  gag: '桥段',
}

const LORE_FIELDS: FormFieldSpec[] = [
  {
    name: 'kind',
    label: '类型',
    kind: 'select',
    options: [
      { value: 'slang', label: '黑话' },
      { value: 'meme', label: '热梗' },
      { value: 'gag', label: '桥段' },
    ],
  },
  { name: 'title', label: '梗名', kind: 'text', maxLength: 48 },
  {
    name: 'origin',
    label: '出处',
    kind: 'text',
    maxLength: 48,
    optional: true,
    placeholder: '游戏 / 作品 / 平台',
  },
  { name: 'content', label: '释义', kind: 'textarea', maxLength: 180, rows: 3 },
  {
    name: 'aliases',
    label: '别名',
    kind: 'text',
    maxLength: 240,
    optional: true,
    placeholder: '逗号或顿号分隔',
  },
  {
    name: 'keywords',
    label: '检索词',
    kind: 'text',
    maxLength: 240,
    optional: true,
    placeholder: '逗号或顿号分隔',
  },
  {
    name: 'visual_cues',
    label: '视觉线索',
    kind: 'text',
    maxLength: 160,
    optional: true,
    placeholder: '逗号或顿号分隔',
  },
  {
    name: 'usage_example',
    label: '例句',
    kind: 'text',
    maxLength: 120,
    optional: true,
  },
  IMPORTANCE_FIELD,
]

function LoreVisualThumb({
  asset,
  onDetach,
}: {
  asset: ChatMemoryLoreVisualAsset
  onDetach: () => void
}) {
  const [src, setSrc] = useState('')

  useEffect(() => {
    let cancelled = false
    let objectUrl = ''
    void backendApi
      .get<Blob>(getChatMemoryMediaUrl(asset.media_type, asset.image_hash), {
        parse: 'blob',
        cache: 'force-cache',
      })
      .then((blob) => {
        if (cancelled) return
        objectUrl = URL.createObjectURL(blob)
        setSrc(objectUrl)
      })
      .catch(() => {})
    return () => {
      cancelled = true
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [asset.image_hash, asset.media_type])

  return (
    <div className="bg-muted relative h-10 w-10 shrink-0 overflow-hidden rounded border">
      {src ? (
        <img
          src={src}
          alt={asset.caption || asset.image_hash.slice(0, 8)}
          title={asset.caption || asset.image_hash}
          className="h-full w-full object-cover"
        />
      ) : (
        <div className="text-muted-foreground flex h-full w-full items-center justify-center text-[10px]">
          {asset.media_type === 'emoji' ? '表情' : '图'}
        </div>
      )}
      <button
        type="button"
        title="解除关联"
        aria-label="解除关联"
        onClick={onDetach}
        className="bg-background/85 text-foreground hover:bg-destructive hover:text-destructive-foreground absolute top-0 right-0 flex h-4 w-4 items-center justify-center rounded-bl opacity-0 transition-opacity group-hover:opacity-100"
      >
        <X className="h-2.5 w-2.5" />
      </button>
    </div>
  )
}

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
  const { toast } = useToast()
  const run = useMemoryAction()
  const [status, setStatus] = useState<ChatMemoryStatusValue>('active')
  const [kindFilter, setKindFilter] = useState<LoreKindFilter>('all')
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(50)
  const [enrichingId, setEnrichingId] = useState<number | null>(null)
  const query = useQuery({
    queryKey: ['chat-memory', sessionId, 'lore', status, kindFilter, search, page, pageSize],
    queryFn: () =>
      getChatMemoryLore({
        session_id: sessionId,
        status,
        kind: kindFilter === 'all' ? undefined : kindFilter,
        search,
        page,
        page_size: pageSize,
      }),
  })
  const items = query.data?.items ?? []
  const refresh = () => queryClient.invalidateQueries({ queryKey: ['chat-memory'] })

  const save = (lore?: ChatMemoryLore) =>
    onForm({
      title: lore ? '编辑群梗' : '添加群梗',
      fields: LORE_FIELDS,
      initial: lore
        ? {
            kind: lore.kind,
            title: lore.title,
            origin: lore.origin ?? '',
            content: lore.content,
            aliases: lore.aliases.join('、'),
            keywords: (lore.keywords ?? []).join('、'),
            visual_cues: lore.visual_cues.join('、'),
            usage_example: lore.usage_example ?? '',
            importance: lore.importance,
          }
        : {
            kind: 'slang',
            title: '',
            origin: '',
            content: '',
            aliases: '',
            keywords: '',
            visual_cues: '',
            usage_example: '',
            importance: 60,
          },
      submitLabel: lore ? '保存' : '添加',
      onSubmit: async (values) => {
        const body = {
          kind: String(values.kind) as ChatMemoryLoreKind,
          title: String(values.title).trim(),
          origin: String(values.origin ?? '').trim(),
          content: String(values.content).trim(),
          aliases: parseMemoryTags(values.aliases),
          keywords: parseMemoryTags(values.keywords),
          visual_cues: parseMemoryTags(values.visual_cues),
          usage_example: String(values.usage_example ?? '').trim(),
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

  const detachAsset = async (loreId: number, assetId: number) => {
    if (await run(() => deleteChatMemoryLoreVisualAsset(loreId, assetId), '已解除关联')) {
      await refresh()
    }
  }

  const enrichLore = async (lore: ChatMemoryLore) => {
    setEnrichingId(lore.id)
    try {
      const result = await run(() => enrichChatMemoryLore(lore.id))
      if (result) {
        toast({
          title: result.enriched
            ? '已联网补全'
            : result.status === 'no_match'
              ? '未匹配到明确出处'
              : '未执行补全',
        })
        await refresh()
      }
    } finally {
      setEnrichingId((current) => (current === lore.id ? null : current))
    }
  }

  return (
    <DataPanel padding="none" inset className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <div className="flex shrink-0 flex-wrap items-center gap-2 border-b px-3 py-2">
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
        <SegmentedFilter
          value={kindFilter}
          onChange={(value) => {
            setKindFilter(value)
            setPage(1)
          }}
          options={[
            { value: 'all', label: '全部' },
            { value: 'slang', label: '黑话' },
            { value: 'meme', label: '热梗' },
            { value: 'gag', label: '桥段' },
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
            <col className="w-[24%]" />
            <col />
            <col className="w-16" />
            <col className="w-14" />
            <col className="w-28" />
            <col className="w-28" />
          </colgroup>
          <TableHeader>
            <TableRow>
              <TableHead>梗名</TableHead>
              <TableHead>释义</TableHead>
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
                  <TableCell className="align-top">
                    <div className="flex items-center gap-1.5">
                      <Badge variant={lore.kind === 'gag' ? 'outline' : 'secondary'} className="shrink-0">
                        {LORE_KIND_LABELS[lore.kind]}
                      </Badge>
                      <span className="truncate font-medium" title={lore.title}>
                        {lore.title}
                      </span>
                    </div>
                    {lore.origin && (
                      <div className="text-muted-foreground mt-1 truncate text-xs" title={lore.origin}>
                        {lore.origin}
                      </div>
                    )}
                    {lore.aliases.length > 0 && (
                      <div className="text-muted-foreground mt-0.5 truncate text-xs" title={lore.aliases.join(' / ')}>
                        {lore.aliases.join(' / ')}
                      </div>
                    )}
                  </TableCell>
                  <TableCell className="break-words whitespace-normal align-top">
                    <div className="flex items-start gap-2">
                      {(lore.visual_assets?.length ?? 0) > 0 && (
                        <div className="flex shrink-0 gap-1">
                          {lore.visual_assets.map((asset) => (
                            <LoreVisualThumb
                              key={asset.id}
                              asset={asset}
                              onDetach={() => void detachAsset(lore.id, asset.id)}
                            />
                          ))}
                        </div>
                      )}
                      <div className="min-w-0 flex-1">
                        <div>{lore.content}</div>
                        {((lore.keywords?.length ?? 0) > 0 || lore.visual_cues.length > 0) && (
                          <div className="mt-1 flex flex-wrap gap-1">
                            {(lore.keywords ?? []).map((kw) => (
                              <span
                                key={`kw:${kw}`}
                                className="bg-primary/10 text-primary rounded px-1.5 py-0.5 text-[11px]"
                              >
                                {kw}
                              </span>
                            ))}
                            {lore.visual_cues.map((cue) => (
                              <span
                                key={`vc:${cue}`}
                                className="bg-muted text-muted-foreground rounded px-1.5 py-0.5 text-[11px]"
                              >
                                {cue}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  </TableCell>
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
                        title="联网补全"
                        aria-label="联网补全"
                        disabled={enrichingId === lore.id}
                        onClick={() => void enrichLore(lore)}
                      >
                        {enrichingId === lore.id ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Sparkles className="h-3.5 w-3.5" />
                        )}
                      </Button>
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
