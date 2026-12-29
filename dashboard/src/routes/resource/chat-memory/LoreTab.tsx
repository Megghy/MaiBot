import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Archive,
  ArchiveRestore,
  Edit,
  Loader2,
  Plus,
  Sparkles,
  Trash2,
  Unlink,
  X,
  ZoomIn,
} from 'lucide-react'
import { useEffect, useState, type MouseEvent } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { DataPagination } from '@/components/ui/data-pagination'
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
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
import { useToast } from '@/hooks/use-toast'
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
import { backendApi } from '@/lib/http'
import { cn } from '@/lib/utils'
import type {
  ChatMemoryLore,
  ChatMemoryLoreKind,
  ChatMemoryLoreVisualAsset,
  ChatMemoryStatusValue,
} from '@/types/chat-memory'

import type { ConfirmRequest, FormRequest } from './shared'
import { SegmentedFilter } from './SegmentedFilter'
import {
  LORE_FIELDS,
  LORE_KIND_BADGE_CLASS,
  LORE_KIND_LABELS,
  formatMemoryTime,
  parseMemoryTags,
  useMemoryAction,
} from './utils'

type LoreKindFilter = 'all' | ChatMemoryLoreKind

interface LightboxTarget {
  loreId: number
  loreTitle: string
  asset: ChatMemoryLoreVisualAsset
  src: string
}

function useMediaBlobUrl(mediaType: 'image' | 'emoji', imageHash: string) {
  const [src, setSrc] = useState('')

  useEffect(() => {
    let cancelled = false
    let objectUrl = ''
    void backendApi
      .get<Blob>(getChatMemoryMediaUrl(mediaType, imageHash), {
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
  }, [imageHash, mediaType])

  return src
}

function LoreVisualThumb({
  asset,
  onPreview,
  onDetach,
}: {
  asset: ChatMemoryLoreVisualAsset
  onPreview: (src: string) => void
  onDetach: () => void
}) {
  const src = useMediaBlobUrl(asset.media_type, asset.image_hash)

  return (
    <div className="bg-muted group/thumb relative h-11 w-11 shrink-0 overflow-hidden rounded border">
      <button
        type="button"
        onClick={(event) => {
          event.stopPropagation()
          onPreview(src)
        }}
        title={asset.caption || '查看大图'}
        aria-label={`预览代表图：${asset.caption || asset.image_hash.slice(0, 8)}`}
        className="focus-visible:ring-ring relative flex h-full w-full cursor-zoom-in items-center justify-center focus-visible:ring-2 focus-visible:outline-none"
      >
        {src ? (
          <img
            src={src}
            alt={asset.caption || asset.image_hash.slice(0, 8)}
            className="h-full w-full object-cover"
          />
        ) : (
          <span className="text-muted-foreground text-[10px]">
            {asset.media_type === 'emoji' ? '表情' : '图'}
          </span>
        )}
        <span className="bg-background/65 text-foreground pointer-events-none absolute inset-0 flex items-center justify-center opacity-0 transition-opacity group-hover/thumb:opacity-100">
          <ZoomIn className="h-3.5 w-3.5" />
        </span>
      </button>
      <button
        type="button"
        title="解除关联"
        aria-label="解除关联"
        onClick={(event) => {
          event.stopPropagation()
          onDetach()
        }}
        className="bg-background/90 text-foreground hover:bg-destructive hover:text-destructive-foreground absolute top-0 right-0 z-10 flex h-4 w-4 items-center justify-center rounded-bl opacity-0 transition-opacity group-hover/thumb:opacity-100"
      >
        <X className="h-2.5 w-2.5" />
      </button>
    </div>
  )
}

function LoreVisualLightbox({
  target,
  onClose,
  onDetach,
}: {
  target: LightboxTarget | null
  onClose: () => void
  onDetach: (loreId: number, assetId: number) => Promise<void>
}) {
  const [detaching, setDetaching] = useState(false)
  const fallbackSrc = useMediaBlobUrl(
    target?.asset.media_type ?? 'image',
    target?.asset.image_hash ?? ''
  )
  const displaySrc = target?.src || fallbackSrc

  if (!target) return null

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="sm:max-w-xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 pr-6">
            <span className="truncate">{target.loreTitle}</span>
            <Badge variant="outline" className="shrink-0 font-normal">
              {target.asset.media_type === 'emoji' ? '表情包' : '原图'}
            </Badge>
          </DialogTitle>
        </DialogHeader>
        <div className="space-y-3">
          <div className="bg-muted/40 flex max-h-[60vh] min-h-48 items-center justify-center overflow-hidden rounded-md border p-2">
            {displaySrc ? (
              <img
                src={displaySrc}
                alt={target.asset.caption || target.loreTitle}
                className="max-h-[56vh] max-w-full rounded object-contain"
              />
            ) : (
              <Loader2 className="text-muted-foreground h-6 w-6 animate-spin" />
            )}
          </div>
          {target.asset.caption && (
            <p className="bg-muted/30 rounded-md px-3 py-2 text-sm leading-relaxed">
              {target.asset.caption}
            </p>
          )}
          <div className="text-muted-foreground flex flex-wrap items-center gap-x-4 gap-y-1 text-xs tabular-nums">
            <span>哈希 {target.asset.image_hash.slice(0, 12)}</span>
            {target.asset.source && <span>来源 {target.asset.source}</span>}
            <span>收录 {formatMemoryTime(target.asset.created_at)}</span>
          </div>
        </div>
        <DialogFooter>
          <Button
            type="button"
            variant="outline"
            className="text-destructive hover:text-destructive mr-auto"
            disabled={detaching}
            onClick={async () => {
              setDetaching(true)
              await onDetach(target.loreId, target.asset.id)
              setDetaching(false)
              onClose()
            }}
          >
            <Unlink className="mr-1.5 h-3.5 w-3.5" />
            解除关联
          </Button>
          <Button type="button" variant="outline" onClick={onClose}>
            关闭
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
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
  const [selectedIds, setSelectedIds] = useState<Set<number>>(new Set())
  const [batchPending, setBatchPending] = useState(false)
  const [lightbox, setLightbox] = useState<LightboxTarget | null>(null)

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

  useEffect(() => {
    setSelectedIds(new Set())
  }, [sessionId, status, kindFilter, search, page])

  const allSelected = items.length > 0 && items.every((item) => selectedIds.has(item.id))
  const toggleSelectAll = () => {
    if (allSelected) {
      setSelectedIds(new Set())
    } else {
      setSelectedIds(new Set(items.map((item) => item.id)))
    }
  }
  const toggleSelect = (id: number) => {
    setSelectedIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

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
            aliases: lore.aliases ?? [],
            keywords: lore.keywords ?? [],
            visual_cues: lore.visual_cues ?? [],
            usage_example: lore.usage_example ?? '',
            importance: lore.importance,
          }
        : {
            kind: 'slang',
            title: '',
            origin: '',
            content: '',
            aliases: [],
            keywords: [],
            visual_cues: [],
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
          aliases: parseMemoryTags(values.aliases, 12),
          keywords: parseMemoryTags(values.keywords, 12),
          visual_cues: parseMemoryTags(values.visual_cues, 12),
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

  const batchArchive = async () => {
    const ids = Array.from(selectedIds)
    if (ids.length === 0) return
    const archived = status === 'active'
    setBatchPending(true)
    try {
      const done = await run(
        () => Promise.all(ids.map((id) => setChatMemoryLoreArchived(id, archived))),
        archived ? `已归档 ${ids.length} 条群梗` : `已恢复 ${ids.length} 条群梗`
      )
      if (done) {
        setSelectedIds(new Set())
        await refresh()
      }
    } finally {
      setBatchPending(false)
    }
  }

  const batchDelete = () => {
    const ids = Array.from(selectedIds)
    if (ids.length === 0) return
    onConfirm({
      title: '批量删除群梗',
      description: `选中的 ${ids.length} 条群梗将被永久删除，无法恢复。`,
      confirmLabel: '删除',
      onConfirm: async () => {
        setBatchPending(true)
        try {
          const done = await run(
            () => Promise.all(ids.map((id) => deleteChatMemoryLore(id))),
            `已删除 ${ids.length} 条群梗`
          )
          if (done) {
            setSelectedIds(new Set())
            await refresh()
          }
        } finally {
          setBatchPending(false)
        }
      },
    })
  }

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

  const handleRowDoubleClick = (event: MouseEvent<HTMLTableRowElement>, lore: ChatMemoryLore) => {
    const target = event.target as HTMLElement | null
    if (target?.closest('button, input, [role="checkbox"], a')) return
    save(lore)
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
        {selectedIds.size > 0 ? (
          <div className="ml-auto flex items-center gap-1.5">
            <span className="text-muted-foreground text-xs tabular-nums">
              已选 {selectedIds.size}
            </span>
            <Button
              size="xs"
              variant="outline"
              disabled={batchPending}
              onClick={() => void batchArchive()}
            >
              {status === 'active' ? (
                <Archive className="h-3 w-3" />
              ) : (
                <ArchiveRestore className="h-3 w-3" />
              )}
              {status === 'active' ? '批量归档' : '批量恢复'}
            </Button>
            <Button
              size="xs"
              variant="destructive"
              disabled={batchPending}
              onClick={batchDelete}
            >
              <Trash2 className="h-3 w-3" />
              批量删除
            </Button>
            <Button
              size="xs"
              variant="ghost"
              disabled={batchPending}
              onClick={() => setSelectedIds(new Set())}
            >
              取消
            </Button>
          </div>
        ) : (
          <Button size="xs" variant="outline" className="ml-auto" onClick={() => save()}>
            <Plus className="h-3 w-3" />
            添加
          </Button>
        )}
      </div>
      <div className="min-h-0 flex-1 overflow-auto">
        <Table density="compact" className="table-fixed" aria-label="群梗">
          <colgroup>
            <col className="w-9" />
            <col className="w-[26%]" />
            <col />
            <col className="w-16" />
            <col className="w-14" />
            <col className="w-28" />
            <col className="w-28" />
          </colgroup>
          <TableHeader>
            <TableRow>
              <TableHead className="text-center">
                <Checkbox
                  size="sm"
                  checked={allSelected}
                  onCheckedChange={toggleSelectAll}
                  aria-label="全选本页群梗"
                />
              </TableHead>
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
                <TableCell colSpan={7}>
                  <ThinkingIllustration size="sm" className="mx-auto my-6" />
                </TableCell>
              </TableRow>
            ) : items.length === 0 ? (
              <TableRow>
                <TableCell colSpan={7} className="text-muted-foreground py-8 text-center">
                  暂无群梗
                </TableCell>
              </TableRow>
            ) : (
              items.map((lore) => {
                const selected = selectedIds.has(lore.id)
                return (
                  <TableRow
                    key={lore.id}
                    data-state={selected ? 'selected' : undefined}
                    className="group cursor-pointer"
                    onDoubleClick={(event) => handleRowDoubleClick(event, lore)}
                  >
                    <TableCell className="text-center align-top">
                      <Checkbox
                        size="sm"
                        checked={selected}
                        onCheckedChange={() => toggleSelect(lore.id)}
                        aria-label={`选择群梗 ${lore.title}`}
                        className="mt-0.5"
                      />
                    </TableCell>
                    <TableCell className="align-top">
                      <div className="flex items-center gap-1.5">
                        <Badge
                          variant="outline"
                          className={cn(
                            'shrink-0 px-1.5 py-0 text-[11px] font-medium',
                            LORE_KIND_BADGE_CLASS[lore.kind]
                          )}
                        >
                          {LORE_KIND_LABELS[lore.kind]}
                        </Badge>
                        <span className="truncate font-medium" title={lore.title}>
                          {lore.title}
                        </span>
                        {lore.enrichment_status === 'enriched' && (
                          <Sparkles
                            className="text-primary h-3 w-3 shrink-0"
                            aria-label="已联网补全"
                          />
                        )}
                      </div>
                      {lore.origin && (
                        <div
                          className="text-muted-foreground mt-1 truncate text-xs"
                          title={lore.origin}
                        >
                          [{lore.origin}]
                        </div>
                      )}
                      {lore.aliases.length > 0 && (
                        <div className="mt-1.5 flex flex-wrap gap-1">
                          {lore.aliases.map((alias) => (
                            <span
                              key={alias}
                              className="bg-muted/80 text-muted-foreground rounded px-1.5 py-0.5 text-[11px] leading-none"
                            >
                              {alias}
                            </span>
                          ))}
                        </div>
                      )}
                    </TableCell>
                    <TableCell className="break-words whitespace-normal align-top">
                      <div className="flex items-start gap-2.5">
                        {(lore.visual_assets?.length ?? 0) > 0 && (
                          <div className="flex shrink-0 gap-1">
                            {lore.visual_assets.map((asset) => (
                              <LoreVisualThumb
                                key={asset.id}
                                asset={asset}
                                onPreview={(src) =>
                                  setLightbox({
                                    loreId: lore.id,
                                    loreTitle: lore.title,
                                    asset,
                                    src,
                                  })
                                }
                                onDetach={() => void detachAsset(lore.id, asset.id)}
                              />
                            ))}
                          </div>
                        )}
                        <div className="min-w-0 flex-1 space-y-1">
                          <div className="leading-relaxed">{lore.content}</div>
                          {lore.usage_example && (
                            <div className="text-muted-foreground text-xs">
                              例：{lore.usage_example}
                            </div>
                          )}
                          {((lore.keywords?.length ?? 0) > 0 || lore.visual_cues.length > 0) && (
                            <div className="flex flex-wrap gap-1 pt-0.5">
                              {(lore.keywords ?? []).map((kw) => (
                                <span
                                  key={`kw:${kw}`}
                                  className="bg-primary/10 text-primary rounded px-1.5 py-0.5 text-[11px] leading-none"
                                >
                                  {kw}
                                </span>
                              ))}
                              {lore.visual_cues.map((cue) => (
                                <span
                                  key={`vc:${cue}`}
                                  className="border-border/80 bg-muted/50 text-muted-foreground rounded border px-1.5 py-0.5 text-[11px] leading-none"
                                >
                                  {cue}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      </div>
                    </TableCell>
                    <TableCell className="text-center align-top tabular-nums">
                      {lore.importance}
                    </TableCell>
                    <TableCell className="text-center align-top tabular-nums">
                      {lore.seen_count}
                    </TableCell>
                    <TableCell className="text-muted-foreground align-top whitespace-nowrap tabular-nums">
                      {formatMemoryTime(lore.last_seen_at)}
                    </TableCell>
                    <TableCell className="align-top">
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
                )
              })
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
      <LoreVisualLightbox
        target={lightbox}
        onClose={() => setLightbox(null)}
        onDetach={detachAsset}
      />
    </DataPanel>
  )
}
