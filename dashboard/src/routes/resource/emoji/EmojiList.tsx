import { useState, type ReactNode } from 'react'
import { Ban, Check, CheckCircle2, Edit, Trash2, X } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { Checkbox } from '@/components/ui/checkbox'
import { Input } from '@/components/ui/input'
import { EmojiThumbnail } from '@/components/emoji-thumbnail'
import { getEmojiThumbnailUrl } from '@/lib/emoji-api'
import { cn } from '@/lib/utils'
import type { Emoji } from '@/types/emoji'

const statusLabel: Record<Emoji['status'], string> = {
  adopted: '已注册',
  known: '待审核 · 已识别',
  unknown: '待审核 · 未识别',
  discarded: '已禁用',
}

function parseEmotionTags(emotion: string | null | undefined): string[] {
  if (!emotion) return []
  const seen = new Set<string>()
  const tags: string[] = []
  for (const part of emotion.split(/[,，、;；]/)) {
    const clean = part.trim()
    if (!clean) continue
    const key = clean.toLowerCase()
    if (seen.has(key)) continue
    seen.add(key)
    tags.push(clean)
  }
  return tags
}

interface EmojiListProps {
  emojiList: Emoji[]
  loading: boolean
  columns: number
  selectedIds: Set<number>
  onToggleSelect: (id: number) => void
  onEdit: (emoji: Emoji) => void
  onViewDetail: (emoji: Emoji) => void
  onRegister: (emoji: Emoji) => void
  onBan: (emoji: Emoji) => void
  onDelete: (emoji: Emoji) => void
  /** 点击情绪标签快捷填入搜索筛选 */
  onTagClick?: (tag: string) => void
  /** 行内快速修改描述 */
  onQuickUpdateDescription?: (emoji: Emoji, description: string) => Promise<void>
  /** 预览可传入本地示例图片；正式页面使用真实缩略图。 */
  renderThumbnail?: (emoji: Emoji) => ReactNode
}

/** 图片、角标与轻量操作放在同一屏幕中，描述与标签留在外面；分页由浏览窗口统一管理。 */
export function EmojiList({
  emojiList,
  loading,
  columns,
  selectedIds,
  onToggleSelect,
  onEdit,
  onViewDetail,
  onRegister,
  onBan,
  onDelete,
  onTagClick,
  onQuickUpdateDescription,
  renderThumbnail,
}: EmojiListProps) {
  const [inlineEditId, setInlineEditId] = useState<number | null>(null)
  const [inlineDraft, setInlineDraft] = useState('')
  const [inlineSaving, setInlineSaving] = useState(false)

  if (loading)
    return (
      <div role="status" className="text-muted-foreground py-12 text-center text-sm">
        正在加载表情包…
      </div>
    )
  if (emojiList.length === 0)
    return <div className="text-muted-foreground py-12 text-center text-sm">暂无数据</div>

  const startInlineEdit = (emoji: Emoji) => {
    if (!onQuickUpdateDescription) return
    setInlineEditId(emoji.id)
    setInlineDraft(emoji.description?.trim() ?? '')
  }

  const commitInlineEdit = async (emoji: Emoji) => {
    if (!onQuickUpdateDescription || inlineSaving) return
    const trimmed = inlineDraft.trim()
    if (trimmed === (emoji.description?.trim() ?? '')) {
      setInlineEditId(null)
      return
    }
    setInlineSaving(true)
    try {
      await onQuickUpdateDescription(emoji, trimmed)
      setInlineEditId(null)
    } finally {
      setInlineSaving(false)
    }
  }

  return (
    <div
      className="grid items-start gap-x-3 gap-y-4"
      style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}
    >
      {emojiList.map((emoji) => {
        const selected = selectedIds.has(emoji.id)
        const tags = parseEmotionTags(emoji.emotion)
        const isEditingDesc = inlineEditId === emoji.id

        return (
          <article key={emoji.id} className="group min-w-0">
            <Card
              variant="flat"
              className={cn(
                'relative aspect-square overflow-hidden transition-colors',
                selected && 'ring-primary ring-2'
              )}
            >
              <button
                type="button"
                className="focus-visible:outline-ring absolute inset-0 flex cursor-pointer items-center justify-center overflow-hidden p-1 focus-visible:outline-2 focus-visible:outline-offset-2"
                onClick={() => onViewDetail(emoji)}
                aria-label={`查看表情包：${emoji.description || emoji.emoji_hash}`}
                title="查看详情"
              >
                {renderThumbnail ? (
                  renderThumbnail(emoji)
                ) : (
                  <EmojiThumbnail
                    src={getEmojiThumbnailUrl(emoji.id)}
                    alt={emoji.description || '表情包'}
                  />
                )}
              </button>
              <Badge
                variant="outline"
                className="bg-background/90 pointer-events-none absolute top-1 left-1 px-1 py-0 text-[10px]"
              >
                {emoji.format.toUpperCase()}
              </Badge>
              <div className="absolute top-1 right-1 flex items-center gap-1">
                <Checkbox
                  size="sm"
                  checked={selected}
                  onCheckedChange={() => onToggleSelect(emoji.id)}
                  aria-label={`选择表情包：${emoji.description || emoji.emoji_hash}`}
                  className={
                    selected
                      ? ''
                      : 'opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100 focus-visible:opacity-100'
                  }
                />
                <span
                  role="img"
                  aria-label={statusLabel[emoji.status]}
                  title={statusLabel[emoji.status]}
                  className={`h-1.5 w-1.5 rounded-full ${emoji.status === 'adopted' ? 'bg-green-500' : emoji.status === 'discarded' ? 'bg-muted-foreground' : 'bg-orange-400'}`}
                />
              </div>
              <div className="pointer-events-none absolute inset-x-1 bottom-1 flex items-end justify-between gap-1">
                <div
                  role="toolbar"
                  aria-label="表情包操作"
                  className="bg-background/90 text-foreground pointer-events-auto flex min-w-0 flex-nowrap rounded border shadow-xs backdrop-blur-xs opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100"
                >
                  <Button
                    variant="ghost"
                    size="icon-xs"
                    title="编辑"
                    aria-label="编辑"
                    onClick={() => onEdit(emoji)}
                  >
                    <Edit />
                  </Button>
                  {emoji.status !== 'adopted' && (
                    <Button
                      variant="ghost"
                      size="icon-xs"
                      title="注册"
                      aria-label="注册"
                      onClick={() => onRegister(emoji)}
                    >
                      <CheckCircle2 />
                    </Button>
                  )}
                  {emoji.status !== 'discarded' && (
                    <Button
                      variant="ghost"
                      size="icon-xs"
                      title="封禁"
                      aria-label="封禁"
                      onClick={() => onBan(emoji)}
                    >
                      <Ban />
                    </Button>
                  )}
                  <Button
                    variant="ghost"
                    size="icon-xs"
                    className="hover:text-destructive"
                    title="删除"
                    aria-label="删除"
                    onClick={() => onDelete(emoji)}
                  >
                    <Trash2 />
                  </Button>
                </div>
                <span
                  title={`使用 ${emoji.usage_count} 次`}
                  className="bg-foreground/85 text-background pointer-events-none shrink-0 rounded-xs px-1 text-[10px] leading-4 tabular-nums"
                >
                  ×{emoji.usage_count}
                </span>
              </div>
            </Card>
            {isEditingDesc ? (
              <div className="mt-1.5 flex items-center gap-1">
                <Input
                  controlSize="sm"
                  autoFocus
                  value={inlineDraft}
                  disabled={inlineSaving}
                  onChange={(event) => setInlineDraft(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' && !event.nativeEvent.isComposing) {
                      event.preventDefault()
                      void commitInlineEdit(emoji)
                    } else if (event.key === 'Escape') {
                      event.preventDefault()
                      setInlineEditId(null)
                    }
                  }}
                  aria-label="编辑表情包描述"
                  className="h-7 min-w-0 flex-1 px-1.5 text-xs"
                />
                <Button
                  type="button"
                  size="icon-xs"
                  variant="ghost"
                  disabled={inlineSaving}
                  aria-label="保存描述"
                  onClick={() => void commitInlineEdit(emoji)}
                >
                  <Check className="h-3.5 w-3.5" />
                </Button>
                <Button
                  type="button"
                  size="icon-xs"
                  variant="ghost"
                  disabled={inlineSaving}
                  aria-label="取消编辑"
                  onClick={() => setInlineEditId(null)}
                >
                  <X className="h-3.5 w-3.5" />
                </Button>
              </div>
            ) : (
              <p
                className={cn(
                  'text-muted-foreground mt-1.5 line-clamp-2 min-h-8 text-xs leading-4 break-all',
                  onQuickUpdateDescription && 'hover:text-foreground cursor-text transition-colors'
                )}
                title={emoji.description?.trim() || '双击补充描述'}
                onDoubleClick={() => startInlineEdit(emoji)}
              >
                {emoji.description?.trim() || '暂无描述'}
              </p>
            )}
            {tags.length > 0 && (
              <div className="mt-1 flex flex-wrap gap-1">
                {tags.slice(0, 3).map((tag) =>
                  onTagClick ? (
                    <button
                      key={tag}
                      type="button"
                      onClick={() => onTagClick(tag)}
                      title={`按「${tag}」筛选`}
                      className="bg-muted hover:bg-primary/15 hover:text-primary text-muted-foreground max-w-full truncate rounded px-1.5 py-0.5 text-[11px] leading-none transition-colors"
                    >
                      {tag}
                    </button>
                  ) : (
                    <span
                      key={tag}
                      className="bg-muted text-muted-foreground max-w-full truncate rounded px-1.5 py-0.5 text-[11px] leading-none"
                    >
                      {tag}
                    </span>
                  )
                )}
                {tags.length > 3 && (
                  <span className="text-muted-foreground px-0.5 text-[10px] leading-4 tabular-nums">
                    +{tags.length - 3}
                  </span>
                )}
              </div>
            )}
          </article>
        )
      })}
    </div>
  )
}
