import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import {
  AlertCircle,
  Check,
  ChevronDown,
  Maximize2,
  Pencil,
  Plus,
  RotateCcw,
  Trash2,
} from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Textarea } from '@/components/ui/textarea'
import { fieldTitleClassName } from '@/components/dynamic-form/fieldStyle'
import {
  deleteDiscoveredBotAccount,
  getDiscoveredBotAccounts,
  setDiscoveredBotAccountDisabled,
  type BotPlatformAccount,
} from '@/lib/bot-accounts-api'
import { resolveFieldLabel } from '@/lib/config-label'
import type { FieldHookComponent } from '@/lib/field-hooks'
import type { FieldSchema } from '@/types/config-schema'

import { createListItemEditorHook } from './ListItemEditorHookFactory'

interface PlatformAccountRow {
  platform: string
  account: string
}

const PLATFORM_ACCOUNT_ROW_GRID_CLASS =
  'grid gap-2 rounded-md border bg-muted/20 p-3 sm:grid-cols-[minmax(0,5.5rem)_minmax(0,8.5rem)_5rem] md:grid-cols-[minmax(0,6rem)_minmax(0,9.5rem)_5rem]'

const ruleTypeLabel = (rule: unknown) => {
  if (rule === 'private') return '私聊'
  if (rule === 'group') return '群聊'
  return rule ? String(rule) : '未指定'
}

const platformLabel = (item: Record<string, unknown>) => {
  const platform = typeof item.platform === 'string' ? item.platform.trim() : ''
  const itemId = typeof item.item_id === 'string' ? item.item_id.trim() : ''
  if (!platform && !itemId) return '全局'
  if (!platform) return itemId
  if (!itemId) return platform
  return `${platform}:${itemId}`
}

const truncate = (text: string, max = 32) => {
  if (text.length <= max) return text
  return `${text.slice(0, max)}…`
}

const collectStringList = (value: unknown): string[] => {
  if (!Array.isArray(value)) return []
  return value
    .map((item) => (typeof item === 'string' ? item.trim() : ''))
    .filter((item) => item.length > 0)
}

const normalizePlatformAccounts = (value: unknown): string[] => {
  if (!Array.isArray(value)) return []
  return value.map((item) => String(item ?? ''))
}

const parsePlatformAccount = (value: string): PlatformAccountRow => {
  const separatorIndex = value.indexOf(':')
  if (separatorIndex < 0) {
    return { platform: '', account: value }
  }
  return {
    platform: value.slice(0, separatorIndex),
    account: value.slice(separatorIndex + 1),
  }
}

const formatPlatformAccount = (row: PlatformAccountRow): string => {
  const platform = row.platform.trim()
  const account = row.account.trim()
  if (!platform) return account
  if (!account) return `${platform}:`
  return `${platform}:${account}`
}

const isPlatformAccountComplete = (platform: string, account: string) =>
  platform.trim() !== '' && account.trim() !== ''

interface ManualAccountCardProps {
  account: string
  badge?: ReactNode
  deleteLabel?: string
  editLabel: string
  platform: string
  onEdit: () => void
  onDelete?: () => void
}

/** 手动填写的平台账号卡片，展示格式与适配器已发现账号一致。 */
const ManualAccountCard = ({
  account,
  badge,
  deleteLabel,
  editLabel,
  platform,
  onEdit,
  onDelete,
}: ManualAccountCardProps) => (
  <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border bg-muted/20 p-3">
    <div className="flex min-w-0 flex-wrap items-center gap-2">
      <span className="font-medium">{platform}</span>
      <span className="font-mono text-sm">{account}</span>
      {badge}
    </div>
    <div className="flex shrink-0 items-center gap-1">
      <button
        type="button"
        className="text-muted-foreground/45 hover:text-foreground focus-visible:ring-ring inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md transition-colors focus-visible:ring-2 focus-visible:outline-none"
        aria-label={editLabel}
        title={editLabel}
        onClick={onEdit}
      >
        <Pencil className="h-4 w-4" />
      </button>
      {onDelete && deleteLabel && (
        <button
          type="button"
          className="text-muted-foreground/45 hover:text-destructive focus-visible:ring-ring inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md transition-colors focus-visible:ring-2 focus-visible:outline-none"
          aria-label={deleteLabel}
          title={deleteLabel}
          onClick={onDelete}
        >
          <Trash2 className="h-4 w-4" />
        </button>
      )}
    </div>
  </div>
)

interface StringListHookOptions {
  addLabel: string
  borderless?: boolean
  emptyText: string
  label: string
  multiline?: boolean
  placeholder?: string
}

function createStringListHook(options: StringListHookOptions): FieldHookComponent {
  return ({ onChange, schema, value }) => {
    const items = Array.isArray(value) ? value.map((item) => String(item ?? '')) : []

    const updateItems = (nextItems: string[]) => {
      onChange?.(nextItems)
    }

    const addItem = () => {
      updateItems([...items, ''])
    }

    const removeItem = (itemIndex: number) => {
      updateItems(items.filter((_, index) => index !== itemIndex))
    }

    const updateItem = (itemIndex: number, nextValue: string) => {
      updateItems(items.map((item, index) => (index === itemIndex ? nextValue : item)))
    }

    const InputComponent = options.multiline ? Textarea : Input

    return (
      <div className="space-y-3">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <Label className={fieldTitleClassName(schema, 'text-[15px] leading-6')}>
            {options.label}
          </Label>
          <Button type="button" size="sm" variant="outline" onClick={addItem}>
            <Plus className="mr-2 h-4 w-4" />
            {options.addLabel}
          </Button>
        </div>

        {items.length === 0 ? (
          <div className="rounded-md border border-dashed bg-muted/30 px-4 py-5 text-center text-sm text-muted-foreground">
            {options.emptyText}
          </div>
        ) : (
          <div className="space-y-2">
            {items.map((item, itemIndex) => (
              <div
                key={itemIndex}
                className={`grid grid-cols-[minmax(0,1fr)_2.5rem] items-start gap-2${options.borderless ? '' : ' rounded-md border bg-muted/20 p-3'}`}
              >
                <InputComponent
                  value={item}
                  aria-label={`${options.label} ${itemIndex + 1}`}
                  placeholder={options.placeholder}
                  onChange={(event) => updateItem(itemIndex, event.target.value)}
                  {...(options.multiline ? { rows: 2 } : {})}
                />
                <div className="flex items-start justify-end">
                  <Button
                    type="button"
                    size="icon"
                    variant="ghost"
                    aria-label={`删除${options.label} ${itemIndex + 1}`}
                    onClick={() => removeItem(itemIndex)}
                  >
                    <Trash2 className="h-4 w-4" />
                  </Button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    )
  }
}

const AliasNamesEditor = createStringListHook({
  addLabel: '添加别名',
  borderless: true,
  emptyText: '暂无别名。',
  label: '别名',
  placeholder: '小麦',
})

export const AliasNamesHook: FieldHookComponent = (props) => {
  const aliasCount = Array.isArray(props.value) ? props.value.length : 0

  return (
    <div className="space-y-1.5">
      <Label className={fieldTitleClassName(props.schema, 'block text-[15px] leading-6')}>
        别名
      </Label>
      <Popover>
        <PopoverTrigger asChild>
          <Button type="button" variant="outline" className="flex w-full items-center gap-2">
            {aliasCount > 0 ? `${aliasCount} 个别名` : '添加别名'}
            <ChevronDown className="h-4 w-4 shrink-0" />
          </Button>
        </PopoverTrigger>
        <PopoverContent
          align="end"
          className="max-h-[min(24rem,var(--radix-popover-content-available-height))] w-96 max-w-[calc(100vw-2rem)] overflow-y-auto"
          aria-label="别名列表"
        >
          <AliasNamesEditor {...props} />
        </PopoverContent>
      </Popover>
    </div>
  )
}

/** 核心长文本字段（人设、表达风格等）：自适应高度 + 实时字数/行数统计 + 宽幅弹窗编辑 */
export const LongTextFieldHook: FieldHookComponent = ({ fieldPath, onChange, schema, value }) => {
  const { i18n } = useTranslation()
  const [expandedOpen, setExpandedOpen] = useState(false)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const text = typeof value === 'string' ? value : ''
  const fieldSchema = schema && 'name' in schema ? (schema as FieldSchema) : undefined
  const label = fieldSchema
    ? resolveFieldLabel(fieldSchema, i18n.language)
    : fieldPath.split('.').pop() || fieldPath
  const placeholder = fieldSchema?.['x-placeholder'] || ''
  const lineCount = text ? text.split('\n').length : 0

  useLayoutEffect(() => {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    const minHeight = 104
    const maxHeight = 360
    el.style.height = `${Math.min(maxHeight, Math.max(minHeight, el.scrollHeight + 2))}px`
  }, [text])

  return (
    <div className="space-y-1.5" data-config-field-path={fieldPath}>
      <div className="flex items-center justify-between gap-2">
        <Label
          htmlFor={`bot-long-text-${fieldPath}`}
          className={fieldTitleClassName(schema, 'text-[15px] leading-6')}
        >
          {label}
        </Label>
        <div className="flex items-center gap-2">
          <span className="text-muted-foreground text-xs tabular-nums">
            {text.length} 字 · {lineCount} 行
          </span>
          <Button
            type="button"
            variant="ghost"
            size="icon-xs"
            title="宽幅编辑"
            aria-label={`展开编辑 ${label}`}
            onClick={() => setExpandedOpen(true)}
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </Button>
        </div>
      </div>
      <Textarea
        ref={textareaRef}
        id={`bot-long-text-${fieldPath}`}
        value={text}
        placeholder={placeholder}
        onChange={(event) => onChange?.(event.target.value)}
        className="min-h-[104px] resize-y leading-relaxed"
      />
      <Dialog open={expandedOpen} onOpenChange={setExpandedOpen}>
        <DialogContent className="flex max-h-[88vh] flex-col sm:max-w-4xl">
          <DialogHeader>
            <div className="flex items-center justify-between gap-3 pr-8">
              <DialogTitle>{label}</DialogTitle>
              <span className="text-muted-foreground text-xs tabular-nums">
                {text.length} 字 · {lineCount} 行
              </span>
            </div>
          </DialogHeader>
          <Textarea
            value={text}
            placeholder={placeholder}
            onChange={(event) => onChange?.(event.target.value)}
            className="min-h-[55vh] flex-1 resize-none leading-relaxed"
            autoFocus
          />
          <DialogFooter>
            <Button type="button" onClick={() => setExpandedOpen(false)}>
              完成
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}

export const PrivateReplyPauseRulesHook = createListItemEditorHook({
  addLabel: '添加私聊暂停规则',
  emptyText: '所有私聊都跟随全局暂停开关。',
  fieldRows: [['platform', 'item_id', 'paused']],
  itemTitle: (item) =>
    `${String(item.platform || '平台')} · ${String(item.item_id || '用户')} · ${item.paused ? '暂停回复' : '正常回复'}`,
})

export const ChatPromptsHook = createListItemEditorHook({
  addLabel: '添加额外 Prompt',
  emptyText: '尚未配置任何聊天额外 Prompt。',
  addButtonPlacement: 'top',
  fieldRows: [
    ['platform', 'item_id'],
    ['rule_type'],
  ],
  fieldSchemaOverrides: {
    item_id: {
      'x-input-width': '6.5rem',
      'x-layout': 'inline-right',
    },
    platform: {
      'x-input-width': '5.5rem',
      'x-layout': 'inline-right',
    },
    prompt: {
      'x-textarea-min-height': 38,
      'x-textarea-rows': 1,
    },
    rule_type: {
      'x-input-width': '5.5rem',
      'x-layout': 'inline-right',
    },
  },
  itemTitle: (item) => `${platformLabel(item)} · ${ruleTypeLabel(item.rule_type)}`,
})

export const HiddenFieldHook: FieldHookComponent = () => null

export const BotPlatformAccountsHook: FieldHookComponent = ({
  onChange,
  onParentChange,
  parentValues,
  value,
}) => {
  const [discoveredAccounts, setDiscoveredAccounts] = useState<BotPlatformAccount[]>([])
  const [accountsLoading, setAccountsLoading] = useState(true)
  const [accountsError, setAccountsError] = useState('')
  const [mutatingAccountId, setMutatingAccountId] = useState<number | null>(null)
  const [disabledAccountsOpen, setDisabledAccountsOpen] = useState(false)
  const [fallbackAccountsOpen, setFallbackAccountsOpen] = useState(false)
  const [activeEditorKey, setActiveEditorKey] = useState<string | null>(null)
  const primaryPlatform = typeof value === 'string' ? value : ''
  const qqAccountValue = parentValues?.qq_account
  const qqAccount =
    typeof qqAccountValue === 'string' || typeof qqAccountValue === 'number'
      ? String(qqAccountValue)
      : ''
  const platforms = normalizePlatformAccounts(parentValues?.platforms)
  const rows = platforms.map(parsePlatformAccount)
  const primaryAccountComplete = isPlatformAccountComplete(primaryPlatform, qqAccount)

  const renderEditorConfirmButton = (enabled: boolean) => (
    <button
      type="button"
      disabled={!enabled}
      className="text-muted-foreground/45 hover:text-primary focus-visible:ring-ring inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md transition-colors focus-visible:ring-2 focus-visible:outline-none disabled:pointer-events-none disabled:opacity-50"
      aria-label="完成编辑"
      title="完成编辑"
      onClick={() => setActiveEditorKey(null)}
    >
      <Check className="h-4 w-4" />
    </button>
  )
  const activeDiscoveredAccounts = discoveredAccounts.filter((account) => !account.disabled)
  const disabledDiscoveredAccounts = discoveredAccounts.filter((account) => account.disabled)

  const loadDiscoveredAccounts = async () => {
    setAccountsLoading(true)
    setAccountsError('')
    try {
      setDiscoveredAccounts(await getDiscoveredBotAccounts())
    } catch (error) {
      setAccountsError(error instanceof Error ? error.message : '读取适配器账号失败')
    } finally {
      setAccountsLoading(false)
    }
  }

  useEffect(() => {
    void loadDiscoveredAccounts()
  }, [])

  const deleteDiscoveredAccount = async (account: BotPlatformAccount) => {
    setMutatingAccountId(account.id)
    setAccountsError('')
    try {
      await deleteDiscoveredBotAccount(account.id)
      setDiscoveredAccounts((current) => current.filter((item) => item.id !== account.id))
    } catch (error) {
      setAccountsError(error instanceof Error ? error.message : '删除适配器账号失败')
    } finally {
      setMutatingAccountId(null)
    }
  }

  const toggleDiscoveredAccount = async (account: BotPlatformAccount) => {
    setMutatingAccountId(account.id)
    setAccountsError('')
    try {
      const updated = await setDiscoveredBotAccountDisabled(account.id, !account.disabled)
      setDiscoveredAccounts((current) =>
        current.map((item) => (item.id === updated.id ? updated : item))
      )
    } catch (error) {
      setAccountsError(error instanceof Error ? error.message : '更新适配器账号失败')
    } finally {
      setMutatingAccountId(null)
    }
  }

  const updateRows = (nextRows: PlatformAccountRow[]) => {
    onParentChange?.('platforms', nextRows.map(formatPlatformAccount))
  }

  const addRow = () => {
    updateRows([...rows, { platform: '', account: '' }])
    setActiveEditorKey(`row-${rows.length}`)
  }

  const removeRow = (rowIndex: number) => {
    updateRows(rows.filter((_, index) => index !== rowIndex))
    setActiveEditorKey(null)
  }

  const updateRow = (rowIndex: number, patch: Partial<PlatformAccountRow>) => {
    updateRows(rows.map((row, index) => (index === rowIndex ? { ...row, ...patch } : row)))
  }

  return (
    <div className="space-y-3">
      <div className="space-y-2">
        <Label className="text-[15px] leading-6 font-semibold">适配器已发现账号</Label>
        {accountsLoading ? (
          <p className="text-muted-foreground text-sm">正在读取适配器账号…</p>
        ) : activeDiscoveredAccounts.length === 0 ? (
          <p className="text-muted-foreground text-sm">尚未收到适配器上报的账号。</p>
        ) : (
          <div className="space-y-2">
            {activeDiscoveredAccounts.map((account) => (
              <div
                key={account.id}
                className="bg-muted/20 flex flex-wrap items-center justify-between gap-3 rounded-md border p-3"
              >
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-medium">{account.platform}</span>
                    <span className="font-mono text-sm">{account.account_id}</span>
                    <Badge variant={account.online ? 'default' : 'outline'}>
                      {account.online ? '在线' : '离线'}
                    </Badge>
                  </div>
                  <p className="text-muted-foreground text-xs">
                    最近通过 {account.last_source === 'ready' ? '就绪状态' : '入站消息'}上报于{' '}
                    {new Date(account.last_seen_at).toLocaleString()}
                  </p>
                </div>
                <button
                  type="button"
                  disabled={mutatingAccountId === account.id}
                  className="text-muted-foreground/45 hover:text-destructive focus-visible:ring-ring inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md transition-colors focus-visible:ring-2 focus-visible:outline-none disabled:pointer-events-none disabled:opacity-50"
                  aria-label="删除账号"
                  title="删除账号记录"
                  onClick={() => void deleteDiscoveredAccount(account)}
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            ))}
          </div>
        )}
        {disabledDiscoveredAccounts.length > 0 && (
          <div className="border-t pt-2">
            <button
              type="button"
              className="text-muted-foreground hover:text-foreground flex w-full items-center justify-between py-1 text-sm transition-colors"
              aria-expanded={disabledAccountsOpen}
              onClick={() => setDisabledAccountsOpen((open) => !open)}
            >
              <span>已排除账号 {disabledDiscoveredAccounts.length}</span>
              <ChevronDown
                className={`h-4 w-4 transition-transform ${disabledAccountsOpen ? 'rotate-180' : ''}`}
              />
            </button>
            {disabledAccountsOpen && (
              <div className="mt-2 space-y-2">
                {disabledDiscoveredAccounts.map((account) => (
                  <div
                    key={account.id}
                    className="bg-muted/20 flex items-center justify-between gap-3 rounded-md border p-3 opacity-70"
                  >
                    <div className="min-w-0 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-medium">{account.platform}</span>
                        <span className="font-mono text-sm">{account.account_id}</span>
                      </div>
                      <p className="text-muted-foreground text-xs">
                        最后上报于 {new Date(account.last_seen_at).toLocaleString()}
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={mutatingAccountId === account.id}
                      className="text-muted-foreground hover:text-primary focus-visible:ring-ring inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md transition-colors focus-visible:ring-2 focus-visible:outline-none disabled:pointer-events-none disabled:opacity-50"
                      aria-label="恢复身份"
                      title="恢复身份"
                      onClick={() => void toggleDiscoveredAccount(account)}
                    >
                      <RotateCcw className="h-4 w-4" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
        {accountsError && (
          <p className="text-destructive flex items-center gap-1 text-xs">
            <AlertCircle className="h-3.5 w-3.5" />
            {accountsError}
          </p>
        )}
      </div>

      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          className="hover:text-primary flex min-w-0 flex-1 items-center gap-2 text-left transition-colors"
          aria-expanded={fallbackAccountsOpen}
          onClick={() => setFallbackAccountsOpen((open) => !open)}
        >
          <ChevronDown
            className={`h-4 w-4 shrink-0 transition-transform ${fallbackAccountsOpen ? 'rotate-180' : ''}`}
          />
          <span className="text-[15px] leading-6 font-semibold">备用平台账号</span>
        </button>
        {fallbackAccountsOpen && (
          <Button
            type="button"
            size="icon"
            variant="outline"
            className="shrink-0"
            aria-label="添加平台"
            title="添加平台"
            onClick={addRow}
          >
            <Plus className="h-4 w-4" />
          </Button>
        )}
      </div>

      {fallbackAccountsOpen && (
        <div className="space-y-2">
          {activeEditorKey === 'primary' || !primaryAccountComplete ? (
            <div className={PLATFORM_ACCOUNT_ROW_GRID_CLASS}>
              <div className="min-w-0 space-y-1">
                <Label className="text-xs">平台</Label>
                <Input
                  className="min-w-0"
                  value={primaryPlatform}
                  placeholder="qq"
                  onChange={(event) => onChange?.(event.target.value)}
                />
              </div>
              <div className="min-w-0 space-y-1">
                <Label className="text-xs">账号</Label>
                <Input
                  className="min-w-0 font-mono"
                  value={qqAccount}
                  placeholder="2814567326"
                  onChange={(event) => onParentChange?.('qq_account', event.target.value)}
                />
              </div>
              <div className="flex shrink-0 items-end justify-end gap-1">
                <span className="bg-primary/10 text-primary rounded-md px-2 py-1 text-xs font-medium">
                  主
                </span>
                {renderEditorConfirmButton(primaryAccountComplete)}
              </div>
            </div>
          ) : (
            <ManualAccountCard
              account={qqAccount}
              badge={
                <span className="bg-primary/10 text-primary rounded-md px-2 py-1 text-xs font-medium">
                  主
                </span>
              }
              deleteLabel="删除主账号"
              editLabel="编辑主账号"
              platform={primaryPlatform}
              onEdit={() => setActiveEditorKey('primary')}
              onDelete={() => {
                onChange?.('')
                onParentChange?.('qq_account', '')
                setActiveEditorKey(null)
              }}
            />
          )}

          {rows.map((row, rowIndex) => {
            const editorKey = `row-${rowIndex}`
            const rowComplete = isPlatformAccountComplete(row.platform, row.account)
            const rowEditing = activeEditorKey === editorKey || !rowComplete
            return rowEditing ? (
              <div key={editorKey} className={PLATFORM_ACCOUNT_ROW_GRID_CLASS}>
                <div className="min-w-0 space-y-1">
                  <Label className="text-xs">平台</Label>
                  <Input
                    className="min-w-0"
                    value={row.platform}
                    placeholder="wx"
                    onChange={(event) => updateRow(rowIndex, { platform: event.target.value })}
                  />
                </div>
                <div className="min-w-0 space-y-1">
                  <Label className="text-xs">账号</Label>
                  <Input
                    className="min-w-0 font-mono"
                    value={row.account}
                    placeholder="114514"
                    onChange={(event) => updateRow(rowIndex, { account: event.target.value })}
                  />
                </div>
                <div className="flex shrink-0 items-end justify-end gap-1">
                  {renderEditorConfirmButton(rowComplete)}
                  <Button
                    type="button"
                    size="icon"
                    variant="ghost"
                    aria-label={`删除备用平台 ${rowIndex + 1}`}
                    onClick={() => removeRow(rowIndex)}
                  >
                    <Trash2 className="h-4 w-4" />
                  </Button>
                </div>
              </div>
            ) : (
              <ManualAccountCard
                key={editorKey}
                account={row.account}
                deleteLabel={`删除备用平台 ${rowIndex + 1}`}
                editLabel={`编辑备用平台 ${rowIndex + 1}`}
                platform={row.platform}
                onEdit={() => setActiveEditorKey(editorKey)}
                onDelete={() => removeRow(rowIndex)}
              />
            )
          })}
        </div>
      )}
    </div>
  )
}

export const RegexRulesHook = createListItemEditorHook({
  addLabel: '添加正则规则',
  emptyText: '尚未添加任何正则规则。',
  visibleFields: ['regex', 'reaction'],
  normalizeItems: (items) =>
    items.map((item) => ({
      ...item,
      keywords: [],
    })),
  itemTitle: (item) => {
    const regex = collectStringList(item.regex)
    const reaction = typeof item.reaction === 'string' ? item.reaction.trim() : ''
    const left = regex.length ? `正则 ${regex.length} 条` : '未配置正则'
    const right = reaction ? `→ ${truncate(reaction)}` : '→ 未填写反应'
    return `${left} ${right}`
  },
})
