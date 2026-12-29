import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import { MoreHorizontal, Search, Send, Sparkles, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'

import { ChatScopeFilterPanel } from '@/components/chat-scope-filter-panel'
import { Button } from '@/components/ui/button'
import { DataBrowserHeader, DataBrowserLayout, MetricStrip } from '@/components/ui/data-browser'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { Input } from '@/components/ui/input'
import { StatusLight } from '@/components/ui/status-light'
import { PageFrame } from '@/components/ui/surface'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { ThinkingIllustration } from '@/components/ui/thinking-illustration'
import { useToast } from '@/hooks/use-toast'
import { formatChatDisplayName, formatChatTargetLabel } from '@/lib/chat-display'
import {
  flushChatMemorySession,
  getChatMemorySessions,
  getChatMemoryStatus,
  resetChatMemorySession,
  runChatMemoryDream,
} from '@/lib/chat-memory-api'
import type { ChatMemorySession } from '@/types/chat-memory'

import { CandidatesTab } from './CandidatesTab'
import { CompartmentsTab } from './CompartmentsTab'
import { LoreTab } from './LoreTab'
import { PeopleTab } from './PeopleTab'
import { RecallTab } from './RecallTab'
import { ConfirmDialog, type ConfirmRequest, type FormRequest, MemoryFormDialog } from './shared'
import { formatMemoryTime, useMemoryAction } from './utils'

type MemoryTab = 'people' | 'compartments' | 'lore' | 'candidates' | 'recall'

const TABS: { value: MemoryTab; label: string }[] = [
  { value: 'people', label: '群友' },
  { value: 'compartments', label: '情景' },
  { value: 'lore', label: '群梗' },
  { value: 'candidates', label: '候选' },
  { value: 'recall', label: '召回测试' },
]
const SEARCHABLE: MemoryTab[] = ['people', 'compartments', 'lore']

function useDebounced<T>(value: T, delay: number): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const timer = window.setTimeout(() => setDebounced(value), delay)
    return () => window.clearTimeout(timer)
  }, [value, delay])
  return debounced
}

function runtimeLabel(session: ChatMemorySession): string | null {
  const { runtime } = session
  if (runtime.dreaming) return '整理中'
  if (runtime.summarizing || runtime.queued_windows > 0) return '摘要中'
  if (runtime.window_failures > 0) return `摘要失败 ${runtime.window_failures} 次`
  return null
}

export function ChatMemoryPage() {
  const queryClient = useQueryClient()
  const { toast } = useToast()
  const run = useMemoryAction()
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [tab, setTab] = useState<MemoryTab>('people')
  const [searchInput, setSearchInput] = useState('')
  const search = useDebounced(searchInput.trim(), 300)
  const [scopeCollapsed, setScopeCollapsed] = useState(false)
  const [formRequest, setFormRequest] = useState<FormRequest | null>(null)
  const [confirmRequest, setConfirmRequest] = useState<ConfirmRequest | null>(null)

  const statusQuery = useQuery({
    queryKey: ['chat-memory', 'status'],
    queryFn: getChatMemoryStatus,
  })
  const enabled = statusQuery.data?.enabled === true
  const sessionsQuery = useQuery({
    queryKey: ['chat-memory', 'sessions'],
    queryFn: getChatMemorySessions,
    enabled,
    refetchInterval: 10_000,
  })
  const sessions = sessionsQuery.data ?? []
  const session = sessions.find((item) => item.session_id === selectedId) ?? sessions[0]
  const sessionId = session?.session_id

  const dream = useMutation({
    mutationFn: (id: string) => runChatMemoryDream(id),
    onSuccess: ({ result }) => {
      if ('failed' in result) {
        toast({ title: '整理失败，30 秒后可重试', variant: 'destructive' })
      } else {
        toast({
          title: '整理完成',
          description: `新增 ${result.added} · 更新 ${result.updated} · 归档 ${result.archived} · 丢弃 ${result.dropped}`,
        })
      }
      void queryClient.invalidateQueries({ queryKey: ['chat-memory'] })
    },
    onError: (error) => toast({ title: error.message, variant: 'destructive' }),
  })

  const flush = async (id: string) => {
    const result = await run(() => flushChatMemorySession(id))
    if (!result) return
    toast({
      title: result.flushed_messages
        ? `已提交 ${result.flushed_messages} 条消息`
        : '没有待提交的消息',
    })
    await queryClient.invalidateQueries({ queryKey: ['chat-memory', 'sessions'] })
  }

  const reset = (target: ChatMemorySession) =>
    setConfirmRequest({
      title: '清空群聊记忆',
      description: `「${target.chat_name}」的情景、群友记忆、群梗和候选将全部删除，无法恢复。`,
      confirmLabel: '清空',
      onConfirm: async () => {
        if (await run(() => resetChatMemorySession(target.session_id), '已清空')) {
          setSelectedId(null)
          await queryClient.invalidateQueries({ queryKey: ['chat-memory'] })
        }
      },
    })

  if (statusQuery.isPending) {
    return (
      <div className="flex h-full items-center justify-center">
        <ThinkingIllustration size="lg" />
      </div>
    )
  }

  if (statusQuery.isError || !enabled) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 p-6 text-center">
        <p className="text-sm">
          {statusQuery.isError ? statusQuery.error.message : '群聊记忆未启用'}
        </p>
        {!statusQuery.isError && (
          <Button asChild variant="outline" size="sm">
            <Link to="/config/bot">前往麦麦设置</Link>
          </Button>
        )}
      </div>
    )
  }

  const stats = session?.stats
  const config = statusQuery.data.config
  const busyLabel = session ? runtimeLabel(session) : null

  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden p-3 pb-4 sm:p-4">
      <Tabs
        value={tab}
        onValueChange={(value) => setTab(value as MemoryTab)}
        className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto lg:overflow-hidden"
      >
        <DataBrowserHeader
          title="群聊记忆"
          navigation={
            <TabsList aria-label="群聊记忆" className="w-auto shrink-0">
              {TABS.map((item) => (
                <TabsTrigger
                  key={item.value}
                  value={item.value}
                  size="sm"
                  className="min-w-0 px-3 text-xs"
                >
                  {item.label}
                </TabsTrigger>
              ))}
            </TabsList>
          }
          summary={
            stats && (
              <MetricStrip
                items={[
                  { label: '情景', value: stats.compartments.toLocaleString() },
                  { label: '群友', value: session.people_count.toLocaleString() },
                  { label: 'CORE', value: stats.active_core.toLocaleString() },
                  { label: 'BANTER', value: stats.active_banter.toLocaleString() },
                  { label: '群梗', value: `${stats.active_lore}/${config.max_group_lore}` },
                  { label: '待整理', value: stats.pending_candidates.toLocaleString() },
                ]}
              />
            )
          }
        />
        <DataBrowserLayout
          sidebar={
            <ChatScopeFilterPanel
              density="compact"
              title="群聊"
              titleMeta={`${sessions.length} 个`}
              items={sessions.map((item) => {
                const label = runtimeLabel(item)
                return {
                  id: item.session_id,
                  label: item.chat_name,
                  title: formatChatDisplayName(item.chat_name, item.account_id),
                  description: formatChatTargetLabel(item) || item.session_id,
                  descriptionTitle: item.session_id,
                  meta: item.stats.compartments.toLocaleString(),
                  trailing: label ? (
                    <StatusLight
                      status={label.startsWith('摘要失败') ? 'error' : 'mixed'}
                      label={label}
                    />
                  ) : undefined,
                }
              })}
              selectedItemId={sessionId}
              onItemSelect={(id) => setSelectedId(String(id))}
              emptyContent={
                <div className="text-muted-foreground px-2 py-6 text-center text-sm">
                  {sessionsQuery.isPending
                    ? '正在加载...'
                    : sessionsQuery.isError
                      ? '加载失败'
                      : '还没有群聊记忆'}
                </div>
              }
              collapsed={scopeCollapsed}
              onCollapsedChange={setScopeCollapsed}
              collapseLabel="折叠群聊列表"
              expandLabel="展开群聊列表"
              listClassName="max-h-64 lg:max-h-none"
            />
          }
        >
          <PageFrame className="flex min-h-0 flex-col overflow-hidden">
            {session ? (
              <>
                <div
                  data-browser-toolbar="true"
                  className="flex min-w-0 flex-wrap items-center gap-2"
                >
                  {SEARCHABLE.includes(tab) && (
                    <div className="relative min-w-40 flex-1">
                      <Search
                        aria-hidden="true"
                        className="text-muted-foreground pointer-events-none absolute top-1/2 left-3 z-10 h-4 w-4 -translate-y-1/2"
                      />
                      <Input
                        controlSize="sm"
                        aria-label="搜索"
                        placeholder={tab === 'people' ? '搜索群友或记忆' : '搜索'}
                        value={searchInput}
                        onChange={(event) => setSearchInput(event.target.value)}
                        className="pl-9"
                      />
                    </div>
                  )}
                  <div className="text-muted-foreground ml-auto flex items-center gap-3 text-xs tabular-nums">
                    {busyLabel && <span>{busyLabel}</span>}
                    <span title="上次整理">整理 {formatMemoryTime(session.last_dream_at)}</span>
                  </div>
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={session.runtime.buffered_messages === 0}
                    onClick={() => void flush(session.session_id)}
                    title="立即摘要缓冲消息"
                  >
                    <Send className="h-4 w-4" />
                    缓冲 {session.runtime.buffered_messages}/{config.window_max_messages}
                  </Button>
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={
                      dream.isPending || session.runtime.dreaming || stats?.pending_candidates === 0
                    }
                    onClick={() => dream.mutate(session.session_id)}
                  >
                    <Sparkles className="h-4 w-4" />
                    {dream.isPending ? '整理中' : '立即整理'}
                  </Button>
                  <DropdownMenu>
                    <DropdownMenuTrigger asChild>
                      <Button
                        variant="outline"
                        size="icon-sm"
                        aria-label="更多操作"
                        title="更多操作"
                      >
                        <MoreHorizontal className="h-4 w-4" />
                      </Button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="end">
                      <DropdownMenuItem
                        className="text-destructive"
                        onSelect={() => reset(session)}
                      >
                        <Trash2 className="mr-2 h-4 w-4" />
                        清空此群记忆
                      </DropdownMenuItem>
                    </DropdownMenuContent>
                  </DropdownMenu>
                </div>
                <div className="flex min-h-0 flex-1 flex-col p-3" key={session.session_id}>
                  <TabsContent value="people" className="mt-0 flex min-h-0 flex-1 flex-col">
                    <PeopleTab
                      sessionId={session.session_id}
                      search={search}
                      onForm={setFormRequest}
                      onConfirm={setConfirmRequest}
                    />
                  </TabsContent>
                  <TabsContent value="compartments" className="mt-0 flex min-h-0 flex-1 flex-col">
                    <CompartmentsTab
                      sessionId={session.session_id}
                      search={search}
                      onForm={setFormRequest}
                      onConfirm={setConfirmRequest}
                    />
                  </TabsContent>
                  <TabsContent value="lore" className="mt-0 flex min-h-0 flex-1 flex-col">
                    <LoreTab
                      sessionId={session.session_id}
                      search={search}
                      maxActive={config.max_group_lore}
                      onForm={setFormRequest}
                      onConfirm={setConfirmRequest}
                    />
                  </TabsContent>
                  <TabsContent value="candidates" className="mt-0 flex min-h-0 flex-1 flex-col">
                    <CandidatesTab sessionId={session.session_id} onForm={setFormRequest} />
                  </TabsContent>
                  <TabsContent value="recall" className="mt-0 flex min-h-0 flex-1 flex-col">
                    <RecallTab sessionId={session.session_id} />
                  </TabsContent>
                </div>
              </>
            ) : (
              <div className="text-muted-foreground flex min-h-48 flex-1 items-center justify-center text-sm">
                {sessionsQuery.isPending ? <ThinkingIllustration size="sm" /> : '暂无数据'}
              </div>
            )}
          </PageFrame>
        </DataBrowserLayout>
      </Tabs>

      <MemoryFormDialog request={formRequest} onClose={() => setFormRequest(null)} />
      <ConfirmDialog request={confirmRequest} onClose={() => setConfirmRequest(null)} />
    </div>
  )
}
