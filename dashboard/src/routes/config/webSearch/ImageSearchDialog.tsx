import { useEffect, useState } from 'react'
import { Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogBody,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'

import type { ImageSearchAdapter, ImageSearchServiceConfig, WebSearchConfig } from './types'

interface Props {
  config: WebSearchConfig
  editingName: string | null
  assignedService: string
  onClose: () => void
  onSave: (config: WebSearchConfig) => Promise<void>
}

const ADAPTER_LABELS: Record<ImageSearchAdapter, string> = {
  serpapi_lens: 'SerpApi (Google Lens)',
  google_vision: 'Google Cloud Vision',
}

const DEFAULT_BASE_URLS: Record<ImageSearchAdapter, string> = {
  serpapi_lens: 'https://serpapi.com',
  google_vision: 'https://vision.googleapis.com',
}

export function ImageSearchDialog({ config, editingName, assignedService, onClose, onSave }: Props) {
  const initial = editingName ? config.image_services[editingName] : undefined
  const isAssigned = Boolean(editingName && assignedService === editingName)
  const [name, setName] = useState(editingName ?? '')
  const [service, setService] = useState<ImageSearchServiceConfig>({
    adapter: 'serpapi_lens',
    api_key: '',
    base_url: '',
    timeout: 45,
    hl: 'zh-cn',
    country: 'cn',
    fallback_bing: true,
    ...initial,
  })
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [confirmDelete, setConfirmDelete] = useState(false)

  useEffect(() => {
    setConfirmDelete(false)
  }, [editingName])

  const patch = (value: Partial<ImageSearchServiceConfig>) =>
    setService((current) => ({ ...current, ...value }))

  async function persist(next: WebSearchConfig) {
    setSaving(true)
    setError('')
    try {
      await onSave(next)
      onClose()
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '保存以图搜图服务失败')
    } finally {
      setSaving(false)
    }
  }

  function save() {
    const nextName = name.trim()
    if (!nextName) {
      setError('请填写服务名称')
      return
    }
    if (nextName !== editingName && Object.hasOwn(config.image_services, nextName)) {
      setError('服务名称已存在，请使用其他名称')
      return
    }
    if (!service.api_key?.trim()) {
      setError('请填写 API Key')
      return
    }
    if (!Number.isFinite(service.timeout) || service.timeout! <= 0 || service.timeout! > 180) {
      setError('超时时间应大于 0 且不超过 180 秒')
      return
    }
    if (service.base_url?.trim()) {
      try {
        const url = new URL(service.base_url.trim())
        if (
          !['http:', 'https:'].includes(url.protocol) ||
          url.username ||
          url.password ||
          url.search ||
          url.hash
        ) {
          throw new Error('invalid URL')
        }
      } catch {
        setError('API 地址须为 HTTP(S) 地址，不能包含用户名、密码、查询参数或片段')
        return
      }
    }
    const imageServices = Object.fromEntries(
      Object.entries(config.image_services).filter(([key]) => key !== editingName)
    )
    const cleaned: ImageSearchServiceConfig = {
      adapter: service.adapter,
      api_key: service.api_key.trim(),
      base_url: service.base_url?.trim() ?? '',
      timeout: service.timeout,
      hl: service.hl?.trim() || 'zh-cn',
      country: service.country?.trim() || 'cn',
      fallback_bing: Boolean(service.fallback_bing),
    }
    void persist({
      ...config,
      image_services: { ...imageServices, [nextName]: cleaned },
    })
  }

  function remove() {
    void persist({
      ...config,
      image_services: Object.fromEntries(
        Object.entries(config.image_services).filter(([key]) => key !== editingName)
      ),
    })
  }

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open && !saving) onClose()
      }}
    >
      <DialogContent className="sm:max-w-lg" preventOutsideClose>
        <DialogHeader>
          <DialogTitle>{editingName ? '编辑以图搜图' : '添加以图搜图'}</DialogTitle>
        </DialogHeader>
        <DialogBody viewportClassName="max-h-[65vh] pr-3">
          <div className="space-y-4">
            <div className="space-y-1.5">
              <Label htmlFor="image-search-name">服务名称</Label>
              <Input
                id="image-search-name"
                value={name}
                disabled={isAssigned}
                placeholder="例如 serpapi"
                onChange={(event) => setName(event.target.value)}
              />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="image-search-adapter">协议</Label>
              <Select
                value={service.adapter}
                onValueChange={(value) => patch({ adapter: value as ImageSearchAdapter })}
              >
                <SelectTrigger id="image-search-adapter">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {(Object.keys(ADAPTER_LABELS) as ImageSearchAdapter[]).map((adapter) => (
                    <SelectItem key={adapter} value={adapter}>
                      {ADAPTER_LABELS[adapter]}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="image-search-key">API Key</Label>
              <Input
                id="image-search-key"
                type="password"
                autoComplete="new-password"
                value={service.api_key ?? ''}
                onChange={(event) => patch({ api_key: event.target.value })}
              />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="image-search-url">API 地址</Label>
              <Input
                id="image-search-url"
                value={service.base_url ?? ''}
                placeholder={DEFAULT_BASE_URLS[service.adapter]}
                onChange={(event) => patch({ base_url: event.target.value })}
              />
            </div>
            <div className="grid grid-cols-3 gap-3">
              <div className="space-y-1.5">
                <Label htmlFor="image-search-timeout">超时（秒）</Label>
                <Input
                  id="image-search-timeout"
                  type="number"
                  min={1}
                  max={180}
                  value={service.timeout ?? 45}
                  onChange={(event) => patch({ timeout: Number(event.target.value) })}
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="image-search-hl">语言 (hl)</Label>
                <Input
                  id="image-search-hl"
                  value={service.hl ?? 'zh-cn'}
                  onChange={(event) => patch({ hl: event.target.value })}
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="image-search-country">地区 (country)</Label>
                <Input
                  id="image-search-country"
                  value={service.country ?? 'cn'}
                  onChange={(event) => patch({ country: event.target.value })}
                />
              </div>
            </div>
            {service.adapter === 'serpapi_lens' && (
              <div className="flex items-center justify-between rounded-md border px-3 py-2">
                <Label htmlFor="image-search-fallback-bing" className="cursor-pointer">
                  Google Lens 无结果时回退 Bing
                </Label>
                <Switch
                  id="image-search-fallback-bing"
                  checked={Boolean(service.fallback_bing)}
                  onCheckedChange={(checked) => patch({ fallback_bing: checked })}
                />
              </div>
            )}
            {error && <p className="text-destructive text-sm">{error}</p>}
          </div>
        </DialogBody>
        <DialogFooter className="gap-2 sm:justify-between">
          <div>
            {editingName && !isAssigned && (
              <Button
                type="button"
                variant={confirmDelete ? 'destructive' : 'outline'}
                disabled={saving}
                onClick={() => (confirmDelete ? remove() : setConfirmDelete(true))}
              >
                {confirmDelete ? '确认删除' : '删除'}
              </Button>
            )}
          </div>
          <div className="flex gap-2">
            <Button type="button" variant="outline" disabled={saving} onClick={onClose}>
              取消
            </Button>
            <Button type="button" disabled={saving} onClick={save}>
              {saving && <Loader2 className="h-4 w-4 animate-spin" />}
              保存
            </Button>
          </div>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
