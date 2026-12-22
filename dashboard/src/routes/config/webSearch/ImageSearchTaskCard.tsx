import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { PageFrame } from '@/components/ui/surface'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'

import type { WebSearchConfig } from './types'

interface Props {
  config: WebSearchConfig
  selected: string
  onChange: (names: string[]) => void
  onAdd: () => void
  onEdit: (name: string) => void
  onSaveLimit: (limit: number) => void
}

export function ImageSearchTaskCard({
  config,
  selected,
  onChange,
  onAdd,
  onEdit,
  onSaveLimit,
}: Props) {
  const services = Object.keys(config.image_services)
  const [limitDraft, setLimitDraft] = useState(String(config.image_search_daily_limit))

  useEffect(() => {
    setLimitDraft(String(config.image_search_daily_limit))
  }, [config.image_search_daily_limit])

  const commitLimit = () => {
    const parsed = Number(limitDraft)
    const next = Number.isFinite(parsed) ? Math.max(0, Math.min(200, Math.floor(parsed))) : config.image_search_daily_limit
    setLimitDraft(String(next))
    if (next !== config.image_search_daily_limit) {
      onSaveLimit(next)
    }
  }

  return (
    <div className="space-y-3">
      <h4 className="text-base font-semibold sm:text-lg">以图搜图 (image_search)</h4>
      <PageFrame className="space-y-3 p-3">
        <Label htmlFor="image-search-task-service">搜图服务</Label>
        <div className="flex gap-2">
          <Select
            value={selected}
            onValueChange={(name) => onChange([name])}
            disabled={services.length === 0}
          >
            <SelectTrigger id="image-search-task-service" className="min-w-0 flex-1">
              <SelectValue placeholder="选择已添加的以图搜图服务" />
            </SelectTrigger>
            <SelectContent>
              {services.map((name) => (
                <SelectItem key={name} value={name}>
                  {name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {selected && (
            <>
              <Button variant="outline" onClick={() => onEdit(selected)}>
                编辑
              </Button>
              <Button variant="outline" onClick={() => onChange([])}>
                取消分配
              </Button>
            </>
          )}
        </div>
        <div className="flex items-center gap-3 pt-1">
          <Label htmlFor="image-search-daily-limit" className="shrink-0">
            单群每日上限
          </Label>
          <Input
            id="image-search-daily-limit"
            type="number"
            min={0}
            max={200}
            className="w-24"
            value={limitDraft}
            onChange={(event) => setLimitDraft(event.target.value)}
            onBlur={commitLimit}
            onKeyDown={(event) => {
              if (event.key === 'Enter') {
                commitLimit()
              }
            }}
          />
        </div>
        <Button variant="outline" onClick={onAdd}>
          添加以图搜图
        </Button>
      </PageFrame>
    </div>
  )
}
