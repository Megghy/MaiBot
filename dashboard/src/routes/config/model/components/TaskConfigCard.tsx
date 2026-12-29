/**
 * 任务配置卡片组件
 */
import React, { useMemo } from 'react'
import { ChevronRight, Info, Sparkles, X } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { PageFrame } from '@/components/ui/surface'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'
import { MultiSelect } from '@/components/ui/multi-select'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from '@/components/ui/tooltip'
import { cn } from '@/lib/utils'

import { getModelThinkingBadge } from '../thinkingFormats'
import type { ModelInfo, TaskConfig } from '../types'

interface TaskConfigCardProps {
  title: string
  description: string
  taskConfig: TaskConfig
  modelNames: string[]
  /** 可选完整模型列表，用于渲染思考档位/开关徽标 */
  models?: ModelInfo[]
  onChange: (field: keyof TaskConfig, value: string[] | number | string) => void
  hideTemperature?: boolean
  hideMaxTokens?: boolean
  /** 嵌入类任务不提供选择策略：向量空间必须保持一致 */
  hideSelectionStrategy?: boolean
  advanced?: boolean
  showAdvancedSettings?: boolean
  dataTour?: string
  /** 单选模型任务（如嵌入模型）用下拉单选替代多选标签列表 */
  singleModel?: boolean
  modelContent?: React.ReactNode
}

const selectionStrategyOptions = [
  {
    value: 'balance',
    label: '负载均衡',
    description: '优先选择当前使用次数较少的模型，适合多个同类模型共同承担请求。',
  },
  {
    value: 'random',
    label: '随机选择',
    description: '每次请求从模型列表中随机选择一个模型，适合简单分散请求。',
  },
  {
    value: 'sequential',
    label: '按顺序优先',
    description: '优先使用模型列表中靠前的模型，前面的模型不可用时再尝试后面的模型。',
  },
]

function clampTemperature(value: number): number {
  return Math.min(2, Math.max(0, value))
}

export const TaskConfigCard = React.memo(function TaskConfigCard({
  title,
  description,
  taskConfig,
  modelNames,
  models = [],
  onChange,
  hideTemperature = false,
  hideMaxTokens = false,
  hideSelectionStrategy = false,
  dataTour,
  singleModel = false,
  modelContent,
}: TaskConfigCardProps) {
  const temperatureInputId = React.useId()
  const timeoutInputId = React.useId()
  const selectedModels = taskConfig.model_list || []
  const selectedModel = selectedModels[0] ?? ''
  const modelsByName = useMemo(
    () => new Map(models.map((model) => [model.name, model])),
    [models]
  )

  const handleModelChange = (values: string[]) => {
    onChange('model_list', values)
  }

  return (
    <div className="@container shrink-0 space-y-3">
      <div className="flex min-w-0 flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between sm:gap-3">
        <h4 className="flex-none text-base font-semibold whitespace-nowrap sm:text-lg">{title}</h4>
        <p className="text-muted-foreground min-w-0 text-xs leading-relaxed sm:flex-1 sm:truncate sm:text-right sm:text-sm">
          {description}
        </p>
      </div>

      <PageFrame
        className={`grid grid-cols-1 gap-x-4 gap-y-2 p-3 ${!hideSelectionStrategy ? '@[28rem]:grid-cols-[minmax(0,1fr)_13rem]' : ''}`}
        aria-label="模型"
      >
        <div className="contents">
          <h5 className="self-center text-sm font-semibold @[28rem]:col-start-1 @[28rem]:row-start-1">
            模型
          </h5>
          {/* 模型选择策略 */}
          {!hideSelectionStrategy && (
            <div className="order-1 flex min-w-0 flex-col gap-2 @[28rem]:order-none @[28rem]:col-start-2 @[28rem]:row-span-2 @[28rem]:row-start-1 @[28rem]:grid @[28rem]:grid-rows-subgrid">
              <Label className="self-start whitespace-nowrap @[28rem]:self-center">选择策略</Label>
              <Select
                value={taskConfig.selection_strategy ?? 'balance'}
                onValueChange={(value) => onChange('selection_strategy', value)}
              >
                <SelectTrigger controlSize="sm" className="w-full min-w-0 @[28rem]:h-full">
                  <SelectValue placeholder="选择模型选择策略" />
                </SelectTrigger>
                <SelectContent>
                  <TooltipProvider delayDuration={150}>
                    {selectionStrategyOptions.map((option) => (
                      <Tooltip key={option.value}>
                        <TooltipTrigger asChild>
                          <SelectItem value={option.value} title={option.description}>
                            {option.label}
                          </SelectItem>
                        </TooltipTrigger>
                        <TooltipContent
                          side="right"
                          align="center"
                          className="bg-background text-foreground max-w-72 border shadow-lg"
                        >
                          {option.description}
                        </TooltipContent>
                      </Tooltip>
                    ))}
                  </TooltipProvider>
                </SelectContent>
              </Select>
            </div>
          )}
        </div>
        {/* 模型列表 */}
        <div
          className="min-w-0 space-y-2 @[28rem]:col-start-1 @[28rem]:row-start-2"
          data-tour={dataTour}
        >
          {singleModel ? (
            <div className="flex min-w-0 items-center gap-2">
              <Select
                value={selectedModel}
                onValueChange={(value) => onChange('model_list', [value])}
              >
                <SelectTrigger controlSize="sm" className="min-w-0 flex-1">
                  <SelectValue placeholder="选择模型..." />
                </SelectTrigger>
                <SelectContent>
                  {modelNames.map((name) => (
                    <SelectItem key={name} value={name}>
                      {name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              {selectedModel && (
                <Button
                  type="button"
                  size="icon"
                  variant="ghost"
                  className="text-muted-foreground hover:text-destructive h-8 w-8 flex-none"
                  aria-label="清除已选模型"
                  onClick={() => onChange('model_list', [])}
                >
                  <X className="h-4 w-4" />
                </Button>
              )}
            </div>
          ) : (
            <MultiSelect
              options={modelNames.map((name) => ({ label: name, value: name }))}
              selected={selectedModels}
              onChange={handleModelChange}
              placeholder="选择模型..."
              emptyText="暂无可用模型"
              compact
            />
          )}
          {/* 模型回退链与思考档位可视化条 */}
          {!singleModel && selectedModels.length > 0 && (
            <div
              data-task-fallback-chain="true"
              className="flex flex-wrap items-center gap-1.5 pt-0.5"
            >
              {selectedModels.map((modelName, index) => {
                const model = modelsByName.get(modelName)
                const thinkingBadge = getModelThinkingBadge(model?.extra_params)
                const isPrimary = index === 0
                return (
                  <React.Fragment key={`${modelName}-${index}`}>
                    {index > 0 && (
                      <ChevronRight
                        aria-hidden="true"
                        className="text-muted-foreground/60 h-3.5 w-3.5 shrink-0"
                      />
                    )}
                    <div
                      className={cn(
                        'inline-flex max-w-full items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs',
                        isPrimary
                          ? 'border-primary/35 bg-primary/8 text-foreground'
                          : 'border-border/80 bg-muted/40 text-muted-foreground'
                      )}
                    >
                      <span
                        className={cn(
                          'inline-flex h-4 min-w-4 shrink-0 items-center justify-center rounded-full px-1 text-[10px] font-semibold tabular-nums',
                          isPrimary
                            ? 'bg-primary text-primary-foreground'
                            : 'bg-muted-foreground/20 text-foreground'
                        )}
                      >
                        {index + 1}
                      </span>
                      <span className="truncate font-medium">{modelName}</span>
                      <span className="text-[10px] opacity-70">{isPrimary ? '主力' : '备选'}</span>
                      {thinkingBadge && (
                        <Badge
                          variant="outline"
                          className={cn(
                            'h-4 shrink-0 gap-0.5 px-1 py-0 text-[10px] font-normal',
                            thinkingBadge.disabled
                              ? 'text-muted-foreground'
                              : 'border-violet-500/35 bg-violet-500/10 text-violet-700 dark:text-violet-300'
                          )}
                        >
                          {!thinkingBadge.disabled && <Sparkles className="h-2.5 w-2.5" />}
                          {thinkingBadge.label}
                        </Badge>
                      )}
                    </div>
                  </React.Fragment>
                )
              })}
            </div>
          )}
          {modelContent}
        </div>
      </PageFrame>

      {/* 推理参数 */}
      {selectedModels.length > 0 && (
        <PageFrame aria-label="参数">
          <div className="bg-muted/40 border-b px-3 py-2">
            <h5 className="text-sm font-semibold">参数</h5>
          </div>
          {/* 按配置区实际宽度排布，并共享标题、控件两行，避免说明图标撑高单列标题。 */}
          <div
            className={`grid gap-3 p-3 ${hideTemperature && hideMaxTokens ? 'grid-cols-1' : 'grid-cols-2'} ${!hideTemperature && !hideMaxTokens ? '@[30rem]:grid-cols-3' : ''}`}
          >
            {!hideTemperature && (
              <div
                className={`row-span-2 grid min-w-0 grid-rows-subgrid gap-2 ${!hideMaxTokens ? 'col-span-2 @[30rem]:col-span-1' : ''}`}
              >
                <Label htmlFor={temperatureInputId} className="self-center whitespace-nowrap">
                  温度
                </Label>
                <Input
                  controlSize="sm"
                  id={temperatureInputId}
                  type="number"
                  value={taskConfig.temperature ?? 0.7}
                  onChange={(e) => {
                    const value = parseFloat(e.target.value)
                    if (!isNaN(value)) {
                      onChange('temperature', clampTemperature(value))
                    }
                  }}
                  min={0}
                  max={2}
                  step={0.1}
                  className="w-full min-w-0 text-sm tabular-nums sm:hidden"
                />
                <Slider
                  value={[taskConfig.temperature ?? 0.7]}
                  onValueChange={(values) => onChange('temperature', values[0])}
                  min={0}
                  max={2}
                  step={0.1}
                  className="hidden min-h-9 min-w-0 sm:flex"
                  variant="value"
                  valueFormat="fixed-1"
                />
              </div>
            )}

            {!hideMaxTokens && (
              <div className="row-span-2 grid min-w-0 grid-rows-subgrid gap-2">
                <Label className="self-center whitespace-nowrap">最大 Token</Label>
                <Input
                  controlSize="sm"
                  type="number"
                  step="1"
                  min="1"
                  value={taskConfig.max_tokens ?? 4096}
                  onChange={(e) => onChange('max_tokens', parseInt(e.target.value))}
                  className="min-w-0 tabular-nums"
                />
              </div>
            )}

            <div className="row-span-2 grid min-w-0 grid-rows-subgrid gap-2">
              <div className="flex shrink-0 items-center gap-1.5">
                <Label htmlFor={timeoutInputId} className="whitespace-nowrap">
                  时间上限 (秒)
                </Label>
                <TooltipProvider delayDuration={150}>
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <Info className="text-muted-foreground h-3.5 w-3.5 cursor-help" />
                    </TooltipTrigger>
                    <TooltipContent side="top" align="start" className="max-w-64">
                      到达此时间会取消本次模型调用，并尝试使用任务中的下一个模型。默认值：240 秒。
                    </TooltipContent>
                  </Tooltip>
                </TooltipProvider>
              </div>
              <Input
                controlSize="sm"
                id={timeoutInputId}
                type="number"
                step="1"
                min="1"
                value={taskConfig.hard_timeout ?? ''}
                onChange={(e) => {
                  const value = parseInt(e.target.value)
                  if (!isNaN(value) && value >= 1) {
                    onChange('hard_timeout', value)
                  }
                }}
                placeholder="240"
                className="min-w-0 tabular-nums"
              />
            </div>
          </div>
        </PageFrame>
      )}
    </div>
  )
})
