import { useEffect, useState } from 'react'

import { Progress } from '@/components/ui/progress'
import {
  getExpressionVectorBuildProgress,
  type ExpressionVectorBuildProgress,
} from '@/lib/expression-api'

interface BuildProgressRow {
  label: string
  detail: string
  percent: number
}

function expressionRow(data: ExpressionVectorBuildProgress | null, error: boolean): BuildProgressRow {
  if (error) return { label: '表达库构建', detail: '状态获取失败', percent: 0 }
  if (!data) return { label: '表达库构建', detail: '正在读取状态', percent: 0 }

  const descriptions: Record<ExpressionVectorBuildProgress['status'], string> = {
    disabled: '表达向量模式未启用',
    unconfigured: '未配置嵌入模型',
    waiting_profile: '等待新模型标定',
    pending: `等待后台补建 · ${data.completed}/${data.total}`,
    running: `后台补建中 · ${data.completed}/${data.total}`,
    completed: `已完成 · ${data.completed}/${data.total}`,
  }
  return {
    label: '表达库构建',
    detail: descriptions[data.status],
    percent: data.status === 'disabled' || data.status === 'unconfigured' ? 0 : data.percent,
  }
}

function ProgressLine({ row }: { row: BuildProgressRow }) {
  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-center justify-between gap-x-3 text-xs">
        <span className="font-medium text-foreground">{row.label}</span>
        <span className="text-muted-foreground">{row.detail}</span>
      </div>
      <Progress value={row.percent} aria-label={row.label} className="h-2" />
    </div>
  )
}

export function EmbeddingBuildProgress() {
  const [expression, setExpression] = useState<ExpressionVectorBuildProgress | null>(null)
  const [expressionError, setExpressionError] = useState(false)

  useEffect(() => {
    let active = true
    let timer: ReturnType<typeof setTimeout> | undefined

    async function refresh() {
      try {
        const result = await getExpressionVectorBuildProgress()
        if (!active) return
        setExpression(result)
        setExpressionError(false)
      } catch {
        if (!active) return
        setExpressionError(true)
      }
      timer = setTimeout(refresh, 10_000)
    }

    void refresh()
    return () => {
      active = false
      if (timer) clearTimeout(timer)
    }
  }, [])

  return (
    <div className="space-y-4 border-t pt-4" aria-label="嵌入模型构建进度">
      <ProgressLine row={expressionRow(expression, expressionError)} />
    </div>
  )
}
