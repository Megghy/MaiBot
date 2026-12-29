import type { ReactNode } from 'react'
import type { TaskConfig } from '../../types'

import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { TaskConfigCard } from '../TaskConfigCard'

vi.mock('@/components/ui/multi-select', () => ({
  MultiSelect: ({
    selected,
    singleSelect,
  }: {
    selected: string[]
    singleSelect?: boolean
  }) => (
    <div
      data-testid="multi-select"
      data-selected={selected.join(',')}
      data-single-select={singleSelect ? 'true' : 'false'}
    />
  ),
}))

vi.mock('@/components/ui/slider', () => ({
  Slider: ({ value }: { value: number[] }) => (
    <button type="button" data-testid="temperature-slider">
      {value[0]}
    </button>
  ),
}))

vi.mock('@/components/ui/select', () => ({
  Select: ({ children, value }: { children: ReactNode; value: string }) => (
    <div data-testid="select-root" data-value={value}>
      {children}
    </div>
  ),
  SelectTrigger: ({ children, ...props }: { children: ReactNode }) => <div {...props}>{children}</div>,
  SelectValue: () => <span>当前选项</span>,
  SelectContent: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  SelectItem: ({ children }: { children: ReactNode }) => <div>{children}</div>,
}))

const baseTask: TaskConfig = {
  model_list: ['alpha'],
  temperature: 0.7,
  max_tokens: 4096,
  selection_strategy: 'balance',
}

afterEach(() => cleanup())

describe('TaskConfigCard 缺口', () => {
  it('缺省字段回落到空模型列表与 balance，未选模型时不展开参数面板', () => {
    render(
      <TaskConfigCard
        title="缺省任务"
        description="默认值"
        taskConfig={{} as TaskConfig}
        modelNames={[]}
        onChange={vi.fn()}
      />
    )

    expect(screen.getByTestId('multi-select')).toHaveAttribute('data-selected', '')
    expect(screen.queryByLabelText('温度')).toBeNull()
    expect(screen.getByTestId('select-root')).toHaveAttribute('data-value', 'balance')
  })

  it('多模型任务展示序号回退链（1 主力 → 2 备选）与思考档位徽标', () => {
    render(
      <TaskConfigCard
        title="回复模型"
        description="回退链"
        taskConfig={{
          model_list: ['gpt-pro', 'deepseek-chat'],
          selection_strategy: 'sequential',
        }}
        modelNames={['gpt-pro', 'deepseek-chat']}
        models={[
          {
            name: 'gpt-pro',
            model_identifier: 'gpt-pro',
            model_type: 'llm',
            api_provider: 'openai',
            price_in: 1,
            price_out: 2,
            extra_params: { reasoning_effort: 'high' },
          },
          {
            name: 'deepseek-chat',
            model_identifier: 'deepseek-chat',
            model_type: 'llm',
            api_provider: 'deepseek',
            price_in: 1,
            price_out: 2,
            extra_params: { enable_thinking: false },
          },
        ]}
        onChange={vi.fn()}
      />
    )

    expect(screen.getByText('主力')).toBeInTheDocument()
    expect(screen.getByText('备选')).toBeInTheDocument()
    expect(screen.getByText('思考·高')).toBeInTheDocument()
    expect(screen.getByText('关闭思考')).toBeInTheDocument()
  })

  it('温度非法值被忽略，越界值被钳制到 0 和 2', () => {
    const onChange = vi.fn()
    render(
      <TaskConfigCard
        title="温度任务"
        description="钳制"
        taskConfig={baseTask}
        modelNames={[]}
        onChange={onChange}
      />
    )

    const input = screen.getByLabelText('温度')
    fireEvent.change(input, { target: { value: 'abc' } })
    expect(onChange).not.toHaveBeenCalled()

    fireEvent.change(input, { target: { value: '-1' } })
    expect(onChange).toHaveBeenCalledWith('temperature', 0)

    fireEvent.change(input, { target: { value: '2.4' } })
    expect(onChange).toHaveBeenCalledWith('temperature', 2)
  })

  it('高级模式、单选、导览标记与硬超时缺省值/非法值', () => {
    const onChange = vi.fn()
    render(
      <TaskConfigCard
        title="嵌入任务"
        description="高级"
        taskConfig={baseTask}
        modelNames={['alpha']}
        onChange={onChange}
        advanced
        singleModel
        dataTour="embedding-models"
        showAdvancedSettings
      />
    )

    // 单选模型任务改用下拉单选，不再渲染多选标签列表（索引 0 为选择策略，索引 1 为模型单选）
    expect(screen.queryByTestId('multi-select')).toBeNull()
    expect(screen.getAllByTestId('select-root')[1]).toHaveAttribute('data-value', 'alpha')
    expect(document.querySelector('[data-tour="embedding-models"]')).not.toBeNull()

    // 硬超时缺省时不预填，输入框为空、由 placeholder 提示后端默认值 240 秒
    const timeoutInput = screen.getByPlaceholderText('240') as HTMLInputElement
    expect(timeoutInput.value).toBe('')

    fireEvent.change(timeoutInput, { target: { value: 'abc' } })
    fireEvent.change(timeoutInput, { target: { value: '' } })
    expect(onChange).not.toHaveBeenCalled()
  })

  it('硬超时已配置时输入框回显配置值', () => {
    render(
      <TaskConfigCard
        title="嵌入任务"
        description="回显"
        taskConfig={{ ...baseTask, hard_timeout: 15 }}
        modelNames={['alpha']}
        onChange={vi.fn()}
        advanced
        showAdvancedSettings
      />
    )

    expect(screen.getByDisplayValue('15')).toBeInTheDocument()
  })
})
