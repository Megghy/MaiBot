import { beforeAll, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import { BotPlatformAccountsHook, MultipleReplyStyleHook } from '../complexFieldHooks'
import { createJsonFieldHook } from '../JsonFieldHookFactory'
import { createListItemEditorHook } from '../ListItemEditorHookFactory'
import * as botAccountsApi from '@/lib/bot-accounts-api'
import type { FieldSchema } from '@/types/config-schema'

vi.mock('@/lib/bot-accounts-api', () => ({
  getDiscoveredBotAccounts: vi.fn(),
  deleteDiscoveredBotAccount: vi.fn(),
  setDiscoveredBotAccountDisabled: vi.fn(),
}))

const advancedSchema: FieldSchema = {
  name: 'advanced_field',
  type: 'array',
  label: 'Advanced field',
  description: 'Advanced field description',
  required: false,
  advanced: true,
}

describe('custom bot config hooks', () => {
  beforeAll(() => {
    Object.defineProperty(HTMLElement.prototype, 'hasPointerCapture', {
      configurable: true,
      value: vi.fn(() => false),
    })
    Object.defineProperty(HTMLElement.prototype, 'setPointerCapture', {
      configurable: true,
      value: vi.fn(),
    })
    Object.defineProperty(HTMLElement.prototype, 'releasePointerCapture', {
      configurable: true,
      value: vi.fn(),
    })
    Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', {
      configurable: true,
      value: vi.fn(),
    })
  })

  it('colors string-list hook titles for advanced fields', () => {
    const { container } = render(
      <MultipleReplyStyleHook
        fieldPath="personality.multiple_reply_style"
        onChange={vi.fn()}
        schema={advancedSchema}
        value={[]}
      />,
    )

    expect(container.querySelector('label')).toHaveClass('text-sky-700')
  })

  it('colors list-editor hook titles for advanced fields', () => {
    const ListHook = createListItemEditorHook({ addLabel: 'Add item' })

    const { getByText } = render(
      <ListHook
        fieldPath="advanced.items"
        onChange={vi.fn()}
        schema={advancedSchema}
        nestedSchema={{
          className: 'AdvancedItem',
          classDoc: 'Advanced item',
          fields: [],
        }}
        value={[]}
      />,
    )

    expect(getByText('Advanced field')).toHaveClass('text-sky-700')
  })

  it('colors JSON hook titles for advanced fields', () => {
    const JsonHook = createJsonFieldHook({
      emptyValue: [],
      helperText: 'Edit JSON.',
      placeholder: '[]',
    })

    const { getByText } = render(
      <JsonHook
        fieldPath="advanced.json"
        onChange={vi.fn()}
        schema={advancedSchema}
        value={[]}
      />,
    )

    expect(getByText('Advanced field')).toHaveClass('text-sky-700')
  })

  it('shows discovered adapter accounts and keeps fallback fields editable', async () => {
    vi.mocked(botAccountsApi.getDiscoveredBotAccounts).mockResolvedValue([
      {
        id: 1,
        platform: 'qq',
        account_id: 'bot-1',
        disabled: false,
        first_seen_at: '2026-08-08T08:00:00',
        last_seen_at: '2026-08-08T09:00:00',
        disabled_at: null,
        last_source: 'ready',
        last_adapter_id: 'adapter-1',
        last_plugin_id: 'plugin-1',
        last_gateway_name: 'gateway-1',
        online: true,
      },
    ])
    vi.mocked(botAccountsApi.deleteDiscoveredBotAccount).mockResolvedValue(undefined)
    const onParentChange = vi.fn()

    render(
      <BotPlatformAccountsHook
        fieldPath="bot.platform"
        onChange={vi.fn()}
        onParentChange={onParentChange}
        parentValues={{ qq_account: 'fallback-qq', platforms: ['wx:fallback-wx'] }}
        schema={advancedSchema}
        value="qq"
      />,
    )

    expect(await screen.findByText('bot-1')).toBeInTheDocument()
    expect(screen.getByText('在线')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '备用平台账号' })).toHaveAttribute(
      'aria-expanded',
      'false',
    )
    expect(screen.queryByDisplayValue('fallback-qq')).not.toBeInTheDocument()
    expect(screen.queryByDisplayValue('fallback-wx')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '添加平台' })).not.toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: '备用平台账号' }))
    expect(screen.getByText('fallback-qq')).toBeInTheDocument()
    expect(screen.getByText('fallback-wx')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '编辑主账号' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '添加平台' })).toBeInTheDocument()

    expect(screen.queryByText(/禁用只影响/)).not.toBeInTheDocument()
    expect(screen.queryByText(/这些配置不会写入/)).not.toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: '删除账号' }))
    await waitFor(() => expect(botAccountsApi.deleteDiscoveredBotAccount).toHaveBeenCalledWith(1))
    await waitFor(() => expect(screen.queryByText('bot-1')).not.toBeInTheDocument())
    expect(screen.queryByRole('button', { name: '已排除账号 1' })).not.toBeInTheDocument()
  })
})
