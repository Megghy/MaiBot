import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { APP_NAME, APP_VERSION } from '@/lib/version'

import { AboutTab } from '../AboutTab'

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}))

afterEach(() => cleanup())

describe('AboutTab', () => {
  it('展示精简后的应用名称、版本、许可证与仓库链接', () => {
    render(<AboutTab />)

    expect(screen.getByRole('heading', { name: APP_NAME })).toBeInTheDocument()
    expect(screen.getAllByText(`v${APP_VERSION}`).length).toBeGreaterThan(0)
    expect(screen.getByText('GPLv3')).toBeInTheDocument()
    expect(screen.getByText('Mai-with-u')).toBeInTheDocument()

    const githubLink = screen.getByRole('link', { name: /settings\.about\.visitGitHub/ })
    expect(githubLink).toHaveAttribute('href', 'https://github.com/Mai-with-u/MaiBot')
    expect(githubLink).toHaveAttribute('target', '_blank')
    expect(githubLink).toHaveAttribute('rel', 'noopener noreferrer')
  })
})
