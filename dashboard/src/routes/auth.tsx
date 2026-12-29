import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate } from '@tanstack/react-router'
import { useTranslation } from 'react-i18next'

import {
  AlertCircle,
  FileText,
  HelpCircle,
  Key,
  Lock,
  Moon,
  Sun,
  Terminal,
} from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { useTheme } from '@/components/use-theme'

import { checkAuthStatus } from '@/lib/auth'
import { authApi } from '@/lib/http'
import { cn } from '@/lib/utils'
import { APP_FULL_NAME } from '@/lib/version'

function createGearPath(teeth: number, outerRadius: number, rootRadius: number) {
  const toothAngle = (Math.PI * 2) / teeth
  const points = Array.from({ length: teeth }, (_, index) => {
    const centerAngle = index * toothAngle - Math.PI / 2
    const rootHalfWidth = toothAngle * 0.5
    const topHalfWidth = toothAngle * 0.22

    return [
      { angle: centerAngle - rootHalfWidth, radius: rootRadius },
      { angle: centerAngle - topHalfWidth, radius: outerRadius },
      { angle: centerAngle + topHalfWidth, radius: outerRadius },
      { angle: centerAngle + rootHalfWidth, radius: rootRadius },
    ]
  })
    .flat()
    .map(({ angle, radius }) => ({
      x: 50 + Math.cos(angle) * radius,
      y: 50 + Math.sin(angle) * radius,
    }))

  return (
    points
      .map((point, index) => `${index === 0 ? 'M' : 'L'} ${point.x.toFixed(2)} ${point.y.toFixed(2)}`)
      .join(' ') + ' Z'
  )
}

const AUTH_GEAR_PATH = createGearPath(28, 48, 38)

function AuthRetroGears() {
  return (
    <div className="auth-retro-gears" aria-hidden="true">
      <svg className="auth-retro-gear auth-retro-gear--primary" viewBox="0 0 100 100" focusable="false">
        <path className="auth-retro-gear__body" d={AUTH_GEAR_PATH} />
        <circle className="auth-retro-gear__ring" cx="50" cy="50" r="31" />
        <circle className="auth-retro-gear__ring auth-retro-gear__ring--inner" cx="50" cy="50" r="13" />
        <circle className="auth-retro-gear__cutout" cx="50" cy="50" r="8" />
      </svg>
      <svg className="auth-retro-gear auth-retro-gear--secondary" viewBox="0 0 100 100" focusable="false">
        <path className="auth-retro-gear__body" d={AUTH_GEAR_PATH} />
        <circle className="auth-retro-gear__ring" cx="50" cy="50" r="29" />
        <circle className="auth-retro-gear__ring auth-retro-gear__ring--inner" cx="50" cy="50" r="12" />
        <circle className="auth-retro-gear__cutout" cx="50" cy="50" r="7" />
      </svg>
    </div>
  )
}

export function AuthPage() {
  const [token, setToken] = useState('')
  const [isValidating, setIsValidating] = useState(false)
  const [error, setError] = useState('')
  const [checkingAuth, setCheckingAuth] = useState(true)
  const navigate = useNavigate()
  const { t } = useTranslation()
  const { theme, setTheme, themeConfig } = useTheme()
  const showRetroGears = themeConfig.dashboardStyle === 'future-retro'
  const urlTokenHandledRef = useRef(false)
  const tokenAutofocusedRef = useRef(false)

  const extractUrlToken = useCallback((): string => {
    if (typeof window === 'undefined') return ''
    const fromQuery = new URLSearchParams(window.location.search).get('token')
    if (fromQuery && fromQuery.trim()) return fromQuery.trim()
    const rawHash = window.location.hash.replace(/^#/, '')
    if (!rawHash) return ''
    const queryIdx = rawHash.indexOf('?')
    const hashQuery = queryIdx >= 0 ? rawHash.slice(queryIdx + 1) : rawHash
    const fromHash = new URLSearchParams(hashQuery).get('token')
    return fromHash && fromHash.trim() ? fromHash.trim() : ''
  }, [])

  const stripTokenFromUrl = useCallback(() => {
    if (typeof window === 'undefined') return
    try {
      const url = new URL(window.location.href)
      let changed = false
      if (url.searchParams.has('token')) {
        url.searchParams.delete('token')
        changed = true
      }
      const rawHash = url.hash.replace(/^#/, '')
      if (rawHash) {
        const queryIdx = rawHash.indexOf('?')
        if (queryIdx >= 0) {
          const path = rawHash.slice(0, queryIdx)
          const hashParams = new URLSearchParams(rawHash.slice(queryIdx + 1))
          if (hashParams.has('token')) {
            hashParams.delete('token')
            const next = hashParams.toString()
            url.hash = next ? `#${path}?${next}` : `#${path}`
            changed = true
          }
        } else if (/^token=/.test(rawHash)) {
          url.hash = ''
          changed = true
        }
      }
      if (changed) {
        window.history.replaceState(null, '', url.toString())
      }
    } catch {
      // 忽略 URL 解析异常
    }
  }, [])

  const actualTheme =
    theme === 'system'
      ? window.matchMedia('(prefers-color-scheme: dark)').matches
        ? 'dark'
        : 'light'
      : theme

  const toggleTheme = () => {
    setTheme(actualTheme === 'dark' ? 'light' : 'dark')
  }

  const verifyToken = useCallback(
    async (rawToken: string): Promise<boolean> => {
      const trimmed = rawToken.trim()
      setError('')

      if (!trimmed) {
        setError(t('auth.tokenRequired'))
        return false
      }

      setIsValidating(true)
      try {
        const data = await authApi.post<{
          valid: boolean
          message?: string
        }>('/api/webui/auth/verify', {
          body: { token: trimmed },
          errorMessage: t('auth.verifyFailed'),
        })

        if (data.valid) {
          await new Promise((resolve) => setTimeout(resolve, 100))
          await checkAuthStatus()
          navigate({ to: '/' })
          return true
        }

        console.error('Token 验证失败:', data.message)
        setError(data.message || t('auth.verifyFailed'))
        return false
      } catch (err) {
        console.error('Token 验证错误:', err)
        setError(err instanceof Error ? err.message : t('auth.connFailed'))
        return false
      } finally {
        setIsValidating(false)
      }
    },
    [navigate, t]
  )

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    await verifyToken(token)
  }

  useEffect(() => {
    const verifyAuth = async () => {
      try {
        const isAuth = await checkAuthStatus()
        if (isAuth) {
          stripTokenFromUrl()
          navigate({ to: '/' })
          return
        }

        const urlToken = extractUrlToken()
        if (urlToken && !urlTokenHandledRef.current) {
          urlTokenHandledRef.current = true
          stripTokenFromUrl()
          setToken(urlToken)
          void verifyToken(urlToken)
        }
      } catch {
        // 保持在登录页
      } finally {
        setCheckingAuth(false)
      }
    }
    void verifyAuth()
  }, [navigate, extractUrlToken, stripTokenFromUrl, verifyToken])

  if (checkingAuth) {
    return (
      <div
        data-auth-page="true"
        className="bg-background relative isolate flex min-h-screen items-center justify-center overflow-hidden p-4"
      >
        {showRetroGears && <AuthRetroGears />}
        <div className="text-muted-foreground">{t('auth.checkingAuth')}</div>
      </div>
    )
  }

  return (
    <div
      data-auth-page="true"
      className="bg-background relative isolate flex min-h-screen items-center justify-center overflow-hidden p-4"
    >
      {showRetroGears && <AuthRetroGears />}

      <Card className="border-border/50 bg-card/85 relative z-10 w-full max-w-md shadow-xl backdrop-blur-xl">
        <button
          type="button"
          data-auth-theme-toggle="true"
          onClick={toggleTheme}
          className="hover:bg-accent text-foreground absolute top-4 right-4 z-10 rounded-lg p-2 transition-colors"
          title={actualTheme === 'dark' ? t('auth.switchToLight') : t('auth.switchToDark')}
        >
          {actualTheme === 'dark' ? (
            <Sun className="h-5 w-5" strokeWidth={2.5} fill="none" />
          ) : (
            <Moon className="h-5 w-5" strokeWidth={2.5} fill="none" />
          )}
        </button>

        <CardHeader className="pr-16 pb-4 text-left">
          <CardTitle className="text-2xl font-bold tracking-tight">{t('auth.welcome')}</CardTitle>
        </CardHeader>

        <CardContent>
          <form onSubmit={handleSubmit} className="space-y-4">
            <div className="relative">
              <Key
                className="text-muted-foreground absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2"
                strokeWidth={2}
                fill="none"
              />
              <Input
                id="token"
                aria-label="Access Token"
                type="password"
                placeholder={t('auth.tokenPlaceholder')}
                value={token}
                onChange={(e) => setToken(e.target.value)}
                className={cn('pl-10', error && 'border-red-500 focus-visible:ring-red-500')}
                disabled={isValidating}
                ref={(element) => {
                  if (element && !tokenAutofocusedRef.current) {
                    tokenAutofocusedRef.current = true
                    element.focus()
                  }
                }}
                autoComplete="off"
                aria-invalid={error ? true : undefined}
                aria-describedby={error ? 'token-error' : undefined}
              />
            </div>

            {error && (
              <div
                id="token-error"
                role="alert"
                className="flex items-center gap-2 rounded-md bg-red-50 p-3 text-sm text-red-600 dark:bg-red-950/50 dark:text-red-400"
              >
                <AlertCircle className="h-4 w-4 flex-shrink-0" strokeWidth={2} fill="none" />
                <span>{error}</span>
              </div>
            )}

            <Button type="submit" className="w-full" disabled={isValidating}>
              {isValidating ? (
                <>
                  <div className="mr-2 h-4 w-4 animate-spin rounded-full border-2 border-current border-t-transparent" />
                  {t('auth.verifyingLabel')}
                </>
              ) : (
                t('auth.verifyEnter')
              )}
            </Button>

            <Dialog>
              <DialogTrigger asChild>
                <button
                  type="button"
                  className="text-primary hover:text-primary/80 flex w-full items-center justify-start gap-1 text-left text-xs underline-offset-4 transition-colors hover:underline"
                >
                  <HelpCircle className="h-3.5 w-3.5" strokeWidth={2} fill="none" />
                  {t('auth.helpLink')}
                </button>
              </DialogTrigger>
              <DialogContent className="sm:max-w-md">
                <DialogHeader>
                  <DialogTitle className="flex items-center gap-2">
                    <Lock className="text-primary h-5 w-5" strokeWidth={2} fill="none" />
                    {t('auth.helpTitle')}
                  </DialogTitle>
                </DialogHeader>

                <div className="space-y-4">
                  <div className="bg-muted/50 space-y-2 rounded-lg border p-4">
                    <div className="flex items-start gap-3">
                      <Terminal
                        className="text-primary mt-0.5 h-5 w-5 flex-shrink-0"
                        strokeWidth={2}
                        fill="none"
                      />
                      <div className="flex-1 space-y-2">
                        <h4 className="text-sm font-semibold">{t('auth.method1Title')}</h4>
                        <p className="text-muted-foreground text-sm">{t('auth.method1Desc')}</p>
                        <div className="bg-background rounded p-2 font-mono text-xs">
                          <p className="text-muted-foreground">{t('auth.method1Example1')}</p>
                          <p className="text-muted-foreground">{t('auth.method1Example2')}</p>
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="bg-muted/50 space-y-2 rounded-lg border p-4">
                    <div className="flex items-start gap-3">
                      <FileText
                        className="text-primary mt-0.5 h-5 w-5 flex-shrink-0"
                        strokeWidth={2}
                        fill="none"
                      />
                      <div className="flex-1 space-y-2">
                        <h4 className="text-sm font-semibold">{t('auth.method2Title')}</h4>
                        <p className="text-muted-foreground text-sm">{t('auth.method2Desc')}</p>
                        <div className="bg-background rounded p-2 font-mono text-xs break-all">
                          <code className="text-primary">data/webui.json</code>
                        </div>
                        <p className="text-muted-foreground text-xs">
                          {t('auth.method2FileHint')}{' '}
                          <code className="bg-background rounded px-1 py-0.5">access_token</code>
                        </p>
                      </div>
                    </div>
                  </div>
                </div>
              </DialogContent>
            </Dialog>
          </form>
        </CardContent>
      </Card>

      <div className="text-muted-foreground absolute right-0 bottom-4 left-0 z-10 text-center text-xs">
        <p>{APP_FULL_NAME}</p>
      </div>
    </div>
  )
}
