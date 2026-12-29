import { useEffect, useState } from 'react'
import { useNavigate } from '@tanstack/react-router'

import { type AuthStatus, getAuthStatus } from '@/lib/auth'

const AUTH_STATUS_CACHE_MS = 30_000
let cachedAuthStatus: (AuthStatus & { checkedAt: number }) | null = null
let authStatusPromise: Promise<AuthStatus> | null = null

function readCachedAuthStatus(): AuthStatus | undefined {
  if (!cachedAuthStatus) {
    return undefined
  }
  if (Date.now() - cachedAuthStatus.checkedAt > AUTH_STATUS_CACHE_MS) {
    cachedAuthStatus = null
    return undefined
  }
  return cachedAuthStatus
}

async function resolveEntryRedirect(): Promise<'auth' | null> {
  authStatusPromise ??= getAuthStatus()
    .then((status) => {
      cachedAuthStatus = { ...status, checkedAt: Date.now() }
      return status
    })
    .finally(() => {
      authStatusPromise = null
    })

  const status = await authStatusPromise
  if (!status.authenticated) {
    return 'auth'
  }
  return null
}

export function useAuthGuard() {
  const navigate = useNavigate()
  const [checking, setChecking] = useState(() => {
    const cached = readCachedAuthStatus()
    return cached?.authenticated !== true
  })

  useEffect(() => {
    let cancelled = false
    const cached = readCachedAuthStatus()
    if (cached?.authenticated === true) {
      setChecking(false)
      return () => {
        cancelled = true
      }
    }

    const verifyAuth = async () => {
      try {
        const redirectTarget = await resolveEntryRedirect()
        if (cancelled) {
          return
        }
        if (redirectTarget === 'auth') {
          navigate({ to: '/auth' })
        }
      } catch {
        if (!cancelled) {
          navigate({ to: '/auth' })
        }
      } finally {
        if (!cancelled) {
          setChecking(false)
        }
      }
    }

    void verifyAuth()

    return () => {
      cancelled = true
    }
  }, [navigate])

  return { checking }
}

/**
 * 检查是否已认证（异步）
 */
export async function checkAuth(): Promise<boolean> {
  return (await getAuthStatus()).authenticated
}
