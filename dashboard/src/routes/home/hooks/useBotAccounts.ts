import { useCallback, useEffect, useRef, useState } from 'react'

import { getDiscoveredBotAccounts, type BotPlatformAccount } from '@/lib/bot-accounts-api'

const BOT_ACCOUNTS_CACHE_TTL = 30_000

let botAccountsCache: { timestamp: number; data: BotPlatformAccount[] } | null = null

function getCachedBotAccounts(): BotPlatformAccount[] | null {
  if (!botAccountsCache || Date.now() - botAccountsCache.timestamp > BOT_ACCOUNTS_CACHE_TTL) {
    return null
  }
  return botAccountsCache.data
}

export function useBotAccounts() {
  const [accounts, setAccounts] = useState<BotPlatformAccount[]>(botAccountsCache?.data ?? [])
  const [loading, setLoading] = useState(!botAccountsCache)
  const isMountedRef = useRef(true)

  useEffect(() => {
    isMountedRef.current = true
    return () => {
      isMountedRef.current = false
    }
  }, [])

  const fetchAccounts = useCallback(async (force = false) => {
    const cached = force ? null : getCachedBotAccounts()
    if (cached) {
      setAccounts(cached)
      setLoading(false)
      return
    }

    setLoading(true)
    try {
      const data = await getDiscoveredBotAccounts()
      if (!isMountedRef.current) return
      botAccountsCache = { timestamp: Date.now(), data }
      setAccounts(data)
    } catch (error) {
      console.error('获取账号连接态失败:', error)
    } finally {
      if (isMountedRef.current) {
        setLoading(false)
      }
    }
  }, [])

  return {
    accounts,
    loading,
    fetchAccounts,
  }
}
