import { Database, Download, HardDrive, RefreshCw, RotateCcw, Trash2, Upload } from 'lucide-react'
import { useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { useToast } from '@/hooks/use-toast'
import { logWebSocket } from '@/lib/log-websocket'
import {
  clearLocalCache,
  exportSettings,
  formatBytes,
  getStorageUsage,
  importSettings,
  resetAllGuidesAndNotices,
  resetAllSettings,
} from '@/lib/settings-manager'

export function OtherTab() {
  const { t } = useTranslation()
  const { toast } = useToast()
  const [storageUsage, setStorageUsage] = useState(() => getStorageUsage())
  const [isExporting, setIsExporting] = useState(false)
  const [isImporting, setIsImporting] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const refreshStorageUsage = () => {
    setStorageUsage(getStorageUsage())
  }

  const handleClearLogCache = () => {
    logWebSocket.clearLogs()
    toast({
      title: t('settings.other.logCleared'),
      description: t('settings.other.logClearedDesc'),
    })
  }

  const handleClearLocalCache = () => {
    const result = clearLocalCache()
    refreshStorageUsage()
    toast({
      title: t('settings.other.cacheCleared'),
      description: t('settings.other.cacheClearedDesc', { count: result.clearedKeys.length }),
    })
  }

  const handleExportSettings = () => {
    setIsExporting(true)
    try {
      const settings = exportSettings()
      const dataStr = JSON.stringify(settings, null, 2)
      const blob = new Blob([dataStr], { type: 'application/json' })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `maibot-webui-settings-${new Date().toISOString().slice(0, 10)}.json`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      URL.revokeObjectURL(url)
      toast({
        title: t('settings.other.exportSuccess'),
        description: t('settings.other.exportSuccessDesc'),
      })
    } catch (error) {
      console.error('导出设置失败:', error)
      toast({
        title: t('settings.other.exportFailed'),
        description: t('settings.other.exportFailedDesc'),
        variant: 'destructive',
      })
    } finally {
      setIsExporting(false)
    }
  }

  const handleImportSettings = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (!file) return

    setIsImporting(true)
    const reader = new FileReader()
    reader.onload = (e) => {
      try {
        const content = e.target?.result as string
        const settings = JSON.parse(content)
        const result = importSettings(settings)

        if (result.success) {
          refreshStorageUsage()
          toast({
            title: t('settings.other.importSuccess'),
            description:
              t('settings.other.importSuccessDesc', { imported: result.imported.length }) +
              (result.skipped.length > 0
                ? t('settings.other.importSkippedSuffix', { skipped: result.skipped.length })
                : ''),
          })

          if (result.imported.includes('theme') || result.imported.includes('accentColor')) {
            toast({
              title: t('settings.other.importRefreshHint'),
              description: t('settings.other.importRefreshHintDesc'),
            })
          }
        } else {
          toast({
            title: t('settings.other.importFailed'),
            description: t('settings.other.importNoDataDesc'),
            variant: 'destructive',
          })
        }
      } catch (error) {
        console.error('导入设置失败:', error)
        toast({
          title: t('settings.other.importFailed'),
          description: t('settings.other.importInvalidDesc'),
          variant: 'destructive',
        })
      } finally {
        setIsImporting(false)
        if (fileInputRef.current) {
          fileInputRef.current.value = ''
        }
      }
    }
    reader.readAsText(file)
  }

  const handleResetAllSettings = () => {
    resetAllSettings()
    refreshStorageUsage()
    toast({
      title: t('settings.other.resetDone'),
      description: t('settings.other.resetDoneDesc'),
    })
  }

  const handleResetGuidesAndNotices = () => {
    const clearedCount = resetAllGuidesAndNotices()
    refreshStorageUsage()
    toast({
      title: t('settings.other.guidesResetDone'),
      description: t('settings.other.guidesResetDoneDesc', { count: clearedCount }),
    })
  }

  return (
    <div className="space-y-4 sm:space-y-6">
      <Card className="p-4 sm:p-6">
        <h3 className="mb-3 flex items-center gap-2 text-base font-semibold sm:mb-4">
          <Database className="h-4 w-4" />
          {t('settings.other.performance')}
        </h3>
        <div className="space-y-4">
          <div className="bg-muted/50 rounded-lg p-3 sm:p-4">
            <div className="mb-1 flex items-center justify-between">
              <span className="flex items-center gap-2 text-sm font-medium">
                <HardDrive className="h-4 w-4" />
                {t('settings.other.localStorage')}
              </span>
              <Button variant="ghost" size="sm" onClick={refreshStorageUsage} className="h-7 px-2">
                <RefreshCw className="h-3.5 w-3.5" />
              </Button>
            </div>
            <div className="text-primary text-2xl font-bold tabular-nums">
              {formatBytes(storageUsage.used)}
            </div>
            <p className="text-muted-foreground mt-1 text-xs tabular-nums">
              {t('settings.other.storageItems', { count: storageUsage.items })}
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            <Button variant="outline" size="sm" onClick={handleClearLogCache} className="gap-2">
              <Trash2 className="h-4 w-4" />
              {t('settings.other.clearLogCacheFn')}
            </Button>
            <AlertDialog>
              <AlertDialogTrigger asChild>
                <Button variant="outline" size="sm" className="gap-2">
                  <Trash2 className="h-4 w-4" />
                  {t('settings.other.clearLocalCache')}
                </Button>
              </AlertDialogTrigger>
              <AlertDialogContent>
                <AlertDialogHeader>
                  <AlertDialogTitle>{t('settings.other.confirmClearCache')}</AlertDialogTitle>
                  <AlertDialogDescription>
                    {t('settings.other.confirmClearCacheDesc')}
                  </AlertDialogDescription>
                </AlertDialogHeader>
                <AlertDialogFooter>
                  <AlertDialogCancel>{t('common.cancel')}</AlertDialogCancel>
                  <AlertDialogAction onClick={handleClearLocalCache}>
                    {t('settings.other.confirmClear')}
                  </AlertDialogAction>
                </AlertDialogFooter>
              </AlertDialogContent>
            </AlertDialog>
            <Button
              variant="outline"
              size="sm"
              onClick={handleResetGuidesAndNotices}
              className="gap-2"
            >
              <RotateCcw className="h-4 w-4" />
              {t('settings.other.resetGuidesAndNotices')}
            </Button>
          </div>
        </div>
      </Card>

      <Card className="p-4 sm:p-6">
        <h3 className="mb-3 flex items-center gap-2 text-base font-semibold sm:mb-4">
          <Download className="h-4 w-4" />
          {t('settings.other.importExport')}
        </h3>
        <div className="space-y-4">
          <div className="flex flex-wrap gap-2">
            <Button
              variant="outline"
              onClick={handleExportSettings}
              disabled={isExporting}
              className="gap-2"
            >
              <Download className="h-4 w-4" />
              {isExporting ? t('settings.other.exporting') : t('settings.other.exportSettings')}
            </Button>

            <input
              ref={fileInputRef}
              type="file"
              accept=".json"
              onChange={handleImportSettings}
              className="hidden"
            />
            <Button
              variant="outline"
              onClick={() => fileInputRef.current?.click()}
              disabled={isImporting}
              className="gap-2"
            >
              <Upload className="h-4 w-4" />
              {isImporting ? t('settings.other.importing') : t('settings.other.importSettings')}
            </Button>
          </div>

          <div className="border-t pt-3">
            <AlertDialog>
              <AlertDialogTrigger asChild>
                <Button
                  variant="outline"
                  size="sm"
                  className="text-destructive hover:text-destructive gap-2"
                >
                  <RotateCcw className="h-4 w-4" />
                  {t('settings.other.resetAllSettingsBtn')}
                </Button>
              </AlertDialogTrigger>
              <AlertDialogContent>
                <AlertDialogHeader>
                  <AlertDialogTitle>{t('settings.other.confirmResetAll')}</AlertDialogTitle>
                  <AlertDialogDescription>
                    {t('settings.other.confirmResetAllDesc')}
                  </AlertDialogDescription>
                </AlertDialogHeader>
                <AlertDialogFooter>
                  <AlertDialogCancel>{t('common.cancel')}</AlertDialogCancel>
                  <AlertDialogAction onClick={handleResetAllSettings}>
                    {t('settings.other.resetAllSettingsConfirm')}
                  </AlertDialogAction>
                </AlertDialogFooter>
              </AlertDialogContent>
            </AlertDialog>
          </div>
        </div>
      </Card>
    </div>
  )
}
