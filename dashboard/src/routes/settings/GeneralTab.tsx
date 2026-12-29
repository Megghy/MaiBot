import { useState } from 'react'
import { useTranslation } from 'react-i18next'

import { Card } from '@/components/ui/card'
import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'
import { Switch } from '@/components/ui/switch'
import { getSetting, setSetting } from '@/lib/settings-manager'

export function GeneralTab() {
  const { t } = useTranslation()
  const [enableAvatarFetch, setEnableAvatarFetch] = useState(() => getSetting('enableAvatarFetch'))
  const [dataSyncInterval, setDataSyncInterval] = useState(() => getSetting('dataSyncInterval'))
  const [logCacheSize, setLogCacheSize] = useState(() => getSetting('logCacheSize'))
  const [wsReconnectInterval, setWsReconnectInterval] = useState(() =>
    getSetting('wsReconnectInterval')
  )
  const [wsMaxReconnectAttempts, setWsMaxReconnectAttempts] = useState(() =>
    getSetting('wsMaxReconnectAttempts')
  )

  return (
    <div className="space-y-4 sm:space-y-6">
      <Card className="p-4 sm:p-6">
        <div className="flex items-center justify-between gap-4">
          <Label htmlFor="general-enable-avatar-fetch" className="text-sm font-medium">
            {t('settings.other.enableAvatarFetch')}
          </Label>
          <Switch
            id="general-enable-avatar-fetch"
            checked={enableAvatarFetch}
            onCheckedChange={(checked) => {
              setEnableAvatarFetch(checked)
              setSetting('enableAvatarFetch', checked)
            }}
            aria-label={t('settings.other.enableAvatarFetch')}
          />
        </div>
      </Card>

      <Card className="space-y-5 p-4 sm:p-6">
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <Label className="text-sm font-medium">
              {t('settings.other.dataSyncIntervalLabel')}
            </Label>
            <span className="text-muted-foreground text-sm tabular-nums">
              {dataSyncInterval} {t('settings.other.dataSyncIntervalUnit')}
            </span>
          </div>
          <Slider
            value={[dataSyncInterval]}
            onValueChange={([value]) => {
              setDataSyncInterval(value)
              setSetting('dataSyncInterval', value)
            }}
            min={10}
            max={120}
            step={5}
          />
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <Label className="text-sm font-medium">{t('settings.other.logCache')}</Label>
            <span className="text-muted-foreground text-sm tabular-nums">
              {logCacheSize} {t('settings.other.logCacheSizeUnit')}
            </span>
          </div>
          <Slider
            value={[logCacheSize]}
            onValueChange={([value]) => {
              setLogCacheSize(value)
              setSetting('logCacheSize', value)
            }}
            min={100}
            max={5000}
            step={100}
          />
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <Label className="text-sm font-medium">{t('settings.other.wsReconnectLabel')}</Label>
            <span className="text-muted-foreground text-sm tabular-nums">
              {wsReconnectInterval / 1000} {t('settings.other.wsReconnectUnit')}
            </span>
          </div>
          <Slider
            value={[wsReconnectInterval]}
            onValueChange={([value]) => {
              setWsReconnectInterval(value)
              setSetting('wsReconnectInterval', value)
            }}
            min={1000}
            max={10000}
            step={500}
          />
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <Label className="text-sm font-medium">{t('settings.other.wsMaxReconnectLabel')}</Label>
            <span className="text-muted-foreground text-sm tabular-nums">
              {wsMaxReconnectAttempts} {t('settings.other.wsMaxReconnectUnit')}
            </span>
          </div>
          <Slider
            value={[wsMaxReconnectAttempts]}
            onValueChange={([value]) => {
              setWsMaxReconnectAttempts(value)
              setSetting('wsMaxReconnectAttempts', value)
            }}
            min={3}
            max={30}
            step={1}
          />
        </div>
      </Card>
    </div>
  )
}
