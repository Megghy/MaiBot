import { ExternalLink } from 'lucide-react'
import { useTranslation } from 'react-i18next'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { APP_NAME, APP_VERSION } from '@/lib/version'

export function AboutTab() {
  const { t } = useTranslation()

  return (
    <div className="space-y-4 sm:space-y-6">
      <Card className="p-4 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2.5">
              <h3 className="text-base font-semibold sm:text-lg">{APP_NAME}</h3>
              <Badge variant="secondary" className="font-mono text-xs tabular-nums">
                v{APP_VERSION}
              </Badge>
            </div>
            <p className="text-muted-foreground text-xs sm:text-sm">
              {t('settings.about.appDesc')}
            </p>
          </div>
          <Button variant="outline" size="sm" asChild className="gap-1.5">
            <a
              href="https://github.com/Mai-with-u/MaiBot"
              target="_blank"
              rel="noopener noreferrer"
            >
              {t('settings.about.visitGitHub')}
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </Button>
        </div>
      </Card>

      <Card className="p-4 sm:p-6">
        <div className="grid gap-4 sm:grid-cols-3">
          <div className="space-y-1">
            <div className="text-muted-foreground text-xs">{t('settings.about.maimaiCore')}</div>
            <div className="text-sm font-medium">Mai-with-u</div>
          </div>
          <div className="space-y-1">
            <div className="text-muted-foreground text-xs">
              {t('settings.about.openSourceLicense')}
            </div>
            <div className="text-sm font-medium">GPLv3</div>
          </div>
          <div className="space-y-1">
            <div className="text-muted-foreground text-xs">{t('settings.about.version')}</div>
            <div className="font-mono text-sm font-medium tabular-nums">v{APP_VERSION}</div>
          </div>
        </div>
      </Card>
    </div>
  )
}
