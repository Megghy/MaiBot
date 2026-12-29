import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { QueryClientProvider } from '@tanstack/react-query'
import { RouterProvider } from '@tanstack/react-router'

import './index.css'
import './styles/controls.css'
import './styles/millennium.css'
import './styles/modern.css'
import './styles/mobile.css'
import './styles/surfaces.css'
import './styles/data-browser.css'
import './styles/workspace.css'
import './styles/management.css'
import './styles/conversation.css'
import './i18n'
import { AnnouncerProvider } from './components/ui/announcer'
import { AssetStoreProvider } from './components/asset-provider'
import { AnimationProvider } from './components/animation-provider'
import { ThemeProvider } from './components/theme-provider'
import { ErrorBoundary } from './components/error-boundary'
import { installMillenniumIconStyle } from './components/ui/millennium-icon-set'
import { Toaster } from './components/ui/toaster'
import { queryClient } from './lib/query'
import { router } from './router'

installMillenniumIconStyle()

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ErrorBoundary>
      <QueryClientProvider client={queryClient}>
        <AnnouncerProvider>
          <AssetStoreProvider>
            <ThemeProvider defaultTheme="system">
              <AnimationProvider>
                <RouterProvider router={router} />
                <Toaster />
              </AnimationProvider>
            </ThemeProvider>
          </AssetStoreProvider>
        </AnnouncerProvider>
      </QueryClientProvider>
    </ErrorBoundary>
  </StrictMode>
)
