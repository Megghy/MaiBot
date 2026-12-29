import i18next from 'i18next'
import { initReactI18next } from 'react-i18next'

import zhLocale from './locales/zh.json'

if (typeof document !== 'undefined') {
  document.documentElement.lang = 'zh'
}

await i18next.use(initReactI18next).init({
  lng: 'zh',
  fallbackLng: 'zh',
  supportedLngs: ['zh'],
  resources: {
    zh: {
      translation: zhLocale,
    },
  },
  interpolation: {
    escapeValue: false,
  },
  keySeparator: '.',
})

export default i18next
