export type WebAdapter = 'deepseek' | 'tavily' | 'stepsearch_mcp' | 'anysearch' | 'exa' | 'firecrawl'

export type ImageSearchAdapter = 'serpapi_lens' | 'google_vision'

export interface WebServiceConfig {
  adapter: WebAdapter
  api_key?: string
  base_url?: string
  server_ref?: string
  timeout?: number
  search_depth?: 'basic' | 'advanced' | 'fast' | 'ultra-fast'
  extract_depth?: 'basic' | 'advanced'
  category?: '' | 'programming' | 'research' | 'gov' | 'business'
}

export interface ImageSearchServiceConfig {
  adapter: ImageSearchAdapter
  api_key?: string
  base_url?: string
  timeout?: number
  hl?: string
  country?: string
  fallback_bing?: boolean
}

export interface WebSearchConfig {
  preview_chars: number
  services: Record<string, WebServiceConfig>
  image_services: Record<string, ImageSearchServiceConfig>
  image_search_daily_limit: number
}

export function readWebSearchConfig(value: unknown): WebSearchConfig {
  const config = (value ?? {}) as Partial<WebSearchConfig>
  return {
    preview_chars: config.preview_chars ?? 4000,
    services: config.services ?? {},
    image_services: config.image_services ?? {},
    image_search_daily_limit: config.image_search_daily_limit ?? 20,
  }
}
