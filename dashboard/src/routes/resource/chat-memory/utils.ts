import { useToast } from '@/hooks/use-toast'

export type FormFieldSpec =
  | { name: string; label: string; kind: 'text' | 'textarea'; maxLength: number; rows?: number }
  | { name: string; label: string; kind: 'number'; min: number; max: number }
  | { name: string; label: string; kind: 'select'; options: { value: string; label: string }[] }

export type FormValues = Record<string, string | number>

const timeFormatter = new Intl.DateTimeFormat('zh-CN', {
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  hour12: false,
})

export function formatMemoryTime(value: string | number | null | undefined): string {
  if (value === null || value === undefined || value === '' || value === 0) return '-'
  const date = typeof value === 'number' ? new Date(value * 1000) : new Date(value)
  return timeFormatter.format(date)
}

export function useMemoryAction() {
  const { toast } = useToast()
  return async <T>(action: () => Promise<T>, success?: string): Promise<T | undefined> => {
    try {
      const result = await action()
      if (success) toast({ title: success })
      return result
    } catch (error) {
      toast({ title: (error as Error).message, variant: 'destructive' })
      return undefined
    }
  }
}

export const IMPORTANCE_FIELD: FormFieldSpec = {
  name: 'importance',
  label: '重要度',
  kind: 'number',
  min: 0,
  max: 100,
}
