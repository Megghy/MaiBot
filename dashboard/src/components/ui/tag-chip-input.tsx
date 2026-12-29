import { X } from 'lucide-react'
import { useRef, useState, type ClipboardEvent, type KeyboardEvent } from 'react'

import { Badge } from '@/components/ui/badge'
import { cn } from '@/lib/utils'

const TAG_SPLIT_RE = /[,，、;；\r\n]+/

export interface TagChipInputProps {
  id?: string
  value: string[]
  onChange: (next: string[]) => void
  maxTags?: number
  maxTagLength?: number
  placeholder?: string
  disabled?: boolean
  className?: string
  'aria-label'?: string
}

export function normalizeTagList(
  items: readonly string[],
  maxTags?: number,
  maxTagLength?: number
): string[] {
  const seen = new Set<string>()
  const result: string[] = []
  for (const raw of items) {
    let clean = raw.trim()
    if (!clean) continue
    if (maxTagLength && clean.length > maxTagLength) {
      clean = clean.slice(0, maxTagLength).trim()
      if (!clean) continue
    }
    const key = clean.toLowerCase()
    if (seen.has(key)) continue
    seen.add(key)
    result.push(clean)
    if (maxTags && result.length >= maxTags) break
  }
  return result
}

export function TagChipInput({
  id,
  value,
  onChange,
  maxTags = 12,
  maxTagLength = 40,
  placeholder = '输入后按回车或顿号添加',
  disabled = false,
  className,
  'aria-label': ariaLabel,
}: TagChipInputProps) {
  const [draft, setDraft] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)
  const atLimit = value.length >= maxTags

  const commitRaw = (raw: string) => {
    const parts = raw.split(TAG_SPLIT_RE).filter((part) => part.trim().length > 0)
    if (parts.length === 0) {
      setDraft('')
      return
    }
    const next = normalizeTagList([...value, ...parts], maxTags, maxTagLength)
    if (next.length !== value.length || next.some((item, idx) => item !== value[idx])) {
      onChange(next)
    }
    setDraft('')
  }

  const removeAt = (index: number) => {
    if (disabled) return
    onChange(value.filter((_, idx) => idx !== index))
    inputRef.current?.focus()
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.nativeEvent.isComposing) return

    if (event.key === 'Enter' || event.key === ',' || event.key === '，' || event.key === '、') {
      if (draft.trim()) {
        event.preventDefault()
        commitRaw(draft)
      } else if (event.key === ',' || event.key === '，' || event.key === '、') {
        event.preventDefault()
      }
      return
    }

    if (event.key === 'Backspace' && draft === '' && value.length > 0) {
      event.preventDefault()
      onChange(value.slice(0, -1))
    }
  }

  const handleChange = (nextDraft: string) => {
    if (TAG_SPLIT_RE.test(nextDraft)) {
      const endsWithDelimiter = /[,，、;；\r\n]$/.test(nextDraft)
      const segments = nextDraft.split(TAG_SPLIT_RE)
      if (endsWithDelimiter) {
        commitRaw(nextDraft)
      } else {
        const trailing = segments.pop() ?? ''
        if (segments.length > 0) {
          const next = normalizeTagList([...value, ...segments], maxTags, maxTagLength)
          onChange(next)
        }
        setDraft(trailing)
      }
      return
    }
    setDraft(nextDraft)
  }

  const handlePaste = (event: ClipboardEvent<HTMLInputElement>) => {
    const pasted = event.clipboardData.getData('text')
    if (TAG_SPLIT_RE.test(pasted)) {
      event.preventDefault()
      commitRaw(draft ? `${draft},${pasted}` : pasted)
    }
  }

  return (
    <div
      data-dashboard-input="true"
      onClick={() => inputRef.current?.focus()}
      className={cn(
        'border-input bg-background focus-within:ring-ring flex min-h-9 w-full flex-wrap items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-sm shadow-sm transition-colors focus-within:ring-1',
        disabled && 'cursor-not-allowed opacity-50',
        className
      )}
    >
      {value.map((tag, index) => (
        <Badge
          key={`${tag}-${index}`}
          variant="secondary"
          className="h-6 max-w-full gap-1 pr-1 pl-2 text-xs font-normal"
        >
          <span className="truncate">{tag}</span>
          {!disabled && (
            <button
              type="button"
              aria-label={`移除 ${tag}`}
              onClick={(event) => {
                event.stopPropagation()
                removeAt(index)
              }}
              className="text-muted-foreground hover:bg-foreground/10 hover:text-foreground inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-sm transition-colors"
            >
              <X className="h-3 w-3" />
            </button>
          )}
        </Badge>
      ))}
      {!atLimit && (
        <input
          ref={inputRef}
          id={id}
          type="text"
          value={draft}
          disabled={disabled}
          aria-label={ariaLabel}
          placeholder={value.length === 0 ? placeholder : '继续添加…'}
          onChange={(event) => handleChange(event.target.value)}
          onKeyDown={handleKeyDown}
          onPaste={handlePaste}
          onBlur={() => {
            if (draft.trim()) commitRaw(draft)
          }}
          className="placeholder:text-muted-foreground min-w-24 flex-1 bg-transparent text-sm outline-none disabled:cursor-not-allowed"
        />
      )}
    </div>
  )
}
