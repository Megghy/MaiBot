import { type KeyboardEvent, type ReactNode, useState } from 'react'

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { TagChipInput } from '@/components/ui/tag-chip-input'
import { Textarea } from '@/components/ui/textarea'
import { cn } from '@/lib/utils'

import { type FormFieldSpec, type FormValues, parseMemoryTags } from './utils'

export interface ConfirmRequest {
  title: string
  description: ReactNode
  confirmLabel: string
  onConfirm: () => Promise<unknown> | void
}

export function ConfirmDialog({
  request,
  onClose,
}: {
  request: ConfirmRequest | null
  onClose: () => void
}) {
  return (
    <AlertDialog open={request !== null} onOpenChange={(open) => !open && onClose()}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{request?.title}</AlertDialogTitle>
          <AlertDialogDescription>{request?.description}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>取消</AlertDialogCancel>
          <AlertDialogAction
            onClick={() => void request?.onConfirm()}
            className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
          >
            {request?.confirmLabel}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}

export interface FormRequest {
  title: string
  fields: FormFieldSpec[]
  initial: FormValues
  submitLabel: string
  onSubmit: (values: FormValues) => Promise<boolean>
}

export function MemoryFormDialog({
  request,
  onClose,
}: {
  request: FormRequest | null
  onClose: () => void
}) {
  return (
    <Dialog open={request !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[90vh] overflow-y-auto sm:max-w-xl">
        {request && <MemoryForm key={request.title} request={request} onClose={onClose} />}
      </DialogContent>
    </Dialog>
  )
}

function getCounterClass(current: number, max: number): string {
  if (current >= max) return 'text-destructive font-medium'
  if (current >= Math.floor(max * 0.9)) return 'text-amber-600 dark:text-amber-400'
  return 'text-muted-foreground'
}

function MemoryForm({ request, onClose }: { request: FormRequest; onClose: () => void }) {
  const [values, setValues] = useState<FormValues>(request.initial)
  const [saving, setSaving] = useState(false)
  const invalid = request.fields.some((field) => {
    if (field.kind === 'number' || field.kind === 'select') return false
    if (field.optional) return false
    if (field.kind === 'tags') return parseMemoryTags(values[field.name]).length === 0
    return !String(values[field.name] ?? '').trim()
  })

  const submit = async () => {
    if (saving || invalid) return
    setSaving(true)
    const done = await request.onSubmit(values)
    setSaving(false)
    if (done) onClose()
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLFormElement>) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
      event.preventDefault()
      void submit()
    }
  }

  return (
    <form
      className="space-y-4"
      onKeyDown={handleKeyDown}
      onSubmit={(event) => {
        event.preventDefault()
        void submit()
      }}
    >
      <DialogHeader>
        <DialogTitle>{request.title}</DialogTitle>
      </DialogHeader>
      <div className="grid grid-cols-1 gap-x-4 gap-y-3.5 sm:grid-cols-2">
        {request.fields.map((field) => {
          const id = `chat-memory-${field.name}`
          const value = values[field.name]
          const set = (next: string | number | string[]) =>
            setValues((current) => ({ ...current, [field.name]: next }))
          const spanFull =
            field.colSpan === 2 ||
            (field.colSpan === undefined && (field.kind === 'textarea' || field.kind === 'tags'))
          const tagList = field.kind === 'tags' ? parseMemoryTags(value, field.maxTags ?? 12) : []
          const maxTags = field.kind === 'tags' ? (field.maxTags ?? 12) : 0

          return (
            <div key={field.name} className={cn('space-y-1.5', spanFull && 'sm:col-span-2')}>
              <div className="flex items-baseline justify-between gap-2">
                <Label htmlFor={id}>{field.label}</Label>
                {(field.kind === 'text' || field.kind === 'textarea') && (
                  <span
                    className={cn(
                      'text-xs tabular-nums',
                      getCounterClass(String(value ?? '').length, field.maxLength)
                    )}
                  >
                    {String(value ?? '').length}/{field.maxLength}
                  </span>
                )}
                {field.kind === 'tags' && (
                  <span
                    className={cn('text-xs tabular-nums', getCounterClass(tagList.length, maxTags))}
                  >
                    {tagList.length}/{maxTags}
                  </span>
                )}
              </div>
              {field.kind === 'select' ? (
                <Select value={String(value ?? '')} onValueChange={set}>
                  <SelectTrigger id={id}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {field.options.map((option) => (
                      <SelectItem key={option.value} value={option.value}>
                        {option.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              ) : field.kind === 'number' ? (
                <Input
                  id={id}
                  type="number"
                  min={field.min}
                  max={field.max}
                  step={1}
                  value={Number(value ?? field.min)}
                  onChange={(event) => set(Number(event.target.value))}
                  className="tabular-nums"
                />
              ) : field.kind === 'tags' ? (
                <TagChipInput
                  id={id}
                  value={tagList}
                  onChange={set}
                  maxTags={maxTags}
                  maxTagLength={field.maxTagLength}
                  placeholder={field.placeholder}
                  aria-label={field.label}
                />
              ) : field.kind === 'textarea' ? (
                <Textarea
                  id={id}
                  rows={field.rows ?? 3}
                  maxLength={field.maxLength}
                  placeholder={field.placeholder}
                  value={String(value ?? '')}
                  onChange={(event) => set(event.target.value)}
                  className="resize-y leading-relaxed"
                />
              ) : (
                <Input
                  id={id}
                  maxLength={field.maxLength}
                  placeholder={field.placeholder}
                  value={String(value ?? '')}
                  onChange={(event) => set(event.target.value)}
                />
              )}
            </div>
          )
        })}
      </div>
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose} disabled={saving}>
          取消
        </Button>
        <Button type="submit" disabled={saving || invalid}>
          {request.submitLabel}
        </Button>
      </DialogFooter>
    </form>
  )
}
