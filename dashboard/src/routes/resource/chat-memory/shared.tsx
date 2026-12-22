import { type ReactNode, useState } from 'react'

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
import { Textarea } from '@/components/ui/textarea'

import type { FormFieldSpec, FormValues } from './utils'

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
      <DialogContent className="sm:max-w-lg">
        {request && <MemoryForm key={request.title} request={request} onClose={onClose} />}
      </DialogContent>
    </Dialog>
  )
}

function MemoryForm({ request, onClose }: { request: FormRequest; onClose: () => void }) {
  const [values, setValues] = useState<FormValues>(request.initial)
  const [saving, setSaving] = useState(false)
  const invalid = request.fields.some(
    (field) =>
      field.kind !== 'number' &&
      field.kind !== 'select' &&
      !field.optional &&
      !String(values[field.name]).trim()
  )

  return (
    <form
      className="space-y-4"
      onSubmit={async (event) => {
        event.preventDefault()
        setSaving(true)
        const done = await request.onSubmit(values)
        setSaving(false)
        if (done) onClose()
      }}
    >
      <DialogHeader>
        <DialogTitle>{request.title}</DialogTitle>
      </DialogHeader>
      {request.fields.map((field) => {
        const id = `chat-memory-${field.name}`
        const value = values[field.name]
        const set = (next: string | number) =>
          setValues((current) => ({ ...current, [field.name]: next }))
        return (
          <div key={field.name} className="space-y-1.5">
            <div className="flex items-baseline justify-between">
              <Label htmlFor={id}>{field.label}</Label>
              {(field.kind === 'text' || field.kind === 'textarea') && (
                <span className="text-muted-foreground text-xs tabular-nums">
                  {String(value).length}/{field.maxLength}
                </span>
              )}
            </div>
            {field.kind === 'select' ? (
              <Select value={String(value)} onValueChange={set}>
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
                value={value}
                onChange={(event) => set(Number(event.target.value))}
              />
            ) : field.kind === 'textarea' ? (
              <Textarea
                id={id}
                rows={field.rows ?? 3}
                maxLength={field.maxLength}
                placeholder={field.placeholder}
                value={String(value)}
                onChange={(event) => set(event.target.value)}
              />
            ) : (
              <Input
                id={id}
                maxLength={field.maxLength}
                placeholder={field.placeholder}
                value={String(value)}
                onChange={(event) => set(event.target.value)}
              />
            )}
          </div>
        )
      })}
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
