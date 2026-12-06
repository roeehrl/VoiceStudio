import { useState, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { Trash2Icon } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { cn } from '@/lib/utils';
import { isActive, type JobState } from './api';

export const selectClass =
  'h-8 min-w-0 rounded-md border border-input bg-input/20 px-2 text-sm outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30 disabled:opacity-50';

export function Panel({
  title,
  children,
  className,
  action,
}: {
  title?: ReactNode;
  children: ReactNode;
  className?: string;
  action?: ReactNode;
}) {
  return (
    <section
      className={cn('space-y-3 rounded-xl border border-border/60 bg-muted/20 p-4', className)}
    >
      {(title || action) && (
        <div className="flex items-center gap-2">
          <h2 className="min-w-0 flex-1 truncate text-sm font-medium">{title}</h2>
          {action}
        </div>
      )}
      {children}
    </section>
  );
}

/** A job's status word, and its progress bar while it runs. */
export function JobStatus({ state, className }: { state: JobState; className?: string }) {
  const { t } = useTranslation();
  const stage = state.stage
    ? t('training.stage_' + state.stage, { defaultValue: state.stage })
    : '';
  return (
    <div role="status" className={cn('space-y-1.5 text-xs text-muted-foreground', className)}>
      <div className="flex items-center gap-2">
        <span
          className={cn(
            'font-medium text-foreground',
            state.status === 'failed' && 'text-destructive',
          )}
        >
          {t('training.status_' + state.status, { defaultValue: state.status })}
        </span>
        {isActive(state) && stage && <span className="min-w-0 truncate">{stage}</span>}
        {isActive(state) && state.message && (
          <span className="min-w-0 truncate">{state.message}</span>
        )}
        {isActive(state) && (
          <span className="ml-auto tabular-nums">{Math.round((state.progress ?? 0) * 100)}%</span>
        )}
      </div>
      {isActive(state) && (
        <progress className="h-1.5 w-full accent-primary" max={1} value={state.progress ?? 0} />
      )}
      {state.error && <p className="text-destructive">{state.error}</p>}
      {state.status === 'interrupted' && state.message && <p>{state.message}</p>}
    </div>
  );
}

/** Delete that asks once more, in place, instead of opening a dialog. */
export function DeleteButton({
  label,
  disabled,
  onDelete,
}: {
  label: string;
  disabled?: boolean;
  onDelete: () => void;
}) {
  const { t } = useTranslation();
  const [asking, setAsking] = useState(false);
  if (asking)
    return (
      <span className="inline-flex items-center gap-1">
        <Button
          size="xs"
          variant="destructive"
          onClick={() => {
            setAsking(false);
            onDelete();
          }}
        >
          {t('common.delete')}
        </Button>
        <Button size="xs" variant="ghost" onClick={() => setAsking(false)}>
          {t('common.cancel')}
        </Button>
      </span>
    );
  return (
    <Button
      size="icon-xs"
      variant="ghost"
      aria-label={t('common.delete') + ': ' + label}
      title={t('common.delete')}
      disabled={disabled}
      onClick={() => setAsking(true)}
    >
      <Trash2Icon />
    </Button>
  );
}

export const minutes = (seconds: number) => Math.max(1, Math.round(seconds / 60));
export const fixed = (value: number | null | undefined, digits = 2) =>
  value == null ? '–' : value.toFixed(digits);
