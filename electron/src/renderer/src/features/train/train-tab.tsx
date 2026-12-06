import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { describeError } from '@/lib/api/client';
import { useProfiles } from '@/hooks/use-profiles';
import {
  isActive,
  training,
  useRefresh,
  useRun,
  type Checkpoint,
  type DatasetSummary,
  type Overview,
  type Run,
  type Trainer,
} from './api';
import { DeleteButton, JobStatus, Panel, fixed, minutes, selectClass } from './parts';

export function TrainTab({ dataset, overview }: { dataset: DatasetSummary; overview: Overview }) {
  const { t } = useTranslation();
  const runs = overview.runs.filter((run) => run.dataset_id === dataset.id);
  const running = overview.runs.some((run) => isActive(run.state));
  return (
    <div className="space-y-4">
      {overview.trainers.map((trainer) => (
        <TrainerPanel
          key={trainer.id}
          trainer={trainer}
          dataset={dataset}
          blocked={running ? t('training.one_at_a_time') : null}
        />
      ))}
      {runs.map((run) => (
        <RunPanel key={run.id} summary={run} />
      ))}
    </div>
  );
}

function TrainerPanel({
  trainer,
  dataset,
  blocked,
}: {
  trainer: Trainer;
  dataset: DatasetSummary;
  blocked: string | null;
}) {
  const { t } = useTranslation();
  const refresh = useRefresh();
  const [params, setParams] = useState<Record<string, number | boolean>>({});
  const [busy, setBusy] = useState(false);
  const prepared = dataset.state.status === 'done' && dataset.stats != null;
  const value = (key: string) => params[key] ?? trainer.params.find((p) => p.key === key)!.default;
  const epochs = Number(value('epochs') ?? 1);
  const perStep = Number(value('batch_size') ?? 2) * Number(value('grad_accum') ?? 2);
  const steps = dataset.stats
    ? Math.max(1, Math.round(dataset.stats.train_clips / perStep)) * epochs
    : 0;
  const reason = !prepared
    ? t('training.need_prepared')
    : !trainer.ready
      ? trainer.ready_detail
      : blocked;
  const start = async () => {
    setBusy(true);
    try {
      await training.startRun({ dataset_id: dataset.id, trainer_id: trainer.id, name: '', params });
    } catch (cause) {
      toast.error(describeError(cause));
    } finally {
      setBusy(false);
      void refresh();
    }
  };
  const field = (key: string) => {
    const param = trainer.params.find((p) => p.key === key)!;
    return (
      <label key={key} className="flex items-center gap-2 text-sm" title={param.help}>
        <span className="min-w-0 flex-1">
          {t('training.param_' + key, { defaultValue: param.label })}
        </span>
        <Input
          type="number"
          className="w-28"
          min={param.min ?? undefined}
          max={param.max ?? undefined}
          step={param.kind === 'int' ? 1 : 'any'}
          value={String(value(key))}
          onChange={(event) =>
            setParams((current) => ({ ...current, [key]: Number(event.target.value) }))
          }
        />
      </label>
    );
  };
  return (
    <Panel
      title={trainer.display_name}
      action={
        !trainer.ready && trainer.managed ? (
          <Button
            size="sm"
            variant="outline"
            disabled={isActive(trainer.setup)}
            onClick={() =>
              void training
                .setupTrainer(trainer.id)
                .then(refresh, (cause) => toast.error(describeError(cause)))
            }
          >
            {t('training.trainer_setup')}
          </Button>
        ) : (
          <Button size="sm" disabled={busy || reason != null} onClick={() => void start()}>
            {t('training.start_training')}
          </Button>
        )
      }
    >
      <p className="text-sm text-muted-foreground">
        {t('training.trainer_' + trainer.id.replace(/-/g, '_'), { defaultValue: trainer.summary })}
      </p>
      <p className="text-xs text-muted-foreground">
        {t('training.memory_' + trainer.id.replace(/-/g, '_'), {
          defaultValue: trainer.memory_note,
        })}
      </p>
      {!trainer.ready && (
        <div className="space-y-2">
          <p className="text-sm">
            {trainer.managed ? t('training.trainer_setup_hint') : trainer.ready_detail}
          </p>
          {trainer.setup.status && trainer.setup.status !== 'done' && (
            <JobStatus state={trainer.setup} />
          )}
          {trainer.setup_log && (
            <pre className="max-h-32 overflow-auto rounded-md bg-background/50 p-2 text-[11px] text-muted-foreground">
              {trainer.setup_log}
            </pre>
          )}
        </div>
      )}
      {trainer.ready && !trainer.engine_ready && (
        <p className="text-xs text-destructive">
          {t('training.engine_not_ready', { detail: trainer.engine_detail })}
        </p>
      )}
      {trainer.ready && (
        <div className="space-y-2">
          {field('epochs')}
          <details className="text-sm">
            <summary className="cursor-pointer text-xs text-muted-foreground">
              {t('training.advanced')}
            </summary>
            <div className="mt-2 space-y-2">
              {trainer.params
                .filter((p) => p.advanced && p.kind !== 'bool')
                .map((p) => field(p.key))}
            </div>
          </details>
          {prepared && (
            <p className="text-xs text-muted-foreground">
              {t('training.plan', {
                clips: dataset.stats!.train_clips,
                steps,
                checkpoints: epochs,
              })}
            </p>
          )}
          {reason && <p className="text-xs text-muted-foreground">{reason}</p>}
        </div>
      )}
    </Panel>
  );
}

function RunPanel({ summary }: { summary: Run }) {
  const { t } = useTranslation();
  const refresh = useRefresh();
  const [open, setOpen] = useState(false);
  const detail = useRun(open ? summary.id : null);
  const run = detail.data ?? summary;
  const live = isActive(run.state);
  const [using, setUsing] = useState<string | null>(null);
  const act = (work: Promise<unknown>) =>
    void work.then(refresh, (cause) => toast.error(describeError(cause)));
  const total = run.progress.total_steps || 1;
  return (
    <Panel
      title={run.name}
      action={
        <span className="flex items-center gap-1">
          {live && (
            <Button
              size="sm"
              variant="outline"
              disabled={run.state.status === 'stopping'}
              onClick={() => act(training.stopRun(run.id))}
            >
              {t('common.stop')}
            </Button>
          )}
          {['stopped', 'interrupted', 'failed', 'ready'].includes(run.state.status) && (
            <Button size="sm" variant="outline" onClick={() => act(training.continueRun(run.id))}>
              {t('training.continue')}
            </Button>
          )}
          <DeleteButton
            label={run.name}
            disabled={live}
            onDelete={() => act(training.deleteRun(run.id))}
          />
        </span>
      }
    >
      <div role="status" className="space-y-1.5 text-xs text-muted-foreground">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span
            className={
              run.state.status === 'failed'
                ? 'font-medium text-destructive'
                : 'font-medium text-foreground'
            }
          >
            {t('training.status_' + run.state.status, { defaultValue: run.state.status })}
          </span>
          <span className="tabular-nums">
            {t('training.run_progress', {
              step: run.progress.step,
              total: run.progress.total_steps,
            })}
          </span>
          {run.progress.last_loss != null && (
            <span className="tabular-nums">
              {t('training.loss', { loss: run.progress.last_loss.toFixed(3) })}
            </span>
          )}
          {live && run.progress.stage && <span>{run.progress.stage}</span>}
          {live && run.progress.eta_seconds != null && (
            <span className="ml-auto tabular-nums">
              {t('training.eta', { minutes: minutes(run.progress.eta_seconds) })}
            </span>
          )}
        </div>
        {live && (
          <progress className="h-1.5 w-full accent-primary" max={total} value={run.progress.step} />
        )}
        {run.state.error && <p className="text-destructive">{run.state.error}</p>}
      </div>
      {run.checkpoints.length > 0 && (
        <ul className="divide-y divide-border/40 text-sm">
          {run.checkpoints.map((checkpoint) => (
            <li key={checkpoint.name} className="space-y-2 py-1.5">
              <div className="flex items-center gap-2">
                <span className="min-w-0 flex-1 truncate">
                  {checkpoint.epoch != null
                    ? t('training.epoch', { epoch: fixed(checkpoint.epoch, 0) })
                    : checkpoint.name}
                  <span className="text-xs text-muted-foreground">
                    {' · '}
                    {t('training.step', { step: checkpoint.step })}
                    {checkpoint.val_loss != null &&
                      ' · ' + t('training.val_loss', { loss: checkpoint.val_loss.toFixed(3) })}
                  </span>
                </span>
                <Button
                  size="xs"
                  variant={using === checkpoint.name ? 'secondary' : 'outline'}
                  onClick={() => setUsing(using === checkpoint.name ? null : checkpoint.name)}
                >
                  {t('training.use_voice')}
                </Button>
              </div>
              {using === checkpoint.name && (
                <AttachForm run={run} checkpoint={checkpoint} onDone={() => setUsing(null)} />
              )}
            </li>
          ))}
        </ul>
      )}
      <details
        className="text-xs"
        onToggle={(event) => setOpen((event.target as HTMLDetailsElement).open)}
      >
        <summary className="cursor-pointer text-muted-foreground">{t('common.details')}</summary>
        {detail.data?.losses && <LossChart points={detail.data.losses} />}
        <pre className="mt-2 max-h-40 overflow-auto rounded-md bg-background/50 p-2 text-[11px] text-muted-foreground">
          {detail.data?.log_tail ?? t('common.loading')}
        </pre>
      </details>
    </Panel>
  );
}

function LossChart({ points }: { points: [number, number][] }) {
  const { t } = useTranslation();
  if (points.length < 2) return null;
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const path = points
    .map(([x, y], i) => {
      const px = ((x - x0) / (x1 - x0 || 1)) * 300;
      const py = 58 - ((y - y0) / (y1 - y0 || 1)) * 56;
      return `${i ? 'L' : 'M'}${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(' ');
  return (
    <figure className="mt-2">
      <svg
        viewBox="0 0 300 60"
        className="h-16 w-full text-primary"
        role="img"
        aria-label={t('training.loss_chart', {
          from: ys[0].toFixed(3),
          to: ys[ys.length - 1].toFixed(3),
        })}
      >
        <path d={path} fill="none" stroke="currentColor" strokeWidth="1.2" />
      </svg>
      <figcaption className="text-muted-foreground">
        {t('training.loss_chart', { from: ys[0].toFixed(3), to: ys[ys.length - 1].toFixed(3) })}
      </figcaption>
    </figure>
  );
}

function AttachForm({
  run,
  checkpoint,
  onDone,
}: {
  run: Run;
  checkpoint: Checkpoint;
  onDone: () => void;
}) {
  const { t } = useTranslation();
  const refresh = useRefresh();
  const profiles = useProfiles();
  const [profile, setProfile] = useState('');
  const [name, setName] = useState('');
  const [conditioning, setConditioning] = useState('reference');
  const [busy, setBusy] = useState(false);
  const submit = async () => {
    setBusy(true);
    try {
      await training.attach({
        run_id: run.id,
        checkpoint: checkpoint.name,
        conditioning,
        ...(profile ? { profile_id: profile } : { new_profile_name: name.trim() }),
      });
      toast.success(t('training.attached'));
      onDone();
      void refresh();
      void profiles.refetch();
    } catch (cause) {
      toast.error(describeError(cause));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="space-y-2 rounded-lg bg-background/40 p-3">
      <div className="flex flex-wrap items-center gap-2">
        <select
          className={selectClass}
          value={profile}
          aria-label={t('training.attach_profile')}
          onChange={(event) => setProfile(event.target.value)}
        >
          <option value="">{t('training.new_profile')}</option>
          {profiles.data?.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </select>
        {!profile && (
          <Input
            className="w-56"
            value={name}
            maxLength={120}
            placeholder={t('training.new_profile_name')}
            aria-label={t('training.new_profile_name')}
            onChange={(event) => setName(event.target.value)}
          />
        )}
        <select
          className={selectClass}
          value={conditioning}
          aria-label={t('training.conditioning')}
          onChange={(event) => setConditioning(event.target.value)}
        >
          {['reference', 'transcript', 'none'].map((value) => (
            <option key={value} value={value}>
              {t('training.conditioning_' + value)}
            </option>
          ))}
        </select>
        <Button
          size="sm"
          disabled={busy || (!profile && !name.trim())}
          onClick={() => void submit()}
        >
          {t('common.save')}
        </Button>
      </div>
      <p className="text-xs text-muted-foreground">{t('training.attach_hint')}</p>
    </div>
  );
}
