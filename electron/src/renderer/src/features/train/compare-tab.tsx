import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { toast } from 'sonner';
import { AudioPreviewButton } from '@/components/audio-preview-button';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import { describeError } from '@/lib/api/client';
import { useEngines } from '@/hooks/use-engines';
import { cn } from '@/lib/utils';
import {
  isActive,
  training,
  useEvaluation,
  useRefresh,
  type AddonEngine,
  type DatasetSummary,
  type Evaluation,
  type Overview,
} from './api';
import { DeleteButton, JobStatus, Panel, fixed, selectClass } from './parts';

export function CompareTab({ dataset, overview }: { dataset: DatasetSummary; overview: Overview }) {
  const { t } = useTranslation();
  const refresh = useRefresh();
  const engines = useEngines();
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [alone, setAlone] = useState(false);
  const [lines, setLines] = useState(6);
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState<string | null>(null);
  const evaluations = overview.evaluations.filter((e) => e.dataset_id === dataset.id);
  const shown = evaluations.find((e) => e.id === open) ?? evaluations[0] ?? null;
  const prepared = dataset.state.status === 'done' && dataset.reference != null;
  const cloning = (engines.data?.tts?.backends ?? []).filter(
    (engine) => engine.available && engine.supports_cloning !== false,
  );
  const addons = overview.engines ?? [];
  const checkpoints = overview.runs
    .filter((run) => run.dataset_id === dataset.id)
    .flatMap((run) => run.checkpoints.map((c) => ({ run, checkpoint: c })));
  const toggle = (key: string) =>
    setPicked((current) => {
      const next = new Set(current);
      if (!next.delete(key)) next.add(key);
      return next;
    });
  const start = async () => {
    const candidates: Record<string, string>[] = [];
    for (const key of picked) {
      const [kind, a, b] = key.split('|');
      if (kind === 'engine') candidates.push({ engine_id: a });
      else {
        candidates.push({ run_id: a, checkpoint: b });
        if (alone) candidates.push({ run_id: a, checkpoint: b, conditioning: 'none' });
      }
    }
    setBusy(true);
    try {
      const made = await training.evaluate({
        dataset_id: dataset.id,
        candidates,
        line_count: lines,
      });
      setOpen(made.id);
    } catch (cause) {
      toast.error(describeError(cause));
    } finally {
      setBusy(false);
      void refresh();
    }
  };
  const row = (key: string, label: string, note?: string) => (
    <label key={key} className="flex items-center gap-2 text-sm">
      <input type="checkbox" checked={picked.has(key)} onChange={() => toggle(key)} />
      <span className="min-w-0 flex-1 truncate">{label}</span>
      {note && <span className="shrink-0 text-xs text-muted-foreground">{note}</span>}
    </label>
  );
  return (
    <div className="space-y-4">
      <Panel
        title={t('training.compare_title')}
        action={
          <Button
            size="sm"
            disabled={
              busy || !prepared || picked.size === 0 || evaluations.some((e) => isActive(e.state))
            }
            onClick={() => void start()}
          >
            {t('training.start_evaluation')}
          </Button>
        }
      >
        <p className="text-sm text-muted-foreground">{t('training.compare_intro')}</p>
        {!prepared && (
          <p className="text-xs text-muted-foreground">{t('training.need_prepared')}</p>
        )}
        {!overview.voice_scoring.available && (
          <p className="text-xs text-muted-foreground">
            {t('training.voice_scoring_off', { note: overview.voice_scoring.note ?? '' })}
          </p>
        )}
        {checkpoints.length > 0 && (
          <div className="space-y-1">
            <h3 className="text-xs font-medium text-muted-foreground">
              {t('training.candidate_checkpoints')}
            </h3>
            {checkpoints.map(({ run, checkpoint }) =>
              row(
                `trained|${run.id}|${checkpoint.name}`,
                `${run.name} · ${
                  checkpoint.epoch != null
                    ? t('training.epoch', { epoch: fixed(checkpoint.epoch, 0) })
                    : checkpoint.name
                }`,
              ),
            )}
            <label className="flex items-center gap-2 pt-1 text-xs text-muted-foreground">
              <Switch checked={alone} onCheckedChange={setAlone} />
              {t('training.also_without_reference')}
            </label>
          </div>
        )}
        <div className="space-y-1">
          <h3 className="text-xs font-medium text-muted-foreground">
            {t('training.candidate_engines')}
          </h3>
          {cloning.map((engine) => row(`engine|${engine.id}`, engine.display_name))}
          {addons
            .filter((addon) => addon.ready && !cloning.some((engine) => engine.id === addon.id))
            .map((addon) => row(`engine|${addon.id}`, addon.display_name))}
          {engines.data && cloning.length === 0 && !addons.some((addon) => addon.ready) && (
            <p className="text-xs text-muted-foreground">{t('training.no_engines')}</p>
          )}
        </div>
        {addons.some((addon) => !addon.ready) && (
          <div className="space-y-2">
            <h3 className="text-xs font-medium text-muted-foreground">
              {t('training.addon_engines')}
            </h3>
            <p className="text-xs text-muted-foreground">{t('training.addon_engines_hint')}</p>
            {addons
              .filter((addon) => !addon.ready)
              .map((addon) => (
                <AddonRow key={addon.id} addon={addon} />
              ))}
          </div>
        )}
        <label className="flex items-center gap-2 text-sm">
          <span>{t('training.line_count')}</span>
          <select
            className={selectClass}
            value={lines}
            onChange={(event) => setLines(Number(event.target.value))}
          >
            {[3, 6, 9, 12].map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </label>
      </Panel>
      {evaluations.length > 1 && (
        <div className="flex flex-wrap gap-1">
          {evaluations.map((evaluation) => (
            <Button
              key={evaluation.id}
              size="xs"
              variant={evaluation.id === shown?.id ? 'secondary' : 'ghost'}
              onClick={() => setOpen(evaluation.id)}
            >
              {evaluation.name}
            </Button>
          ))}
        </div>
      )}
      {shown && <Results key={shown.id} summary={shown} datasetId={dataset.id} />}
    </div>
  );
}

function AddonRow({ addon }: { addon: AddonEngine }) {
  const { t } = useTranslation();
  const refresh = useRefresh();
  return (
    <div className="space-y-1.5 rounded-lg bg-background/40 p-2">
      <div className="flex items-center gap-2">
        <span className="min-w-0 flex-1 truncate text-sm">{addon.display_name}</span>
        {addon.non_commercial && (
          <span className="shrink-0 rounded-full border border-border/60 px-2 py-0.5 text-[11px] text-muted-foreground">
            {t('training.non_commercial')}
          </span>
        )}
        {addon.managed && (
          <Button
            size="xs"
            variant="outline"
            disabled={isActive(addon.setup)}
            onClick={() =>
              void training
                .setupEngine(addon.id)
                .then(refresh, (cause) => toast.error(describeError(cause)))
            }
          >
            {t('training.trainer_setup')}
          </Button>
        )}
      </div>
      <p className="text-xs text-muted-foreground">
        {addon.summary}
        {' · '}
        {addon.license}
        {addon.download_gb > 0 && ' · ' + t('training.addon_download', { gb: addon.download_gb })}
      </p>
      {!addon.managed && <p className="text-xs text-muted-foreground">{addon.ready_detail}</p>}
      {addon.setup.status && addon.setup.status !== 'done' && <JobStatus state={addon.setup} />}
      {addon.setup_log && (
        <pre className="max-h-32 overflow-auto rounded-md bg-background/50 p-2 text-[11px] text-muted-foreground">
          {addon.setup_log}
        </pre>
      )}
    </div>
  );
}

function Results({ summary, datasetId }: { summary: Evaluation; datasetId: string }) {
  const { t } = useTranslation();
  const refresh = useRefresh();
  const detail = useEvaluation(summary.id);
  const evaluation = detail.data ?? summary;
  const live = isActive(evaluation.state);
  const act = (work: Promise<unknown>) =>
    void work.then(refresh, (cause) => toast.error(describeError(cause)));
  const label = (id: string) => evaluation.candidates.find((c) => c.id === id)?.label ?? id;
  const model = (id: string) => evaluation.candidates.find((c) => c.id === id)?.model ?? null;
  // Engine names carry a long description in brackets; the model that spoke says more.
  const short = (id: string) => {
    const name = label(id).replace(/\s*\([^)]*\)\s*$/, '') || label(id);
    const spoke = model(id)?.split('/').pop();
    return spoke ? `${name} · ${spoke}` : name;
  };
  const scores = [...evaluation.summary].sort((a, b) => (b.voice ?? -1) - (a.voice ?? -1));
  const best = scores[0]?.voice ?? null;
  const real = evaluation.real;
  const columns = ['voice', 'words', 'pitch', 'range', 'pace', 'pauses', 'speed'];
  return (
    <Panel
      title={evaluation.name}
      action={
        <span className="flex items-center gap-1">
          {live ? (
            <Button
              size="sm"
              variant="outline"
              onClick={() => act(training.cancelEvaluation(evaluation.id))}
            >
              {t('common.stop')}
            </Button>
          ) : (
            evaluation.state.status !== 'done' && (
              <Button
                size="sm"
                variant="outline"
                onClick={() => act(training.continueEvaluation(evaluation.id))}
              >
                {t('training.continue')}
              </Button>
            )
          )}
          <DeleteButton
            label={evaluation.name}
            disabled={live}
            onDelete={() => act(training.deleteEvaluation(evaluation.id))}
          />
        </span>
      }
    >
      {evaluation.state.status !== 'done' && <JobStatus state={evaluation.state} />}
      {real?.voice && (
        <p className="text-xs text-muted-foreground">
          {t('training.voice_ceiling', { mean: real.voice.mean.toFixed(2) })}
        </p>
      )}
      {real?.voice_note && <p className="text-xs text-muted-foreground">{real.voice_note}</p>}
      {real?.includes_training_clips && (
        <p className="text-xs text-muted-foreground">{t('training.real_borrowed')}</p>
      )}
      {scores.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-muted-foreground">
                <th className="py-1 pr-3 font-medium">{t('training.col_candidate')}</th>
                {columns.map((column) => (
                  <th key={column} className="px-2 py-1 text-right font-medium">
                    {t('training.col_' + column)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="tabular-nums">
              {real && (
                <tr className="border-t border-border/40 text-muted-foreground">
                  <td className="py-1.5 pr-3">{t('training.real_speaker')}</td>
                  <td className="px-2 text-right">{fixed(real.voice?.mean)}</td>
                  <td className="px-2 text-right">–</td>
                  <td className="px-2 text-right">{fixed(real.f0_hz, 0)}</td>
                  <td className="px-2 text-right">{fixed(real.f0_range_st, 1)}</td>
                  <td className="px-2 text-right">{fixed(real.cps, 1)}</td>
                  <td className="px-2 text-right">–</td>
                  <td className="px-2 text-right">–</td>
                </tr>
              )}
              {scores.map((score) => (
                <tr key={score.candidate} className="border-t border-border/40">
                  <td
                    className="max-w-[18rem] truncate py-1.5 pr-3"
                    title={
                      score.error ??
                      [label(score.candidate), model(score.candidate)].filter(Boolean).join(' · ')
                    }
                  >
                    {short(score.candidate)}
                    {score.failed > 0 && (
                      <span className="text-xs text-destructive">
                        {' · '}
                        {t('training.takes_failed', { count: score.failed })}
                      </span>
                    )}
                  </td>
                  <td
                    className={cn(
                      'px-2 text-right',
                      best != null && score.voice === best && 'font-semibold text-foreground',
                    )}
                  >
                    {fixed(score.voice)}
                  </td>
                  <td
                    className={cn(
                      'px-2 text-right',
                      score.match != null && score.match < 0.9 && 'text-destructive',
                    )}
                  >
                    {score.match == null ? '–' : Math.round(score.match * 100) + '%'}
                  </td>
                  <td className="px-2 text-right">{fixed(score.f0_hz, 0)}</td>
                  <td className="px-2 text-right">{fixed(score.f0_range_st, 1)}</td>
                  <td className="px-2 text-right">{fixed(score.cps, 1)}</td>
                  <td className="px-2 text-right">{score.long_pauses}</td>
                  <td className="px-2 text-right">
                    {score.speed == null
                      ? '–'
                      : t('training.seconds', { seconds: score.speed.toFixed(2) })}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-muted-foreground">{t('training.columns_hint')}</p>
        </div>
      )}
      {(evaluation.takes?.length ?? 0) > 0 && (
        <div className="space-y-3">
          <h3 className="text-xs font-medium text-muted-foreground">{t('training.listen')}</h3>
          {evaluation.lines.map((line, index) => (
            <div key={index} className="space-y-1 rounded-lg bg-background/40 p-2">
              <p dir="auto" className="text-sm">
                {line.text}
              </p>
              <div className="flex flex-wrap gap-x-4 gap-y-1">
                {line.real_clip && (
                  <span className="inline-flex items-center gap-1 text-xs font-medium">
                    <AudioPreviewButton
                      src={training.clipUrl(datasetId, line.real_clip)}
                      source={`eval-real:${evaluation.id}:${index}`}
                    />
                    {t('training.real_speaker')}
                  </span>
                )}
                {evaluation.takes
                  ?.filter((take) => take.line === index && !take.error)
                  .map((take) => (
                    <span key={take.file} className="inline-flex items-center gap-1 text-xs">
                      <AudioPreviewButton
                        src={training.takeUrl(evaluation.id, take.file)}
                        source={`eval:${evaluation.id}:${take.file}`}
                      />
                      <span className="max-w-[14rem] truncate" title={label(take.candidate)}>
                        {short(take.candidate)}
                      </span>
                      {take.voice != null && (
                        <span className="tabular-nums text-muted-foreground">
                          {take.voice.toFixed(2)}
                        </span>
                      )}
                    </span>
                  ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </Panel>
  );
}
