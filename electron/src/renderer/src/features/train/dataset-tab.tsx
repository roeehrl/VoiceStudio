import { useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { UploadIcon, XIcon } from 'lucide-react';
import { toast } from 'sonner';
import { AudioPreviewButton } from '@/components/audio-preview-button';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Switch } from '@/components/ui/switch';
import { describeError } from '@/lib/api/client';
import { cn } from '@/lib/utils';
import { isActive, training, useClips, useDataset, useRefresh } from './api';
import { JobStatus, Panel, selectClass } from './parts';

const ROLES = ['train', 'holdout', 'val', 'dropped'] as const;

export function DatasetTab({ datasetId }: { datasetId: string }) {
  const { t } = useTranslation();
  const dataset = useDataset(datasetId);
  const refresh = useRefresh();
  const input = useRef<HTMLInputElement>(null);
  const [upload, setUpload] = useState<{ done: number; total: number } | null>(null);
  const [rejected, setRejected] = useState<{ name: string; reason: string }[]>([]);
  const [holdout, setHoldout] = useState<string[] | null>(null);
  const [verify, setVerify] = useState<boolean | null>(null);
  const [manual, setManual] = useState<boolean | null>(null);
  const [window, setWindow] = useState<{ file: string; start: string; end: string } | null>(null);
  const [role, setRole] = useState<string>('train');
  const data = dataset.data;
  const busy = isActive(data?.state);
  const prepared = Boolean(data?.stats);
  const clips = useClips(datasetId, role, prepared && !busy);
  if (!data) return <p className="text-sm text-muted-foreground">{t('common.loading')}</p>;
  const held = holdout ?? data.stats?.holdout_files ?? data.options.holdout_files ?? [];
  const verifyText = verify ?? data.options.verify_text;
  // The stretch cloning engines listen to: chosen by hand, or the longest unbroken one.
  const saved = data.options.reference;
  const manualRef = (manual ?? Boolean(saved)) && held.length > 0;
  const form = window ?? {
    file: saved?.file ?? '',
    start: saved ? String(saved.start) : '',
    end: saved ? String(saved.end) : '',
  };
  const refFile = held.includes(form.file) ? form.file : (held[0] ?? '');
  const refStart = Number(form.start);
  const refEnd = Number(form.end);
  const refValid = form.start !== '' && form.end !== '' && refStart >= 0 && refEnd - refStart >= 2;
  const reference = manualRef ? { file: refFile, start: refStart, end: refEnd } : null;

  const add = async (files: File[]) => {
    if (!files.length || upload) return;
    // Recordings first: a transcript is matched to its recording by name.
    const isText = (file: File) => /\.(json|srt|vtt)$/i.test(file.name);
    const ordered = [...files.filter((f) => !isText(f)), ...files.filter(isText)];
    const failures: { name: string; reason: string }[] = [];
    setRejected([]);
    for (let i = 0; i < ordered.length; i++) {
      setUpload({ done: i, total: ordered.length });
      try {
        failures.push(...(await training.upload(datasetId, [ordered[i]])).rejected);
      } catch (cause) {
        failures.push({ name: ordered[i].name, reason: describeError(cause) });
      }
    }
    setUpload(null);
    setRejected(failures);
    void refresh();
  };
  const act = (work: Promise<unknown>) =>
    void work.then(refresh, (cause) => toast.error(describeError(cause)));

  return (
    <div className="space-y-4">
      <Panel title={t('training.tab_recordings')}>
        <input
          ref={input}
          type="file"
          multiple
          accept="audio/*,.wav,.flac,.mp3,.m4a,.ogg,.opus,.json,.srt,.vtt"
          className="hidden"
          aria-label={t('training.add_recordings')}
          onChange={(event) => {
            const selected = Array.from(event.target.files || []);
            event.target.value = '';
            void add(selected);
          }}
        />
        <div
          className="space-y-2 rounded-lg border border-dashed border-border/70 p-4 text-center"
          onDragOver={(event) => event.preventDefault()}
          onDrop={(event) => {
            event.preventDefault();
            void add(Array.from(event.dataTransfer.files));
          }}
        >
          <Button disabled={Boolean(upload) || busy} onClick={() => input.current?.click()}>
            <UploadIcon />
            {t('training.add_recordings')}
          </Button>
          <p className="text-xs text-muted-foreground">
            {upload ? t('training.uploading', upload) : t('training.drop_hint')}
          </p>
          {upload && (
            <progress
              className="h-1.5 w-full accent-primary"
              max={upload.total}
              value={upload.done}
            />
          )}
        </div>
        {rejected.map((item) => (
          <p key={item.name} className="text-xs text-destructive">
            {item.name}: {item.reason}
          </p>
        ))}
        {data.files.length > 0 && (
          <ul className="divide-y divide-border/40 text-sm">
            {data.files.map((file) => (
              <li key={file.stem} className="flex items-center gap-2 py-1.5">
                <span className="min-w-0 flex-1 truncate">{file.name}</span>
                <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
                  {t('training.minutes', { minutes: (file.seconds / 60).toFixed(1) })}
                </span>
                <span className="w-28 shrink-0 truncate text-xs text-muted-foreground">
                  {t('training.transcript_' + (file.transcript ?? 'none'))}
                </span>
                <Button
                  size="xs"
                  variant={held.includes(file.stem) ? 'secondary' : 'ghost'}
                  aria-pressed={held.includes(file.stem)}
                  disabled={busy}
                  onClick={() =>
                    setHoldout(
                      held.includes(file.stem)
                        ? held.filter((s) => s !== file.stem)
                        : [...held, file.stem],
                    )
                  }
                >
                  {t('training.holdout')}
                </Button>
                <Button
                  size="icon-xs"
                  variant="ghost"
                  aria-label={t('common.remove', { term: file.name })}
                  disabled={busy}
                  onClick={() => act(training.removeFile(datasetId, file.stem))}
                >
                  <XIcon />
                </Button>
              </li>
            ))}
          </ul>
        )}
        {data.files.length > 0 && (
          <p className="text-xs text-muted-foreground">{t('training.holdout_hint')}</p>
        )}
      </Panel>

      {data.files.length > 0 && (
        <Panel
          title={t('training.prepare_title')}
          action={
            busy ? (
              <Button
                size="sm"
                variant="outline"
                onClick={() => act(training.cancelPrepare(datasetId))}
              >
                {t('common.stop')}
              </Button>
            ) : (
              <Button
                size="sm"
                disabled={manualRef && !refValid}
                onClick={() =>
                  act(
                    training.prepare(datasetId, {
                      holdout_files: held,
                      verify_text: verifyText,
                      reference,
                    }),
                  )
                }
              >
                {t(prepared ? 'training.prepare_again' : 'training.prepare')}
              </Button>
            )
          }
        >
          <label className="flex items-center gap-2 text-sm">
            <Switch checked={verifyText} disabled={busy} onCheckedChange={setVerify} />
            {t('training.verify_text')}
          </label>
          {held.length > 0 && (
            <div className="space-y-1.5">
              <label className="flex items-center gap-2 text-sm">
                <Switch checked={manualRef} disabled={busy} onCheckedChange={setManual} />
                {t('training.reference_manual')}
              </label>
              <p className="text-xs text-muted-foreground">{t('training.reference_manual_hint')}</p>
              {manualRef && (
                <div className="flex flex-wrap items-center gap-2 text-sm">
                  <select
                    className={selectClass}
                    aria-label={t('training.reference_clip')}
                    disabled={busy}
                    value={refFile}
                    onChange={(event) => setWindow({ ...form, file: event.target.value })}
                  >
                    {data.files
                      .filter((file) => held.includes(file.stem))
                      .map((file) => (
                        <option key={file.stem} value={file.stem}>
                          {file.name}
                        </option>
                      ))}
                  </select>
                  {(['start', 'end'] as const).map((edge) => (
                    <label key={edge} className="flex items-center gap-1.5">
                      <span className="text-xs text-muted-foreground">
                        {t(edge === 'start' ? 'training.reference_from' : 'training.reference_to')}
                      </span>
                      <Input
                        type="number"
                        className="w-24"
                        min={0}
                        step="any"
                        disabled={busy}
                        value={form[edge]}
                        onChange={(event) =>
                          setWindow({ ...form, file: refFile, [edge]: event.target.value })
                        }
                      />
                    </label>
                  ))}
                </div>
              )}
            </div>
          )}
          <JobStatus state={data.state} />
          {data.stats && !busy && (
            <div className="space-y-1 text-sm">
              <p>
                {t('training.stats_summary', {
                  train: data.stats.train_clips,
                  minutes: data.stats.train_minutes,
                  holdout: data.stats.holdout_clips,
                  dropped: data.stats.dropped_clips,
                })}
              </p>
              {Object.entries(data.stats.dropped).map(([reason, count]) => (
                <p key={reason} className="text-xs text-muted-foreground">
                  {count} · {t('training.dropped_' + reason, { defaultValue: reason })}
                </p>
              ))}
            </div>
          )}
        </Panel>
      )}

      {prepared && !busy && (
        <Panel title={t('training.clips_title')}>
          {data.reference && (
            <div className="flex items-start gap-2 rounded-lg bg-background/40 p-2 text-sm">
              <AudioPreviewButton
                src={training.clipUrl(datasetId, 'reference.wav')}
                source={'train-ref:' + datasetId}
              />
              <div className="min-w-0 flex-1">
                <p className="font-medium">
                  {t('training.reference_clip')} · {data.reference.file} ·{' '}
                  {t('training.seconds', { seconds: data.reference.seconds.toFixed(1) })}
                </p>
                <p dir="auto" className="text-xs text-muted-foreground">
                  {data.reference.text}
                </p>
              </div>
            </div>
          )}
          <div className="flex flex-wrap gap-1" role="tablist">
            {ROLES.map((value) => (
              <Button
                key={value}
                role="tab"
                aria-selected={role === value}
                size="xs"
                variant={role === value ? 'secondary' : 'ghost'}
                onClick={() => setRole(value)}
              >
                {t('training.role_' + value)}
              </Button>
            ))}
            {clips.data && (
              <span className="ml-auto self-center text-xs tabular-nums text-muted-foreground">
                {t('training.clips_showing', {
                  shown: clips.data.clips.length,
                  total: clips.data.total,
                })}
              </span>
            )}
          </div>
          <ul className="max-h-[28rem] divide-y divide-border/40 overflow-y-auto text-sm">
            {clips.data?.clips.map((clip) => (
              <li key={clip.clip} className="flex items-start gap-2 py-1.5">
                <AudioPreviewButton
                  src={training.clipUrl(datasetId, clip.clip)}
                  source={'train-clip:' + clip.clip}
                />
                <div className="min-w-0 flex-1">
                  <p dir="auto">{clip.text}</p>
                  {clip.dropped.length > 0 && (
                    <p className="text-xs text-destructive">
                      {clip.dropped
                        .map((reason) => t('training.dropped_' + reason, { defaultValue: reason }))
                        .join(' · ')}
                      {clip.dropped.includes('text_mismatch') && clip.heard
                        ? ` · ${clip.heard}`
                        : ''}
                    </p>
                  )}
                </div>
                <span
                  className={cn(
                    'shrink-0 text-xs tabular-nums text-muted-foreground',
                    clip.match != null && clip.match < 0.9 && 'text-destructive',
                  )}
                >
                  {t('training.seconds', { seconds: clip.duration.toFixed(1) })}
                  {clip.match != null && ` · ${Math.round(clip.match * 100)}%`}
                </span>
              </li>
            ))}
          </ul>
        </Panel>
      )}
    </div>
  );
}
