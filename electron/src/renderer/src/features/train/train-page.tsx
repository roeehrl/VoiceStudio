import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { GraduationCapIcon, PlusIcon } from 'lucide-react';
import { toast } from 'sonner';
import { WorkspaceHeader } from '@/components/app-shell/workspace-header';
import { SecondarySidebar } from '@/components/workspace-sidebar';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { describeError } from '@/lib/api/client';
import { useProfiles } from '@/hooks/use-profiles';
import { cn } from '@/lib/utils';
import { isActive, training, useOverview, useRefresh } from './api';
import { DeleteButton, Panel } from './parts';
import { DatasetTab } from './dataset-tab';
import { TrainTab } from './train-tab';
import { CompareTab } from './compare-tab';

const TABS = ['recordings', 'train', 'compare'] as const;

export function TrainPage() {
  const { t } = useTranslation();
  const overview = useOverview();
  const refresh = useRefresh();
  const profiles = useProfiles();
  const [selected, setSelected] = useState<string | null>(null);
  const [tab, setTab] = useState<(typeof TABS)[number]>('recordings');
  const [creating, setCreating] = useState(false);
  const datasets = overview.data?.datasets ?? [];
  const current = datasets.find((d) => d.id === selected) ?? datasets[0] ?? null;
  const voices = overview.data?.voices ?? [];
  const profileName = (id: string) => profiles.data?.find((p) => p.id === id)?.name ?? id;

  return (
    <div className="flex h-full min-h-0 flex-col">
      <WorkspaceHeader>
        <h1>{t('training.nav')}</h1>
      </WorkspaceHeader>
      <div className="flex min-h-0 flex-1 @max-[40rem]:flex-col">
        <SecondarySidebar
          title={t('training.nav')}
          icon={GraduationCapIcon}
          size="wide"
          variant="controls"
          className="space-y-3"
        >
          <p className="text-xs text-muted-foreground">{t('training.intro')}</p>
          <section className="space-y-1.5">
            <h2 className="text-xs font-medium text-muted-foreground">{t('training.datasets')}</h2>
            {datasets.length === 0 && !creating && (
              <p className="text-xs text-muted-foreground">{t('training.no_datasets')}</p>
            )}
            {datasets.map((dataset) => (
              <div key={dataset.id} className="flex items-center gap-1">
                <button
                  type="button"
                  aria-current={dataset.id === current?.id}
                  onClick={() => setSelected(dataset.id)}
                  className={cn(
                    'min-w-0 flex-1 rounded-lg px-2 py-1.5 text-left text-sm outline-none hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring',
                    dataset.id === current?.id && 'bg-muted font-medium',
                  )}
                >
                  <span className="block truncate">{dataset.name}</span>
                  <span className="block truncate text-xs font-normal text-muted-foreground">
                    {t('training.dataset_meta', {
                      files: dataset.files,
                      minutes: Math.round(dataset.seconds / 60),
                    })}
                    {' · '}
                    {t('training.status_' + dataset.state.status, {
                      defaultValue: dataset.state.status,
                    })}
                  </span>
                </button>
                <DeleteButton
                  label={dataset.name}
                  disabled={isActive(dataset.state)}
                  onDelete={() =>
                    void training
                      .deleteDataset(dataset.id)
                      .then(refresh, (cause) => toast.error(describeError(cause)))
                  }
                />
              </div>
            ))}
            {creating ? (
              <NewDataset
                onDone={(id) => {
                  setCreating(false);
                  if (id) setSelected(id);
                  void refresh();
                }}
              />
            ) : (
              <Button
                size="sm"
                variant="outline"
                className="w-full"
                onClick={() => setCreating(true)}
              >
                <PlusIcon />
                {t('training.new_dataset')}
              </Button>
            )}
          </section>
          {voices.length > 0 && (
            <section className="space-y-1.5 border-t border-border/50 pt-3">
              <h2 className="text-xs font-medium text-muted-foreground">
                {t('training.trained_voices')}
              </h2>
              {voices.map((voice) => (
                <div key={voice.profile_id} className="flex items-center gap-1 text-sm">
                  <div className="min-w-0 flex-1 px-2">
                    <span className="block truncate">{profileName(voice.profile_id)}</span>
                    <span className="block truncate text-xs text-muted-foreground">
                      {voice.run_name} · {voice.checkpoint}
                    </span>
                  </div>
                  <DeleteButton
                    label={profileName(voice.profile_id)}
                    onDelete={() =>
                      void training
                        .detach(voice.profile_id)
                        .then(refresh, (cause) => toast.error(describeError(cause)))
                    }
                  />
                </div>
              ))}
              <p className="px-2 text-xs text-muted-foreground">
                {t('training.trained_voices_hint')}
              </p>
            </section>
          )}
        </SecondarySidebar>
        <main className="min-w-0 flex-1 overflow-y-auto p-5">
          {!current || !overview.data ? (
            <p className="text-sm text-muted-foreground">
              {overview.isError ? describeError(overview.error) : t('training.select_dataset')}
            </p>
          ) : (
            <div className="mx-auto max-w-4xl space-y-4">
              <div className="flex flex-wrap items-center gap-1" role="tablist">
                {TABS.map((value) => (
                  <Button
                    key={value}
                    role="tab"
                    aria-selected={tab === value}
                    size="sm"
                    variant={tab === value ? 'secondary' : 'ghost'}
                    onClick={() => setTab(value)}
                  >
                    {t('training.tab_' + value)}
                  </Button>
                ))}
                <span className="ml-auto truncate text-sm text-muted-foreground">
                  {[current.name, current.speaker, current.language].filter(Boolean).join(' · ')}
                </span>
              </div>
              {tab === 'recordings' && <DatasetTab key={current.id} datasetId={current.id} />}
              {tab === 'train' && (
                <TrainTab key={current.id} dataset={current} overview={overview.data} />
              )}
              {tab === 'compare' && (
                <CompareTab key={current.id} dataset={current} overview={overview.data} />
              )}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

function NewDataset({ onDone }: { onDone: (id: string | null) => void }) {
  const { t } = useTranslation();
  const [name, setName] = useState('');
  const [speaker, setSpeaker] = useState('');
  const [language, setLanguage] = useState('');
  const [basis, setBasis] = useState('');
  const [busy, setBusy] = useState(false);
  const submit = async () => {
    setBusy(true);
    try {
      const made = await training.createDataset({
        name: name.trim(),
        speaker: speaker.trim(),
        language: language.trim(),
        consent_basis: basis,
      });
      onDone(made.id);
    } catch (cause) {
      toast.error(describeError(cause));
    } finally {
      setBusy(false);
    }
  };
  return (
    <Panel className="space-y-2 p-3">
      <Input
        value={name}
        onChange={(event) => setName(event.target.value)}
        placeholder={t('training.name')}
        aria-label={t('training.name')}
        maxLength={120}
      />
      <Input
        value={speaker}
        onChange={(event) => setSpeaker(event.target.value)}
        placeholder={t('training.speaker')}
        aria-label={t('training.speaker')}
        maxLength={120}
      />
      <Input
        value={language}
        onChange={(event) => setLanguage(event.target.value)}
        placeholder={t('training.language_code')}
        aria-label={t('training.language_code')}
        maxLength={16}
      />
      <fieldset className="space-y-1 text-xs">
        <legend className="font-medium">{t('training.consent_title')}</legend>
        {['own_voice', 'speaker_permission'].map((value) => (
          <label key={value} className="flex items-start gap-2">
            <input
              type="radio"
              name="training-consent"
              className="mt-0.5"
              checked={basis === value}
              onChange={() => setBasis(value)}
            />
            <span>{t('training.consent_' + value)}</span>
          </label>
        ))}
      </fieldset>
      <div className="flex justify-end gap-1">
        <Button size="sm" variant="ghost" onClick={() => onDone(null)}>
          {t('common.cancel')}
        </Button>
        <Button size="sm" disabled={busy || !name.trim() || !basis} onClick={() => void submit()}>
          {t('training.create')}
        </Button>
      </div>
    </Panel>
  );
}
