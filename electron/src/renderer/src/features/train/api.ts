import { useQuery, useQueryClient } from '@tanstack/react-query';
import { apiJson, apiPath } from '@/lib/api/client';

export interface JobState {
  status: string;
  stage?: string;
  progress?: number;
  message?: string;
  error?: string | null;
}
export interface TrainerParam {
  key: string;
  label: string;
  kind: 'int' | 'float' | 'bool';
  default: number | boolean;
  min: number | null;
  max: number | null;
  help: string;
  advanced: boolean;
}
export interface Trainer {
  id: string;
  engine_id: string;
  display_name: string;
  summary: string;
  license: string;
  memory_note: string;
  params: TrainerParam[];
  ready: boolean;
  ready_detail: string;
  managed: boolean;
  setup: JobState;
  setup_log: string;
  engine_ready: boolean;
  engine_detail: string;
}
export interface AddonEngine {
  id: string;
  display_name: string;
  summary: string;
  license: string;
  non_commercial: boolean;
  homepage: string;
  download_gb: number;
  ready: boolean;
  ready_detail: string;
  managed: boolean;
  setup: JobState;
  setup_log: string;
}
export interface DatasetStats {
  clips: number;
  minutes: number;
  train_clips: number;
  train_minutes: number;
  val_clips: number;
  holdout_clips: number;
  dropped_clips: number;
  dropped: Record<string, number>;
  holdout_files: string[];
}
export interface Reference {
  file: string;
  start: number;
  end: number;
  seconds: number;
  text: string;
}
export interface ReferenceWindow {
  file: string;
  start: number;
  end: number;
}
export interface DatasetSummary {
  id: string;
  name: string;
  language: string | null;
  speaker: string;
  state: JobState;
  stats: DatasetStats | null;
  reference: Reference | null;
  files: number;
  seconds: number;
}
export interface DatasetFile {
  stem: string;
  name: string;
  seconds: number;
  transcript: 'upload' | 'asr' | null;
  segments: number;
}
export interface Dataset extends Omit<DatasetSummary, 'files'> {
  files: DatasetFile[];
  options: {
    holdout_files: string[];
    verify_text: boolean;
    reference: ReferenceWindow | null;
  };
}
export interface Clip {
  clip: string;
  file: string;
  duration: number;
  text: string;
  heard?: string;
  match?: number;
  floor_db: number;
  role: string;
  dropped: string[];
}
export interface Checkpoint {
  name: string;
  step: number;
  epoch: number | null;
  val_loss: number | null;
}
export interface Run {
  id: string;
  name: string;
  dataset_id: string;
  trainer_id: string;
  engine_id: string;
  plan: { total_steps: number; estimated_seconds: number; checkpoints: number };
  train_clips: number;
  train_minutes: number;
  created_at: number;
  state: JobState;
  progress: {
    step: number;
    total_steps: number;
    stage: string;
    last_loss: number | null;
    eta_seconds: number | null;
  };
  checkpoints: Checkpoint[];
  losses?: [number, number][];
  log_tail?: string;
}
export interface Candidate {
  id: string;
  label: string;
  kind: 'engine' | 'trained';
  conditioning: string;
  model?: string | null;
}
export interface CandidateScore {
  candidate: string;
  takes: number;
  failed: number;
  error: string | null;
  voice: number | null;
  match: number | null;
  f0_hz: number | null;
  f0_range_st: number | null;
  cps: number | null;
  long_pauses: number;
  speed: number | null;
}
export interface Take {
  candidate: string;
  line: number;
  file: string;
  error?: string;
  voice?: number | null;
  match?: number;
  seconds?: number;
}
export interface Evaluation {
  id: string;
  name: string;
  dataset_id: string;
  created_at: number;
  state: JobState;
  lines: { text: string; real_clip: string | null }[];
  candidates: Candidate[];
  real: {
    clips: number;
    f0_hz: number | null;
    f0_range_st: number | null;
    cps: number | null;
    voice: { mean: number; min: number; max: number } | null;
    voice_note: string | null;
    includes_training_clips: boolean;
  } | null;
  summary: CandidateScore[];
  takes?: Take[];
}
export interface TrainedVoice {
  profile_id: string;
  engine_id: string;
  run_id: string;
  run_name: string;
  checkpoint: string;
  conditioning: string;
}
export interface Overview {
  trainers: Trainer[];
  engines: AddonEngine[];
  datasets: DatasetSummary[];
  runs: Run[];
  evaluations: Evaluation[];
  voices: TrainedVoice[];
  voice_scoring: { available: boolean; note: string | null };
}

const ACTIVE = new Set(['queued', 'running', 'starting', 'stopping']);
export const isActive = (state?: JobState | null) => ACTIVE.has(state?.status ?? '');

const KEY = ['training'] as const;

export function useOverview() {
  return useQuery({
    queryKey: [...KEY, 'overview'],
    queryFn: ({ signal }) => apiJson<Overview>('/training/overview', { signal }),
    refetchInterval: (query) => {
      const data = query.state.data;
      const busy =
        data &&
        (data.datasets.some((d) => isActive(d.state)) ||
          data.runs.some((r) => isActive(r.state)) ||
          data.evaluations.some((e) => isActive(e.state)) ||
          data.trainers.some((t) => isActive(t.setup)) ||
          data.engines.some((e) => isActive(e.setup)));
      return busy ? 2000 : 20000;
    },
  });
}

function useOne<T extends { state: JobState }>(kind: string, id: string | null) {
  return useQuery({
    queryKey: [...KEY, kind, id],
    enabled: Boolean(id),
    queryFn: ({ signal }) => apiJson<T>(`/training/${kind}/${encodeURIComponent(id!)}`, { signal }),
    refetchInterval: (query) => (isActive(query.state.data?.state) ? 2000 : false),
  });
}
export const useDataset = (id: string | null) => useOne<Dataset>('datasets', id);
export const useRun = (id: string | null) => useOne<Run>('runs', id);
export const useEvaluation = (id: string | null) => useOne<Evaluation>('evaluations', id);

export function useClips(datasetId: string, role: string, enabled: boolean) {
  return useQuery({
    queryKey: [...KEY, 'clips', datasetId, role],
    enabled,
    queryFn: ({ signal }) =>
      apiJson<{ total: number; clips: Clip[] }>(
        `/training/datasets/${encodeURIComponent(datasetId)}/clips?` +
          new URLSearchParams({ limit: '200', ...(role ? { role } : {}) }),
        { signal },
      ),
  });
}

export function useRefresh() {
  const client = useQueryClient();
  return () => client.invalidateQueries({ queryKey: KEY });
}

const post = <T>(path: string, body?: unknown) =>
  apiJson<T>(path, { method: 'POST', body: JSON.stringify(body ?? {}) });
const del = (path: string) => apiJson<unknown>(path, { method: 'DELETE' });
const enc = encodeURIComponent;

export const training = {
  createDataset: (body: {
    name: string;
    language: string;
    speaker: string;
    consent_basis: string;
  }) => post<Dataset>('/training/datasets', body),
  deleteDataset: (id: string) => del(`/training/datasets/${enc(id)}`),
  upload: (id: string, files: File[]) => {
    const body = new FormData();
    for (const file of files) body.append('files', file, file.name);
    return apiJson<{ rejected: { name: string; reason: string }[] }>(
      `/training/datasets/${enc(id)}/files`,
      { method: 'POST', body },
    );
  },
  removeFile: (id: string, stem: string) => del(`/training/datasets/${enc(id)}/files/${enc(stem)}`),
  prepare: (
    id: string,
    options: { holdout_files: string[]; verify_text: boolean; reference: ReferenceWindow | null },
  ) => post(`/training/datasets/${enc(id)}/prepare`, options),
  cancelPrepare: (id: string) => post(`/training/datasets/${enc(id)}/cancel`),
  setupTrainer: (id: string) => post(`/training/trainers/${enc(id)}/setup`),
  setupEngine: (id: string) => post(`/training/engines/${enc(id)}/setup`),
  startRun: (body: {
    dataset_id: string;
    trainer_id: string;
    name: string;
    params: Record<string, number | boolean>;
  }) => post<Run>('/training/runs', body),
  continueRun: (id: string) => post(`/training/runs/${enc(id)}/start`),
  stopRun: (id: string) => post(`/training/runs/${enc(id)}/stop`),
  deleteRun: (id: string) => del(`/training/runs/${enc(id)}`),
  evaluate: (body: {
    dataset_id: string;
    candidates: Record<string, string>[];
    line_count: number;
  }) => post<Evaluation>('/training/evaluations', body),
  continueEvaluation: (id: string) => post(`/training/evaluations/${enc(id)}/start`),
  cancelEvaluation: (id: string) => post(`/training/evaluations/${enc(id)}/cancel`),
  deleteEvaluation: (id: string) => del(`/training/evaluations/${enc(id)}`),
  attach: (body: {
    run_id: string;
    checkpoint: string;
    conditioning: string;
    profile_id?: string;
    new_profile_name?: string;
  }) => post<TrainedVoice>('/training/voices', body),
  detach: (profileId: string) => del(`/training/voices/${enc(profileId)}`),
  clipUrl: (datasetId: string, name: string) =>
    apiPath(`/training/datasets/${enc(datasetId)}/audio/${enc(name)}`),
  takeUrl: (evalId: string, name: string) =>
    apiPath(`/training/evaluations/${enc(evalId)}/audio/${enc(name)}`),
};
