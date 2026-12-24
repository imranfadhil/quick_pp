export type ModalJobKind = 'export' | 'preflight';
export type TrackedJobStatus = 'idle' | 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';

export interface JobProgressSnapshot {
	job_id: string;
	status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
	progress: number;
	stage: string;
	queue_position?: number | null;
}

export interface TrackedJobProgress {
	jobId: string | null;
	status: TrackedJobStatus;
	progress: number;
	stage: string;
	queuePosition: number | null;
}

export interface DisplayedJobProgress extends TrackedJobProgress {
	kind: ModalJobKind;
	isQueued: boolean;
	badgeLabel: string;
	percentText: string;
	barWidthPct: number;
}

export function createIdleJobProgress(): TrackedJobProgress {
	return {
		jobId: null,
		status: 'idle',
		progress: 0,
		stage: '',
		queuePosition: null
	};
}

export function createStartingJobProgress(stage: string): TrackedJobProgress {
	return {
		jobId: null,
		status: 'queued',
		progress: 0,
		stage,
		queuePosition: null
	};
}

function clampProgress(value: unknown): number {
	const num = Number(value);
	if (!Number.isFinite(num)) return 0;
	return Math.max(0, Math.min(100, Math.round(num)));
}

/**
 * Merge a polled job status snapshot into the tracked job state while preventing:
 * - cross-job contamination (updates from a different job_id are ignored once bound)
 * - status regression (running/completed never jumps back to queued)
 * - backward progress jumps within the same active job
 */
export function applyJobProgressUpdate(
	prev: TrackedJobProgress,
	incoming: JobProgressSnapshot,
	fallbackStage: string
): TrackedJobProgress {
	if (prev.jobId && incoming.job_id && incoming.job_id !== prev.jobId) {
		return prev;
	}

	const boundJobId = prev.jobId ?? (incoming.job_id || null);
	const incomingStatus = incoming.status;
	const incomingProgress = clampProgress(incoming.progress);

	// Prevent a stale queued snapshot from regressing a job that is already running/completed.
	if (
		(prev.status === 'running' || prev.status === 'completed') &&
		incomingStatus === 'queued'
	) {
		return prev;
	}

	const nextStatus: TrackedJobStatus = incomingStatus;
	const isTerminal =
		nextStatus === 'completed' || nextStatus === 'failed' || nextStatus === 'cancelled';

	// Keep percentage monotonic while running; allow terminal 100% on completion.
	let nextProgress = incomingProgress;
	if (nextStatus === 'completed') {
		nextProgress = 100;
	} else if (nextStatus === 'running') {
		nextProgress = Math.max(prev.status === 'running' ? prev.progress : 0, incomingProgress);
	} else if (nextStatus === 'queued') {
		nextProgress = 0;
	} else if (isTerminal) {
		nextProgress = Math.max(prev.progress, incomingProgress);
	}

	// Preserve existing stage text if an out-of-order lower-progress update arrives.
	const regressedWhileRunning =
		prev.status === 'running' &&
		nextStatus === 'running' &&
		incomingProgress < prev.progress;

	const nextStage = regressedWhileRunning
		? prev.stage || fallbackStage
		: (incoming.stage || '').trim() || prev.stage || fallbackStage;

	const rawQPos = incoming.queue_position;
	const nextQueuePosition =
		nextStatus === 'queued' && typeof rawQPos === 'number' && Number.isFinite(rawQPos) && rawQPos > 0
			? Math.round(rawQPos)
			: null;

	return {
		jobId: boundJobId,
		status: nextStatus,
		progress: nextProgress,
		stage: nextStage,
		queuePosition: nextQueuePosition
	};
}

/**
 * Select the single progress banner to display in DeliverablesExportModal.
 * Export progress strictly takes precedence over pre-flight validation.
 */
export function selectDisplayedJobProgress(params: {
	isExporting: boolean;
	exportJob: TrackedJobProgress;
	isChecking: boolean;
	preflightJob: TrackedJobProgress;
}): DisplayedJobProgress | null {
	const { isExporting, exportJob, isChecking, preflightJob } = params;
	let kind: ModalJobKind | null = null;
	let active: TrackedJobProgress | null = null;

	if (isExporting) {
		kind = 'export';
		active = exportJob;
	} else if (isChecking) {
		kind = 'preflight';
		active = preflightJob;
	}

	if (!kind || !active) return null;

	const isQueued = active.status === 'queued';
	const queueSuffix =
		isQueued && active.queuePosition != null && active.queuePosition > 1
			? ` (#${active.queuePosition})`
			: '';

	return {
		...active,
		kind,
		isQueued,
		badgeLabel: kind === 'export' ? 'Export' : 'Pre-Flight',
		percentText: isQueued ? `Queued${queueSuffix}` : `${active.progress}%`,
		barWidthPct: isQueued ? 100 : Math.max(2, Math.min(100, active.progress))
	};
}
