import test from 'node:test';
import assert from 'node:assert/strict';

import {
	applyJobProgressUpdate,
	createIdleJobProgress,
	createStartingJobProgress,
	selectDisplayedJobProgress
} from '../src/lib/utils/exportJobProgress.ts';

test('applyJobProgressUpdate ignores updates from a different job_id (prevents preflight/export interleaving)', () => {
	let state = createStartingJobProgress('Queuing archive build...');
	state = applyJobProgressUpdate(
		state,
		{
			job_id: 'job_export_1',
			status: 'running',
			progress: 6,
			stage: 'Loading project wells & curves...'
		},
		'Building archive...'
	);
	assert.equal(state.jobId, 'job_export_1');
	assert.equal(state.status, 'running');
	assert.equal(state.progress, 6);
	assert.equal(state.stage, 'Loading project wells & curves...');

	// A stale queued pre-flight poll must never overwrite the bound export job.
	const afterRoguePreflight = applyJobProgressUpdate(
		state,
		{
			job_id: 'job_preflight_stale',
			status: 'queued',
			progress: 0,
			stage: 'Queued lightweight archive pre-flight...',
			queue_position: 2
		},
		'Building archive...'
	);
	assert.deepEqual(afterRoguePreflight, state);
});

test('applyJobProgressUpdate keeps progress monotonic and prevents running -> queued regression', () => {
	let state = createStartingJobProgress('Queuing archive build...');
	state = applyJobProgressUpdate(
		state,
		{
			job_id: 'job_export_2',
			status: 'queued',
			progress: 0,
			stage: 'Queued (position 2)...',
			queue_position: 2
		},
		'Building archive...'
	);
	assert.equal(state.status, 'queued');
	assert.equal(state.progress, 0);
	assert.equal(state.queuePosition, 2);

	state = applyJobProgressUpdate(
		state,
		{
			job_id: 'job_export_2',
			status: 'running',
			progress: 24,
			stage: 'Packaged well 2/9 (2-5-1)'
		},
		'Building archive...'
	);
	assert.equal(state.status, 'running');
	assert.equal(state.progress, 24);
	assert.equal(state.queuePosition, null);

	// Out-of-order stale queued snapshot is ignored
	const afterStaleQueued = applyJobProgressUpdate(
		state,
		{
			job_id: 'job_export_2',
			status: 'queued',
			progress: 0,
			stage: 'Queued archive export...',
			queue_position: 1
		},
		'Building archive...'
	);
	assert.deepEqual(afterStaleQueued, state);

	// Out-of-order lower running percentage does not jump bar or stage backwards
	const afterLowerPct = applyJobProgressUpdate(
		state,
		{
			job_id: 'job_export_2',
			status: 'running',
			progress: 12,
			stage: 'Resolving deliverables context...'
		},
		'Building archive...'
	);
	assert.equal(afterLowerPct.progress, 24);
	assert.equal(afterLowerPct.stage, 'Packaged well 2/9 (2-5-1)');

	// Completion snaps to 100%
	const done = applyJobProgressUpdate(
		afterLowerPct,
		{
			job_id: 'job_export_2',
			status: 'completed',
			progress: 100,
			stage: 'Downloading archive (.zip)...'
		},
		'Building archive...'
	);
	assert.equal(done.status, 'completed');
	assert.equal(done.progress, 100);
	assert.equal(done.stage, 'Downloading archive (.zip)...');
});

test('selectDisplayedJobProgress prioritizes export over preflight and formats queued vs running states cleanly', () => {
	const queuedPreflight = applyJobProgressUpdate(
		createStartingJobProgress('Validating package inventory...'),
		{
			job_id: 'job_pf_1',
			status: 'queued',
			progress: 0,
			stage: 'Queued lightweight archive pre-flight...',
			queue_position: 2
		},
		'Validating package inventory...'
	);
	const runningExport = applyJobProgressUpdate(
		createStartingJobProgress('Queuing archive build...'),
		{
			job_id: 'job_exp_1',
			status: 'running',
			progress: 35,
			stage: 'Packaged well 4/9 (2-5-4)'
		},
		'Building archive...'
	);

	// When both flags happen to be true, export strictly owns the progress display
	const shownExport = selectDisplayedJobProgress({
		isExporting: true,
		exportJob: runningExport,
		isChecking: true,
		preflightJob: queuedPreflight
	});
	assert.ok(shownExport);
	assert.equal(shownExport.kind, 'export');
	assert.equal(shownExport.badgeLabel, 'Export');
	assert.equal(shownExport.isQueued, false);
	assert.equal(shownExport.percentText, '35%');
	assert.equal(shownExport.barWidthPct, 35);

	// When only a queued pre-flight is active, show "Queued (#2)" rather than a stuck "0%"
	const shownQueuedPreflight = selectDisplayedJobProgress({
		isExporting: false,
		exportJob: createIdleJobProgress(),
		isChecking: true,
		preflightJob: queuedPreflight
	});
	assert.ok(shownQueuedPreflight);
	assert.equal(shownQueuedPreflight.kind, 'preflight');
	assert.equal(shownQueuedPreflight.badgeLabel, 'Pre-Flight');
	assert.equal(shownQueuedPreflight.isQueued, true);
	assert.equal(shownQueuedPreflight.percentText, 'Queued (#2)');

	// Idle returns null
	assert.equal(
		selectDisplayedJobProgress({
			isExporting: false,
			exportJob: createIdleJobProgress(),
			isChecking: false,
			preflightJob: createIdleJobProgress()
		}),
		null
	);
});
