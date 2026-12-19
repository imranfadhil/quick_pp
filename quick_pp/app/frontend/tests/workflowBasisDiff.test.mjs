import assert from 'node:assert/strict';
import test from 'node:test';
import { diffRuns } from '../src/lib/utils/workflowBasisDiff.ts';

test('diffRuns reports identical runs as same with no diffs', () => {
	const run = {
		method: 'archie',
		params_resolved: { m: 2.0, n: 2.0, rw: 0.05 },
		units: { rw: 'ohm.m' },
		inputs_used: [{ role: 'rt', mnemonic: 'RT', tier: 'raw' }]
	};
	const res = diffRuns(run, run, { primaryOrigin: 'user', secondaryOrigin: 'user' });
	assert.equal(res.diffStatus, 'same');
	assert.equal(res.hasDiff, false);
	assert.equal(res.modelChanged, false);
	assert.deepEqual(res.paramDiffs, []);
	assert.equal(res.inputTiersChanged, false);
	assert.equal(res.originChanged, false);
});

test('diffRuns detects model, parameter, unit, tier, and origin changes', () => {
	const previous = {
		method: 'archie',
		params_resolved: { m: 2.0, n: 2.0, rw: 0.05 },
		units: { rw: 'ohm.m' },
		inputs_used: [{ role: 'rt', mnemonic: 'RT', tier: 'raw' }]
	};
	const latest = {
		method: 'indonesian',
		params_resolved: { m: 1.85, n: 2.0, rw: 0.042 },
		units: { rw: 'ohm.m' },
		inputs_used: [{ role: 'rt', mnemonic: 'RT_ENV_CORR', tier: 'env_corrected' }]
	};
	const res = diffRuns(latest, previous, {
		primaryOrigin: 'calibrated',
		secondaryOrigin: 'user'
	});
	assert.equal(res.diffStatus, 'changed');
	assert.equal(res.hasDiff, true);
	assert.equal(res.modelChanged, true);
	assert.equal(res.secondaryModel, 'archie');
	assert.equal(res.primaryModel, 'indonesian');
	assert.deepEqual(res.paramDiffs, [
		{ key: 'm', before: '2', after: '1.85', unit: '' },
		{ key: 'rw', before: '0.05', after: '0.042', unit: 'ohm.m' }
	]);
	assert.equal(res.inputTiersChanged, true);
	assert.equal(res.originChanged, true);
});

test('diffRuns handles missing primary or secondary runs explicitly', () => {
	const run = { method: 'vshale_gr', params_resolved: { gr_min: 20 } };
	assert.equal(diffRuns(null, null).diffStatus, 'both_not_run');
	assert.equal(diffRuns(run, null).diffStatus, 'added');
	assert.equal(diffRuns(null, run).diffStatus, 'removed');
});

test('diffRuns unwraps { value, origin } parameter envelopes', () => {
	const prev = {
		method: 'archie',
		params_resolved: {
			method: { value: 'archie', origin: 'user' },
			a: { value: 1, origin: 'user' },
			m_p50: { value: 2.0, origin: 'user' },
			rw_p50: { value: 0.075, origin: 'calibrated' }
		}
	};
	const curr = {
		method: 'archie',
		params_resolved: {
			method: { value: 'archie', origin: 'user' },
			a: { value: 1, origin: 'user' },
			m_p50: { value: 1.85, origin: 'calibrated' },
			rw_p50: { value: 0.075, origin: 'calibrated' }
		}
	};
	const res = diffRuns(curr, prev);
	assert.equal(res.diffStatus, 'changed');
	assert.deepEqual(res.paramDiffs, [
		{ key: 'm_p50', before: '2', after: '1.85', unit: '' }
	]);
});
