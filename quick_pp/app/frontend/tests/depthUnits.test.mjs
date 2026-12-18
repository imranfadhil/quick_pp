import assert from 'node:assert/strict';
import test from 'node:test';
import {
	convertDepthInputDraft,
	convertDepthOrNull,
	convertDepthValue,
	depthAxisTicks,
	depthFromMeters,
	depthToMeters,
	displayUnitLabel,
	formatDepthInput,
	isDepthScaledUnit,
	isMeterZonalSummaryColumn,
	khFromMdMeters,
	khToMdMeters,
	khUnitLabel,
	normalizeDepthUnit,
	roundDepthForInput
} from '../src/lib/utils/depthUnits.ts';
import { roundInputNum } from '../src/lib/utils/formatters.ts';

test('converts depths between feet and meters without rounding', () => {
	assert.equal(depthToMeters(8440, 'ft'), 2572.512);
	assert.ok(Math.abs(depthFromMeters(2572.512, 'ft') - 8440) < 1e-10);
	assert.equal(depthToMeters(1000, 'm'), 1000);
	assert.equal(depthFromMeters(1000, 'm'), 1000);
	assert.ok(Math.abs(depthToMeters(depthFromMeters(-1234.56789, 'ft'), 'ft') + 1234.56789) < 1e-10);
});

test('foot axis ticks retain meter coordinates for plot interactions', () => {
	const ticks = depthAxisTicks([320, 300], 'ft');
	assert.ok(ticks.tickvals.length > 0);
	for (let i = 0; i < ticks.tickvals.length; i++) {
		assert.ok(Math.abs(ticks.tickvals[i] - Number(ticks.ticktext[i]) * 0.3048) < 1e-10);
		assert.ok(ticks.tickvals[i] >= 300 && ticks.tickvals[i] <= 320);
	}
	assert.deepEqual(depthAxisTicks([100, 100], 'ft'), { tickvals: [], ticktext: [] });
});

test('normalizes stored header depth unit strings and converts datum values cleanly', () => {
	assert.equal(normalizeDepthUnit('ft'), 'ft');
	assert.equal(normalizeDepthUnit('FEET'), 'ft');
	assert.equal(normalizeDepthUnit('F'), 'ft');
	assert.equal(normalizeDepthUnit('foot'), 'ft');
	assert.equal(normalizeDepthUnit('m'), 'm');
	assert.equal(normalizeDepthUnit('M'), 'm');
	assert.equal(normalizeDepthUnit(''), 'm');
	assert.equal(normalizeDepthUnit(undefined), 'm');

	// Stored in meters, displayed in feet
	assert.ok(Math.abs(convertDepthValue(30.48, 'm', 'ft') - 100) < 1e-10);
	// Stored in feet, displayed in meters
	assert.ok(Math.abs(convertDepthValue(100, 'FEET', 'm') - 30.48) < 1e-10);
	// Same unit is identity
	assert.equal(convertDepthValue(109.5, 'ft', 'ft'), 109.5);
	assert.equal(convertDepthValue(25, 'm', 'm'), 25);

	// Null-safe conversion
	assert.equal(convertDepthOrNull(null, 'm', 'ft'), null);
	assert.equal(convertDepthOrNull(undefined, 'ft', 'm'), null);
	assert.equal(convertDepthOrNull(Number.NaN, 'm', 'ft'), null);
	assert.ok(Math.abs(convertDepthOrNull(30.48, 'm', 'ft') - 100) < 1e-10);
});

test('identifies meter-valued zonal reservoir summary columns without matching ratios', () => {
	for (const col of [
		'top',
		'bottom',
		'gross',
		'net',
		'net_pay',
		'net_res',
		'hcpt',
		'mean_hcpt',
		'top_depth',
		'gross_thickness',
		'tvdss'
	]) {
		assert.equal(isMeterZonalSummaryColumn(col), true, `expected ${col} to be meter-valued`);
	}
	for (const col of [
		'zones',
		'flag',
		'ntg',
		'ntg_pay',
		'av_vshale',
		'av_phit',
		'av_swt',
		'av_bvhc',
		'av_perm_gm',
		'kv_kh_ratio',
		'stoiip_p50'
	]) {
		assert.equal(isMeterZonalSummaryColumn(col), false, `expected ${col} NOT to be meter-valued`);
	}
});

test('converts kh between mD·m and mD·ft in lockstep with active depth unit', () => {
	assert.equal(khUnitLabel('m'), 'mD·m');
	assert.equal(khUnitLabel('ft'), 'mD·ft');
	assert.equal(displayUnitLabel('m', 'ft'), 'ft');
	assert.equal(displayUnitLabel('mD·m', 'ft'), 'mD·ft');
	assert.equal(displayUnitLabel('mD·m', 'm'), 'mD·m');
	assert.equal(displayUnitLabel('mD', 'ft'), 'mD');
	assert.equal(isDepthScaledUnit('m'), true);
	assert.equal(isDepthScaledUnit('mD·m'), true);
	assert.equal(isDepthScaledUnit('mD'), false);

	// 1000 mD·ft == 304.8 mD·m
	assert.ok(Math.abs(khToMdMeters(1000, 'ft') - 304.8) < 1e-10);
	assert.ok(Math.abs(khFromMdMeters(304.8, 'ft') - 1000) < 1e-10);
	assert.equal(khToMdMeters(304.8, 'm'), 304.8);
	assert.equal(khFromMdMeters(304.8, 'm'), 304.8);
});

test('formats depth inputs and drafts cleanly without floating-point noise', () => {
	// 3468.62 m / 0.3048 = 11379.98687664042 ft -> should display cleanly as 11379.99
	assert.equal(roundDepthForInput(3468.62, 'ft'), 11379.99);
	assert.equal(formatDepthInput(3468.62, 'ft'), '11379.99');
	// Exact foot depth drops trailing zeros
	assert.equal(formatDepthInput(3337.56, 'ft'), '10950');
	// Meters preserve clean decimals without noise
	assert.equal(formatDepthInput(3468.62, 'm'), '3468.62');
	assert.equal(formatDepthInput(-0.0001, 'm'), '0');
	assert.equal(formatDepthInput(null, 'ft'), '');
	assert.equal(formatDepthInput(undefined, 'm'), '');
	assert.equal(formatDepthInput(Number.NaN, 'ft'), '');

	// Draft conversion across unit toggle
	assert.equal(convertDepthInputDraft('3468.62', 'm', 'ft'), '11379.99');
	assert.equal(convertDepthInputDraft('10950', 'ft', 'm'), '3337.56');
	assert.equal(convertDepthInputDraft('', 'm', 'ft'), '');
	assert.equal(convertDepthInputDraft('abc', 'm', 'ft'), 'abc');

	// Generic input number rounding
	assert.equal(roundInputNum(0.15000000000000002, 3), 0.15);
	assert.equal(roundInputNum(1.23456789, 4), 1.2346);
	assert.equal(roundInputNum(-0.00001, 3), 0);
	assert.equal(roundInputNum(null, 3), '');
});
