import assert from 'node:assert/strict';
import test from 'node:test';
import {
	CHOO_SHF_FLUID_PRESETS,
	deriveChooShfGroups,
	seedChooShfFwlM
} from '../src/lib/utils/chooShf.ts';

test('deriveChooShfGroups groups by pressure_system when tagged and falls back to zones', () => {
	const taggedTops = [
		{ name: 'Sand-1', depth: 2000, pressure_system: 'Upper' },
		{ name: 'Sand-2', depth: 2040, pressure_system: 'Upper' },
		{ name: 'Sand-3', depth: 2120, pressure_system: 'Lower' }
	];
	const grouped = deriveChooShfGroups(taggedTops);
	assert.equal(grouped.mode, 'pressure_system');
	assert.deepEqual(grouped.groups, [
		{ name: 'Upper', zones: ['Sand-1', 'Sand-2'] },
		{ name: 'Lower', zones: ['Sand-3'] }
	]);

	// Filtering to a single zone collapses cleanly to single mode
	const filtered = deriveChooShfGroups(taggedTops, ['Sand-1']);
	assert.equal(filtered.mode, 'single');
	assert.deepEqual(filtered.groups, [{ name: 'Upper', zones: ['Sand-1'] }]);

	// Untagged multi-zone tops fall back to per-zone mode
	const untagged = deriveChooShfGroups([
		{ name: 'Zone-A', depth: 1800 },
		{ name: 'Zone-B', depth: 1900 }
	]);
	assert.equal(untagged.mode, 'zone');
	assert.deepEqual(untagged.groups, [
		{ name: 'Zone-A', zones: ['Zone-A'] },
		{ name: 'Zone-B', zones: ['Zone-B'] }
	]);
});

test('seedChooShfFwlM prioritizes shfFwlByZone, then matching contact, then fallback', () => {
	const contacts = [
		{ type: 'FWL', name: 'Upper FWL', depth: 2075 },
		{ type: 'GOC', name: 'Upper GOC', depth: 2010 }
	];
	// Direct match in Multi-Well SHF fwlByZone wins
	assert.equal(
		seedChooShfFwlM('Upper', ['Sand-1'], contacts, { Upper: 2080 }, 2100),
		2080
	);
	// Member zone match in fwlByZone wins over contact
	assert.equal(
		seedChooShfFwlM('Upper', ['Sand-1'], contacts, { 'Sand-1': 2078 }, 2100),
		2078
	);
	// Matching water contact (ignoring GOC) is used when fwlByZone has no entry
	assert.equal(seedChooShfFwlM('Upper', ['Sand-1'], contacts, {}, 2100), 2075);
	// Fallback when multiple water contacts don't match by name
	const multiContacts = [
		{ type: 'OWC', name: 'Other-1', depth: 2050 },
		{ type: 'OWC', name: 'Other-2', depth: 2150 }
	];
	assert.equal(seedChooShfFwlM('Lower', ['Sand-3'], multiContacts, {}, 2160), 2160);
	assert.equal(seedChooShfFwlM('Lower', ['Sand-3'], multiContacts, {}, 0), null);
	assert.ok(CHOO_SHF_FLUID_PRESETS.oil.gw > CHOO_SHF_FLUID_PRESETS.oil.ghc);
	assert.ok(CHOO_SHF_FLUID_PRESETS.gas.gw > CHOO_SHF_FLUID_PRESETS.gas.ghc);
});
