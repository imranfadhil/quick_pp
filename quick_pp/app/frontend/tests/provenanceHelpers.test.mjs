import assert from 'node:assert/strict';
import test from 'node:test';
import {
	buildFluidSalinityProvenance,
	computeClippingQc,
	detectDraftParamDiffs,
	detectMixedScopeRuns,
	extractActiveManualOverrides,
	formatProvenanceAuditMarkdown,
	formatProvenanceValue,
	normalizeProvenanceModuleKey,
	renderSsotMarkdownToHtml,
	splitStalenessForOutputs
} from '../src/lib/utils/provenanceHelpers.ts';

test('computeClippingQc separates low/high clipping and ignores non-finite values', () => {
	const qc = computeClippingQc([0.0, 0.25, 0.5, 1.0, Number.NaN, null], 0.0, 1.0);
	assert.equal(qc.n_total, 6);
	assert.equal(qc.n_valid, 4);
	assert.equal(qc.n_nan, 2);
	assert.equal(qc.n_clipped, 2);
	assert.equal(qc.n_clipped_low, 1);
	assert.equal(qc.n_clipped_high, 1);
	assert.equal(qc.clipped_pct, 50.0);
});

test('splitStalenessForOutputs distinguishes upstream-stale outputs from downstream stale curves', () => {
	const res = splitStalenessForOutputs(
		['SWT', 'SWE'],
		{
			SWT: {
				stage: 'SATURATION',
				stale_reasons: [{ stage: 'POROSITY', module: 'porosity', run_id: 'r-1' }]
			},
			PERM: {
				stage: 'PERMEABILITY',
				stale_reasons: [{ stage: 'SATURATION', module: 'saturation', run_id: 'r-2' }]
			}
		},
		['SWT', 'PERM', 'PAY_FLAG']
	);
	assert.equal(res.staleUpstream.length, 1);
	assert.equal(res.staleUpstream[0].curve, 'SWT');
	assert.equal(res.staleUpstream[0].reasons[0].module, 'porosity');
	assert.deepEqual(res.staleDownstream, ['PERM', 'PAY_FLAG']);
});

test('detectDraftParamDiffs flags changed scalar controls and skips zone-override maps', () => {
	const diffs = detectDraftParamDiffs(
		{
			method: { value: 'dual_water', origin: 'user' },
			m: { value: { zones: { SandA: 1.95 }, fallback: { rows: 10, mode: 'constant', value: 2.0 } }, origin: 'electrical_zone' },
			n: { value: 2.0, origin: 'user' }
		},
		{
			method: 'waxman_smits',
			m: 2.1,
			n: 2.0
		}
	);
	assert.deepEqual(Object.keys(diffs), ['method']);
	assert.equal(diffs.method.committed, 'dual_water');
	assert.equal(diffs.method.draft, 'waxman_smits');
});

test('formatProvenanceValue formats nested zone maps cleanly and audit markdown includes units', () => {
	const formatted = formatProvenanceValue({
		zones: { SandA: 1.95, SandB: 2.1 },
		fallback: { rows: 12, mode: 'constant', value: 2.0 }
	});
	assert.ok(formatted.includes('SandA: 1.95'));
	assert.ok(formatted.includes('fallback (12 rows): constant=2'));

	const md = formatProvenanceAuditMarkdown('Saturation Equation & Provenance', {
		method: 'dual_water',
		basis: 'total',
		run_id: 'run-1234',
		params_used: { rw_p50: { value: 0.045, origin: 'fluid_system' } },
		units: { rw_p50: 'ohm·m' },
		inputs_used: [{ role: 'resistivity', curve: 'RT_ENV_CORR', tier: 'env_corrected' }],
		closure_checks: [{ label: 'HCPV conservation', status: 'pass', detail: 'max 0.0001' }]
	});
	assert.ok(md.includes('`rw_p50` | 0.045 | ohm·m | fluid_system'));
	assert.ok(md.includes('RT_ENV_CORR'));
	assert.ok(md.includes('[PASS] HCPV conservation'));
	assert.equal(normalizeProvenanceModuleKey('perm'), 'permeability');
	assert.equal(normalizeProvenanceModuleKey('toc'), 'source_rock');
});

test('renderSsotMarkdownToHtml renders equations, tables, headings, and escapes HTML', () => {
	const md = [
		'## Saturation Models {#method-saturation-models}',
		'',
		'Exact closure: $\\phi_t(1-S_{wt}) = \\phi_e(1-S_{we})$ and <script>alert(1)</script>.',
		'',
		'$$S_w^n = \\frac{a R_w}{\\phi^m R_t}$$',
		'',
		'| Model | Basis |',
		'| :--- | :---: |',
		'| **Archie** | `SWT` |'
	].join('\n');
	const html = renderSsotMarkdownToHtml(md);
	assert.ok(!html.includes('{#method-saturation-models}'));
	assert.ok(!html.includes('<script>'));
	assert.ok(html.includes('&lt;script&gt;'));
	assert.ok(html.includes('ssot-math-inline'));
	assert.ok(html.includes('ssot-math-block'));
	assert.ok(html.includes('<table'));
	assert.ok(html.includes('<strong>Archie</strong>'));
});

test('extractActiveManualOverrides and detectMixedScopeRuns detect interval overrides and mixed scopes', () => {
	const overrides = extractActiveManualOverrides(
		[
			{
				run_id: 'ov-1',
				module: 'manual_override',
				output_curves: ['PHIT'],
				override_metadata: {
					curve_name: 'PHIT',
					md_top: 2100,
					md_bottom: 2110,
					operation: 'constant',
					value: 0.14,
					reason_comment: 'Calcite streak from core'
				}
			},
			{
				run_id: 'ov-2',
				module: 'manual_override',
				output_curves: ['SWT'],
				override_metadata: { curve_name: 'SWT', md_top: 2200, md_bottom: 2205, operation: 'constant', value: 1.0 }
			}
		],
		['PHIT', 'PHIE']
	);
	assert.equal(overrides.length, 1);
	assert.equal(overrides[0].curve, 'PHIT');
	assert.equal(overrides[0].reason, 'Calcite streak from core');

	const mixed = detectMixedScopeRuns([
		{ run_id: 'r3', method: 'dual_water', scope: { mode: 'zones', zones: ['SAND_B'] } },
		{ run_id: 'r2', method: 'archie', scope: { mode: 'zones', zones: ['SAND_A'] } },
		{ run_id: 'r1', method: 'archie', scope: { mode: 'full_well' } }
	]);
	assert.ok(mixed !== null);
	assert.equal(mixed.scopes.length, 2);
	assert.ok(mixed.message.includes('SAND_B'));
	assert.ok(mixed.message.includes('dual_water'));

	// Full-well run on top supersedes older partial runs -> no mixed-scope warning
	const clean = detectMixedScopeRuns([
		{ run_id: 'r4', method: 'dual_water', scope: { mode: 'full_well' } },
		{ run_id: 'r3', method: 'archie', scope: { mode: 'zones', zones: ['SAND_A'] } }
	]);
	assert.equal(clean, null);
});

test('buildFluidSalinityProvenance and formatProvenanceValue preserve multi-system salinities', () => {
	const fromApplied = buildFluidSalinityProvenance({
		useFluidSystems: true,
		defaultSalinity: 35000,
		fallbackMode: 'default',
		appliedMeta: {
			fallback_rows: 14,
			propagated_rows: 0,
			fallback_mode: 'default',
			systems: {
				Shallow_Aquifer: { value: 18000, rw_p50: 0.145, rows: 120 },
				Deep_HPHT: { value: 95000, rw_p50: 0.032, rows: 90 }
			}
		}
	});
	assert.equal(fromApplied.origin, 'fluid_system + fallback');
	assert.deepEqual(fromApplied.value, {
		systems: { Shallow_Aquifer: 18000, Deep_HPHT: 95000 },
		fallback: { rows: 14, mode: 'default', value: 35000 }
	});

	const formatted = formatProvenanceValue(fromApplied.value);
	assert.ok(formatted.includes('Shallow_Aquifer: 1.800e+4'));
	assert.ok(formatted.includes('Deep_HPHT: 9.500e+4'));
	assert.ok(formatted.includes('fallback (14 rows): default=3.500e+4'));

	const fromProjectSystems = buildFluidSalinityProvenance({
		useFluidSystems: true,
		defaultSalinity: 30000,
		fluidSystems: [
			{ pressure_system: 'Sys_A', formation_water_salinity_ppm: 12000 },
			{ pressure_system: 'Sys_B', formation_water_salinity_ppm: 58000 }
		]
	});
	assert.equal(fromProjectSystems.origin, 'fluid_system');
	assert.deepEqual(fromProjectSystems.value, {
		systems: { Sys_A: 12000, Sys_B: 58000 },
		fallback: { mode: 'default', value: 30000 }
	});

	const disabled = buildFluidSalinityProvenance({
		useFluidSystems: false,
		defaultSalinity: 35000,
		fluidSystems: [{ pressure_system: 'Sys_A', formation_water_salinity_ppm: 12000 }]
	});
	assert.equal(disabled.origin, 'user');
	assert.equal(disabled.value, 35000);
});
