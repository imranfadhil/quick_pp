import assert from 'node:assert/strict';
import test from 'node:test';
import {
	formatCompactInputSource,
	isCoreCorrectedMnemonic,
	isRawBackupMnemonic,
	resolveCurveEditInfo
} from '../src/lib/utils/curveProvenance.ts';

test('resolveCurveEditInfo distinguishes import-mapped curves from analyst remaps without heuristic guessing', () => {
	// 1. LAS import alias stays in Edited with 'import' tone
	const imported = resolveCurveEditInfo('RT', {
		curveProvenance: {
			RT: {
				origin: 'las_import',
				sources: ['ILD'],
				root_source: 'ILD',
				filename: 'well_1.las',
				source_unit: 'OHMM',
				stored_unit: 'ohm.m'
			}
		},
		curves: { RT: [10], ILD: [10], LLD: [20] }
	});
	assert.equal(imported.edited, true);
	assert.equal(imported.tone, 'import');
	assert.equal(imported.label, 'import: ILD');
	assert.equal(imported.isImportOnly, true);
	assert.match(imported.tooltip ?? '', /well_1\.las/);

	// 2. Analyst duplicates LLD -> RT (with RT_ORI backup from ILD)
	const duplicated = resolveCurveEditInfo('RT', {
		curveProvenance: {
			RT: {
				origin: 'duplicate',
				sources: ['LLD'],
				root_source: 'LLD',
				backup_curve: 'RT_ORI',
				backup_source: 'ILD',
				history: [
					{ origin: 'las_import', sources: ['ILD'] },
					{ origin: 'duplicate', sources: ['LLD'] }
				]
			}
		},
		curves: { RT: [20], RT_ORI: [10], ILD: [10], LLD: [20] }
	});
	assert.equal(duplicated.edited, true);
	assert.equal(duplicated.tone, 'analyst');
	assert.equal(duplicated.label, 'from LLD');
	assert.equal(duplicated.backupSource, 'ILD');
	assert.match(duplicated.tooltip ?? '', /Duplicated from LLD/);
	assert.match(duplicated.tooltip ?? '', /Backup: RT_ORI \(originally from ILD\)/);
	assert.match(duplicated.tooltip ?? '', /History: import\(ILD\) → dup\(LLD\)/);
	assert.equal(formatCompactInputSource(duplicated), 'from LLD');

	// 3. Native RT with ILD/LLD also in well MUST NOT falsely guess 'from ILD'
	const nativeRt = resolveCurveEditInfo('RT', {
		curveProvenance: {},
		curveLineage: [{ source_mnemonic: 'RT', stored_curve: 'RT' }],
		curves: { RT: [15], ILD: [10], LLD: [20] }
	});
	assert.equal(nativeRt.edited, false);
});

test('resolveCurveEditInfo overlays pending unsaved edits cleanly over committed provenance', () => {
	const pendingSplice = resolveCurveEditInfo('RT', {
		curveProvenance: {
			RT: { origin: 'las_import', sources: ['ILD'], root_source: 'ILD' }
		},
		pendingCurveProvenance: {
			RT: {
				origin: 'splice',
				sources: ['ILD', 'LLD'],
				operation: 'Splice (blend)',
				backup_curve: 'RT_ORI',
				backup_source: 'ILD'
			}
		},
		curves: { RT: [15], RT_ORI: [10], ILD: [10], LLD: [20] }
	});
	assert.equal(pendingSplice.edited, true);
	assert.equal(pendingSplice.tone, 'pending');
	assert.equal(pendingSplice.label, 'spliced: ILD + LLD');
	assert.match(pendingSplice.tooltip ?? '', /Unsaved preview/);
});

test('resolveCurveEditInfo keeps raw core and raw backups in raw, while classifying shifted/corrected core as edited', () => {
	// Unmodified raw core stays raw
	assert.equal(
		resolveCurveEditInfo('CPORE', { curves: { CPORE: [0.2], CPERM: [50] } }).edited,
		false
	);
	assert.equal(
		resolveCurveEditInfo('CPERM', { curves: { CPORE: [0.2], CPERM: [50] } }).edited,
		false
	);

	// Raw backups (_UNSHIFTED, _AMB, _AIR, _ORI) stay raw
	for (const backup of ['CPORE_UNSHIFTED', 'CPORE_AMB', 'CPERM_AIR', 'GR_ORI']) {
		assert.equal(isRawBackupMnemonic(backup), true);
		assert.equal(resolveCurveEditInfo(backup, { coreShiftApplied: true }).edited, false);
	}

	// Shifted core (via _UNSHIFTED backup) is edited with 'core shifted' badge
	const shiftedCore = resolveCurveEditInfo('CPORE', {
		curves: { CPORE: [0.2], CPORE_UNSHIFTED: [0.2] }
	});
	assert.equal(shiftedCore.edited, true);
	assert.equal(shiftedCore.label, 'core shifted');
	assert.equal(shiftedCore.backupCurve, 'CPORE_UNSHIFTED');

	// Stress/Klinkenberg corrected core (via _AMB/_AIR backup or sample metadata) is edited
	const stressCore = resolveCurveEditInfo('CPORE', {
		curves: { CPORE: [0.19], CPORE_AMB: [0.2] }
	});
	assert.equal(stressCore.edited, true);
	assert.equal(stressCore.label, 'stress corr');

	const klinkCore = resolveCurveEditInfo('CPERM', {
		curves: { CPERM: [42] },
		coreSamples: [{ perm_air: 55 }]
	});
	assert.equal(klinkCore.edited, true);
	assert.equal(klinkCore.label, 'klinkenberg');

	// Explicitly suffixed shifted/corrected core curves
	assert.equal(isCoreCorrectedMnemonic('CPORE_NOBP'), true);
	assert.equal(isCoreCorrectedMnemonic('CPERM_KLINK'), true);
	assert.equal(resolveCurveEditInfo('CPERM_KLINK', {}).label, 'klinkenberg');

	// Conditioned/corrected raw log variants get clear edited badges
	assert.equal(resolveCurveEditInfo('GR_ENV_CORR', {}).label, 'env corr');
	assert.equal(resolveCurveEditInfo('RHOB_DEN_CORR', {}).label, 'den corr');
	assert.equal(resolveCurveEditInfo('RHOB_HC', {}).label, 'hc corr');
	assert.equal(resolveCurveEditInfo('GR_NORM', {}).label, 'normalized');
	assert.equal(resolveCurveEditInfo('DTC_CORR', {}).label, 'sonic corr');
});
