/**
 * Canonical Curve Provenance types & badge formatting helpers.
 *
 * Mirrors backend `header.curve_provenance` (SSOT in `quick_pp/core/curve_provenance.py`)
 * without mutating immutable LAS `header.curve_lineage` and without fragile
 * mnemonic-guessing heuristics.
 */

export type CurveProvenanceOrigin =
	| 'las_import'
	| 'duplicate'
	| 'rename'
	| 'transform'
	| 'splice'
	| 'alias_map'
	| 'outer_limits'
	| 'unit_scale'
	| 'manual_override'
	| 'core_shift'
	| 'core_corr';

export interface CurveProvenanceHistoryItem {
	origin?: string;
	sources?: string[];
	operation?: string | null;
	at_utc?: string | null;
}

export interface CurveProvenanceEntry {
	origin: CurveProvenanceOrigin | string;
	sources: string[];
	root_source?: string | null;
	operation?: string | null;
	source_unit?: string | null;
	stored_unit?: string | null;
	filename?: string | null;
	backup_curve?: string | null;
	backup_source?: string | null;
	unit_warning?: string | null;
	updated_at_utc?: string | null;
	history?: CurveProvenanceHistoryItem[];
}

export type CurveEditBadgeTone = 'import' | 'analyst' | 'pending';

export interface CurveEditBadgeInfo {
	edited: boolean;
	tone?: CurveEditBadgeTone;
	/** Concise pill label shown next to the curve mnemonic */
	label?: string;
	/** Full human-readable provenance tooltip (action, source, backup, trail) */
	tooltip?: string;
	/** Primary source mnemonic (e.g. 'LLD') */
	source?: string;
	sources?: string[];
	reason?: string;
	origin?: string;
	backupCurve?: string | null;
	backupSource?: string | null;
	unitWarning?: string | null;
	isImportOnly?: boolean;
}

const CORE_LOG_CURVES = new Set(['CPORE', 'CPERM', 'CPERMV', 'CPOR', 'CKHA', 'CKVA', 'CGD']);

const RAW_BACKUP_SUFFIXES = ['_ORI', '_UNSHIFTED', '_AMB', '_AIR'];

const CORE_CORRECTED_SUFFIXES = [
	'_SHIFTED',
	'_NOBP',
	'_KLINK',
	'_KLINKENBERG',
	'_RES',
	'_LIQUID',
	'_OVERBURDEN',
	'_CORR'
];

export function isRawBackupMnemonic(curveName: string): boolean {
	const up = cleanMnem(curveName);
	if (!up) return false;
	return RAW_BACKUP_SUFFIXES.some((suf) => up.endsWith(suf));
}

const CONDITIONED_RAW_SUFFIXES: ReadonlyArray<{ suffix: string; label: string; desc: string }> = [
	{ suffix: '_ENV_CORR', label: 'env corr', desc: 'Environmental borehole correction' },
	{ suffix: '_DEN_CORR', label: 'den corr', desc: 'Density badhole correction' },
	{ suffix: '_NEU_CORR', label: 'neu corr', desc: 'Neutron badhole correction' },
	{ suffix: '_HC', label: 'hc corr', desc: 'Hydrocarbon effect correction' },
	{ suffix: '_NORM', label: 'normalized', desc: 'Multi-well log normalization' },
	{ suffix: '_ENH', label: 'enhanced', desc: 'Resolution enhancement' },
	{ suffix: '_RECON', label: 'badhole recon', desc: 'Badhole log reconstruction' },
	{ suffix: '_IMP', label: 'imputed', desc: 'Imputed raw log' },
	{ suffix: '_FILLED', label: 'filled', desc: 'Gap-filled raw log' }
];

const CONDITIONED_RAW_NAMES = new Set(['DTC_CORR', 'DTS_CORR']);

export function isConditionedRawMnemonic(curveName: string): boolean {
	const up = cleanMnem(curveName);
	if (!up || isRawBackupMnemonic(up)) return false;
	if (CONDITIONED_RAW_NAMES.has(up)) return true;
	return CONDITIONED_RAW_SUFFIXES.some((item) => up.endsWith(item.suffix));
}
export function isCoreCorrectedMnemonic(curveName: string): boolean {
	const up = cleanMnem(curveName);
	if (!up || isRawBackupMnemonic(up)) return false;
	for (const base of CORE_LOG_CURVES) {
		if (up.startsWith(`${base}_`) && CORE_CORRECTED_SUFFIXES.some((suf) => up.endsWith(suf))) {
			return true;
		}
	}
	return false;
}

function cleanMnem(s: unknown): string {
	return String(s ?? '')
		.trim()
		.toUpperCase();
}

function formatHistoryTrail(history?: CurveProvenanceHistoryItem[]): string {
	if (!Array.isArray(history) || history.length <= 1) return '';
	const parts = history
		.slice(-4)
		.map((h) => {
			const srcs = Array.isArray(h.sources) ? h.sources.filter(Boolean).join(' + ') : '';
			const op = h.operation?.trim();
			if (h.origin === 'las_import') return `import(${srcs || '?'})`;
			if (h.origin === 'duplicate') return `dup(${srcs || '?'})`;
			if (h.origin === 'rename') return `rename(${srcs || '?'})`;
			if (h.origin === 'splice') return `splice(${srcs || '?'})`;
			if (h.origin === 'alias_map') return `alias(${srcs || '?'})`;
			return op || h.origin || 'edit';
		})
		.filter(Boolean);
	return parts.length > 1 ? `History: ${parts.join(' → ')}` : '';
}

function buildTooltip(
	curve: string,
	entry: CurveProvenanceEntry,
	hasOriBackup: boolean,
	isPending: boolean
): string {
	const lines: string[] = [];
	const srcs = (entry.sources ?? []).map(cleanMnem).filter(Boolean);
	const srcText = srcs.join(' + ');
	const op = entry.operation?.trim();

	if (entry.origin === 'las_import') {
		const unitPart =
			entry.source_unit && entry.stored_unit && entry.source_unit !== entry.stored_unit
				? ` (${entry.source_unit} → ${entry.stored_unit})`
				: entry.source_unit
					? ` (${entry.source_unit})`
					: '';
		const filePart = entry.filename ? ` from ${entry.filename}` : '';
		lines.push(`Imported${filePart}: ${srcText || curve}${unitPart} → ${curve}`);
	} else if (entry.origin === 'duplicate') {
		lines.push(`Duplicated from ${srcText || curve} → ${curve}`);
	} else if (entry.origin === 'rename') {
		const rootNote =
			entry.root_source && entry.root_source !== srcText
				? ` (original: ${entry.root_source})`
				: '';
		lines.push(`Renamed from ${srcText || curve} → ${curve}${rootNote}`);
	} else if (entry.origin === 'splice') {
		lines.push(`${op || 'Spliced'}: ${srcText || curve} → ${curve}`);
	} else if (entry.origin === 'alias_map') {
		lines.push(`${op || 'Aliased'} (${srcText || curve} → ${curve})`);
	} else if (entry.origin === 'outer_limits' || entry.origin === 'unit_scale') {
		lines.push(`${op || entry.origin}${srcText && srcText !== curve ? ` from ${srcText}` : ''}`);
	} else {
		const rootNote =
			entry.root_source && entry.root_source !== curve ? ` (source: ${entry.root_source})` : '';
		lines.push(`${op || 'Edited'} on ${curve}${rootNote}`);
	}

	if (isPending) {
		lines.push('Unsaved preview (click Save to persist)');
	}

	const backupCurve = entry.backup_curve || (hasOriBackup ? `${curve}_ORI` : null);
	if (backupCurve) {
		const bSrc = entry.backup_source;
		lines.push(
			bSrc && bSrc !== curve
				? `Backup: ${backupCurve} (originally from ${bSrc})`
				: `Backup: ${backupCurve}`
		);
	}

	if (entry.unit_warning) {
		lines.push(`⚠ ${entry.unit_warning}`);
	}

	const trail = formatHistoryTrail(entry.history);
	if (trail) {
		lines.push(trail);
	}

	return lines.join('\n');
}

/**
 * Resolve the authoritative edit/provenance badge for a curve mnemonic.
 */
export function resolveCurveEditInfo(
	curveName: string,
	ctx: {
		curveProvenance?: Record<string, CurveProvenanceEntry> | null;
		pendingCurveProvenance?: Record<string, CurveProvenanceEntry> | null;
		curveLineage?: Array<Record<string, any>> | null;
		curves?: Record<string, unknown> | null;
		pendingQaqcEditCurves?: string[] | null;
		coreShiftApplied?: boolean;
		coreSamples?: Array<Record<string, any>> | null;
	}
): CurveEditBadgeInfo {
	const up = cleanMnem(curveName);
	if (!up || isRawBackupMnemonic(up)) return { edited: false };

	if (isCoreCorrectedMnemonic(up)) {
		const isShift = up.endsWith('_SHIFTED');
		const isKlink = up.endsWith('_KLINK') || up.endsWith('_KLINKENBERG') || up.endsWith('_LIQUID');
		const label = isShift ? 'core shifted' : isKlink ? 'klinkenberg' : 'core corr';
		return {
			edited: true,
			tone: 'analyst',
			label,
			tooltip: `Shifted/corrected core curve (${up})`,
			reason: label,
			origin: isShift ? 'core_shift' : 'core_corr',
			isImportOnly: false
		};
	}

	if (isConditionedRawMnemonic(up)) {
		if (CONDITIONED_RAW_NAMES.has(up)) {
			return {
				edited: true,
				tone: 'analyst',
				label: 'sonic corr',
				tooltip: `Conditioned / corrected sonic log (${up})`,
				reason: 'sonic correction',
				origin: 'transform',
				isImportOnly: false
			};
		}
		const match = CONDITIONED_RAW_SUFFIXES.find((item) => up.endsWith(item.suffix));
		if (match) {
			return {
				edited: true,
				tone: 'analyst',
				label: match.label,
				tooltip: `${match.desc} (${up})`,
				reason: match.label,
				origin: 'transform',
				isImportOnly: false
			};
		}
	}

	const hasOriBackup = Boolean(ctx.curves && ctx.curves[`${up}_ORI`]);
	const pendingEntry = ctx.pendingCurveProvenance?.[up];
	const committedEntry = ctx.curveProvenance?.[up];
	const activeEntry = pendingEntry ?? committedEntry;
	const isPending = Boolean(pendingEntry);

	if (activeEntry) {
		const origin = String(activeEntry.origin || 'transform').toLowerCase();
		const srcs = (activeEntry.sources ?? []).map(cleanMnem).filter(Boolean);
		const primarySrc = srcs[0] ?? cleanMnem(activeEntry.root_source);
		const rootSrc = cleanMnem(activeEntry.root_source) || primarySrc;
		const backupCurve = activeEntry.backup_curve || (hasOriBackup ? `${up}_ORI` : null);
		const backupSource = activeEntry.backup_source ?? null;

		const isImportOnly = origin === 'las_import' && !hasOriBackup && !isPending;
		const tone: CurveEditBadgeTone = isPending
			? 'pending'
			: isImportOnly
				? 'import'
				: 'analyst';

		let label: string;
		let reason: string;
		if (origin === 'las_import') {
			label = primarySrc && primarySrc !== up ? `import: ${primarySrc}` : 'imported';
			reason = 'mapped on import';
		} else if (origin === 'splice') {
			const shortSrcs = srcs.length <= 2 ? srcs.join(' + ') : `${srcs[0]} +${srcs.length - 1}`;
			label = shortSrcs ? `spliced: ${shortSrcs}` : 'spliced';
			reason = 'spliced';
		} else if (origin === 'duplicate' || origin === 'rename' || origin === 'alias_map') {
			label = primarySrc && primarySrc !== up ? `from ${primarySrc}` : origin;
			reason =
				origin === 'duplicate'
					? 'duplicated'
					: origin === 'rename'
						? 'renamed'
						: 'aliased';
		} else {
			// transform / outer_limits / unit_scale / manual_override
			if (primarySrc && primarySrc !== up) {
				label = `edited · ${primarySrc}`;
			} else if (rootSrc && rootSrc !== up) {
				label = `edited · ${rootSrc}`;
			} else if (activeEntry.operation && activeEntry.operation.length <= 18) {
				label = activeEntry.operation;
			} else {
				label = 'edited';
			}
			reason = activeEntry.operation || 'in-place edit';
		}

		return {
			edited: true,
			tone,
			label,
			tooltip: buildTooltip(up, activeEntry, hasOriBackup, isPending),
			source: primarySrc && primarySrc !== up ? primarySrc : rootSrc && rootSrc !== up ? rootSrc : undefined,
			sources: srcs,
			reason,
			origin,
			backupCurve,
			backupSource,
			unitWarning: activeEntry.unit_warning ?? null,
			isImportOnly
		};
	}

	// Read-only fallback for legacy wells loaded before curve_provenance existed
	if (Array.isArray(ctx.curveLineage)) {
		for (let i = ctx.curveLineage.length - 1; i >= 0; i--) {
			const entry = ctx.curveLineage[i];
			if (!entry) continue;
			const stored = cleanMnem(entry.stored_curve);
			const src = cleanMnem(entry.source_mnemonic || entry.raw_curve);
			if (stored === up && src && src !== up) {
				const isImportOnly = entry.filename !== 'Curve Editor' && !hasOriBackup;
				const synthetic: CurveProvenanceEntry = {
					origin: isImportOnly ? 'las_import' : 'rename',
					sources: [src],
					root_source: src,
					filename: entry.filename ?? null,
					source_unit: entry.source_unit ?? null,
					stored_unit: entry.stored_unit ?? null
				};
				return {
					edited: true,
					tone: isImportOnly ? 'import' : 'analyst',
					label: isImportOnly ? `import: ${src}` : `from ${src}`,
					tooltip: buildTooltip(up, synthetic, hasOriBackup, false),
					source: src,
					sources: [src],
					reason: isImportOnly ? 'mapped on import' : 'renamed',
					origin: synthetic.origin,
					backupCurve: hasOriBackup ? `${up}_ORI` : null,
					backupSource: hasOriBackup ? src : null,
					isImportOnly
				};
			}
		}
	}

	// In-place edit backed up by *_ORI with no explicit provenance record
	if (hasOriBackup) {
		return {
			edited: true,
			tone: 'analyst',
			label: 'edited',
			tooltip: `In-place edit on ${up}\nBackup: ${up}_ORI`,
			reason: 'in-place edit',
			origin: 'transform',
			backupCurve: `${up}_ORI`,
			backupSource: up,
			isImportOnly: false
		};
	}

	// Unsaved QAQC edit pending in memory
	if (ctx.pendingQaqcEditCurves?.includes(up)) {
		return {
			edited: true,
			tone: 'pending',
			label: 'edited (unsaved)',
			tooltip: `Unsaved edit on ${up} (click Save to persist)`,
			reason: 'edited in QAQC',
			origin: 'transform',
			isImportOnly: false
		};
	}

	// Core depth shift and/or stress/Klinkenberg correction applied
	if (CORE_LOG_CURVES.has(up)) {
		const hasUnshifted = Boolean(ctx.curves && ctx.curves[`${up}_UNSHIFTED`]);
		const hasAmb = Boolean(ctx.curves && ctx.curves[`${up}_AMB`]);
		const hasAir = Boolean(ctx.curves && ctx.curves[`${up}_AIR`]);
		const samplePorAmb =
			up === 'CPORE' &&
			Array.isArray(ctx.coreSamples) &&
			ctx.coreSamples.some((s) => s && s.porosity_amb != null);
		const samplePermAir =
			up === 'CPERM' &&
			Array.isArray(ctx.coreSamples) &&
			ctx.coreSamples.some((s) => s && s.perm_air != null);

		const shifted = Boolean(ctx.coreShiftApplied || hasUnshifted);
		const stressCorr = Boolean(hasAmb || samplePorAmb);
		const klinkCorr = Boolean(hasAir || samplePermAir);

		if (shifted || stressCorr || klinkCorr) {
			const tags: string[] = [];
			const reasons: string[] = [];
			if (shifted) {
				tags.push('core shifted');
				reasons.push('Core depth shift applied');
			}
			if (stressCorr) {
				tags.push('stress corr');
				reasons.push('Overburden stress correction applied');
			}
			if (klinkCorr) {
				tags.push('klinkenberg');
				reasons.push('Klinkenberg / stress correction applied');
			}
			const backupCurve = hasUnshifted
				? `${up}_UNSHIFTED`
				: hasAmb
					? `${up}_AMB`
					: hasAir
						? `${up}_AIR`
						: null;
			const label = tags.length > 1 ? 'shifted + corr' : tags[0];
			const tooltipLines = [`${reasons.join(' & ')} on ${up}`];
			if (backupCurve) tooltipLines.push(`Raw backup: ${backupCurve}`);
			return {
				edited: true,
				tone: 'analyst',
				label,
				tooltip: tooltipLines.join('\n'),
				reason: reasons.join(', '),
				origin: shifted ? 'core_shift' : 'core_corr',
				backupCurve,
				isImportOnly: false
			};
		}
	}

	return { edited: false };
}

/**
 * Format a compact inline source tag for downstream modules (e.g. "from LLD" or "spliced").
 */
export function formatCompactInputSource(info: CurveEditBadgeInfo): string | null {
	if (!info.edited || !info.label) return null;
	return info.label;
}
