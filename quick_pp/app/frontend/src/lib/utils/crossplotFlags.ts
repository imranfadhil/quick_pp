export type SampleFlagKind = 'normal' | 'coal' | 'tight' | 'badhole';

export interface CrossplotFlagOptions {
	enableCoalFlagging?: boolean;
	enableTightFlagging?: boolean;
	bypassManualOverrides?: boolean;
	manualOverrides?: ReadonlyArray<{
		enabled?: boolean;
		coalMode?: string;
		tightMode?: string;
	}> | null;
}

export interface ResolvedSampleFlags {
	coal: readonly (number | null | undefined)[];
	tight: readonly (number | null | undefined)[];
	badhole: readonly (number | null | undefined)[];
	showCoal: boolean;
	showTight: boolean;
}

export const COAL_FLAG_CURVES = ['COAL_FLAG', 'VCOAL'] as const;
export const TIGHT_FLAG_CURVES = ['TIGHT_FLAG'] as const;
export const BADHOLE_FLAG_CURVES = ['BADHOLE', 'BAD_HOLE', 'BAD_HOLE_FLAG'] as const;

export const COAL_MARKER = {
	size: 6.5,
	color: '#1E293B',
	symbol: 'square',
	opacity: 0.9,
	line: { color: '#0F172A', width: 1 }
} as const;

export const TIGHT_MARKER = {
	size: 6.8,
	color: '#38BDF8',
	symbol: 'diamond',
	opacity: 0.92,
	line: { color: '#0369A1', width: 1.2 }
} as const;

export const BADHOLE_MARKER = {
	size: 6.5,
	color: 'rgba(220, 38, 38, 0.25)',
	symbol: 'circle',
	opacity: 0.9,
	line: { color: '#DC2626', width: 1.5 }
} as const;

export function shouldShowCoalFlags(options?: CrossplotFlagOptions): boolean {
	if (!options) return true;
	if (options.enableCoalFlagging) return true;
	if (options.bypassManualOverrides) return false;
	return (options.manualOverrides ?? []).some(
		(o) => o.enabled !== false && o.coalMode === 'flag'
	);
}

export function shouldShowTightFlags(options?: CrossplotFlagOptions): boolean {
	if (!options) return true;
	if (options.enableTightFlagging) return true;
	if (options.bypassManualOverrides) return false;
	return (options.manualOverrides ?? []).some(
		(o) => o.enabled !== false && o.tightMode === 'flag'
	);
}

export function resolveSampleFlags(
	curves: Record<string, readonly (number | null | undefined)[] | undefined>,
	options?: CrossplotFlagOptions
): ResolvedSampleFlags {
	const coal = curves['COAL_FLAG'] ?? curves['VCOAL'] ?? [];
	const tight = curves['TIGHT_FLAG'] ?? [];
	const badhole =
		curves['BADHOLE'] ?? curves['BAD_HOLE'] ?? curves['BAD_HOLE_FLAG'] ?? [];
	return {
		coal,
		tight,
		badhole,
		showCoal: shouldShowCoalFlags(options),
		showTight: shouldShowTightFlags(options)
	};
}

export function isCoalFlaggedAt(flags: ResolvedSampleFlags, idx: number): boolean {
	if (!flags.showCoal) return false;
	const v = flags.coal[idx];
	return typeof v === 'number' && Number.isFinite(v) && v >= 0.5;
}

export function isTightFlaggedAt(flags: ResolvedSampleFlags, idx: number): boolean {
	if (!flags.showTight) return false;
	const v = flags.tight[idx];
	return typeof v === 'number' && Number.isFinite(v) && v >= 0.5;
}

export function isBadholeFlaggedAt(flags: ResolvedSampleFlags, idx: number): boolean {
	const v = flags.badhole[idx];
	return typeof v === 'number' && Number.isFinite(v) && v >= 0.5;
}

/**
 * Classifies a depth sample as 'coal', 'tight', 'badhole', or 'normal'.
 * Precedence: coal > tight > badhole > normal.
 */
export function classifySampleFlag(flags: ResolvedSampleFlags, idx: number): SampleFlagKind {
	if (isCoalFlaggedAt(flags, idx)) return 'coal';
	if (isTightFlaggedAt(flags, idx)) return 'tight';
	if (isBadholeFlaggedAt(flags, idx)) return 'badhole';
	return 'normal';
}

export function filterUnflaggedIndices(
	indices: readonly number[],
	flags: ResolvedSampleFlags
): number[] {
	return indices.filter((idx) => classifySampleFlag(flags, idx) === 'normal');
}

export interface FlagTraceOptions {
	x: number[];
	y: number[];
	customdata?: number[];
	text?: (string | number | null)[];
	hovertemplate: string;
	type?: 'scatter' | 'scattergl';
	namePrefix?: string;
	xaxis?: string;
	yaxis?: string;
	showlegend?: boolean;
	size?: number;
}

export function buildCoalFlagTrace(opts: FlagTraceOptions) {
	const trace: Record<string, any> = {
		type: opts.type ?? 'scatter',
		mode: 'markers',
		name: `${opts.namePrefix ?? 'Coal Flagged'} (${opts.x.length})`,
		x: opts.x,
		y: opts.y,
		marker: {
			...COAL_MARKER,
			...(opts.size !== undefined ? { size: opts.size } : {})
		},
		hovertemplate: opts.hovertemplate
	};
	if (opts.customdata) trace.customdata = opts.customdata;
	if (opts.text) trace.text = opts.text;
	if (opts.xaxis) trace.xaxis = opts.xaxis;
	if (opts.yaxis) trace.yaxis = opts.yaxis;
	if (opts.showlegend !== undefined) trace.showlegend = opts.showlegend;
	return trace;
}

export function buildTightFlagTrace(opts: FlagTraceOptions) {
	const trace: Record<string, any> = {
		type: opts.type ?? 'scatter',
		mode: 'markers',
		name: `${opts.namePrefix ?? 'Tight / Cement'} (${opts.x.length})`,
		x: opts.x,
		y: opts.y,
		marker: {
			...TIGHT_MARKER,
			...(opts.size !== undefined ? { size: opts.size } : {})
		},
		hovertemplate: opts.hovertemplate
	};
	if (opts.customdata) trace.customdata = opts.customdata;
	if (opts.text) trace.text = opts.text;
	if (opts.xaxis) trace.xaxis = opts.xaxis;
	if (opts.yaxis) trace.yaxis = opts.yaxis;
	if (opts.showlegend !== undefined) trace.showlegend = opts.showlegend;
	return trace;
}

export function buildBadholeFlagTrace(opts: FlagTraceOptions) {
	const trace: Record<string, any> = {
		type: opts.type ?? 'scatter',
		mode: 'markers',
		name: `${opts.namePrefix ?? 'Badhole Flagged'} (${opts.x.length})`,
		x: opts.x,
		y: opts.y,
		marker: {
			...BADHOLE_MARKER,
			...(opts.size !== undefined ? { size: opts.size } : {})
		},
		hovertemplate: opts.hovertemplate
	};
	if (opts.customdata) trace.customdata = opts.customdata;
	if (opts.text) trace.text = opts.text;
	if (opts.xaxis) trace.xaxis = opts.xaxis;
	if (opts.yaxis) trace.yaxis = opts.yaxis;
	if (opts.showlegend !== undefined) trace.showlegend = opts.showlegend;
	return trace;
}

export function isFlaggedTraceName(name: string): boolean {
	return (
		name.startsWith('Coal Flagged') ||
		name.startsWith('Tight / Cement') ||
		name.startsWith('Badhole Flagged')
	);
}
