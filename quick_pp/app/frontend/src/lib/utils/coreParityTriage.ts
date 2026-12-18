import type { CoreParityCell } from '$lib/state/projectData.svelte';

export type CoreParityTriageFilter =
	| 'all'
	| 'attention'
	| 'depth_shift'
	| 'bias'
	| 'badhole'
	| 'aligned';

export type CoreParityProperty = 'poro' | 'perm' | 'cgd';

export function getCellDiagnosis(cell: CoreParityCell, prop: CoreParityProperty) {
	return prop === 'perm' ? cell.perm_diagnosis : cell.diagnosis;
}

export function matchesParityFilter(
	cell: CoreParityCell,
	filter: CoreParityTriageFilter,
	prop: CoreParityProperty = 'poro'
): boolean {
	if (prop === 'cgd') {
		if (filter === 'all') return cell.cgd.count > 0;
		const absBias = Math.abs(cell.cgd.bias_gcc ?? 0);
		if (filter === 'aligned') return cell.cgd.count > 0 && absBias < 0.03;
		if (filter === 'attention' || filter === 'bias') return cell.cgd.count > 0 && absBias >= 0.03;
		return cell.cgd.count > 0;
	}

	const diag = getCellDiagnosis(cell, prop);
	switch (filter) {
		case 'all':
			return true;
		case 'attention':
			return diag.status === 'MISALIGNED' || diag.status === 'REVIEW';
		case 'depth_shift':
			return diag.primary_diagnosis === 'DEPTH_MISMATCH';
		case 'bias':
			return (
				diag.primary_diagnosis === 'OVERESTIMATE' ||
				diag.primary_diagnosis === 'UNDERESTIMATE' ||
				diag.primary_diagnosis === 'SLOPE_ENDPOINT'
			);
		case 'badhole':
			return diag.primary_diagnosis === 'BADHOLE_CONTAMINATED';
		case 'aligned':
			return diag.status === 'ALIGNED';
		default:
			return true;
	}
}

export function diagnosisGlyph(primary: string): string {
	switch (primary) {
		case 'ALIGNED':
			return '✓';
		case 'DEPTH_MISMATCH':
			return '↕';
		case 'OVERESTIMATE':
			return '↑';
		case 'UNDERESTIMATE':
			return '↓';
		case 'BADHOLE_CONTAMINATED':
			return '⚠';
		case 'SLOPE_ENDPOINT':
			return '◇';
		case 'RESOLUTION_HETEROGENEITY':
			return '≈';
		case 'LOW_N':
			return '·';
		default:
			return '—';
	}
}

export function statusBadgeClasses(status: string): string {
	switch (status) {
		case 'ALIGNED':
			return 'border-emerald-200 bg-emerald-50 text-emerald-800';
		case 'REVIEW':
			return 'border-amber-200 bg-amber-50 text-amber-800';
		case 'MISALIGNED':
			return 'border-red-200 bg-red-50 text-red-800';
		case 'LOW_N':
			return 'border-slate-200 bg-slate-100 text-slate-600';
		default:
			return 'border-slate-200 bg-slate-50 text-slate-400';
	}
}

export function diagnosisColorHex(primary: string): string {
	switch (primary) {
		case 'ALIGNED':
			return '#059669';
		case 'DEPTH_MISMATCH':
			return '#7C3AED';
		case 'OVERESTIMATE':
			return '#DC2626';
		case 'UNDERESTIMATE':
			return '#2563EB';
		case 'BADHOLE_CONTAMINATED':
			return '#D97706';
		case 'SLOPE_ENDPOINT':
			return '#DB2777';
		case 'RESOLUTION_HETEROGENEITY':
			return '#0891B2';
		default:
			return '#64748B';
	}
}

export function recommendedActionLabel(action: string): string {
	switch (action) {
		case 'core_shift':
			return 'Core Shift →';
		case 'core_overburden':
			return 'Overburden →';
		case 'litho_poro':
			return 'Litho-Poro →';
		case 'badhole_recon':
			return 'Badhole QC →';
		case 'perm_transform':
			return 'Perm Trans →';
		default:
			return 'Inspect →';
	}
}

export function heatCellTone(
	cell: CoreParityCell | undefined,
	metric: 'status' | 'bias' | 'rmse' | 'ccc' | 'lag',
	prop: CoreParityProperty
): string {
	if (!cell) return 'bg-slate-50/70 text-slate-300 border-slate-100';

	if (prop === 'cgd') {
		if (cell.cgd.count === 0) return 'bg-slate-50/70 text-slate-300 border-slate-100';
		const absB = Math.abs(cell.cgd.bias_gcc ?? 0);
		if (absB >= 0.06) return 'bg-red-100 text-red-900 border-red-300';
		if (absB >= 0.03) return 'bg-amber-100 text-amber-900 border-amber-300';
		return 'bg-emerald-100 text-emerald-900 border-emerald-300';
	}

	const diag = getCellDiagnosis(cell, prop);
	if (diag.status === 'NO_DATA') return 'bg-slate-50/70 text-slate-300 border-slate-100';
	if (diag.status === 'LOW_N') return 'bg-slate-100 text-slate-600 border-slate-200';

	if (metric === 'status') {
		if (diag.primary_diagnosis === 'DEPTH_MISMATCH') {
			return diag.status === 'MISALIGNED'
				? 'bg-violet-100 text-violet-900 border-violet-300'
				: 'bg-violet-50 text-violet-800 border-violet-200';
		}
		if (diag.status === 'MISALIGNED') return 'bg-red-100 text-red-900 border-red-300';
		if (diag.status === 'REVIEW') return 'bg-amber-100 text-amber-900 border-amber-300';
		return 'bg-emerald-100 text-emerald-900 border-emerald-300';
	}

	if (metric === 'bias') {
		const b = prop === 'perm' ? cell.perm.log10_bias : cell.poro.bias;
		if (b == null) return 'bg-slate-50 text-slate-400 border-slate-200';
		const limOk = prop === 'perm' ? 0.25 : 0.015;
		const limWarn = prop === 'perm' ? 0.5 : 0.03;
		if (Math.abs(b) <= limOk) return 'bg-emerald-50 text-emerald-900 border-emerald-200';
		if (b > 0) {
			return b >= limWarn
				? 'bg-red-200 text-red-950 border-red-300'
				: 'bg-red-50 text-red-800 border-red-200';
		}
		return Math.abs(b) >= limWarn
			? 'bg-blue-200 text-blue-950 border-blue-300'
			: 'bg-blue-50 text-blue-800 border-blue-200';
	}

	if (metric === 'rmse') {
		const r = prop === 'perm' ? cell.perm.log10_rmse : cell.poro.rmse;
		if (r == null) return 'bg-slate-50 text-slate-400 border-slate-200';
		const ok = prop === 'perm' ? 0.5 : 0.025;
		const bad = prop === 'perm' ? 0.85 : 0.04;
		if (r <= ok) return 'bg-emerald-100 text-emerald-900 border-emerald-300';
		if (r <= bad) return 'bg-amber-100 text-amber-900 border-amber-300';
		return 'bg-red-100 text-red-900 border-red-300';
	}

	if (metric === 'ccc') {
		const c = prop === 'perm' ? cell.perm.ccc : cell.poro.ccc;
		if (c == null) return 'bg-slate-50 text-slate-400 border-slate-200';
		if (c >= 0.7) return 'bg-emerald-100 text-emerald-900 border-emerald-300';
		if (c >= 0.45) return 'bg-amber-100 text-amber-900 border-amber-300';
		return 'bg-red-100 text-red-900 border-red-300';
	}

	// lag metric
	const lag = cell.lag;
	if (!lag?.evaluated) return 'bg-slate-50 text-slate-400 border-slate-200';
	if (
		Math.abs(lag.best_lag_m) >= 0.25 &&
		lag.confidence !== 'low' &&
		(lag.rmse_reduction_pct >= 20 || lag.r_gain >= 0.15)
	) {
		return lag.confidence === 'high'
			? 'bg-violet-200 text-violet-950 border-violet-400'
			: 'bg-violet-100 text-violet-900 border-violet-300';
	}
	return 'bg-emerald-50 text-emerald-800 border-emerald-200';
}

export interface BatchShiftCandidate {
	well_name: string;
	zone: string;
	delta_m: number;
	confidence: 'high' | 'medium' | 'low';
	rmse_before: number | null;
	rmse_after: number | null;
	rmse_reduction_pct: number;
	overlap_count: number;
	multi_run_warning: boolean;
}

export function extractBatchShiftCandidates(cells: readonly CoreParityCell[]): BatchShiftCandidate[] {
	const out: BatchShiftCandidate[] = [];
	for (const cell of cells) {
		const lag = cell.lag;
		if (!lag?.evaluated) continue;
		if (
			Math.abs(lag.best_lag_m) >= 0.25 &&
			(lag.confidence === 'high' || lag.confidence === 'medium') &&
			(lag.rmse_reduction_pct >= 18 || lag.r_gain >= 0.15)
		) {
			const sigRuns = (cell.core_runs ?? []).filter(
				(r) =>
					r.evaluated &&
					Math.abs(r.best_lag_m) >= 0.25 &&
					(r.rmse_reduction_pct >= 18 || r.r_gain >= 0.15)
			);
			const lagVals = sigRuns.map((r) => r.best_lag_m);
			const multiRun =
				sigRuns.length >= 2 && Math.max(...lagVals) - Math.min(...lagVals) >= 0.5;
			out.push({
				well_name: cell.well_name,
				zone: cell.zone,
				delta_m: lag.best_lag_m,
				confidence: lag.confidence,
				rmse_before: lag.zero_lag_rmse,
				rmse_after: lag.best_rmse,
				rmse_reduction_pct: lag.rmse_reduction_pct,
				overlap_count: lag.overlap_count,
				multi_run_warning: multiRun
			});
		}
	}
	out.sort((a, b) => {
		const cOrder = (c: string) => (c === 'high' ? 0 : c === 'medium' ? 1 : 2);
		return (
			cOrder(a.confidence) - cOrder(b.confidence) ||
			b.rmse_reduction_pct - a.rmse_reduction_pct
		);
	});
	return out;
}
