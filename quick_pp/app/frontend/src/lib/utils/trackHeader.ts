/**
 * Shared sticky well-log track header specification used by multi-track depth plots
 * in CrossplotCanvas (sw-comparison, hc-corr-qc, rhob-recon-qc).
 */

export const TRACK_HEADER_MARGIN_L = 62;
export const TRACK_HEADER_MARGIN_R = 12;

export interface TrackHeaderItem {
	traceName: string;
	label: string;
	title?: string;
	color: string;
	kind: 'solid' | 'dashed' | 'dotted' | 'marker' | 'diamond' | 'fill';
	emphasized?: boolean;
}

export interface TrackHeaderSpec {
	key: string;
	title: string;
	leftLabel: string;
	rightLabel: string;
	reversed?: boolean;
	/** Optional second scale row (e.g. RHOB under NPHI in crossover tracks, or S_hi under Rt). */
	secondaryLeftLabel?: string;
	secondaryRightLabel?: string;
	secondaryReversed?: boolean;
	secondaryColor?: string;
	domain: [number, number];
	items: TrackHeaderItem[];
}

export function formatTrackLogTick(exp10: number): string {
	const val = Math.pow(10, exp10);
	if (val >= 1000) return `${Math.round(val)}`;
	if (val >= 1) return `${Number(val.toFixed(0))}`;
	return String(Number(val.toFixed(2)));
}
