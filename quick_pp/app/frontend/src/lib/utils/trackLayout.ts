/**
 * Single source of truth for the multi-track well-plot geometry.
 *
 * `left`/`width` are percentages of the plot area (used by the HTML scale
 * headers and the inspection hover boxes). `domain` is the matching Plotly
 * axis domain in 0..1 fractions. Keep the two in sync when changing a track.
 *
 * With 8 tracks the widths plus the 1% inter-track gaps must total 100%:
 *   13 + 13 + 13 + 12.5 + 11.5 + 13 + 5.5 + 11.5 = 93, gaps = 7 x 1 = 7.
 */
export interface TrackLayoutEntry {
	left: number;
	width: number;
	domain: [number, number];
}

export const TRACK_LAYOUT = {
	gr: { left: 0, width: 13, domain: [0, 0.13] },
	res: { left: 14, width: 13, domain: [0.14, 0.27] },
	porLogs: { left: 28, width: 13, domain: [0.28, 0.41] },
	litho: { left: 42, width: 12.5, domain: [0.42, 0.545] },
	porosity: { left: 55.5, width: 11.5, domain: [0.555, 0.67] },
	perm: { left: 68, width: 13, domain: [0.68, 0.81] },
	drt: { left: 82, width: 5.5, domain: [0.82, 0.875] },
	sat: { left: 88.5, width: 11.5, domain: [0.885, 1] }
} as const satisfies Record<string, TrackLayoutEntry>;

export type TrackKey = keyof typeof TRACK_LAYOUT;

/**
 * Porosity track x-axis range. Porosity is plotted in true v/v (0 -> 0.5);
 * the old combined lithology track stretched it x2 to share a 0 -> 1 axis.
 */
export const POROSITY_TRACK_RANGE = [0, 0.5] as const;
