export type DepthUnit = 'm' | 'ft';

export const METERS_PER_FOOT = 0.3048;

export function normalizeDepthUnit(raw: unknown): DepthUnit {
	const s = String(raw ?? '')
		.trim()
		.toLowerCase();
	if (s === 'ft' || s === 'f' || s === 'feet' || s === 'foot') return 'ft';
	return 'm';
}

export function depthToMeters(value: number, unit: DepthUnit): number {
	return unit === 'ft' ? value * METERS_PER_FOOT : value;
}

export function depthFromMeters(value: number, unit: DepthUnit): number {
	return unit === 'ft' ? value / METERS_PER_FOOT : value;
}

/**
 * Convert a meter depth to the active display unit and round cleanly for UI inputs,
 * avoiding IEEE-754 noise (e.g. 11379.98687664042 -> 11379.99) and `-0`.
 */
export function roundDepthForInput(value: number, unit: DepthUnit, decimals: number = 2): number {
	const converted = depthFromMeters(value, unit);
	return Number(converted.toFixed(decimals)) + 0;
}

/**
 * Format a meter depth as a clean string for numeric input values/placeholders
 * without unnecessary trailing zeros or floating-point noise.
 */
export function formatDepthInput(
	value: number | null | undefined,
	unit: DepthUnit,
	decimals: number = 2
): string {
	if (value === null || value === undefined || !Number.isFinite(value)) return '';
	return String(roundDepthForInput(value, unit, decimals));
}

/**
 * Convert an in-progress numeric depth input string between display units with clean rounding.
 */
export function convertDepthInputDraft(
	raw: string,
	fromUnit: DepthUnit,
	toUnit: DepthUnit,
	decimals: number = 2
): string {
	const trimmed = raw.trim();
	if (!trimmed) return raw;
	const parsed = Number(trimmed);
	if (!Number.isFinite(parsed)) return raw;
	if (fromUnit === toUnit) return String(Number(parsed.toFixed(decimals)) + 0);
	return String(roundDepthForInput(depthToMeters(parsed, fromUnit), toUnit, decimals));
}

export function khUnitLabel(unit: DepthUnit): string {
	return unit === 'ft' ? 'mD·ft' : 'mD·m';
}

export function khToMdMeters(value: number, unit: DepthUnit): number {
	return depthToMeters(value, unit);
}

export function khFromMdMeters(value: number, unit: DepthUnit): number {
	return depthFromMeters(value, unit);
}

/** True for canonical meter-based units ('m' and 'mD·m') that scale linearly with depthDisplay.unit. */
export function isDepthScaledUnit(unit: string | undefined): boolean {
	return unit === 'm' || unit === 'mD·m';
}

export function displayUnitLabel(unit: string, depthUnit: DepthUnit): string {
	if (unit === 'm') return depthUnit;
	if (unit === 'mD·m') return khUnitLabel(depthUnit);
	return unit;
}

export function convertDepthValue(value: number, fromUnit: unknown, toUnit: DepthUnit): number {
	const src = normalizeDepthUnit(fromUnit);
	if (src === toUnit) return value;
	return depthFromMeters(depthToMeters(value, src), toUnit);
}

export function convertDepthOrNull(
	value: number | null | undefined,
	fromUnit: unknown,
	toUnit: DepthUnit
): number | null {
	if (value === null || value === undefined || !Number.isFinite(value)) return null;
	return convertDepthValue(value, fromUnit, toUnit);
}

const METER_ZONAL_SUMMARY_COLUMNS = new Set([
	'top',
	'bottom',
	'top_depth',
	'base_depth',
	'bottom_depth',
	'gross',
	'gross_thickness',
	'net',
	'net_res',
	'net_pay',
	'net_thickness',
	'net_p10',
	'net_p50',
	'net_p90',
	'hcpt',
	'mean_hcpt',
	'depth',
	'md',
	'tvd',
	'tvdss',
	'thickness'
]);

/**
 * Returns true if a dynamically-keyed zonal reservoir summary column holds a
 * meter-valued depth or thickness quantity (and not a dimensionless ratio like NTG).
 */
export function isMeterZonalSummaryColumn(key: string): boolean {
	const k = key.trim().toLowerCase();
	if (METER_ZONAL_SUMMARY_COLUMNS.has(k)) return true;
	if (k.includes('ntg') || k.includes('ratio') || k.includes('pct') || k.includes('frac')) {
		return false;
	}
	return k.endsWith('_depth') || k.endsWith('_thickness') || k.endsWith('_hcpt');
}

export function depthAxisTicks(range: readonly [number, number], unit: DepthUnit) {
	const low = depthFromMeters(Math.min(...range), unit);
	const high = depthFromMeters(Math.max(...range), unit);
	const span = high - low;
	if (!Number.isFinite(span) || span <= 0) return { tickvals: [], ticktext: [] };
	const rawStep = span / 7;
	const magnitude = 10 ** Math.floor(Math.log10(rawStep));
	const normalized = rawStep / magnitude;
	const step = (normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10) * magnitude;
	const decimals = Math.max(0, Math.min(10, -Math.floor(Math.log10(step))));
	const tickvals: number[] = [];
	const ticktext: string[] = [];
	const firstIndex = Math.ceil(low / step);
	const lastIndex = Math.floor(high / step);
	for (let i = firstIndex; i <= lastIndex && tickvals.length < 20; i++) {
		const display = i * step;
		tickvals.push(depthToMeters(display, unit));
		ticktext.push(display.toFixed(decimals));
	}
	return { tickvals, ticktext };
}
