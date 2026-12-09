import { salinityFromRmf } from './fluidUnits.ts';

/** Minimal hole-section shape needed for mud filtrate resolution. */
export interface FiltrateSectionLike {
	id?: string;
	name?: string;
	top: number;
	bottom: number;
	mud_type?: string | null;
	mud_salinity?: number | null;
	rmf?: number | null;
	rmf_temp?: number | null;
	filtrate_density?: number | null;
}

/** Subset of the lithology params that describe the fallback / manual mud filtrate. */
export interface FiltrateParamsLike {
	fluidDensityMudType: 'WBM' | 'OBM' | 'SBM';
	fluidDensitySalinityPpm: number;
	fluidDensityRmf: number;
	fluidDensityRmfTempC: number;
	fluidDensityObmBase: number;
	fluidDensityFiltratePrimary?: 'rmf' | 'salinity';
}

export type FiltrateSource = 'section' | 'derived' | 'fallback';

export interface EffectiveSectionFiltrate {
	id: string;
	name: string;
	top: number;
	bottom: number;
	mudType: 'WBM' | 'OBM';
	salinityPpm: number | null;
	salinitySource: FiltrateSource;
	rmf: number | null;
	rmfSource: FiltrateSource;
	rmfTempC: number | null;
	filtrateDensity: number | null;
}

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

/** Deepest hole section by bottom depth (used to seed manual/fallback values). */
export function deepestSection<T extends { bottom: number }>(
	sections: readonly T[] | null | undefined
): T | null {
	if (!sections || sections.length === 0) return null;
	return [...sections].sort((a, b) => b.bottom - a.bottom)[0] ?? null;
}

/** Map a stored mud type onto the UI's two-way WBM / OBM(+SBM) switch. */
export function uiMudType(mudType: string | null | undefined): 'WBM' | 'OBM' | null {
	const mt = String(mudType ?? '').toUpperCase();
	if (mt === 'OBM' || mt === 'SBM') return 'OBM';
	if (mt === 'WBM') return 'WBM';
	return null;
}

/**
 * Copy a hole section's mud properties into the lithology fallback/manual params.
 * Fields the section leaves blank are left untouched. Single source of truth for
 * the initial seed, the Manual Override seed and the HC filtrate resolver.
 */
export function seedFiltrateFromSection(
	sec: FiltrateSectionLike | null | undefined,
	lp: FiltrateParamsLike
): void {
	if (!sec) return;
	const mt = uiMudType(sec.mud_type);
	if (mt) lp.fluidDensityMudType = mt;
	if (finite(sec.mud_salinity) && sec.mud_salinity >= 0) lp.fluidDensitySalinityPpm = sec.mud_salinity;
	if (finite(sec.rmf) && sec.rmf > 0) lp.fluidDensityRmf = sec.rmf;
	if (finite(sec.rmf_temp)) lp.fluidDensityRmfTempC = sec.rmf_temp;
	if (
		finite(sec.filtrate_density) &&
		sec.filtrate_density > 0 &&
		(sec.mud_type === 'OBM' || sec.mud_type === 'SBM')
	) {
		lp.fluidDensityObmBase = sec.filtrate_density;
	}
}

/**
 * What the backend effectively uses inside one hole section: the section's own
 * values, else values derived from its counterpart (Rmf <-> salinity), else the
 * fallback params. Mirrors `_compute_continuous_rho_fluid` in workspace.py.
 */
export function effectiveSectionFiltrate(
	sec: FiltrateSectionLike,
	lp: FiltrateParamsLike
): EffectiveSectionFiltrate {
	const mudType = uiMudType(sec.mud_type) ?? (lp.fluidDensityMudType === 'WBM' ? 'WBM' : 'OBM');
	const base = {
		id: sec.id ?? `${sec.top}-${sec.bottom}`,
		name: sec.name ?? '',
		top: sec.top,
		bottom: sec.bottom,
		mudType
	};
	const filtrateDensity =
		finite(sec.filtrate_density) && sec.filtrate_density > 0 ? sec.filtrate_density : null;
	if (mudType === 'OBM') {
		return {
			...base,
			salinityPpm: null,
			salinitySource: 'fallback',
			rmf: null,
			rmfSource: 'fallback',
			rmfTempC: null,
			filtrateDensity: filtrateDensity ?? lp.fluidDensityObmBase
		};
	}
	const hasSal = finite(sec.mud_salinity);
	const hasRmf = finite(sec.rmf) && sec.rmf > 0;
	const rmfT = finite(sec.rmf_temp) ? sec.rmf_temp : lp.fluidDensityRmfTempC;
	let salinityPpm: number | null;
	let salinitySource: FiltrateSource;
	let rmf: number | null;
	let rmfSource: FiltrateSource;
	if (hasSal) {
		salinityPpm = sec.mud_salinity as number;
		salinitySource = 'section';
	} else if (hasRmf) {
		salinityPpm = salinityFromRmf(sec.rmf as number, rmfT);
		salinitySource = 'derived';
	} else {
		salinityPpm = lp.fluidDensitySalinityPpm;
		salinitySource = 'fallback';
	}
	if (hasRmf) {
		rmf = sec.rmf as number;
		rmfSource = 'section';
	} else if (hasSal) {
		rmf = null;
		rmfSource = 'derived';
	} else {
		rmf = lp.fluidDensityRmf > 0 ? lp.fluidDensityRmf : null;
		rmfSource = 'fallback';
	}
	return {
		...base,
		salinityPpm,
		salinitySource,
		rmf,
		rmfSource,
		rmfTempC: rmfT,
		filtrateDensity
	};
}

export interface FiltrateWarning {
	level: 'warn' | 'info';
	text: string;
}

/** Validate the fallback params and each section; returns human-readable issues. */
export function filtrateWarnings(
	lp: FiltrateParamsLike,
	sections: readonly FiltrateSectionLike[],
	useHoleSections: boolean
): FiltrateWarning[] {
	const out: FiltrateWarning[] = [];
	const label = (s: FiltrateSectionLike) => s.name || `${s.top}–${s.bottom}`;
	if (lp.fluidDensityMudType === 'WBM' || (useHoleSections && sections.length > 0)) {
		const r = lp.fluidDensityRmf;
		const s = lp.fluidDensitySalinityPpm;
		const t = lp.fluidDensityRmfTempC;
		if (finite(r) && r > 0 && (r < 0.005 || r > 5)) {
			out.push({
				level: 'warn',
				text: `Fallback Rmf ${r} Ω·m is outside the plausible range (0.005–5 Ω·m).`
			});
		}
		if (finite(s) && s > 0 && s < 500) {
			out.push({
				level: 'warn',
				text: `Fallback salinity ${s} ppm is very low; check units (ppm, not kppm).`
			});
		}
		if (finite(t) && (t < 5 || t > 60)) {
			out.push({
				level: 'info',
				text: `Rmf measurement temp ${t} °C is unusual for a surface measurement.`
			});
		}
		if (!useHoleSections && finite(r) && r > 0 && finite(s) && s > 0) {
			const derived = salinityFromRmf(r, finite(t) ? t : 20);
			if (derived != null && (s / derived > 1.4 || s / derived < 0.6)) {
				out.push({
					level: 'warn',
					text: `Salinity (${Math.round(s).toLocaleString()} ppm) and Rmf imply different filtrates (Rmf → ~${derived.toLocaleString()} ppm). Only the "${lp.fluidDensityFiltratePrimary ?? 'rmf'}" input is used.`
				});
			}
		}
	}
	if (useHoleSections) {
		for (const sec of sections) {
			const obm = uiMudType(sec.mud_type) === 'OBM';
			if (obm && (finite(sec.mud_salinity) || finite(sec.rmf))) {
				out.push({
					level: 'info',
					text: `Section ${label(sec)} is ${sec.mud_type}: its salinity / Rmf are ignored.`
				});
			}
			if (!obm && finite(sec.mud_salinity) && finite(sec.rmf) && sec.rmf > 0) {
				const d = salinityFromRmf(sec.rmf, finite(sec.rmf_temp) ? sec.rmf_temp : 25);
				if (d != null && d > 0 && (sec.mud_salinity / d > 1.4 || sec.mud_salinity / d < 0.6)) {
					out.push({
						level: 'warn',
						text: `Section ${label(sec)}: salinity and Rmf disagree (Rmf → ~${d.toLocaleString()} ppm). Density uses salinity, resistivity uses Rmf.`
					});
				}
			}
		}
	}
	return out;
}
