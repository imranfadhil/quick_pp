export type EmpiricalContinuousMModel =
	| 'sethi'
	| 'tixier'
	| 'unconsolidated'
	| 'byrnes_cluff'
	| 'borai'
	| 'shell_lucia'
	| 'nugent'
	| 'lucia_vug'
	| 'rasmus';

export type ContinuousMModel = 'calibrated' | 'curve' | EmpiricalContinuousMModel;

export interface EmpiricalMModelMeta {
	id: EmpiricalContinuousMModel;
	group: 'sandstone' | 'carbonate';
	label: string;
	shortLabel: string;
	optionLabel: string;
	formula: string;
	description: string;
	color: string;
	cardTone: 'sky' | 'indigo' | 'teal' | 'violet' | 'emerald' | 'amber';
}

export const EMPIRICAL_M_MODELS: Record<EmpiricalContinuousMModel, EmpiricalMModelMeta> = {
	sethi: {
		id: 'sethi',
		group: 'sandstone',
		label: 'Sethi (1979) / Humble Eq.',
		shortLabel: 'Sethi',
		optionLabel: 'Sethi (1979) / Humble Eq. [General Sandstone]',
		formula: 'm(Φ) = 2.05 − Φ   (a = 1.0)',
		description:
			'General clastic compaction trend matching the Humble a=1 equivalent within ±0.01 across Φ = 3–38% (compacted to moderately unconsolidated sands).',
		color: '#0284C7',
		cardTone: 'sky'
	},
	tixier: {
		id: 'tixier',
		group: 'sandstone',
		label: 'Tixier Eq. (Consolidated Sand)',
		shortLabel: 'Tixier',
		optionLabel: 'Tixier Eq. [Consolidated Sandstone]',
		formula: 'm(Φ) = 2.00 − ln(0.81) / ln(Φ)   (a = 1.0)',
		description:
			'Unit-tortuosity equivalent of F = 0.81·Φ⁻² for consolidated clean sandstones (m ≈ 1.82–1.94 across typical sandstone porosities).',
		color: '#4F46E5',
		cardTone: 'indigo'
	},
	unconsolidated: {
		id: 'unconsolidated',
		group: 'sandstone',
		label: 'Unconsolidated Loose Sand',
		shortLabel: 'Unconsolidated',
		optionLabel: 'Unconsolidated Loose Sand [High-Φ Clastics]',
		formula: 'm(Φ) = 1.85 − 0.8·Φ   (a = 1.0)',
		description:
			'Lower-tortuosity linear trend for friable / unconsolidated high-porosity sands (m ≈ 1.53–1.65 at Φ = 25–40%).',
		color: '#0D9488',
		cardTone: 'teal'
	},
	byrnes_cluff: {
		id: 'byrnes_cluff',
		group: 'sandstone',
		label: 'Byrnes & Cluff (2009) Tight Gas Sand',
		shortLabel: 'Byrnes-Cluff',
		optionLabel: 'Byrnes & Cluff (2009) [Tight Gas Sandstone]',
		formula: 'm(Φ) = min(1.95, a_s·ln(100·Φ) + b_s)   (a = 1.0)',
		description:
			'Captures the drop in apparent m below ~10–12% porosity in slot-pore tight gas sandstones; coefficients interpolate with current water salinity (20k–200k ppm).',
		color: '#7C3AED',
		cardTone: 'violet'
	},
	borai: {
		id: 'borai',
		group: 'carbonate',
		label: 'Borai (1987) Correlation',
		shortLabel: 'Borai',
		optionLabel: 'Borai (1987) Empirical [Low-Φ Carbonates]',
		formula: 'm(Φ) = 2.2 − 0.035 / (Φ + 0.042)   (a = 1.0)',
		description:
			'Offshore carbonate correlation where m decreases at low porosity while approaching 2.20 in higher-porosity intervals.',
		color: '#059669',
		cardTone: 'emerald'
	},
	shell_lucia: {
		id: 'shell_lucia',
		group: 'carbonate',
		label: 'Shell Formula (Tight Carbonates)',
		shortLabel: 'Shell',
		optionLabel: 'Shell Formula [Tight Carbonates]',
		formula: 'm(Φ) = 1.87 + 0.019 / Φ   (a = 1.0)',
		description:
			'Classic Shell empirical formula for low-porosity unfractured carbonates where matrix tortuosity rises sharply as porosity tightens.',
		color: '#D97706',
		cardTone: 'amber'
	},
	nugent: {
		id: 'nugent',
		group: 'carbonate',
		label: 'Nugent (1984) Vuggy Carbonate',
		shortLabel: 'Nugent',
		optionLabel: 'Nugent (1984) Dual-Porosity [Vuggy Carbonates · PHIS]',
		formula: 'm(z) = max(m₀, 2·log(Φ_s) / log(Φ_t))   (a = 1.0)',
		description:
			'Dual-porosity separate-vug bound using sonic matrix porosity (PHIS) and total porosity (PHIT); raises m > 2 in isolated vuggy intervals.',
		color: '#0F766E',
		cardTone: 'teal'
	},
	lucia_vug: {
		id: 'lucia_vug',
		group: 'carbonate',
		label: 'Lucia (1983) Separate-Vug Ratio',
		shortLabel: 'Lucia VPR',
		optionLabel: 'Lucia (1983/2007) Separate-Vug Ratio [PHI_VUG / PHIT]',
		formula: 'm(z) = 2.14·(Φ_vug / Φ_t) + 1.76   (a = 1.0)',
		description:
			'Estimates variable m directly from the separate-vug porosity ratio (PHI_VUG / PHIT, or max(PHIT − PHIS, 0) / PHIT).',
		color: '#059669',
		cardTone: 'emerald'
	},
	rasmus: {
		id: 'rasmus',
		group: 'carbonate',
		label: 'Rasmus (1983) Fractured Carbonate',
		shortLabel: 'Rasmus',
		optionLabel: 'Rasmus (1983) Dual-Porosity [Fractured Carbonates · PHIS]',
		formula: 'm(z) = log(Φ_s³ + Φ_s²(1−Φ_t) + Φ_t − Φ_s) / log(Φ_t)   (a = 1.0)',
		description:
			'Parallel matrix + fracture dual-porosity model using sonic (PHIS) and total porosity (PHIT); reduces m below 2.0 where open fractures occur.',
		color: '#B45309',
		cardTone: 'amber'
	}
};

export const SANDSTONE_M_MODEL_IDS: EmpiricalContinuousMModel[] = [
	'sethi',
	'tixier',
	'unconsolidated',
	'byrnes_cluff'
];

export const CARBONATE_M_MODEL_IDS: EmpiricalContinuousMModel[] = [
	'borai',
	'shell_lucia',
	'nugent',
	'lucia_vug',
	'rasmus'
];

export function isEmpiricalMModel(model: string | null | undefined): model is EmpiricalContinuousMModel {
	return Boolean(model && model in EMPIRICAL_M_MODELS);
}

export function isUnitAContinuousMModel(model: string | null | undefined): boolean {
	return isEmpiricalMModel(model);
}

export function getByrnesCluffCoeffs(salinityPpm = 35000): { slopeLn: number; intercept1Pct: number } {
	const sal = Math.max(Number.isFinite(salinityPpm) ? salinityPpm : 35000, 100);
	const t = Math.max(0, Math.min(1, (Math.log10(sal) - Math.log10(20000)) / 1.0));
	return {
		slopeLn: 0.23 + (0.16 - 0.23) * t,
		intercept1Pct: 1.25 + (1.57 - 1.25) * t
	};
}

export function formatEmpiricalFormula(
	model: EmpiricalContinuousMModel,
	salinityPpm = 35000
): string {
	if (model === 'byrnes_cluff') {
		const { slopeLn, intercept1Pct } = getByrnesCluffCoeffs(salinityPpm);
		const salK = Math.round(Math.max(salinityPpm || 35000, 100) / 1000);
		return `m(Φ) = min(1.95, ${slopeLn.toFixed(2)}·ln(100·Φ) + ${intercept1Pct.toFixed(2)})  [@ ${salK}k ppm, a = 1]`;
	}
	return EMPIRICAL_M_MODELS[model].formula;
}

export function evaluateEmpiricalM(
	model: EmpiricalContinuousMModel,
	phi: number,
	salinityPpm = 35000,
	minM = 1.0,
	maxM = 3.5,
	opts?: { phis?: number | null; phiVug?: number | null; defaultM?: number }
): number {
	let m = opts?.defaultM ?? 2.0;
	switch (model) {
		case 'sethi': {
			const safePhi = Math.max(0.0, Math.min(0.65, phi));
			m = 2.05 - safePhi;
			break;
		}
		case 'tixier': {
			const safePhi = Math.max(0.005, Math.min(0.65, phi));
			m = 2.0 - Math.log(0.81) / Math.log(safePhi);
			break;
		}
		case 'unconsolidated': {
			const safePhi = Math.max(0.0, Math.min(0.65, phi));
			m = 1.85 - 0.8 * safePhi;
			break;
		}
		case 'byrnes_cluff': {
			const safePhi = Math.max(0.005, phi);
			const { slopeLn, intercept1Pct } = getByrnesCluffCoeffs(salinityPpm);
			m = Math.min(1.95, slopeLn * Math.log(100 * safePhi) + intercept1Pct);
			break;
		}
		case 'borai': {
			m = 2.2 - 0.035 / (Math.max(phi, 1e-4) + 0.042);
			break;
		}
		case 'shell_lucia': {
			m = 1.87 + 0.019 / Math.max(phi, 0.005);
			break;
		}
		case 'nugent': {
			const ps = opts?.phis;
			if (ps != null && Number.isFinite(ps) && ps > 0.005 && phi > ps && phi < 0.99) {
				m = Math.max(opts?.defaultM ?? 2.0, (2.0 * Math.log(ps)) / Math.log(phi));
			}
			break;
		}
		case 'lucia_vug': {
			let sv: number | null =
				opts?.phiVug != null && Number.isFinite(opts.phiVug) ? Math.max(opts.phiVug, 0) : null;
			if (sv === null && opts?.phis != null && Number.isFinite(opts.phis)) {
				sv = Math.max(phi - opts.phis, 0);
			}
			if (sv !== null && phi > 0.005) {
				const vpr = Math.max(0, Math.min(1, sv / phi));
				m = 2.14 * vpr + 1.76;
			}
			break;
		}
		case 'rasmus': {
			const ps = opts?.phis;
			if (ps != null && Number.isFinite(ps) && ps >= 0 && phi > 0.005 && phi < 0.99) {
				const psc = Math.min(ps, phi);
				const inner = Math.max(psc * psc * psc + psc * psc * (1 - phi) + (phi - psc), 1e-12);
				m = Math.log(inner) / Math.log(phi);
			}
			break;
		}
	}
	return Math.max(minM, Math.min(maxM, m));
}

export function computeAverageEmpiricalM(
	model: EmpiricalContinuousMModel,
	porosityCurve: number[],
	visibleIndices: number[],
	salinityPpm = 35000,
	dualPoro?: { phis?: number[]; phiVug?: number[]; defaultM?: number }
): number {
	const indices =
		visibleIndices.length > 0 ? visibleIndices : porosityCurve.map((_, i) => i);
	let sum = 0;
	let count = 0;
	for (const i of indices) {
		const p = porosityCurve[i];
		if (Number.isFinite(p) && p > 0.01 && p < 0.6) {
			sum += evaluateEmpiricalM(model, p, salinityPpm, 1.0, 3.5, {
				phis: dualPoro?.phis?.[i],
				phiVug: dualPoro?.phiVug?.[i],
				defaultM: dualPoro?.defaultM
			});
			count++;
		}
	}
	return count > 0 ? Number((sum / count).toFixed(3)) : (dualPoro?.defaultM ?? 2.0);
}
