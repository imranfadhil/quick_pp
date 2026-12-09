export type ScalFluidSystem = 'micp' | 'air_brine' | 'lab_oil_brine' | 'reservoir';

export const SCAL_FLUID_SYSTEM_OPTIONS: Array<{
	key: ScalFluidSystem;
	label: string;
	shortLabel: string;
}> = [
	{ key: 'micp', label: 'MICP (Hg–Air · 485, 140°)', shortLabel: 'MICP' },
	{ key: 'air_brine', label: 'Air–Brine (72, 0°)', shortLabel: 'Air–Brine' },
	{ key: 'lab_oil_brine', label: 'Lab Oil–Brine (48, 30°)', shortLabel: 'Lab Oil' },
	{ key: 'reservoir', label: 'Reservoir Fluid (IFT, θ)', shortLabel: 'Res Fluid' }
];

/** Default lab IFT and contact angle for each SCAL fluid system.
 * These match the backend constants in `_resolve_scal_fluid_system`.
 * The 'reservoir' row holds the default values; at runtime they are
 * overridden by shfParams.ift / shfParams.theta.
 */
export const SCAL_FLUID_DEFAULT_PARAMS: Record<
	ScalFluidSystem,
	{ iftLab: number; thetaLab: number }
> = {
	micp: { iftLab: 485.0, thetaLab: 140.0 },
	air_brine: { iftLab: 72.0, thetaLab: 0.0 },
	lab_oil_brine: { iftLab: 48.0, thetaLab: 30.0 },
	reservoir: { iftLab: 30.0, thetaLab: 30.0 } // placeholder; actual values come from shfParams
};

export interface ResolvedScalFluidProps {
	system: ScalFluidSystem;
	shortLabel: string;
	iftLab: number;
	thetaLab: number;
	labIftCos: number;
	resIftCos: number;
}

/**
 * Resolve laboratory fluid system and IFT*|cos(theta)| factors for a SCAL sample.
 * Ensures MICP (Hg-Air), Porous Plate / Centrifuge (Air-Brine or Lab Oil-Brine),
 * and Reservoir-fluid curves map onto a consistent Leverett-J and Washburn radius scale.
 *
 * @param labOverrides  Per-system lab IFT/theta overrides. If the resolved system
 *   has an entry here its iftLab/thetaLab replace the hard-coded defaults.
 *   The 'reservoir' entry also overrides resIftCos.
 */
export function resolveScalFluidSystem(
	expTypeRaw?: string | null,
	maxPcRaw: number = 0,
	iftRes: number = 30.0,
	thetaRes: number = 30.0,
	fluidOverride?: string | null,
	labOverrides?: Partial<Record<string, { iftLab: number; thetaLab: number }>> | null
): ResolvedScalFluidProps {
	const safeResIft = Math.max(1e-4, Number.isFinite(iftRes) && iftRes > 0 ? iftRes : 30.0);
	const safeResTheta = Number.isFinite(thetaRes) ? thetaRes : 30.0;

	// Compute res-side IFT·cosθ, allowing the reservoir row override
	const resOv = labOverrides?.['reservoir'];
	const resIftEff = resOv?.iftLab != null ? Math.max(1e-4, resOv.iftLab) : safeResIft;
	const resThetaEff = resOv?.thetaLab != null ? resOv.thetaLab : safeResTheta;
	const resIftCos = Math.max(
		1e-4,
		resIftEff * Math.abs(Math.cos((resThetaEff * Math.PI) / 180.0))
	);

	const ov = String(fluidOverride || '')
		.trim()
		.toLowerCase();
	let system: ScalFluidSystem;
	if (ov === 'micp' || ov === 'air_brine' || ov === 'lab_oil_brine' || ov === 'reservoir') {
		system = ov;
	} else {
		const expT = String(expTypeRaw || '')
			.trim()
			.toLowerCase();
		if (expT.includes('res_scaled')) {
			system = 'reservoir';
		} else if (
			expT.includes('lab_oil') ||
			expT.includes('soltrol') ||
			expT.includes('isopar')
		) {
			system = 'lab_oil_brine';
		} else if (
			expT.includes('micp') ||
			expT.includes('mercury') ||
			expT.includes('hg') ||
			((expT === '' || expT === 'unknown' || expT === 'none') && maxPcRaw > 1000.0)
		) {
			system = 'micp';
		} else if (
			expT.includes('porous_plate') ||
			expT.includes('centrifuge') ||
			expT.includes('air_brine') ||
			expT.includes('brine_air') ||
			expT.includes('air_water')
		) {
			system = 'air_brine';
		} else if (
			expT.includes('oil_brine') ||
			expT.includes('brine_oil') ||
			expT.includes('water_oil') ||
			expT.includes('oil_water') ||
			expT.includes('res') ||
			expT.includes('reservoir')
		) {
			system = 'reservoir';
		} else if (maxPcRaw > 1000.0) {
			system = 'micp';
		} else {
			system = 'air_brine';
		}
	}

	let iftLab: number;
	let thetaLab: number;
	let shortLabel: string;
	if (system === 'micp') {
		iftLab = 485.0;
		thetaLab = 140.0;
		shortLabel = 'MICP';
	} else if (system === 'air_brine') {
		iftLab = 72.0;
		thetaLab = 0.0;
		shortLabel = 'Air–Brine';
	} else if (system === 'lab_oil_brine') {
		iftLab = 48.0;
		thetaLab = 30.0;
		shortLabel = 'Lab Oil';
	} else {
		iftLab = resIftEff;
		thetaLab = resThetaEff;
		shortLabel = 'Res Fluid';
	}

	// Apply per-system lab overrides
	const sysOv = labOverrides?.[system];
	if (sysOv && system !== 'reservoir') {
		if (sysOv.iftLab != null && Number.isFinite(sysOv.iftLab)) iftLab = Math.max(1e-4, sysOv.iftLab);
		if (sysOv.thetaLab != null && Number.isFinite(sysOv.thetaLab)) thetaLab = sysOv.thetaLab;
	}

	const labIftCos = Math.max(1e-4, iftLab * Math.abs(Math.cos((thetaLab * Math.PI) / 180.0)));
	return { system, shortLabel, iftLab, thetaLab, labIftCos, resIftCos };
}

/**
 * Compute consistent laboratory and reservoir capillary pressure arrays for a SCAL plug
 * regardless of whether `plug.pc_curve` was fetched in `'lab'` or `'reservoir'` domain.
 */
export function resolvePlugLabAndResPc(
	plug: {
		experiment_type?: string | null;
		fluid_system?: string | null;
		pc_domain?: string | null;
		pc_curve?: number[] | null;
		pc_lab_curve?: number[] | null;
	},
	iftRes: number = 30.0,
	thetaRes: number = 30.0,
	fluidOverride?: string | null,
	labOverrides?: Partial<Record<string, { iftLab: number; thetaLab: number }>> | null
): { fluid: ResolvedScalFluidProps; pcLabCurve: number[]; pcResCurve: number[] } {
	const rawPc = Array.isArray(plug.pc_curve) ? plug.pc_curve : [];
	const hasExplicitLab =
		Array.isArray(plug.pc_lab_curve) && plug.pc_lab_curve.length === rawPc.length;

	if (hasExplicitLab) {
		const pcLab = plug.pc_lab_curve!.map((v) => Number(v));
		const maxLab = pcLab.length > 0 ? Math.max(0, ...pcLab.filter(Number.isFinite)) : 0;
		const fluid = resolveScalFluidSystem(
			plug.experiment_type,
			maxLab,
			iftRes,
			thetaRes,
			fluidOverride,
			labOverrides
		);
		const scale = fluid.resIftCos / fluid.labIftCos;
		const pcRes = pcLab.map((v) => v * scale);
		return { fluid, pcLabCurve: pcLab, pcResCurve: pcRes };
	}

	const isResDomain = String(plug.pc_domain || 'lab').toLowerCase() === 'reservoir';
	if (isResDomain) {
		const pcRes = rawPc.map((v) => Number(v));
		const fluid = resolveScalFluidSystem(
			plug.experiment_type || plug.fluid_system,
			0,
			iftRes,
			thetaRes,
			fluidOverride,
			labOverrides
		);
		const invScale = fluid.labIftCos / fluid.resIftCos;
		const pcLab = pcRes.map((v) => v * invScale);
		return { fluid, pcLabCurve: pcLab, pcResCurve: pcRes };
	}

	const pcLab = rawPc.map((v) => Number(v));
	const maxLab = pcLab.length > 0 ? Math.max(0, ...pcLab.filter(Number.isFinite)) : 0;
	const fluid = resolveScalFluidSystem(
		plug.experiment_type,
		maxLab,
		iftRes,
		thetaRes,
		fluidOverride,
		labOverrides
	);
	const scale = fluid.resIftCos / fluid.labIftCos;
	const pcRes = pcLab.map((v) => v * scale);
	return { fluid, pcLabCurve: pcLab, pcResCurve: pcRes };
}

export function normalizedScalSaturation(sw: number, swirr: number): number {
	return Math.min(0.99, Math.max(0.005, (sw - swirr) / Math.max(0.05, 1 - swirr)));
}

/**
 * Swn without the [0.005, 0.99] clamp of `normalizedScalSaturation`. The clamp turns points whose
 * Sw is at or below Swirr into flat plateaus, which shows up as artificial zero-slope tails (and
 * exaggerated neighbouring slopes) in dSwn/dLog R. Only the denominator is guarded.
 */
export function unclampedScalSwn(sw: number, swirr: number): number {
	return (sw - swirr) / Math.max(0.05, 1 - swirr);
}

/** Default pore-size class cutoffs (µm). Editable in the UI; these are conventions, not physics. */
export const PORE_CLASS_DEFAULTS = { microMesoUm: 0.5, mesoMacroUm: 2 } as const;

export interface PoreThroatPoint {
	logRadius: number;
	distribution: number;
	/** Normalized saturation at this radius (input to the derivative). */
	saturation: number;
}

/** Washburn radius and the same nonuniform finite differences as numpy.gradient. */
export function poreThroatDistribution(
	pc: number[],
	swn: number[],
	ift: number,
	theta: number
): PoreThroatPoint[] {
	const factor = 2 * 0.145 * ift * Math.abs(Math.cos((theta * Math.PI) / 180));
	if (!Number.isFinite(factor) || ift <= 0 || factor < 1e-12) return [];

	const points = pc
		.slice(0, Math.min(pc.length, swn.length))
		.map((pressure, index) => ({ pressure, saturation: swn[index] }))
		.filter((point) => Number.isFinite(point.pressure) && point.pressure > 0 && Number.isFinite(point.saturation))
		.sort((a, b) => a.pressure - b.pressure)
		.filter((point, index, sorted) => index === 0 || point.pressure !== sorted[index - 1].pressure)
		.map((point) => ({
			logRadius: Math.log10(factor / point.pressure),
			saturation: point.saturation
		}))
		.filter((point) => Number.isFinite(point.logRadius));
	if (points.length < 2) return [];

	return points.map((point, i) => {
		let derivative: number;
		if (i === 0 || i === points.length - 1) {
			const a = i === 0 ? points[0] : points[i - 1];
			const b = i === 0 ? points[1] : points[i];
			derivative = (b.saturation - a.saturation) / (b.logRadius - a.logRadius);
		} else {
			const previous = points[i - 1];
			const next = points[i + 1];
			const h1 = point.logRadius - previous.logRadius;
			const h2 = next.logRadius - point.logRadius;
			derivative =
				(-h2 / (h1 * (h1 + h2))) * previous.saturation +
				((h2 - h1) / (h1 * h2)) * point.saturation +
				(h1 / (h2 * (h1 + h2))) * next.saturation;
		}
		return {
			logRadius: point.logRadius,
			distribution: derivative,
			saturation: point.saturation
		};
	}).filter((point) => Number.isFinite(point.distribution));
}

export interface PoreThroatInterpolator {
	minLogR: number;
	maxLogR: number;
	/** Interpolated Swn at logR (NaN outside the measured range). */
	swnAt: (logR: number) => number;
	/** dSwn/dLogR linearly interpolated between plotted points (NaN outside the measured range). */
	densityAt: (logR: number) => number;
	/** First logR where the interpolated Swn crosses `target`, or null if never bracketed. */
	logRAtSwn: (target: number) => number | null;
}

/**
 * Interpolators for one sample. `swnAt` / `logRAtSwn` use a monotone cubic (Fritsch-Carlson /
 * PCHIP) interpolant of Swn against log10 radius, so R50 is not biased by noisy points.
 * `densityAt` is linear between the plotted dSwn/dLogR points, so a mean built from it is the
 * average of exactly the polylines that are drawn.
 */
export function buildPoreThroatInterpolator(
	points: PoreThroatPoint[]
): PoreThroatInterpolator | null {
	const sorted = points
		.filter((p) => Number.isFinite(p.logRadius) && Number.isFinite(p.saturation))
		.map((p) => ({ x: p.logRadius, y: p.saturation, dens: p.distribution }))
		.sort((a, b) => a.x - b.x)
		.filter((p, i, arr) => i === 0 || p.x > arr[i - 1].x);
	const n = sorted.length;
	if (n < 2) return null;
	const x = sorted.map((p) => p.x);
	const y = sorted.map((p) => p.y);
	const h: number[] = [];
	const delta: number[] = [];
	for (let i = 0; i < n - 1; i++) {
		h.push(x[i + 1] - x[i]);
		delta.push((y[i + 1] - y[i]) / h[i]);
	}
	const d = new Array<number>(n).fill(0);
	if (n === 2) {
		d[0] = delta[0];
		d[1] = delta[0];
	} else {
		for (let i = 1; i < n - 1; i++) {
			if (delta[i - 1] * delta[i] <= 0) {
				d[i] = 0;
			} else {
				const w1 = 2 * h[i] + h[i - 1];
				const w2 = h[i] + 2 * h[i - 1];
				d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
			}
		}
		const endSlope = (h0: number, h1: number, d0: number, d1: number) => {
			let s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
			if (Math.sign(s) !== Math.sign(d0)) s = 0;
			else if (Math.sign(d0) !== Math.sign(d1) && Math.abs(s) > 3 * Math.abs(d0)) s = 3 * d0;
			return s;
		};
		d[0] = endSlope(h[0], h[1], delta[0], delta[1]);
		d[n - 1] = endSlope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
	}

	const segmentAt = (t: number): number => {
		let lo = 0;
		let hi = n - 2;
		while (lo < hi) {
			const mid = (lo + hi + 1) >> 1;
			if (x[mid] <= t) lo = mid;
			else hi = mid - 1;
		}
		return lo;
	};
	const inRange = (t: number) => Number.isFinite(t) && t >= x[0] && t <= x[n - 1];
	const swnAt = (t: number) => {
		if (!inRange(t)) return NaN;
		const i = segmentAt(t);
		const s = (t - x[i]) / h[i];
		const s2 = s * s;
		const s3 = s2 * s;
		return (
			(2 * s3 - 3 * s2 + 1) * y[i] +
			(s3 - 2 * s2 + s) * h[i] * d[i] +
			(-2 * s3 + 3 * s2) * y[i + 1] +
			(s3 - s2) * h[i] * d[i + 1]
		);
	};
	const dens = sorted.map((p) => p.dens);
	const densityAt = (t: number) => {
		if (!inRange(t)) return NaN;
		const i = segmentAt(t);
		const s = (t - x[i]) / h[i];
		return dens[i] + s * (dens[i + 1] - dens[i]);
	};
	const logRAtSwn = (target: number) => {
		for (let i = 0; i < n - 1; i++) {
			const a = y[i] - target;
			const b = y[i + 1] - target;
			if (a === 0) return x[i];
			if (a * b > 0) continue;
			let lo = x[i];
			let hi = x[i + 1];
			for (let k = 0; k < 50; k++) {
				const mid = 0.5 * (lo + hi);
				const v = swnAt(mid) - target;
				if (v === 0) return mid;
				if ((swnAt(lo) - target) * v < 0) hi = mid;
				else lo = mid;
			}
			return 0.5 * (lo + hi);
		}
		return null;
	};
	return { minLogR: x[0], maxLogR: x[n - 1], swnAt, densityAt, logRAtSwn };
}

/** Mean and contributing-sample count of the interpolated density on a shared grid. */
export function meanDensityOnGrid(
	interpolators: PoreThroatInterpolator[],
	grid: number[],
	minSamples = Math.min(interpolators.length, Math.max(2, Math.ceil(interpolators.length / 2)))
): { logR: number[]; mean: number[]; count: number[] } {
	const logR: number[] = [];
	const mean: number[] = [];
	const count: number[] = [];
	for (const g of grid) {
		let sum = 0;
		let c = 0;
		for (const it of interpolators) {
			const v = it.densityAt(g);
			if (Number.isFinite(v)) {
				sum += v;
				c += 1;
			}
		}
		if (c >= minSamples) {
			logR.push(g);
			mean.push(sum / c);
			count.push(c);
		}
	}
	return { logR, mean, count };
}
