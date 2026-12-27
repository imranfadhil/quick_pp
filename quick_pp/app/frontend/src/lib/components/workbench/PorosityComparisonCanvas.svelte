<script lang="ts">
	import { browser } from '$app/environment';
	import { onDestroy, untrack } from 'svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { comparisonMetrics, sampleCurveAtDepth } from '$lib/utils/porosityComparison';
	import { comparisonKey } from '$lib/utils/methodComparison';
	import { comparisonPlotConfig, POROSITY_RANGE } from '$lib/utils/comparisonPlot';
	import { GR_EARTH_SHADE_BANDS, PETRO_COLORS } from '$lib/utils/petrophysicsColors';

	const methods = [
		{ key: 'den', label: 'Density', shortLabel: 'Density', color: '#2563eb' },
		{ key: 'neu_den', label: 'N-D crossplot', shortLabel: 'N-D xplot', color: '#9333ea' },
		{ key: 'sonic_wyllie', label: 'Sonic Wyllie', shortLabel: 'Wyllie', color: '#ea580c' },
		{ key: 'sonic_hunt_raymer', label: 'Sonic Hunt-Raymer', shortLabel: 'H-Raymer', color: '#c2410c' },
		{ key: 'avg_weighted', label: 'N-D weighted', shortLabel: 'N-D wtd', color: '#059669' },
		{ key: 'avg_arithmetic', label: 'N-D arithmetic', shortLabel: 'N-D arith', color: '#0891b2' },
		{ key: 'avg_gaymard', label: 'N-D RMS', shortLabel: 'N-D RMS', color: '#be185d' }
	] as const;
	type Method = (typeof methods)[number]['key'];

	const PORO_COMP_MARGIN_L = 62;
	const PORO_COMP_MARGIN_R = 12;

	interface PoroCompHeaderItem {
		traceName: string;
		label: string;
		title?: string;
		color: string;
		kind: 'solid' | 'dashed' | 'dotted' | 'marker' | 'diamond';
		emphasized?: boolean;
	}

	interface PoroCompHeaderTrack {
		key: string;
		title: string;
		subtitle?: string;
		leftLabel: string;
		rightLabel: string;
		domain: [number, number];
		items: PoroCompHeaderItem[];
	}

	let selected = $state<Method[]>(['den', 'neu_den']);
	const result = $derived(wellData.porosityComparison);
	let error = $state<string | null>(null);
	let plotEl = $state<HTMLDivElement | null>(null);
	let plotly: typeof import('plotly.js-dist-min') | null = $state(null);
	let headerTracks = $state<PoroCompHeaderTrack[]>([]);
	let hiddenTraces = $state<Record<string, boolean>>({});
	const stale = $derived(result !== null && wellData.porosityComparisonKey !== comparisonKey('porosity'));
	const unsupported = $derived(workbench.lithoParams.model === 'vsh_bulk' || workbench.useBrushedCalculationFilter);
	const core = $derived(
		wellData.coreComparison.rows
			.filter((row) => row.CPORE !== null)
			.map((row) => ({
				depth: row.PLUG_DEPTH ?? wellData.deptCurve[row.logIndex],
				logDepth: wellData.deptCurve[row.logIndex],
				porosity: row.CPORE!,
				sample: row.SAMPLE,
				shiftM: row.SHIFT_M,
				overburdenCorrected: row.OVERBURDEN_CORRECTED
			}))
	);
	const coreGrainDensity = $derived(
		wellData.coreComparison.rows
			.filter((row) => row.CGD !== null)
			.map((row) => ({
				depth: row.PLUG_DEPTH ?? wellData.deptCurve[row.logIndex],
				logDepth: wellData.deptCurve[row.logIndex],
				grainDensity: row.CGD!,
				sample: row.SAMPLE,
				shiftM: row.SHIFT_M
			}))
	);
	const coreStatus = $derived.by(() => {
		if (core.length === 0) return null;
		const shifted =
			wellData.coreShiftApplied ||
			wellData.coreShiftDirty ||
			core.some((c) => Math.abs(c.shiftM) > 1e-3);
		const overburden =
			Boolean(workbench.scalParams.core_corrected) ||
			Boolean(wellData.config?.core_corrected) ||
			core.some((c) => c.overburdenCorrected);
		return { shifted, overburden };
	});

	const coalDepthSet = $derived.by(() => {
		const coalFlag = wellData.curves['COAL_FLAG'] ?? [];
		const vcoal = wellData.curves['VCOAL'] ?? [];
		const out = new Set<number>();
		for (let i = 0; i < wellData.deptCurve.length; i++) {
			if (
				(Number.isFinite(coalFlag[i]) && coalFlag[i] >= 0.5) ||
				(Number.isFinite(vcoal[i]) && vcoal[i] >= 0.5)
			) {
				out.add(wellData.deptCurve[i]);
			}
		}
		if (result?.coal_mask) {
			for (let i = 0; i < result.coal_mask.length && i < result.depth.length; i++) {
				if (result.coal_mask[i]) out.add(result.depth[i]);
			}
		}
		return out;
	});

	const excludedDepths = $derived.by(() => {
		const flags = wellData.curves['BADHOLE'] ?? wellData.curves['BAD_HOLE'] ?? wellData.curves['BAD_HOLE_FLAG'] ?? [];
		const out = new Set<number>(coalDepthSet);
		for (let i = 0; i < wellData.deptCurve.length; i++) {
			if (Number.isFinite(flags[i]) && flags[i] >= 0.5) {
				out.add(wellData.deptCurve[i]);
			}
		}
		return out;
	});

	function toggleTrace(traceName: string) {
		const nextHidden = !hiddenTraces[traceName];
		hiddenTraces = { ...hiddenTraces, [traceName]: nextHidden };
		if (!plotly || !plotEl) return;
		const data: any[] = (plotEl as any)?.data ?? [];
		const indicesToUpdate: number[] = [];
		for (let i = 0; i < data.length; i++) {
			if (data[i]?.name === traceName || data[i]?.legendgroup === traceName) {
				indicesToUpdate.push(i);
			}
		}
		if (indicesToUpdate.length > 0) {
			void plotly.restyle(
				plotEl,
				{ visible: nextHidden ? 'legendonly' : true },
				indicesToUpdate
			);
		}
	}

	function percentile(arr: number[], p: number): number {
		if (arr.length === 0) return NaN;
		const sorted = [...arr].sort((a, b) => a - b);
		const pos = Math.max(0, Math.min(sorted.length - 1, (sorted.length - 1) * p));
		const lo = Math.floor(pos);
		const hi = Math.ceil(pos);
		return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
	}

	function finiteNums(arr: (number | null)[]): number[] {
		return arr.filter((v): v is number => v !== null && Number.isFinite(v));
	}

	function buildZeroPinchedFill(
		vals: (number | null)[],
		depths: number[],
		baseline = 0
	): { x: number[]; y: number[] } {
		const fx: number[] = [];
		const fy: number[] = [];
		const n = depths.length;
		const isValid = (idx: number) =>
			idx >= 0 &&
			idx < n &&
			vals[idx] !== null &&
			Number.isFinite(vals[idx]!) &&
			Number.isFinite(depths[idx]);
		for (let i = 0; i < n; i++) {
			const d = depths[i];
			if (!Number.isFinite(d)) continue;
			if (isValid(i)) {
				const v = vals[i]!;
				if (!isValid(i - 1)) {
					fx.push(baseline);
					fy.push(d);
				}
				fx.push(v);
				fy.push(d);
				if (!isValid(i + 1)) {
					fx.push(baseline);
					fy.push(d);
				}
			} else {
				fx.push(baseline);
				fy.push(d);
			}
		}
		return { x: fx, y: fy };
	}

	$effect(() => {
		if (!browser) return;
		let cancelled = false;
		import('plotly.js-dist-min').then((mod) => {
			if (!cancelled) plotly = mod.default || mod;
		}).catch((e: unknown) => {
			if (!cancelled) error = `Could not load comparison plot: ${e instanceof Error ? e.message : String(e)}`;
		});
		return () => { cancelled = true; };
	});

	$effect(() => {
		const active = workbench.lithoParams.porosityMethod;
		untrack(() => {
			if (!selected.includes(active)) selected = [...selected, active];
		});
	});

	$effect(() => {
		if (!plotEl || !plotly || !result || stale || unsupported) return;
		const unit = depthDisplay.unit;
		const depthM = result.depth;
		const depth = depthM.map((d) => depthFromMeters(d, unit));
		const traces: Record<string, unknown>[] = [];

		// Coal mask aligned to result.depth (server coal_mask takes precedence, with curve fallback)
		const coalMaskAt = (i: number): boolean => {
			if (result.coal_mask && i < result.coal_mask.length) {
				return Boolean(result.coal_mask[i]);
			}
			return coalDepthSet.has(depthM[i]);
		};

		// Map wellData curves onto result.depth as fallback if backend payload predates rhob_raw/rhob_used/gr
		const depthToWellIdx = new Map<number, number>();
		if (!result.rhob_raw || !result.rhob_used || !result.gr) {
			for (let j = 0; j < wellData.deptCurve.length; j++) {
				depthToWellIdx.set(wellData.deptCurve[j], j);
			}
		}
		const fallbackCurveAt = (curve: number[] | undefined, i: number): number | null => {
			if (!curve) return null;
			const idx = depthToWellIdx.get(depthM[i]);
			if (idx === undefined) return null;
			const v = curve[idx];
			return typeof v === 'number' && Number.isFinite(v) ? v : null;
		};

		const maskSeries = (
			values: (number | null)[] | undefined | null,
			minVal = -Infinity,
			maxVal = Infinity
		): (number | null)[] => {
			if (!values) return [];
			const out: (number | null)[] = [];
			for (let i = 0; i < depth.length; i++) {
				if (coalMaskAt(i)) {
					out.push(null);
					continue;
				}
				const v = values[i];
				out.push(typeof v === 'number' && Number.isFinite(v) && v >= minVal && v <= maxVal ? v : null);
			}
			return out;
		};

		const fallbackGrCurve =
			(workbench.enhanceParams.useEnhancedLogs && wellData.curves['GR_ENH']) ||
			(workbench.lithoParams.useImputedLogs && wellData.curves['GR_IMP']) ||
			wellData.curves['GR'] ||
			wellData.curves['SGR'] ||
			wellData.curves['CGR'];
		const grLabel =
			result.gr_source ??
			(workbench.enhanceParams.useEnhancedLogs && wellData.curves['GR_ENH']
				? 'GR_ENH'
				: workbench.lithoParams.useImputedLogs && wellData.curves['GR_IMP']
					? 'GR_IMP'
					: wellData.curves['GR']
						? 'GR'
						: wellData.curves['SGR']
							? 'SGR'
							: wellData.curves['CGR']
								? 'CGR'
								: 'GR');
		const grSource: (number | null)[] =
			result.gr ?? depthM.map((_, i) => fallbackCurveAt(fallbackGrCurve, i));
		// Keep GR continuous across coal intervals so low-GR coal signatures remain distinguishable from shale
		const grX: (number | null)[] = depth.map((_, i) => {
			const v = grSource[i];
			return typeof v === 'number' && Number.isFinite(v) && v >= -10 && v <= 500 ? v : null;
		});
		const grFinite = finiteNums(grX);
		const hasGrTrack = grFinite.length > 0;
		const GR_RANGE: [number, number] = [0, 150];

		const diagnostics = result.rho_fl_diagnostics ?? {};
		const rhoFlX = maskSeries(diagnostics['RHO_FL'], 0.1, 2.0);
		const rhoMfX = maskSeries(diagnostics['RHO_MF'], 0.1, 2.0);
		const sxoEstRaw = diagnostics['SXO_EST'] ?? [];
		const tierRaw = diagnostics['RHO_FL_TIER'] ?? [];
		const rhoFlHoverMeta = depth.map((_, i) => {
			const sxoVal = sxoEstRaw[i];
			const tVal = tierRaw[i];
			const sxoTxt =
				typeof sxoVal === 'number' && Number.isFinite(sxoVal)
					? `${(sxoVal * 100).toFixed(1)}%`
					: '—';
			const tierTxt =
				tVal === 1
					? 'Tier 1 (Rxo)'
					: tVal === 2
						? 'Tier 2 (Sw^c)'
						: tVal === 3
							? 'Tier 3 (Zonal)'
							: '—';
			return [sxoTxt, tierTxt];
		});
		const rhoFlFinite = finiteNums(rhoFlX);
		const rhoMfFinite = finiteNums(rhoMfX);
		const hasFluidTrack = rhoFlFinite.length > 0 || rhoMfFinite.length > 0;

		type TrackKey = 'gr' | 'fluid' | 'density' | 'poro';
		const activeTrackKeys: TrackKey[] = [
			...(hasGrTrack ? (['gr'] as const) : []),
			...(hasFluidTrack ? (['fluid'] as const) : []),
			'density',
			'poro'
		];
		const axisRefOf = (key: TrackKey): string => {
			const idx = activeTrackKeys.indexOf(key);
			return idx <= 0 ? 'x' : `x${idx + 1}`;
		};
		const layoutAxisKeyOf = (key: TrackKey): string => {
			const idx = activeTrackKeys.indexOf(key);
			return idx <= 0 ? 'xaxis' : `xaxis${idx + 1}`;
		};

		const domains: {
			gr: [number, number] | null;
			fluid: [number, number] | null;
			density: [number, number];
			poro: [number, number];
		} =
			hasGrTrack && hasFluidTrack
				? {
						gr: [0.0, 0.15],
						fluid: [0.17, 0.32],
						density: [0.34, 0.57],
						poro: [0.59, 1.0]
					}
				: hasGrTrack
					? {
							gr: [0.0, 0.18],
							fluid: null,
							density: [0.2, 0.48],
							poro: [0.5, 1.0]
						}
					: hasFluidTrack
						? {
								gr: null,
								fluid: [0.0, 0.16],
								density: [0.185, 0.475],
								poro: [0.5, 1.0]
							}
						: {
								gr: null,
								fluid: null,
								density: [0.0, 0.36],
								poro: [0.39, 1.0]
							};

		const grAxisRef = axisRefOf('gr');
		const fluidAxisRef = axisRefOf('fluid');
		const densityAxisRef = axisRefOf('density');
		const poroAxisRef = axisRefOf('poro');

		// --- Optional Track 1: Gamma Ray (0–150 gAPI) with Earth-Tone Lithology Shading ---
		if (hasGrTrack) {
			const grPinched = buildZeroPinchedFill(grX, depth, 0);
			const grBands = GR_EARTH_SHADE_BANDS.filter((band) => band.maxGr <= GR_RANGE[1]);
			for (let b = 0; b < grBands.length; b++) {
				const band = grBands[b];
				const clampedGr = grPinched.x.map((v) => Math.max(0, Math.min(v, band.maxGr)));
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `GR_BAND_${band.maxGr}`,
					legendgroup: 'GR',
					xaxis: grAxisRef,
					yaxis: 'y',
					x: clampedGr,
					y: grPinched.y,
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					fill: b === 0 ? 'tozerox' : 'tonextx',
					fillcolor: band.fillRgba,
					hoverinfo: 'skip',
					showlegend: false
				});
			}
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'GR',
				legendgroup: 'GR',
				xaxis: grAxisRef,
				yaxis: 'y',
				x: grX,
				y: depth,
				connectgaps: false,
				line: { color: PETRO_COLORS.gr, width: 1.4 },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>${grLabel}: %{x:.1f} gAPI<extra></extra>`
			});
		}

		// --- Optional Fluid Density Track (RHO_FL, RHO_MF, RHO_FLUID) ---
		const rhoFluid = result.rho_fluid;
		let fluidRangeMin = 0.5;
		let fluidRangeMax = 1.2;
		if (hasFluidTrack) {
			if (rhoFlFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'RHO_FL',
					xaxis: fluidAxisRef,
					yaxis: 'y',
					x: rhoFlX,
					y: depth,
					customdata: rhoFlHoverMeta,
					connectgaps: false,
					line: { color: PETRO_COLORS.rhoFl, width: 1.6, dash: '6px,3px' },
					hovertemplate: `Depth: %{y:.2f} ${unit}<br>RHO_FL: %{x:.3f} g/cc<br>Sxo: %{customdata[0]} | %{customdata[1]}<extra></extra>`
				});
			}
			if (rhoMfFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'RHO_MF',
					xaxis: fluidAxisRef,
					yaxis: 'y',
					x: rhoMfX,
					y: depth,
					connectgaps: false,
					line: { color: PETRO_COLORS.rhoMf, width: 1.2, dash: '2px,3px' },
					hovertemplate: `Depth: %{y:.2f} ${unit}<br>RHO_MF: %{x:.3f} g/cc<extra></extra>`
				});
			}
			if (typeof rhoFluid === 'number' && Number.isFinite(rhoFluid) && depth.length) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'RHO_FLUID',
					xaxis: fluidAxisRef,
					yaxis: 'y',
					x: [rhoFluid, rhoFluid],
					y: [depth[0], depth[depth.length - 1]],
					line: { color: '#b45309', width: 1.2, dash: 'dash' },
					hovertemplate: `RHO_FLUID: %{x:.3f} g/cc<extra></extra>`
				});
			}
			const allFluid = [
				...rhoFlFinite,
				...rhoMfFinite,
				...(typeof rhoFluid === 'number' && Number.isFinite(rhoFluid) ? [rhoFluid] : [])
			];
			if (allFluid.length > 0) {
				const lo = Math.min(...allFluid);
				const hi = Math.max(...allFluid);
				fluidRangeMin = Math.max(0.2, Math.min(0.5, Math.floor((lo - 0.05) * 10) / 10));
				fluidRangeMax = Math.min(1.5, Math.max(1.2, Math.ceil((hi + 0.05) * 10) / 10));
			}
		}

		// --- Bulk & Matrix Density Track: RHOB (raw), RHOB (used), RHOM ---
		const fallbackRawCurve = wellData.curves['RHOB_ORI'] ?? wellData.curves['RHOB'];
		const fallbackUsedCurve =
			(workbench.lithoParams.badholeTreatment === 'reconstruct' && wellData.curves['RHOB_DEN_CORR']) ||
			(workbench.lithoParams.logCorrectionMode === 'hc' && wellData.curves['RHOB_HC']) ||
			(workbench.enhanceParams.useEnhancedLogs && wellData.curves['RHOB_ENH']) ||
			(workbench.lithoParams.useNormalizedLogs && wellData.curves['RHOB_NORM']) ||
			(workbench.envCorrParams.useEnvCorrected && wellData.curves['RHOB_ENV_CORR']) ||
			(workbench.lithoParams.useImputedLogs && wellData.curves['RHOB_IMP']) ||
			wellData.curves['RHOB'];

		const rhobRawSource: (number | null)[] =
			result.rhob_raw ?? depthM.map((_, i) => fallbackCurveAt(fallbackRawCurve, i));
		const rhobUsedSource: (number | null)[] =
			result.rhob_used ?? depthM.map((_, i) => fallbackCurveAt(fallbackUsedCurve, i));

		const rhobRawX = maskSeries(rhobRawSource, 1.0, 3.5);
		const rhobUsedX = maskSeries(rhobUsedSource, 1.0, 3.5);
		const rhomX = maskSeries(result.rhom, 1.0, 3.5);

		const rhobRawFinite = finiteNums(rhobRawX);
		const rhobUsedFinite = finiteNums(rhobUsedX);
		const rhomFinite = finiteNums(rhomX);

		if (rhobRawFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RHOB (raw)',
				xaxis: densityAxisRef,
				yaxis: 'y',
				x: rhobRawX,
				y: depth,
				connectgaps: false,
				line: { color: '#f87171', width: 1.3, dash: 'dash' },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>RHOB (raw): %{x:.3f} g/cc<extra></extra>`
			});
		}
		if (rhobUsedFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RHOB (used)',
				xaxis: densityAxisRef,
				yaxis: 'y',
				x: rhobUsedX,
				y: depth,
				connectgaps: false,
				line: { color: PETRO_COLORS.rhob, width: 1.6 },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>RHOB (used): %{x:.3f} g/cc<extra></extra>`
			});
		}
		if (rhomFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RHOM',
				xaxis: densityAxisRef,
				yaxis: 'y',
				x: rhomX,
				y: depth,
				connectgaps: false,
				line: { color: '#0f766e', width: 1.5 },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>RHOM: %{x:.3f} g/cc<extra></extra>`
			});
		}

		const minResultDepth = depthM.length > 0 ? depthM[0] : Infinity;
		const maxResultDepth = depthM.length > 0 ? depthM[depthM.length - 1] : -Infinity;
		const matchedCgd = coreGrainDensity.filter(
			(sample) =>
				sample.depth >= minResultDepth - 0.5 &&
				sample.depth <= maxResultDepth + 0.5 &&
				!coalDepthSet.has(sample.logDepth) &&
				!coalDepthSet.has(sample.depth)
		);
		if (matchedCgd.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'CGD',
				xaxis: densityAxisRef,
				yaxis: 'y',
				x: matchedCgd.map((sample) => sample.grainDensity),
				y: matchedCgd.map((sample) => depthFromMeters(sample.depth, unit)),
				customdata: matchedCgd.map((sample) => {
					const rhomAtPlug =
						rhomFinite.length > 0
							? sampleCurveAtDepth(depthM, rhomX, sample.depth, coalDepthSet, 0.5)
							: null;
					const rhomTxt =
						rhomAtPlug !== null
							? `RHOM: ${rhomAtPlug.toFixed(3)} g/cc (Δ ${rhomAtPlug - sample.grainDensity >= 0 ? '+' : ''}${(rhomAtPlug - sample.grainDensity).toFixed(3)})`
							: 'RHOM: —';
					const shiftTxt =
						Math.abs(sample.shiftM) > 1e-3
							? `Shift ${sample.shiftM >= 0 ? '+' : ''}${depthFromMeters(sample.shiftM, unit).toFixed(2)} ${unit}`
							: 'Unshifted';
					return [sample.sample, rhomTxt, shiftTxt];
				}),
				marker: {
					color: '#f59e0b',
					symbol: 'diamond',
					size: 6.5,
					line: { color: '#0f172a', width: 0.9 }
				},
				hovertemplate: `Depth: %{y:.2f} ${unit} (%{customdata[0]})<br>CGD (dry RCA): %{x:.3f} g/cc<br>%{customdata[1]} • %{customdata[2]}<extra></extra>`
			});
		}

		// Standard petrophysical bulk/matrix density range [1.95, 2.95], gently expanded if data falls outside
		const allDensity = [
			...rhobRawFinite,
			...rhobUsedFinite,
			...rhomFinite,
			...matchedCgd.map((sample) => sample.grainDensity)
		];
		let denRangeMin = 1.95;
		let denRangeMax = 2.95;
		if (allDensity.length > 0) {
			const p01 = allDensity.length >= 20 ? percentile(allDensity, 0.01) : Math.min(...allDensity);
			const p99 = allDensity.length >= 20 ? percentile(allDensity, 0.99) : Math.max(...allDensity);
			if (p01 < denRangeMin) {
				denRangeMin = Math.max(1.5, Math.floor((p01 - 0.05) * 20) / 20);
			}
			if (p99 > denRangeMax) {
				denRangeMax = Math.min(3.2, Math.ceil((p99 + 0.05) * 20) / 20);
			}
		}

		// --- Total Porosity Track ---
		const phidRawX = maskSeries(diagnostics['PHID_RAW_100'], -0.1, 1.0);
		const phidCorrX = maskSeries(diagnostics['PHID'], -0.1, 1.0);
		const phidRawFinite = finiteNums(phidRawX);
		const phidCorrFinite = finiteNums(phidCorrX);

		if (phidRawFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PHID (rho_fl=1.0)',
				xaxis: poroAxisRef,
				yaxis: 'y',
				x: phidRawX,
				y: depth,
				connectgaps: false,
				line: { color: '#94a3b8', width: 1.1, dash: '3px,3px' },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>PHID (ρ_fl=1.0): %{x:.3f} v/v<extra></extra>`
			});
		}
		if (phidCorrFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PHID (corrected)',
				xaxis: poroAxisRef,
				yaxis: 'y',
				x: phidCorrX,
				y: depth,
				connectgaps: false,
				line: { color: '#1d4ed8', width: 1.4, dash: 'dash' },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>PHID (corr): %{x:.3f} v/v<extra></extra>`
			});
		}

		const plottedMethods = methods.filter(
			(item) => selected.includes(item.key) && result?.curves[item.key]
		);
		for (const m of plottedMethods) {
			const methodX = maskSeries(result.curves[m.key], -0.1, 1.0);
			const isActive = m.key === workbench.lithoParams.porosityMethod;
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: m.label,
				xaxis: poroAxisRef,
				yaxis: 'y',
				x: methodX,
				y: depth,
				connectgaps: false,
				opacity: isActive ? 1.0 : 0.8,
				line: { color: m.color, width: isActive ? 2.4 : 1.4 },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>${m.label}: %{x:.3f} v/v<extra></extra>`
			});
		}

		const matched = core.filter(
			(sample) =>
				sample.depth >= minResultDepth - 0.5 &&
				sample.depth <= maxResultDepth + 0.5 &&
				!coalDepthSet.has(sample.logDepth) &&
				!coalDepthSet.has(sample.depth)
		);
		if (matched.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'CPORE',
				xaxis: poroAxisRef,
				yaxis: 'y',
				x: matched.map((sample) => sample.porosity),
				y: matched.map((sample) => depthFromMeters(sample.depth, unit)),
				customdata: matched.map((sample) => [
					sample.sample,
					sample.overburdenCorrected ? 'Overburden-corrected' : 'Ambient',
					Math.abs(sample.shiftM) > 1e-3
						? `Shift ${sample.shiftM >= 0 ? '+' : ''}${depthFromMeters(sample.shiftM, unit).toFixed(2)} ${unit}`
						: 'Unshifted'
				]),
				marker: {
					color: '#0f172a',
					symbol: 'circle',
					size: 6.5,
					line: { color: '#ffffff', width: 0.6 }
				},
				hovertemplate: `Depth: %{y:.2f} ${unit} (%{customdata[0]})<br>CPORE: %{x:.3f} v/v<br>%{customdata[1]} • %{customdata[2]}<extra></extra>`
			});
		}

		// Preserve user-toggled curve visibility from per-track headers without re-triggering this effect on toggle
		const currentHidden = untrack(() => hiddenTraces);
		for (const t of traces) {
			const tName = t.name as string | undefined;
			const tGroup = t.legendgroup as string | undefined;
			if ((tName && currentHidden[tName]) || (tGroup && currentHidden[tGroup])) {
				t.visible = 'legendonly';
			}
		}

		// Build pixel-aligned per-track header metadata
		const nextHeaderTracks: PoroCompHeaderTrack[] = [];
		if (hasGrTrack && domains.gr) {
			nextHeaderTracks.push({
				key: 'gr',
				title: 'GR (gAPI)',
				leftLabel: String(GR_RANGE[0]),
				rightLabel: String(GR_RANGE[1]),
				domain: domains.gr,
				items: [
					{
						traceName: 'GR',
						label: grLabel,
						title: `${grLabel} — Gamma Ray lithology indicator (${GR_RANGE[0]}–${GR_RANGE[1]} gAPI)`,
						color: PETRO_COLORS.gr,
						kind: 'solid' as const
					}
				]
			});
		}
		if (hasFluidTrack && domains.fluid) {
			nextHeaderTracks.push({
				key: 'fluid',
				title: 'Fluid ρ (g/cc)',
				leftLabel: String(Number(fluidRangeMin.toFixed(2))),
				rightLabel: String(Number(fluidRangeMax.toFixed(2))),
				domain: domains.fluid,
				items: [
					...(rhoFlFinite.length > 0
						? [{ traceName: 'RHO_FL', label: 'RHO_FL', title: 'Continuous apparent fluid density (RHO_FL)', color: PETRO_COLORS.rhoFl, kind: 'dashed' as const }]
						: []),
					...(rhoMfFinite.length > 0
						? [{ traceName: 'RHO_MF', label: 'RHO_MF', title: 'Mud filtrate density (RHO_MF)', color: PETRO_COLORS.rhoMf, kind: 'dotted' as const }]
						: []),
					...(typeof rhoFluid === 'number' && Number.isFinite(rhoFluid)
						? [{ traceName: 'RHO_FLUID', label: `ρ_fl (${rhoFluid.toFixed(2)})`, title: `Static fluid density (${rhoFluid.toFixed(2)} g/cc)`, color: '#b45309', kind: 'dashed' as const }]
						: [])
				]
			});
		}
		nextHeaderTracks.push({
			key: 'density',
			title: hasFluidTrack ? 'Bulk & Matrix ρ (g/cc)' : 'Density (g/cc)',
			subtitle:
				!hasFluidTrack && typeof rhoFluid === 'number' && Number.isFinite(rhoFluid)
					? `ρ_fl=${rhoFluid.toFixed(2)}`
					: undefined,
			leftLabel: String(Number(denRangeMin.toFixed(2))),
			rightLabel: String(Number(denRangeMax.toFixed(2))),
			domain: domains.density,
			items: [
				...(rhobRawFinite.length > 0
					? [{ traceName: 'RHOB (raw)', label: 'RHOB raw', title: 'Original pre-correction bulk density (RHOB)', color: '#f87171', kind: 'dashed' as const }]
					: []),
				...(rhobUsedFinite.length > 0
					? [{ traceName: 'RHOB (used)', label: 'RHOB used', title: 'Actual corrected/reconstructed RHOB used in porosity calculation', color: PETRO_COLORS.rhob, kind: 'solid' as const }]
					: []),
				...(rhomFinite.length > 0
					? [{ traceName: 'RHOM', label: 'RHOM', title: 'Matrix grain density (RHOM)', color: '#0f766e', kind: 'solid' as const }]
					: []),
				...(matchedCgd.length > 0
					? [{ traceName: 'CGD', label: 'CGD', title: 'RCA core grain density (CGD, dry helium pycnometry)', color: '#f59e0b', kind: 'diamond' as const }]
					: [])
			]
		});
		nextHeaderTracks.push({
			key: 'poro',
			title: 'Total Porosity (v/v)',
			leftLabel: String(POROSITY_RANGE[0]),
			rightLabel: String(POROSITY_RANGE[1]),
			domain: domains.poro,
			items: [
				...plottedMethods.map((m) => ({
					traceName: m.label,
					label: m.shortLabel,
					title: `${m.label}${m.key === workbench.lithoParams.porosityMethod ? ' (Active)' : ''}`,
					color: m.color,
					kind: 'solid' as const,
					emphasized: m.key === workbench.lithoParams.porosityMethod
				})),
				...(phidCorrFinite.length > 0
					? [{ traceName: 'PHID (corrected)', label: 'PHID corr', title: 'Density porosity with continuous RHO_FL', color: '#1d4ed8', kind: 'dashed' as const }]
					: []),
				...(phidRawFinite.length > 0
					? [{ traceName: 'PHID (rho_fl=1.0)', label: 'PHID 1.0', title: 'Density porosity at constant ρ_fl = 1.0 g/cc', color: '#94a3b8', kind: 'dotted' as const }]
					: []),
				...(matched.length > 0
					? [{ traceName: 'CPORE', label: 'CPORE', title: 'Core porosity plugs (CPORE)', color: '#0f172a', kind: 'marker' as const }]
					: [])
			]
		});
		headerTracks = nextHeaderTracks;

		const axisCommon = {
			showgrid: true,
			gridcolor: '#e2e8f0',
			zeroline: false,
			automargin: false,
			tickfont: { family: 'JetBrains Mono', size: 10, color: '#64748b' },
			anchor: 'y',
			fixedrange: true
		};

		const layout: Record<string, unknown> = {
			dragmode: 'pan',
			margin: { l: PORO_COMP_MARGIN_L, r: PORO_COMP_MARGIN_R, t: 6, b: 24 },
			yaxis: {
				title: { text: `Depth (${unit})`, standoff: 6 },
				autorange: 'reversed',
				automargin: false,
				showgrid: true,
				gridcolor: '#e2e8f0',
				tickfont: { family: 'JetBrains Mono', size: 10, color: '#64748b' },
				titlefont: { family: 'Inter', size: 11, color: '#0f172a' }
			},
			showlegend: false,
			paper_bgcolor: 'rgba(0,0,0,0)',
			plot_bgcolor: 'rgba(0,0,0,0)',
			autosize: true,
			uirevision: `${workbench.wellId}-${unit}-${activeTrackKeys.join('-')}`
		};

		if (hasGrTrack && domains.gr) {
			layout[layoutAxisKeyOf('gr')] = {
				...axisCommon,
				domain: domains.gr,
				range: GR_RANGE,
				tickvals: [0, 75, 150]
			};
		}
		if (hasFluidTrack && domains.fluid) {
			layout[layoutAxisKeyOf('fluid')] = {
				...axisCommon,
				domain: domains.fluid,
				range: [fluidRangeMin, fluidRangeMax]
			};
		}
		layout[layoutAxisKeyOf('density')] = {
			...axisCommon,
			domain: domains.density,
			range: [denRangeMin, denRangeMax]
		};
		layout[layoutAxisKeyOf('poro')] = {
			...axisCommon,
			domain: domains.poro,
			range: POROSITY_RANGE
		};

		void plotly.react(plotEl, traces, layout, comparisonPlotConfig).catch((e: unknown) => {
			error = `Could not render comparison plot: ${e instanceof Error ? e.message : String(e)}`;
		});
	});

	$effect(() => {
		if (!browser || !plotEl) return;
		const el = plotEl;
		const observer = new ResizeObserver(() => {
			if (plotly && (el as HTMLDivElement & { _fullLayout?: unknown })._fullLayout) void plotly.Plots.resize(el);
		});
		observer.observe(el);
		return () => observer.disconnect();
	});

	onDestroy(() => {
		if (plotly && plotEl) plotly.purge(plotEl);
	});
</script>

<div class="flex h-full flex-col overflow-auto bg-[var(--bg-surface)] p-2 text-xs">
	<div class="flex flex-wrap items-center justify-between gap-1">
		<strong>Porosity methods vs core</strong>
		{#if coreStatus}
			<span class="mono-num flex items-center gap-1 text-[9.5px]">
				<span
					class="rounded-2xs border px-1 py-0.5 font-medium {coreStatus.shifted
						? 'border-emerald-200 bg-emerald-50 text-emerald-800'
						: 'border-slate-200 bg-slate-50 text-slate-600'}"
				>
					{coreStatus.shifted ? 'Depth-matched' : 'Unshifted'}
				</span>
				<span
					class="rounded-2xs border px-1 py-0.5 font-medium {coreStatus.overburden
						? 'border-emerald-200 bg-emerald-50 text-emerald-800'
						: 'border-amber-200 bg-amber-50 text-amber-800'}"
				>
					{coreStatus.overburden ? 'Overburden-corr' : 'Ambient CPORE'}
				</span>
			</span>
		{/if}
	</div>
	<p class="my-1 text-[10px] text-[var(--text-secondary)]">
		Read-only results from the latest lithology and porosity run; active PHIT is not changed.
		{#if result?.rho_fl_pre_hc_rerouted}
			<span class="text-blue-700">RHO_FL auto-routed to pre-HC RHOB.</span>
		{/if}
	</p>
	{#if workbench.lithoParams.model === 'vsh_bulk'}
		<p class="text-amber-700">Comparison is not available for bulk shale.</p>
	{:else if workbench.useBrushedCalculationFilter}
		<p class="text-amber-700">Clear the brushed calculation filter and use depth or zone filters for comparison.</p>
	{:else if error}
		<p role="alert" class="text-red-700">{error}</p>
	{:else if wellData.porosityComparisonError}
		<p role="alert" class="text-red-700">{wellData.porosityComparisonError}</p>
	{:else if stale}
		<p class="text-amber-700">Parameters changed. Run lithology and porosity again.</p>
	{:else if !result}
		<p class="text-[var(--text-muted)]">Run lithology and porosity to calculate the comparison.</p>
	{/if}
	{#if result && !stale && !unsupported}
		<div class="flex flex-wrap gap-x-2 gap-y-1 py-1">
			{#each methods as method}
				<label class="flex items-center gap-1" title={result.errors[method.key] ?? ''}>
					<input type="checkbox" value={method.key} bind:group={selected} disabled={!result.curves[method.key]} />
					<span style:color={method.color}>{method.label}{method.key === workbench.lithoParams.porosityMethod ? ' *' : ''}</span>
				</label>
			{/each}
		</div>
		{#if headerTracks.length > 0}
			<div class="flex shrink-0 items-stretch border-y border-slate-200 bg-slate-50/90 select-none">
				<div
					style="width: {PORO_COMP_MARGIN_L}px;"
					class="flex shrink-0 flex-col items-center justify-center border-r border-slate-200/80 px-1 py-1 text-center"
				>
					<span class="text-[8.5px] font-bold tracking-wide text-slate-700">DEPTH</span>
					<span class="mono-num text-[8px] font-medium text-slate-500">({depthDisplay.unit})</span>
				</div>
				<div class="relative min-h-[58px] flex-1" style="margin-right: {PORO_COMP_MARGIN_R}px;">
					{#each headerTracks as track (track.key)}
						<div
							style="left: {(track.domain[0] * 100).toFixed(3)}%; width: {(
								(track.domain[1] - track.domain[0]) *
								100
							).toFixed(3)}%;"
							class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x border-slate-200/80 bg-white/95 px-1 py-0.5"
						>
							<div class="flex items-center justify-center gap-1 truncate">
								<span class="truncate text-[8.5px] leading-tight font-bold text-slate-800" title={track.title}>
									{track.title}
								</span>
								{#if track.subtitle}
									<span class="mono-num shrink-0 rounded-2xs bg-amber-50 px-1 text-[7.5px] font-medium text-amber-800">
										{track.subtitle}
									</span>
								{/if}
							</div>
							<div class="my-0.5 flex flex-wrap items-center justify-center gap-x-1.5 gap-y-0.5">
								{#each track.items as item (item.traceName)}
									{@const isHidden = Boolean(hiddenTraces[item.traceName])}
									<button
										type="button"
										onclick={() => toggleTrace(item.traceName)}
										title="{item.title ?? item.label} (click to {isHidden ? 'show' : 'hide'})"
										class="inline-flex cursor-pointer items-center gap-0.5 rounded-2xs px-0.5 text-[8px] leading-none transition-opacity hover:bg-slate-100 {isHidden
											? 'line-through opacity-35'
											: ''} {item.emphasized
											? 'bg-slate-100/90 font-bold text-slate-900 ring-1 ring-slate-300/80'
											: 'font-medium text-slate-700'}"
									>
										{#if item.kind === 'marker'}
											<span
												class="inline-block h-1.5 w-1.5 shrink-0 rounded-full"
												style="background: {item.color};"
											></span>
										{:else if item.kind === 'diamond'}
											<span
												class="inline-block h-1.5 w-1.5 shrink-0 rotate-45 border border-slate-900/80"
												style="background: {item.color};"
											></span>
										{:else if item.kind === 'dashed'}
											<span
												class="inline-block w-2.5 shrink-0 border-t-[1.5px] border-dashed"
												style="border-color: {item.color};"
											></span>
										{:else if item.kind === 'dotted'}
											<span
												class="inline-block w-2.5 shrink-0 border-t-[1.5px] border-dotted"
												style="border-color: {item.color};"
											></span>
										{:else}
											<span
												class="inline-block w-2.5 shrink-0 {item.emphasized ? 'h-[2px]' : 'h-[1.5px]'}"
												style="background: {item.color};"
											></span>
										{/if}
										<span class="whitespace-nowrap">{item.label}</span>
									</button>
								{/each}
							</div>
							<div
								class="mono-num flex items-center justify-between border-t border-slate-100 pt-0.5 text-[7.5px] leading-none font-medium text-slate-500"
							>
								<span>{track.leftLabel}</span>
								<span class="text-[6.5px] text-slate-400">►</span>
								<span>{track.rightLabel}</span>
							</div>
						</div>
					{/each}
				</div>
			</div>
		{/if}
		<div bind:this={plotEl} class="min-h-64 flex-1"></div>
		<div class="overflow-x-auto">
			<table class="w-full text-left text-[10px]">
				<thead><tr><th>Method</th><th>Matched n</th><th>RMSE (v/v)</th><th>Bias (v/v)</th></tr></thead>
				<tbody>
					{#each methods.filter((m) => selected.includes(m.key) && result?.curves[m.key]) as method}
						{@const metrics = comparisonMetrics(result.depth, result.curves[method.key]!, core, excludedDepths)}
						<tr><td>{method.label}{method.key === workbench.lithoParams.porosityMethod ? ' *' : ''}</td>
							<td>{metrics.count}</td><td>{metrics.rmse?.toFixed(4) ?? '—'}</td><td>{metrics.bias?.toFixed(4) ?? '—'}</td></tr>
					{/each}
				</tbody>
			</table>
		</div>
		{#each methods.filter((m) => result?.errors[m.key]) as method}
			<p class="text-[10px] text-amber-700">{method.label}: {result.errors[method.key]}</p>
		{/each}
		<p class="mt-1 text-[10px] text-[var(--text-secondary)]">
			* Active method. Core markers reflect depth-matched &amp; overburden-corrected plugs when applied
			(interpolated onto log depths within 0.5 m); CGD markers show dry RCA grain density on the
			density track when available. Coal intervals are excluded from plot tracks; metrics exclude
			flagged coal and badhole samples; bias = PHIT − CPORE.
		</p>
	{/if}
</div>
