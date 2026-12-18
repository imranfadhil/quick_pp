<script lang="ts">
	import { browser } from '$app/environment';
	import { onDestroy, untrack } from 'svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { permeabilityComparisonMetrics } from '$lib/utils/permeabilityComparison';
	import { comparisonKey, comparisonRequest } from '$lib/utils/methodComparison';
	import { comparisonPlotConfig, POROSITY_RANGE } from '$lib/utils/comparisonPlot';
	import { PETRO_COLORS } from '$lib/utils/petrophysicsColors';

	const methods = [
		{ key: 'choo', label: 'Choo', shortLabel: 'Choo', color: '#2563eb' },
		{ key: 'kozeny_carman', label: 'Kozeny-Carman', shortLabel: 'K-Carman', color: '#9333ea' },
		{ key: 'timur', label: 'Timur', shortLabel: 'Timur', color: '#ea580c' },
		{ key: 'tixier', label: 'Tixier', shortLabel: 'Tixier', color: '#059669' },
		{ key: 'coates', label: 'Coates', shortLabel: 'Coates', color: '#be185d' },
		{ key: 'morris_biggs', label: 'Morris-Biggs', shortLabel: 'M-Biggs', color: '#0891b2' },
		{ key: 'morris_biggs_modified', label: 'Mod. Morris-Biggs', shortLabel: 'Mod. M-B', color: '#ca8a04' }
	] as const;
	type Method = (typeof methods)[number]['key'];

	const PERM_COMP_MARGIN_L = 62;
	const PERM_COMP_MARGIN_R = 12;
	const PERM_COMP_DOMAINS = {
		vsh: [0.0, 0.15] as [number, number],
		poro: [0.17, 0.34] as [number, number],
		swirr: [0.36, 0.52] as [number, number],
		perm: [0.54, 1.0] as [number, number]
	};

	interface PermCompHeaderItem {
		traceName: string;
		label: string;
		title?: string;
		color: string;
		kind: 'solid' | 'dashed' | 'dotted' | 'marker' | 'fill';
		emphasized?: boolean;
	}

	interface PermCompHeaderTrack {
		key: string;
		title: string;
		leftLabel: string;
		rightLabel: string;
		domain: [number, number];
		items: PermCompHeaderItem[];
	}

	let selected = $state<Method[]>(['choo', 'timur']);
	const result = $derived(wellData.permeabilityComparison);
	let error = $state<string | null>(null);
	let plotEl = $state<HTMLDivElement | null>(null);
	let plotly: typeof import('plotly.js-dist-min') | null = $state(null);
	let headerTracks = $state<PermCompHeaderTrack[]>([]);
	let hiddenTraces = $state<Record<string, boolean>>({});
	const request = $derived(comparisonRequest('permeability'));
	const stale = $derived(result !== null && wellData.permeabilityComparisonKey !== comparisonKey('permeability'));
	const unsupported = $derived(workbench.useBrushedCalculationFilter);
	const corePerm = $derived(wellData.coreComparison.rows
		.filter((row) => row.CPERM !== null && row.CPERM > 0)
		.map((row) => ({ depth: wellData.deptCurve[row.logIndex], permeability: row.CPERM! })));
	const corePoro = $derived(wellData.coreComparison.rows
		.filter((row) => row.CPORE !== null && row.CPORE >= 0)
		.map((row) => ({ depth: wellData.deptCurve[row.logIndex], porosity: row.CPORE! })));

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
			if (data[i]?.name === traceName) indicesToUpdate.push(i);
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

	function formatPermTick(logExp: number): string {
		const v = Math.pow(10, logExp);
		if (v >= 1000) return `${Math.round(v / 1000)}k`;
		if (v >= 1) return String(Math.round(v));
		return String(Number(v.toFixed(4)));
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
		const active = workbench.permParams.method;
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

		const coalMaskAt = (i: number): boolean => {
			if (result.coal_mask && i < result.coal_mask.length) {
				return Boolean(result.coal_mask[i]);
			}
			return coalDepthSet.has(depthM[i]);
		};

		const depthToWellIdx = new Map<number, number>();
		for (let j = 0; j < wellData.deptCurve.length; j++) {
			depthToWellIdx.set(wellData.deptCurve[j], j);
		}
		const wellCurveAt = (curve: number[] | undefined, i: number): number | null => {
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

		// --- TRACK 1: Lithology / Shale Drivers (VSHALE, VCLAY, VSILT, VSH_LAM — 0 -> 1 v/v) ---
		const vshX = maskSeries(result.vshale, 0, 1);
		const vshFinite = finiteNums(vshX);
		if (vshFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'VSHALE',
				xaxis: 'x',
				yaxis: 'y',
				x: vshX,
				y: depth,
				connectgaps: false,
				fill: 'tozerox',
				fillcolor: 'rgba(22, 163, 74, 0.14)',
				line: { color: '#16a34a', width: 1.4 },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>VSHALE: %{x:.3f} v/v<extra></extra>`
			});
		}
		const vclayX = maskSeries(result.vclay, 0, 1);
		const vclayFinite = finiteNums(vclayX);
		if (vclayFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'VCLAY',
				xaxis: 'x',
				yaxis: 'y',
				x: vclayX,
				y: depth,
				connectgaps: false,
				line: { color: '#64748b', width: 1.2, dash: 'dash' },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>VCLAY: %{x:.3f} v/v<extra></extra>`
			});
		}
		const vsiltX = maskSeries(result.vsilt, 0, 1);
		const vsiltFinite = finiteNums(vsiltX);
		if (vsiltFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'VSILT',
				xaxis: 'x',
				yaxis: 'y',
				x: vsiltX,
				y: depth,
				connectgaps: false,
				line: { color: '#ca8a04', width: 1.1, dash: 'dot' },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>VSILT: %{x:.3f} v/v<extra></extra>`
			});
		}
		const vshLamX = maskSeries(result.vsh_lam, 0, 1);
		const vshLamFinite = finiteNums(vshLamX);
		if (vshLamFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'VSH_LAM',
				xaxis: 'x',
				yaxis: 'y',
				x: vshLamX,
				y: depth,
				connectgaps: false,
				line: { color: '#0d9488', width: 1.3 },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>VSH_LAM (TS): %{x:.3f} v/v<extra></extra>`
			});
		}

		// --- TRACK 2: Porosity (PHIT, PHIE, PHIT_SAND, CPORE — 0 -> 0.5 v/v) ---
		const activePhiCurve = result.porosity_curve ?? (result.sat_basis === 'effective' ? 'PHIE' : 'PHIT');
		const phitSource: (number | null)[] =
			result.phit ?? depthM.map((_, i) => wellCurveAt(wellData.curves['PHIT'], i));
		const phieSource: (number | null)[] =
			result.phie ?? depthM.map((_, i) => wellCurveAt(wellData.curves['PHIE'], i));
		const phitX = maskSeries(phitSource, 0, 0.6);
		const phieX = maskSeries(phieSource, 0, 0.6);
		const phitSandX = maskSeries(result.phit_sand, 0, 0.6);
		const phitFinite = finiteNums(phitX);
		const phieFinite = finiteNums(phieX);
		const phitSandFinite = finiteNums(phitSandX);

		if (phitFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PHIT',
				xaxis: 'x2',
				yaxis: 'y',
				x: phitX,
				y: depth,
				connectgaps: false,
				line: { color: '#0284c7', width: activePhiCurve === 'PHIT' ? 1.8 : 1.1 },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>PHIT: %{x:.3f} v/v<extra></extra>`
			});
		}
		if (phieFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PHIE',
				xaxis: 'x2',
				yaxis: 'y',
				x: phieX,
				y: depth,
				connectgaps: false,
				line: {
					color: PETRO_COLORS.phie,
					width: activePhiCurve === 'PHIE' ? 1.8 : 1.2,
					dash: activePhiCurve === 'PHIE' ? 'solid' : 'dot'
				},
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>PHIE: %{x:.3f} v/v<extra></extra>`
			});
		}
		if (phitSandFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PHIT_SAND',
				xaxis: 'x2',
				yaxis: 'y',
				x: phitSandX,
				y: depth,
				connectgaps: false,
				line: { color: '#0d9488', width: 1.4, dash: 'dash' },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>PHIT_SAND (TS): %{x:.3f} v/v<extra></extra>`
			});
		}

		const availableDepths = new Set(depthM);
		const matchedPoro = corePoro.filter(
			(sample) => availableDepths.has(sample.depth) && !coalDepthSet.has(sample.depth)
		);
		if (matchedPoro.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'CPORE',
				xaxis: 'x2',
				yaxis: 'y',
				x: matchedPoro.map((sample) => sample.porosity),
				y: matchedPoro.map((sample) => depthFromMeters(sample.depth, unit)),
				marker: {
					color: '#0f172a',
					symbol: 'circle',
					size: 5.5,
					line: { color: '#ffffff', width: 0.5 }
				},
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>CPORE: %{x:.3f} v/v<extra></extra>`
			});
		}

		// --- TRACK 3: Swirr & Fluid Driver (SWIRR_USED, optional Sw overlay, GAS_FLAG shading) ---
		const swirrUsedX = maskSeries(result.swirr_used, 0, 1);
		const swirrUsedFinite = finiteNums(swirrUsedX);
		const swLabel = result.sat_basis === 'effective' && result.swe ? 'SWE' : 'SWT';
		const swSource =
			result.sat_basis === 'effective'
				? (result.swe ?? result.swt ?? depthM.map((_, i) => wellCurveAt(wellData.curves['SWE'] ?? wellData.curves['SWT'], i)))
				: (result.swt ?? result.swe ?? depthM.map((_, i) => wellCurveAt(wellData.curves['SWT'] ?? wellData.curves['SWE'], i)));
		const swOverlayX = maskSeries(swSource, 0, 1);
		const swOverlayFinite = finiteNums(swOverlayX);

		if (swOverlayFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: swLabel,
				xaxis: 'x3',
				yaxis: 'y',
				x: swOverlayX,
				y: depth,
				connectgaps: false,
				line: { color: '#38bdf8', width: 1.1, dash: 'dot' },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>${swLabel}: %{x:.3f} v/v<extra></extra>`
			});
		}
		if (swirrUsedFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'SWIRR',
				xaxis: 'x3',
				yaxis: 'y',
				x: swirrUsedX,
				y: depth,
				connectgaps: false,
				fill: 'tozerox',
				fillcolor: 'rgba(217, 119, 6, 0.12)',
				line: { color: '#d97706', width: 1.8 },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>Swirr used: %{x:.3f} v/v<extra></extra>`
			});
		}

		// Gas interval shading on Track 3 (highlights where Morris-Biggs auto switches C=250 -> 79)
		const gasShapes: Record<string, unknown>[] = [];
		const gasMask = result.gas_mask;
		let hasGasFlag = false;
		if (gasMask && gasMask.length === depth.length) {
			let runStart: number | null = null;
			for (let i = 0; i <= depth.length; i++) {
				const isGas = i < depth.length && Boolean(gasMask[i]) && !coalMaskAt(i);
				if (isGas && runStart === null) {
					runStart = i;
					hasGasFlag = true;
				} else if (!isGas && runStart !== null) {
					const endIdx = i - 1;
					const y0 = depth[runStart];
					const y1 =
						endIdx === runStart && endIdx + 1 < depth.length
							? depth[endIdx] + (depth[endIdx + 1] - depth[endIdx]) * 0.5
							: depth[endIdx];
					gasShapes.push({
						type: 'rect',
						xref: 'x3',
						yref: 'y',
						x0: 0,
						x1: 1,
						y0,
						y1,
						fillcolor: 'rgba(239, 68, 68, 0.12)',
						line: { width: 0 },
						layer: 'below'
					});
					runStart = null;
				}
			}
		}

		// --- TRACK 4: Permeability (decade-snapped dynamic log scale with minor gridlines) ---
		const plottedMethods = methods.filter(
			(item) => selected.includes(item.key) && result?.curves[item.key]
		);
		const allPermFinite: number[] = [];
		for (const m of plottedMethods) {
			const permX = maskSeries(result.curves[m.key], 1e-6, 1e8);
			const permFinite = finiteNums(permX);
			for (const v of permFinite) allPermFinite.push(v);
			const isActive = m.key === workbench.permParams.method;
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: m.label,
				xaxis: 'x4',
				yaxis: 'y',
				x: permX,
				y: depth,
				connectgaps: false,
				opacity: isActive ? 1.0 : 0.8,
				line: { color: m.color, width: isActive ? 2.4 : 1.4 },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>${m.label}: %{x:.3g} mD<extra></extra>`
			});
		}

		// Optional rock-type calibrated permeability transform (PERM_TRANS) for side-by-side comparison
		const permTransSource = wellData.curves['PERM_TRANS']
			? depthM.map((_, i) => wellCurveAt(wellData.curves['PERM_TRANS'], i))
			: null;
		const permTransX = maskSeries(permTransSource, 1e-6, 1e8);
		const permTransFinite = finiteNums(permTransX);
		if (permTransFinite.length > 0) {
			for (const v of permTransFinite) allPermFinite.push(v);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PERM_TRANS',
				xaxis: 'x4',
				yaxis: 'y',
				x: permTransX,
				y: depth,
				connectgaps: false,
				line: { color: '#7c3aed', width: 1.5, dash: 'dash' },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>PERM_TRANS: %{x:.3g} mD<extra></extra>`
			});
		}

		// Optional DST-adjusted permeability (PERM_DST) for side-by-side comparison
		const permDstSource = wellData.curves['PERM_DST']
			? depthM.map((_, i) => wellCurveAt(wellData.curves['PERM_DST'], i))
			: null;
		const permDstX = maskSeries(permDstSource, 1e-6, 1e8);
		const permDstFinite = finiteNums(permDstX);
		if (permDstFinite.length > 0) {
			for (const v of permDstFinite) allPermFinite.push(v);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PERM_DST',
				xaxis: 'x4',
				yaxis: 'y',
				x: permDstX,
				y: depth,
				connectgaps: false,
				line: { color: '#b45309', width: 1.5, dash: 'dot' },
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>PERM_DST: %{x:.3g} mD<extra></extra>`
			});
		}

		const matchedPerm = corePerm.filter(
			(sample) => availableDepths.has(sample.depth) && !coalDepthSet.has(sample.depth)
		);
		if (matchedPerm.length > 0) {
			for (const sample of matchedPerm) allPermFinite.push(sample.permeability);
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'CPERM',
				xaxis: 'x4',
				yaxis: 'y',
				x: matchedPerm.map((sample) => sample.permeability),
				y: matchedPerm.map((sample) => depthFromMeters(sample.depth, unit)),
				marker: {
					color: '#0f172a',
					symbol: 'circle',
					size: 6.5,
					line: { color: '#ffffff', width: 0.6 }
				},
				hovertemplate: `Depth: %{y:.2f} ${unit}<br>CPERM: %{x:.3g} mD<extra></extra>`
			});
		}

		// Decade-snapped dynamic log range: baseline [0.01, 10000] mD (matching center pane),
		// expanding down to 0.001 or up to 100k mD if non-coal curves/core warrant it.
		let permMinLog = -2;
		let permMaxLog = 4;
		if (allPermFinite.length > 0) {
			const p02 = allPermFinite.length >= 20 ? percentile(allPermFinite, 0.02) : Math.min(...allPermFinite);
			const p98 = allPermFinite.length >= 20 ? percentile(allPermFinite, 0.98) : Math.max(...allPermFinite);
			const coreMin = matchedPerm.length > 0 ? Math.min(...matchedPerm.map((s) => s.permeability)) : p02;
			const coreMax = matchedPerm.length > 0 ? Math.max(...matchedPerm.map((s) => s.permeability)) : p98;
			const loRef = Math.min(p02, coreMin);
			const hiRef = Math.max(p98, coreMax);
			if (loRef < 0.01) {
				permMinLog = Math.max(-3, Math.floor(Math.log10(Math.max(1e-4, loRef))));
			}
			if (hiRef > 10000) {
				permMaxLog = Math.min(5, Math.ceil(Math.log10(hiRef)));
			}
		}

		// Preserve user-toggled curve visibility without re-triggering this effect on toggle
		const currentHidden = untrack(() => hiddenTraces);
		for (const t of traces) {
			const tName = t.name as string | undefined;
			if (tName && currentHidden[tName]) {
				t.visible = 'legendonly';
			}
		}

		headerTracks = [
			{
				key: 'vsh',
				title: 'Litho / Vsh (v/v)',
				leftLabel: '0',
				rightLabel: '1',
				domain: PERM_COMP_DOMAINS.vsh,
				items: [
					...(vshFinite.length > 0
						? [{ traceName: 'VSHALE', label: 'VSH', title: 'Shale volume (v/v)', color: '#16a34a', kind: 'fill' as const }]
						: []),
					...(vclayFinite.length > 0
						? [{ traceName: 'VCLAY', label: 'VCL', title: 'Clay volume — drives Choo attenuation', color: '#64748b', kind: 'dashed' as const }]
						: []),
					...(vsiltFinite.length > 0
						? [{ traceName: 'VSILT', label: 'VSL', title: 'Silt volume — drives Choo attenuation', color: '#ca8a04', kind: 'dotted' as const }]
						: []),
					...(vshLamFinite.length > 0
						? [{ traceName: 'VSH_LAM', label: 'V_LAM', title: 'Thomas-Stieber laminated shale (kh = (1−V_lam)·k_sand)', color: '#0d9488', kind: 'solid' as const }]
						: [])
				]
			},
			{
				key: 'poro',
				title: 'Porosity (v/v)',
				leftLabel: String(POROSITY_RANGE[0]),
				rightLabel: String(POROSITY_RANGE[1]),
				domain: PERM_COMP_DOMAINS.poro,
				items: [
					...(phitFinite.length > 0
						? [{ traceName: 'PHIT', label: 'PHIT', title: 'Total porosity (PHIT)', color: '#0284c7', kind: 'solid' as const, emphasized: activePhiCurve === 'PHIT' }]
						: []),
					...(phieFinite.length > 0
						? [{ traceName: 'PHIE', label: 'PHIE', title: 'Effective porosity (PHIE)', color: PETRO_COLORS.phie, kind: activePhiCurve === 'PHIE' ? ('solid' as const) : ('dotted' as const), emphasized: activePhiCurve === 'PHIE' }]
						: []),
					...(phitSandFinite.length > 0
						? [{ traceName: 'PHIT_SAND', label: 'Φ_SD', title: 'Thomas-Stieber sand-lamina porosity', color: '#0d9488', kind: 'dashed' as const }]
						: []),
					...(matchedPoro.length > 0
						? [{ traceName: 'CPORE', label: 'CPORE', title: 'Core porosity plugs (CPORE)', color: '#0f172a', kind: 'marker' as const }]
						: [])
				]
			},
			{
				key: 'swirr',
				title: hasGasFlag ? 'Swirr / Gas (v/v)' : 'Swirr / Sw (v/v)',
				leftLabel: '0',
				rightLabel: '1',
				domain: PERM_COMP_DOMAINS.swirr,
				items: [
					...(swirrUsedFinite.length > 0
						? [{ traceName: 'SWIRR', label: 'Swirr', title: 'Active irreducible Sw used by Timur/Tixier/Coates/Morris-Biggs', color: '#d97706', kind: 'solid' as const, emphasized: true }]
						: []),
					...(swOverlayFinite.length > 0
						? [{ traceName: swLabel, label: swLabel, title: `Log water saturation (${swLabel}) — transition zones have ${swLabel} > Swirr`, color: '#38bdf8', kind: 'dotted' as const }]
						: [])
				]
			},
			{
				key: 'perm',
				title: 'Permeability (mD)',
				leftLabel: formatPermTick(permMinLog),
				rightLabel: formatPermTick(permMaxLog),
				domain: PERM_COMP_DOMAINS.perm,
				items: [
					...plottedMethods.map((m) => ({
						traceName: m.label,
						label: m.shortLabel,
						title: `${m.label}${m.key === workbench.permParams.method ? ' (Active)' : ''}`,
						color: m.color,
						kind: 'solid' as const,
						emphasized: m.key === workbench.permParams.method
					})),
					...(permTransFinite.length > 0
						? [{ traceName: 'PERM_TRANS', label: 'P_TRANS', title: 'Rock-type calibrated permeability transform (PERM_TRANS)', color: '#7c3aed', kind: 'dashed' as const }]
						: []),
					...(permDstFinite.length > 0
						? [{ traceName: 'PERM_DST', label: 'P_DST', title: 'DST kh-calibrated permeability (PERM_DST)', color: '#b45309', kind: 'dotted' as const }]
						: []),
					...(matchedPerm.length > 0
						? [{ traceName: 'CPERM', label: 'CPERM', title: 'Core permeability plugs (CPERM)', color: '#0f172a', kind: 'marker' as const }]
						: [])
				]
			}
		];

		const axisCommon = {
			showgrid: true,
			gridcolor: '#e2e8f0',
			zeroline: false,
			automargin: false,
			tickfont: { family: 'JetBrains Mono', size: 10, color: '#64748b' },
			anchor: 'y' as const,
			fixedrange: true
		};

		const layout: Record<string, unknown> = {
			dragmode: 'pan',
			margin: { l: PERM_COMP_MARGIN_L, r: PERM_COMP_MARGIN_R, t: 6, b: 24 },
			xaxis: { ...axisCommon, domain: PERM_COMP_DOMAINS.vsh, range: [0, 1] },
			xaxis2: { ...axisCommon, domain: PERM_COMP_DOMAINS.poro, range: POROSITY_RANGE },
			xaxis3: { ...axisCommon, domain: PERM_COMP_DOMAINS.swirr, range: [0, 1] },
			xaxis4: {
				...axisCommon,
				domain: PERM_COMP_DOMAINS.perm,
				type: 'log',
				range: [permMinLog, permMaxLog],
				dtick: 1,
				gridcolor: '#cbd5e1',
				minor: {
					dtick: 'D1',
					showgrid: true,
					gridcolor: '#f1f5f9',
					gridwidth: 1
				}
			},
			shapes: gasShapes,
			yaxis: {
				title: {
					text: `Depth (${unit})`,
					standoff: 6,
					font: { family: 'Inter', size: 11, color: '#0f172a' }
				},
				autorange: 'reversed',
				automargin: false,
				showgrid: true,
				gridcolor: '#e2e8f0',
				tickfont: { family: 'JetBrains Mono', size: 10, color: '#64748b' }
			},
			showlegend: false,
			paper_bgcolor: 'rgba(0,0,0,0)',
			plot_bgcolor: 'rgba(0,0,0,0)',
			autosize: true,
			uirevision: `${workbench.wellId}-${unit}`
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
		<strong>Permeability Composite vs Core</strong>
		<div class="flex flex-wrap items-center gap-1">
			{#if result?.porosity_curve || result?.sat_basis}
				<span class="mono-num rounded-2xs border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[9.5px] font-medium text-slate-700">
					Φ: {result.porosity_curve ?? (result.sat_basis === 'effective' ? 'PHIE' : 'PHIT')}
				</span>
			{/if}
			{#if result?.swirr_info}
				{@const si = result.swirr_info}
				<span
					class="mono-num rounded-2xs border px-1.5 py-0.5 text-[9.5px] font-medium {si.circularity_risk
						? 'border-amber-300 bg-amber-50 text-amber-900'
						: 'border-amber-200/80 bg-amber-50/50 text-amber-900'}"
					title={si.warnings.join(' ')}
				>
					Swirr: {si.mode_used === 'curve'
						? `${si.curve_used ?? 'SWIRR'} (${si.coverage_pct.toFixed(0)}%)`
						: si.mode_used === 'buckles'
							? 'Buckles BVW/φ'
							: 'Constant'}{si.median !== null ? ` · med ${si.median.toFixed(3)}` : ''}{si.circularity_risk ? ' ⚠' : ''}
				</span>
			{/if}
			{#if result?.mb_fluid_summary && (selected.includes('morris_biggs') || workbench.permParams.method === 'morris_biggs')}
				<span class="mono-num rounded-2xs border border-cyan-200 bg-cyan-50/70 px-1.5 py-0.5 text-[9.5px] font-medium text-cyan-900">
					MB: {result.mb_fluid_summary}
				</span>
			{/if}
			<button
				type="button"
				onclick={() => (workbench.crossplotTemplateOverride = 'perm-buckles')}
				class="rounded-2xs border border-blue-200 bg-blue-50/80 px-1.5 py-0.5 text-[9.5px] font-semibold text-blue-700 hover:bg-blue-100"
				title="Open Buckles & Swirr Analysis plot to inspect BVW_irr and Swirr vs porosity"
			>
				Buckles / Swirr ↗
			</button>
		</div>
	</div>
	<p class="my-1 text-[10px] text-[var(--text-secondary)]">Read-only results from the latest permeability run; active PERM is not changed.</p>
	{#if unsupported}
		<p class="text-amber-700">Clear the brushed calculation filter and use depth or zone filters for comparison.</p>
	{:else if error}
		<p role="alert" class="text-red-700">{error}</p>
	{:else if wellData.permeabilityComparisonError}
		<p role="alert" class="text-red-700">{wellData.permeabilityComparisonError}</p>
	{:else if stale}
		<p class="text-amber-700">Parameters or input curves changed. Run permeability again.</p>
	{:else if !result}
		<p class="text-[var(--text-muted)]">Run permeability to calculate the comparison.</p>
	{/if}
	{#if result && !stale && !unsupported}
		<div class="flex flex-wrap gap-x-2 gap-y-1 py-1">
			{#each methods as method}
				<label class="flex items-center gap-1" title={result.errors[method.key] ?? ''}>
					<input type="checkbox" value={method.key} bind:group={selected} disabled={!result.curves[method.key]} />
					<span style:color={method.color}>{method.label}{method.key === workbench.permParams.method ? ' *' : ''}</span>
				</label>
			{/each}
		</div>
		{#if headerTracks.length > 0}
			<div class="flex shrink-0 items-stretch border-y border-slate-200 bg-slate-50/90 select-none">
				<div
					style="width: {PERM_COMP_MARGIN_L}px;"
					class="flex shrink-0 flex-col items-center justify-center border-r border-slate-200/80 px-1 py-1 text-center"
				>
					<span class="text-[8.5px] font-bold tracking-wide text-slate-700">DEPTH</span>
					<span class="mono-num text-[8px] font-medium text-slate-500">({depthDisplay.unit})</span>
				</div>
				<div class="relative min-h-[58px] flex-1" style="margin-right: {PERM_COMP_MARGIN_R}px;">
					{#each headerTracks as track (track.key)}
						<div
							style="left: {(track.domain[0] * 100).toFixed(3)}%; width: {(
								(track.domain[1] - track.domain[0]) *
								100
							).toFixed(3)}%;"
							class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x border-slate-200/80 bg-white/95 px-1 py-0.5"
						>
							<div
								class="truncate text-center text-[8.5px] leading-tight font-bold text-slate-800"
								title={track.title}
							>
								{track.title}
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
										{:else if item.kind === 'fill'}
											<span
												class="inline-block h-1.5 w-2 shrink-0 rounded-[1px] border"
												style="border-color: {item.color}; background: rgba(22, 163, 74, 0.22);"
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
				<thead><tr><th>Method</th><th>Matched n</th><th>RMSE (log10)</th><th>Factor</th><th>Bias (log10)</th></tr></thead>
				<tbody>
					{#each methods.filter((m) => selected.includes(m.key) && result?.curves[m.key]) as method}
						{@const metrics = permeabilityComparisonMetrics(result.depth, result.curves[method.key]!, corePerm, excludedDepths)}
						<tr>
							<td>{method.label}{method.key === workbench.permParams.method ? ' *' : ''}</td>
							<td class="mono-num">{metrics.count}</td>
							<td class="mono-num">{metrics.rmse?.toFixed(4) ?? '—'}</td>
							<td class="mono-num">{metrics.rmse !== null ? `${Math.pow(10, metrics.rmse).toFixed(2)}×` : '—'}</td>
							<td class="mono-num">{metrics.bias?.toFixed(4) ?? '—'}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
		{#each methods.filter((m) => result?.errors[m.key]) as method}
			<p class="text-[10px] text-amber-700">{method.label}: {result.errors[method.key]}</p>
		{/each}
		<p class="mt-1 text-[10px] text-[var(--text-secondary)]">
			* Active method. Core markers appear at matched log depths (nearest sample within 0.5 m).
			Coal intervals are excluded from plot tracks; coal and badhole samples are excluded from metrics;
			bias = log10(PERM) − log10(CPERM).
			{'use_thomas_stieber' in request && request.use_thomas_stieber ? ' Thomas-Stieber thin-bed inputs are active.' : ''}
		</p>
	{/if}
</div>
