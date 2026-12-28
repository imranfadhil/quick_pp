<script lang="ts">
	import { postJson } from '$lib/api/client';
	import NumericScrubber from '$lib/components/workbench/NumericScrubber.svelte';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import CalculationProvenanceDrawer, {
		type CalculationProvenanceEnvelope
	} from '$lib/components/workbench/CalculationProvenanceDrawer.svelte';
	import {
		computeClippingQc,
		splitStalenessForOutputs
	} from '$lib/utils/provenanceHelpers';
	import { projectData } from '$lib/state/projectData.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters, depthToMeters } from '$lib/utils/depthUnits';
	import { normalizeSatBasis, satBasisCurves } from '$lib/utils/satBasis';
	import { downloadCsv, fmtNum } from '$lib/utils/formatters';
	import SavedParamsIndicator from '$lib/components/workbench/SavedParamsIndicator.svelte';

	// Cutoff, upscaling, uncertainty & volumetric inputs live in shared workbench state so they persist
	// across module switches and are restored per zone / depth interval from saved well config.
	const rp = workbench.resSumParams;


	// Upscaling & Log Blocking state
	let upscaledCellCount = $state<number | null>(null);
	let blockedCells = $state<Record<string, any>[]>([]);
	let permBounds = $state<{
		k_harm: number;
		k_geom: number;
		k_power: number;
		k_arith: number;
		kv_kh_ratio: number;
		scope?: string;
		perm_curve?: string;
	} | null>(null);
	let activeThicknessBasis = $state<'TVT' | 'MD' | null>(null);
	let activeVshCurve = $state<string | null>(null);
	let thinBedSummary = $state<{
		available: boolean;
		thickness_basis: string;
		zones: Array<{
			zone: string;
			gross_h: number;
			ts_rows: number;
			bulk_net_pay: number;
			ts_net_sand: number;
			ts_net_pay: number;
			ts_ntg: number;
			bulk_hcpv: number;
			ts_hcpv: number;
			hcpv_uplift_pct: number;
		}>;
		totals: {
			zone: string;
			gross_h: number;
			ts_rows: number;
			bulk_net_pay: number;
			ts_net_sand: number;
			ts_net_pay: number;
			ts_ntg: number;
			bulk_hcpv: number;
			ts_hcpv: number;
			hcpv_uplift_pct: number;
		};
	} | null>(null);

	// Log-level & Zonal Monte Carlo Uncertainty state
	let zoneUncertaintySummary = $state<Record<string, any>[]>([]);
	let wellUncertaintyTotals = $state<{
		gross: number;
		thickness_basis?: string;
		hcpv_low: number;
		hcpv_p50: number;
		hcpv_high: number;
		hcpv_mean: number;
		hcpv_std: number;
		net_low: number;
		net_p50: number;
		net_high: number;
		ntg_low: number;
		ntg_p50: number;
		ntg_high: number;
		av_phit_low?: number;
		av_phit_p50?: number;
		av_phit_high?: number;
		av_swt_low?: number;
		av_swt_p50?: number;
		av_swt_high?: number;
		av_bvhc_low?: number;
		av_bvhc_p50?: number;
		av_bvhc_high?: number;
	} | null>(null);
	let uncertaintySensitivity = $state<
		Array<{ param: string; label: string; spearman_r: number; variance_pct: number }>
	>([]);

	// Data-Confidence Presets for ±2σ (~95% CI, truncated normal) Parameter Uncertainty Half-Ranges
	type ConfidencePresetId = 'high' | 'standard' | 'low';
	interface ConfidencePresetDef {
		id: ConfidencePresetId;
		label: string;
		sublabel: string;
		tooltip: string;
		rwRelPct: number;
		mHalf: number;
		nHalf: number;
		rhoMaHalf: number;
		rhoShHalf: number;
	}
	const CONFIDENCE_PRESETS: readonly ConfidencePresetDef[] = [
		{
			id: 'high',
			label: 'High Conf.',
			sublabel: 'Core / Lab',
			tooltip: 'SCAL m & n, lab water sample Rw, core grain density (±2σ narrow bounds)',
			rwRelPct: 10,
			mHalf: 0.1,
			nHalf: 0.1,
			rhoMaHalf: 0.02,
			rhoShHalf: 0.04
		},
		{
			id: 'standard',
			label: 'Standard',
			sublabel: 'Log / Pickett',
			tooltip: 'Pickett-derived Rw/m, clean log crossplot endpoints (±2σ typical bounds)',
			rwRelPct: 20,
			mHalf: 0.15,
			nHalf: 0.15,
			rhoMaHalf: 0.03,
			rhoShHalf: 0.06
		},
		{
			id: 'low',
			label: 'Low Conf.',
			sublabel: 'Analog / Expl.',
			tooltip: 'Regional analog Rw, uncalibrated m & n, heterogeneous lithology (±2σ wide bounds)',
			rwRelPct: 35,
			mHalf: 0.25,
			nHalf: 0.3,
			rhoMaHalf: 0.05,
			rhoShHalf: 0.1
		}
	];

	let activeConfidenceTier = $derived.by<ConfidencePresetId | 'custom'>(() => {
		const near = (a: number | undefined, b: number, tol = 1e-4) =>
			a !== undefined && Math.abs(a - b) <= tol;
		for (const p of CONFIDENCE_PRESETS) {
			if (
				near(rp.uncRwRelPct, p.rwRelPct, 0.5) &&
				near(rp.uncMHalf, p.mHalf, 0.005) &&
				near(rp.uncNHalf, p.nHalf, 0.005) &&
				near(rp.uncRhoMaHalf, p.rhoMaHalf, 0.002) &&
				near(rp.uncRhoShHalf, p.rhoShHalf, 0.002)
			) {
				return p.id;
			}
		}
		return 'custom';
	});

	let activeConfidenceLabel = $derived.by(() => {
		const hit = CONFIDENCE_PRESETS.find((p) => p.id === activeConfidenceTier);
		return hit ? `${hit.label} (${hit.sublabel})` : 'Custom';
	});

	function applyConfidencePreset(preset: ConfidencePresetDef) {
		rp.uncRwRelPct = preset.rwRelPct;
		rp.uncMHalf = preset.mHalf;
		rp.uncNHalf = preset.nHalf;
		rp.uncRhoMaHalf = preset.rhoMaHalf;
		rp.uncRhoShHalf = preset.rhoShHalf;
		if (rp.includeUncertainty) {
			executeResSum(false);
		}
	}

	let uniqueZoneCount = $derived(
		new Set(
			wellData.zonalSummary
				.map((r) => String(r.zones ?? r.ZONE ?? '').trim())
				.filter(Boolean)
		).size
	);

	// Guard against legacy saved config having uncMetric='stoiip'
	let activeUncMetric = $derived<ResSumUncMetric>(
		(['hcpv', 'net', 'ntg', 'phit', 'swt', 'bvhc'] as const).includes(rp.uncMetric as any)
			? (rp.uncMetric as ResSumUncMetric)
			: 'hcpv'
	);
	type ResSumUncMetric = 'hcpv' | 'net' | 'ntg' | 'phit' | 'swt' | 'bvhc';

	// Active petrophysical centers pulled live from Step 3 (Lithology/Porosity) & Step 4 (Saturation)
	let uncSeedSummary = $derived.by(() => {
		const lp = workbench.lithoParams;
		const sp = workbench.saturationParams;
		const isCarb = (lp.model || '').toLowerCase().includes('carb');
		const rhoMa = isCarb ? 2.71 : lp.drySandRhob || 2.65;
		const rhoSh = lp.dryClayRhob || (isCarb ? 2.78 : 2.68);
		const rwLabel =
			sp.rwMode === 'pickett' && sp.rwPickett > 0
				? `${sp.rwPickett.toFixed(3)} Ω·m`
				: sp.waterSalinity > 0
					? `${Math.round(sp.waterSalinity).toLocaleString()} ppm`
					: '0.080 Ω·m';
		const satMethodNorm = (sp.method || '').toLowerCase();
		const satLabel =
			satMethodNorm === 'archie'
				? 'Archie'
				: satMethodNorm === 'dual_water'
					? 'Dual Water'
					: 'Waxman-Smits';
		return {
			modelLabel: isCarb ? 'Carbonate' : 'SSC',
			satLabel,
			a: sp.a || 1.0,
			m: sp.m || 2.0,
			n: sp.n || 2.0,
			rwLabel,
			rhoMa,
			rhoSh
		};
	});

	function buildUncertaintyPayload() {
		const lp = workbench.lithoParams;
		const sp = workbench.saturationParams;
		const isCarb = (lp.model || '').toLowerCase().includes('carb');
		const rhoMaCenter = isCarb ? 2.71 : lp.drySandRhob || 2.65;
		const rhoShCenter = lp.dryClayRhob || (isCarb ? 2.78 : 2.68);
		const aCenter = sp.a || 1.0;
		const mCenter = sp.m || 2.0;
		const nCenter = sp.n || 2.0;

		const bounded = (
			center: number,
			half: number,
			lo: number,
			hi: number
		): number | [number, number, number, number] => {
			if (!Number.isFinite(half) || half <= 1e-6) return center;
			const mn = Math.max(lo, center - half);
			const mx = Math.min(hi, center + half);
			const mean = Math.min(mx, Math.max(mn, center));
			return [mn, mx, mean, Math.max(1e-4, half / 2)];
		};

		const rwRel = Math.max(0, rp.uncRwRelPct ?? 20) / 100;
		const paramBounds: Record<string, number | [number, number, number, number]> = {
			a: aCenter,
			m: bounded(mCenter, rp.uncMHalf ?? 0.15, 1.1, 3.0),
			n: bounded(nCenter, rp.uncNHalf ?? 0.15, 1.1, 3.5),
			rho_ma: bounded(rhoMaCenter, rp.uncRhoMaHalf ?? 0.03, 2.5, 2.95),
			rho_sh: bounded(rhoShCenter, rp.uncRhoShHalf ?? 0.06, 2.2, 2.95)
		};

		let waterSalinity: number | null = null;
		if (sp.rwMode === 'pickett' && sp.rwPickett > 0) {
			paramBounds.rw = bounded(sp.rwPickett, sp.rwPickett * rwRel, 0.005, 5.0);
		} else if (sp.waterSalinity > 0) {
			waterSalinity = sp.waterSalinity;
			paramBounds.rw_scale = bounded(1.0, rwRel, 0.25, 2.5);
		} else {
			paramBounds.rw = bounded(0.08, 0.08 * rwRel, 0.005, 5.0);
		}

		const satMethodKey = (sp.method || '').toLowerCase();
		return {
			saturation_method:
				satMethodKey === 'archie'
					? 'archie'
					: satMethodKey === 'dual_water'
						? 'dual_water'
						: 'waxman_smits',
			param_bounds: paramBounds,
			water_salinity: waterSalinity
		};
	}

	// Reset cached uncertainty results when switching wells
	let lastUncWellKey = $state('');
	$effect(() => {
		const wk = `${workbench.projectId ?? ''}::${workbench.wellId ?? ''}`;
		if (wk !== lastUncWellKey) {
			lastUncWellKey = wk;
			zoneUncertaintySummary = [];
			wellUncertaintyTotals = null;
			uncertaintySensitivity = [];
		}
	});

	// Cutoff Sensitivity & PRMS Optimization state
	// Cutoff & volumetric pair chosen for Reservoir Summary (PHIE/SWE or PHIT/SWT).
	let satB = $derived(satBasisCurves(rp.satBasis));
	let isAnalyzingSensitivity = $state(false);
	let sensitivityTargetPct = $state(95);
	let sensitivityData = $state<any>(null);
	let sensitivityError = $state<string | null>(null);
	let cutoffsAppliedMessage = $state<string | null>(null);

	// Sync with wellData cache
	$effect(() => {
		if (wellData.ressumCutoffsSensitivity && !sensitivityData) {
			sensitivityData = wellData.ressumCutoffsSensitivity;
		}
	});

	async function runCutoffsSensitivity() {
		if (!workbench.projectId || !workbench.wellId) return;
		isAnalyzingSensitivity = true;
		sensitivityError = null;
		cutoffsAppliedMessage = null;
		try {
			const payload = {
				sat_basis: satB.basis,
				lithology_model: workbench.lithoParams.model,
				percentile: sensitivityTargetPct,
				min_depth: workbench.depthFilter?.min ?? null,
				max_depth: workbench.depthFilter?.max ?? null,
				zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null
			};
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/cutoffs_sensitivity`,
				payload
			);
			sensitivityData = res;
			wellData.ressumCutoffsSensitivity = res;
		} catch (e: any) {
			sensitivityError = e?.message || 'Cutoff sensitivity analysis failed';
		} finally {
			isAnalyzingSensitivity = false;
		}
	}

	function applyOptimalCutoffs() {
		if (!sensitivityData?.optimal_cutoffs) return;
		const { vshale, phit, swt } = sensitivityData.optimal_cutoffs;
		if (typeof vshale === 'number') rp.vshMax = vshale;
		if (typeof phit === 'number') rp.phitMin = phit;
		if (typeof swt === 'number') rp.swtMax = swt;
		cutoffsAppliedMessage = 'Recommended Cutoff Thresholds Applied ✓';
		executeResSum(false);
		setTimeout(() => {
			cutoffsAppliedMessage = null;
		}, 3500);
	}

	function getSparklinePoints(
		items: Array<{ cutoff: number; hcpv_pct: number }>,
		width: number,
		height: number,
		padding: number = 6
	): string {
		if (!items || items.length === 0) return '';
		const xVals = items.map((d) => d.cutoff);
		const minX = Math.min(...xVals);
		const maxX = Math.max(...xVals);
		const rangeX = maxX - minX || 1;
		const minY = 0;
		const maxY = 100;
		const rangeY = maxY - minY || 1;

		return items
			.map((d) => {
				const x = padding + ((d.cutoff - minX) / rangeX) * (width - 2 * padding);
				const y = height - padding - ((d.hcpv_pct - minY) / rangeY) * (height - 2 * padding);
				return `${x.toFixed(1)},${y.toFixed(1)}`;
			})
			.join(' ');
	}

	function getSparklineArea(
		items: Array<{ cutoff: number; hcpv_pct: number }>,
		width: number,
		height: number,
		padding: number = 6
	): string {
		if (!items || items.length === 0) return '';
		const xVals = items.map((d) => d.cutoff);
		const minX = Math.min(...xVals);
		const maxX = Math.max(...xVals);
		const rangeX = maxX - minX || 1;
		const minY = 0;
		const maxY = 100;
		const rangeY = maxY - minY || 1;

		const pts = items.map((d) => {
			const x = padding + ((d.cutoff - minX) / rangeX) * (width - 2 * padding);
			const y = height - padding - ((d.hcpv_pct - minY) / rangeY) * (height - 2 * padding);
			return `${x.toFixed(1)},${y.toFixed(1)}`;
		});

		const firstX = padding + ((items[0].cutoff - minX) / rangeX) * (width - 2 * padding);
		const lastX = padding + ((items[items.length - 1].cutoff - minX) / rangeX) * (width - 2 * padding);
		const bottomY = height - padding;

		return `M ${firstX.toFixed(1)},${bottomY.toFixed(1)} L ${pts.join(' L ')} L ${lastX.toFixed(1)},${bottomY.toFixed(1)} Z`;
	}

	function getCutoffX(
		cutoffVal: number,
		items: Array<{ cutoff: number; hcpv_pct: number }>,
		width: number,
		padding: number = 6
	): number {
		if (!items || items.length === 0) return width / 2;
		const xVals = items.map((d) => d.cutoff);
		const minX = Math.min(...xVals);
		const maxX = Math.max(...xVals);
		const rangeX = maxX - minX || 1;
		const clamped = Math.max(minX, Math.min(maxX, cutoffVal));
		return padding + ((clamped - minX) / rangeX) * (width - 2 * padding);
	}

	function getPctY(pct: number, height: number, padding: number = 6): number {
		const minY = 0;
		const maxY = 100;
		const rangeY = maxY - minY || 1;
		const clamped = Math.max(minY, Math.min(maxY, pct));
		return height - padding - ((clamped - minY) / rangeY) * (height - 2 * padding);
	}

	async function executeResSum(persist: boolean = false) {
		if (!workbench.projectId || !workbench.wellId) return;
		const projectId = workbench.projectId;
		const wellId = workbench.wellId;
		const selectionIndices = wellData.getBrushedCalculationIndices();
		if (selectionIndices && selectionIndices.size === 0) {
			wellData.lastError = 'The selection contains no rows in the active depth/zone filter.';
			return;
		}
		const selectionMode = selectionIndices !== null;
		wellData.isCalculating = true;
		wellData.lastError = null;
		try {
			const uncPayload = rp.includeUncertainty ? buildUncertaintyPayload() : null;
			const data = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/reservoir_summary`,
				{
					lithology_model: workbench.lithoParams.model,
					sat_basis: satB.basis,
					cut_offs: {
						VSHALE: rp.vshMax,
						[satB.phi]: rp.phitMin,
						[satB.sw]: rp.swtMax,
						...(rp.applyPermCutoff && rp.permMin != null ? { PERM: rp.permMin } : {})
					},
					perm_source: rp.permSource,
					include_upscaling: rp.includeUpscaling,
					cell_size: rp.cellSize,
					by_zone: rp.byZone,
					perm_method: rp.permMethod,
					omega: rp.omega,
					include_uncertainty: rp.includeUncertainty,
					n_samples: rp.nSamples,
					...(uncPayload ?? {}),
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
					save: persist && !selectionMode
				}
			);
			if (workbench.projectId !== projectId || workbench.wellId !== wellId) return;

			if (data.flags?.data) {
				wellData.mergeComputedCurves(data.flags.data, undefined, selectionIndices);
				wellData.markModuleComputed('ressum', data.flags.data);
			}
			if (data.upscaling?.step_log?.data) {
				wellData.mergeComputedCurves(
					data.upscaling.step_log.data,
					undefined,
					selectionIndices
				);
				wellData.markModuleComputed('ressum', data.upscaling.step_log.data);
			}
			if (data.uncertainty?.cpi?.data) {
				wellData.mergeComputedCurves(
					data.uncertainty.cpi.data,
					undefined,
					selectionIndices
				);
				wellData.markModuleComputed('ressum', data.uncertainty.cpi.data);
			}
			wellData.zonalSummary = data.summary || [];
			wellData.zonalSummarySource = { projectId, wellId };
			if (data.thickness_basis === 'TVT' || data.thickness_basis === 'MD') {
				activeThicknessBasis = data.thickness_basis;
			}
			if (typeof data.vsh_curve === 'string' && data.vsh_curve) {
				activeVshCurve = data.vsh_curve;
			}
			if (data.cutoffs_sensitivity) {
				sensitivityData = data.cutoffs_sensitivity;
				wellData.ressumCutoffsSensitivity = data.cutoffs_sensitivity;
			}
			upscaledCellCount = data.upscaling?.n_cells ?? null;
			blockedCells = data.upscaling?.blocked_cells ?? [];
			permBounds = data.perm_bounds ?? null;
			thinBedSummary = data.thin_bed_summary?.available ? data.thin_bed_summary : null;
			const rawUncRows: Record<string, any>[] =
				data.uncertainty?.zone_summary ?? data.uncertainty?.summary ?? [];
			// Keep one row per zone (preferring 'pay' flag rows)
			const payRows = rawUncRows.filter((r) => !r.flag || r.flag === 'pay');
			const seenZones = new Set<string>();
			const dedupedUnc: Record<string, any>[] = [];
			for (const r of payRows.length > 0 ? payRows : rawUncRows) {
				const zn = String(r.zones ?? r.ZONE ?? 'ALL');
				if (!seenZones.has(zn)) {
					seenZones.add(zn);
					dedupedUnc.push(r);
				}
			}
			zoneUncertaintySummary = dedupedUnc;
			wellUncertaintyTotals = data.uncertainty?.well_totals ?? null;
			uncertaintySensitivity = data.uncertainty?.sensitivity ?? [];

			if (data.provenance) {
				wellData.setModuleProvenance('ressum', data.provenance);
			}
			if (persist) {
				if (selectionMode) {
					await wellData.saveModuleComputed('ressum', 'Pay Flags Saved ✓');
				} else {
					wellData.lastSavedMessage = 'Pay Flags Saved ✓';
					void wellData.refreshStaleCurves();
					void wellData.refreshCalcRunHistory();
				}
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Reservoir summary error';
		} finally {
			wellData.isCalculating = false;
		}
	}

	let resSumDraftParams = $derived.by(() => ({
		vsh_cutoff: rp.vshMax,
		phi_cutoff: rp.phitMin,
		sw_cutoff: rp.swtMax,
		omega_averaging: rp.omega
	}));

	let resSumProvenanceEnvelope = $derived.by((): CalculationProvenanceEnvelope => {
		const payArr = wellData.curves['PAY_FLAG'] ?? wellData.curves['PAY_FLAGS'] ?? [];
		const { staleUpstream, staleDownstream } = splitStalenessForOutputs(
			['RES_FLAG', 'PAY_FLAG', 'PAY_FLAGS', 'PHIT_BLK', 'SW_UPSCALED'],
			wellData.staleCurvesMeta,
			wellData.staleCurveNames
		);
		const backendEnv = wellData.getModuleProvenance('ressum');
		if (backendEnv) {
			return {
				...backendEnv,
				stale_upstream: staleUpstream,
				stale_downstream:
					backendEnv.stale_downstream && backendEnv.stale_downstream.length > 0
						? backendEnv.stale_downstream
						: staleDownstream
			};
		}
		const basis = normalizeSatBasis(projectData.poroSatBasis);
		const anchors = ['sw-step-6-ressum', 'method-ressum-cutoffs'];
		if (rp.includeUpscaling) anchors.push('method-log-blocking-upscaling');
		if (rp.includeUncertainty) anchors.push('method-volumetrics-and-lhs');
		return {
			module: 'ressum',
			method: 'prms_4level_cutoffs',
			basis,
			ssot_anchor: anchors[0],
			ssot_anchors: anchors,
			triggered_by: 'ui',
			saved: null,
			params_used: {
				vsh_cutoff: { value: rp.vshMax, origin: 'user' },
				phi_cutoff: { value: rp.phitMin, origin: 'user' },
				sw_cutoff: { value: rp.swtMax, origin: 'user' },
				...(rp.applyPermCutoff ? { perm_cutoff: { value: rp.permMin, origin: 'user' } } : {}),
				omega_averaging: { value: rp.omega, origin: 'user' },
				thickness_basis: {
					value: activeThicknessBasis ?? (wellData.curves['TVD'] ? 'TVT' : 'MD'),
					origin: wellData.curves['TVD'] ? 'calibrated' : 'default'
				},
				...(rp.includeUncertainty ? { lhs_samples: { value: rp.nSamples, origin: 'user' } } : {})
			},
			units: { vsh_cutoff: 'v/v', phi_cutoff: 'v/v', sw_cutoff: 'v/v', perm_cutoff: 'mD' },
			qc: computeClippingQc(payArr),
			datum: { tvd_source: activeThicknessBasis ?? (wellData.curves['TVD'] ? 'TVT' : 'MD') },
			stale_upstream: staleUpstream,
			stale_downstream: staleDownstream
		};
	});

	async function saveResSumFlags() {
		await wellData.saveModuleComputed('ressum', 'Pay Flags Saved ✓');
	}

	const BLOCKED_CURVES = ['PHIT_BLK', 'PHIE_BLK', 'VCLAY_BLK', 'PERM_BLK', 'SWT_BLK', 'SWE_BLK'];
	const UNC_CURVES = [
		'SW_P10',
		'SW_P50',
		'SW_P90',
		'SWE_P10',
		'SWE_P50',
		'SWE_P90',
		'PHIT_P10',
		'PHIT_P50',
		'PHIT_P90',
		'PHIE_P10',
		'PHIE_P50',
		'PHIE_P90',
		'VCLAY_P10',
		'VCLAY_P50',
		'VCLAY_P90',
		'BVHC_P10',
		'BVHC_P50',
		'BVHC_P90',
		'PAY_PROB'
	];
	let hasBlockedCurves = $derived(BLOCKED_CURVES.some((c) => Boolean(wellData.curves[c])));
	let hasUncCurves = $derived(UNC_CURVES.some((c) => Boolean(wellData.curves[c])));
	let hasPermTrans = $derived(Boolean(wellData.curves['PERM_TRANS']));

	async function clearBlockedCurves() {
		const present = BLOCKED_CURVES.filter((c) => Boolean(wellData.curves[c]));
		if (present.length > 0) {
			await wellData.clearCalculatedCurves({
				scope: 'full',
				curves: present,
				persist: true
			});
		}
		upscaledCellCount = null;
		blockedCells = [];
	}

	async function clearUncertaintyCurves() {
		const present = UNC_CURVES.filter((c) => Boolean(wellData.curves[c]));
		if (present.length > 0) {
			await wellData.clearCalculatedCurves({
				scope: 'full',
				curves: present,
				persist: false
			});
		}
		zoneUncertaintySummary = [];
		wellUncertaintyTotals = null;
		uncertaintySensitivity = [];
	}

	function exportSummaryCsv() {
		if (!wellData.zonalSummary.length) return;
		const headers = Object.keys(wellData.zonalSummary[0]);
		downloadCsv(
			`${workbench.wellId || 'well'}_reservoir_summary.csv`,
			headers,
			wellData.zonalSummary
		);
	}

	function exportBlockedCsv() {
		if (!blockedCells.length) return;
		const headers = Object.keys(blockedCells[0]);
		downloadCsv(
			`${workbench.wellId || 'well'}_upscaled_grid.csv`,
			headers,
			blockedCells
		);
	}

	function exportUncertaintyCsv() {
		if (!zoneUncertaintySummary.length && !wellUncertaintyTotals) return;
		const unit = depthDisplay.unit;
		const tBasis = wellUncertaintyTotals?.thickness_basis ?? activeThicknessBasis ?? 'MD';
		const rows: Record<string, any>[] = zoneUncertaintySummary.map((z) => ({
			Zone: z.zones ?? z.ZONE ?? 'ALL',
			Thickness_Basis: tBasis,
			Confidence_Tier: activeConfidenceLabel,
			[`HCPV_P90_${unit}`]: z.hcpv_p10 != null ? Number(depthFromMeters(Number(z.hcpv_p10), unit).toFixed(4)) : '',
			[`HCPV_P50_${unit}`]: z.hcpv_p50 != null ? Number(depthFromMeters(Number(z.hcpv_p50), unit).toFixed(4)) : '',
			[`HCPV_P10_${unit}`]: z.hcpv_p90 != null ? Number(depthFromMeters(Number(z.hcpv_p90), unit).toFixed(4)) : '',
			[`NetPay_P90_${unit}`]: z.net_p10 != null ? Number(depthFromMeters(Number(z.net_p10), unit).toFixed(3)) : '',
			[`NetPay_P50_${unit}`]: z.net_p50 != null ? Number(depthFromMeters(Number(z.net_p50), unit).toFixed(3)) : '',
			[`NetPay_P10_${unit}`]: z.net_p90 != null ? Number(depthFromMeters(Number(z.net_p90), unit).toFixed(3)) : '',
			NTG_P90: z.ntg_p10 ?? '',
			NTG_P50: z.ntg_p50 ?? '',
			NTG_P10: z.ntg_p90 ?? '',
			[`${satB.phi}_P90`]: z.av_phit_p10 ?? '',
			[`${satB.phi}_P50`]: z.av_phit_p50 ?? '',
			[`${satB.phi}_P10`]: z.av_phit_p90 ?? '',
			[`${satB.sw}_P90_LowHC`]: z.av_swt_p90 ?? '',
			[`${satB.sw}_P50`]: z.av_swt_p50 ?? '',
			[`${satB.sw}_P10_HighHC`]: z.av_swt_p10 ?? '',
			BVHC_P90: z.av_bvhc_p10 ?? '',
			BVHC_P50: z.av_bvhc_p50 ?? '',
			BVHC_P10: z.av_bvhc_p90 ?? ''
		}));
		if (wellUncertaintyTotals) {
			const wt = wellUncertaintyTotals;
			rows.push({
				Zone: 'ALL ZONES (PROBABILISTIC)',
				Thickness_Basis: tBasis,
				Confidence_Tier: activeConfidenceLabel,
				[`HCPV_P90_${unit}`]: Number(depthFromMeters(wt.hcpv_low, unit).toFixed(4)),
				[`HCPV_P50_${unit}`]: Number(depthFromMeters(wt.hcpv_p50, unit).toFixed(4)),
				[`HCPV_P10_${unit}`]: Number(depthFromMeters(wt.hcpv_high, unit).toFixed(4)),
				[`NetPay_P90_${unit}`]: Number(depthFromMeters(wt.net_low, unit).toFixed(3)),
				[`NetPay_P50_${unit}`]: Number(depthFromMeters(wt.net_p50, unit).toFixed(3)),
				[`NetPay_P10_${unit}`]: Number(depthFromMeters(wt.net_high, unit).toFixed(3)),
				NTG_P90: wt.ntg_low,
				NTG_P50: wt.ntg_p50,
				NTG_P10: wt.ntg_high,
				[`${satB.phi}_P90`]: wt.av_phit_low ?? '',
				[`${satB.phi}_P50`]: wt.av_phit_p50 ?? '',
				[`${satB.phi}_P10`]: wt.av_phit_high ?? '',
				[`${satB.sw}_P90_LowHC`]: wt.av_swt_low ?? '',
				[`${satB.sw}_P50`]: wt.av_swt_p50 ?? '',
				[`${satB.sw}_P10_HighHC`]: wt.av_swt_high ?? '',
				BVHC_P90: wt.av_bvhc_low ?? '',
				BVHC_P50: wt.av_bvhc_p50 ?? '',
				BVHC_P10: wt.av_bvhc_high ?? ''
			});
		}
		if (rows.length > 0) {
			downloadCsv(
				`${workbench.wellId || 'well'}_petrophysical_uncertainty.csv`,
				Object.keys(rows[0]),
				rows
			);
		}
	}

	// Well-total probabilistic footer values matching the active Zonal P90/P50/P10 dropdown metric
	let wellTotalRow = $derived.by(() => {
		if (!wellUncertaintyTotals) return null;
		const wt = wellUncertaintyTotals;
		const u = depthDisplay.unit;
		switch (activeUncMetric) {
			case 'hcpv':
				return {
					label: 'All Zones (Sum)',
					p90: depthFromMeters(wt.hcpv_low, u),
					p50: depthFromMeters(wt.hcpv_p50, u),
					p10: depthFromMeters(wt.hcpv_high, u),
					dec: 2
				};
			case 'net':
				return {
					label: 'All Zones (Sum)',
					p90: depthFromMeters(wt.net_low, u),
					p50: depthFromMeters(wt.net_p50, u),
					p10: depthFromMeters(wt.net_high, u),
					dec: 2
				};
			case 'ntg':
				return {
					label: 'All Zones (Gross-Wt)',
					p90: wt.ntg_low,
					p50: wt.ntg_p50,
					p10: wt.ntg_high,
					dec: 3
				};
			case 'phit':
				return {
					label: 'All Zones (Pay-Wt)',
					p90: wt.av_phit_low ?? null,
					p50: wt.av_phit_p50 ?? null,
					p10: wt.av_phit_high ?? null,
					dec: 3
				};
			case 'swt':
				return {
					label: 'All Zones (PV-Wt)',
					p90: wt.av_swt_low ?? null,
					p50: wt.av_swt_p50 ?? null,
					p10: wt.av_swt_high ?? null,
					dec: 3
				};
			case 'bvhc':
				return {
					label: 'All Zones (Pay-Wt)',
					p90: wt.av_bvhc_low ?? null,
					p50: wt.av_bvhc_p50 ?? null,
					p10: wt.av_bvhc_high ?? null,
					dec: 3
				};
		}
	});
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<div class="flex-1 overflow-y-auto">
		<SavedParamsIndicator modules={['ressum']} />
		<ParameterSection title="Net Rock & Net Pay Cutoffs" badge="Live Flag Strip">
			<div
				class="mb-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
			>
				<div class="mb-1 flex items-center justify-between text-[10px] font-semibold">
					<span class="text-[var(--text-primary)]">Basis Contract (SSOT)</span>
					<div class="flex items-center gap-1">
						{#if activeThicknessBasis}
							<span
								class="mono-num rounded-xs border px-1 py-0.5 text-[9px] font-semibold {activeThicknessBasis === 'TVT'
									? 'border-emerald-200 bg-emerald-50 text-emerald-800'
									: 'border-amber-300 bg-amber-100 text-amber-900'}"
								title={activeThicknessBasis === 'TVT'
									? 'True Vertical Thickness integrated from TVD/TVDSS'
									: 'No valid TVD/TVDSS curve found — using Measured Depth (MD) fallback; thickness may be overstated in deviated wells'}
							>
								{activeThicknessBasis === 'TVT' ? 'TVT' : 'MD ⚠'}
							</span>
						{/if}
						<span
							class="mono-num rounded-xs border border-[var(--accent-primary)]/30 bg-[var(--accent-primary)]/10 px-1.5 py-0.5 text-[9.5px] font-semibold text-[var(--accent-primary)]"
							title="Controlled globally from the Top Bar Basis Contract toggle"
						>
							{satB.basisLabel}
						</span>
					</div>
				</div>
				<div class="text-[9.5px] leading-snug text-[var(--text-muted)]">
					Cutoffs and averages strictly follow {activeVshCurve ?? 'VCLAY'} · {satB.phi} / {satB.sw}. Switch porosity/Sw basis in the Top Bar.
				</div>
			</div>
			<NumericScrubber
				label="Max Shale (Vsh,max)"
				bind:value={rp.vshMax}
				unit="v/v"
				min={0.05}
				max={1.0}
				step={0.02}
				onrun={() => executeResSum(false)}
			/>
			<NumericScrubber
				label="Min Porosity ({satB.phi},min)"
				bind:value={rp.phitMin}
				unit="v/v"
				min={0.0}
				max={0.35}
				step={0.005}
				onrun={() => executeResSum(false)}
			/>
			<NumericScrubber
				label="Max Water Sat ({satB.sw},max)"
				bind:value={rp.swtMax}
				unit="v/v"
				min={0.1}
				max={1.0}
				step={0.02}
				onrun={() => executeResSum(false)}
			/>
			<div class="mt-2 pt-2 border-t border-[var(--border-hairline)]">
				<label class="flex items-center justify-between text-xs cursor-pointer py-0.5">
					<span class="font-medium text-[var(--text-secondary)]">Apply Min Perm Cutoff</span>
					<input
						type="checkbox"
						bind:checked={rp.applyPermCutoff}
						onchange={() => executeResSum(false)}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
				</label>
				{#if rp.applyPermCutoff}
					<div class="mt-1">
						<NumericScrubber
							label="Min Perm (k,min)"
							bind:value={rp.permMin}
							unit="mD"
							min={0.01}
							max={500.0}
							step={0.1}
							onrun={() => executeResSum(false)}
						/>
					</div>
				{/if}
			</div>

			<!-- Cutoff Sensitivity & Empirical HCPV Target -->
			<div class="mt-3 border-t border-[var(--border-hairline)] pt-2.5">
				<div class="flex items-center justify-between">
					<div class="flex items-center gap-1.5">
						<span class="text-[11px] font-bold text-[var(--text-primary)]">Sensitivity Analysis</span>
						<span class="rounded-xs bg-blue-50 px-1 py-0.2 text-[9px] font-medium text-blue-700 border border-blue-200" title="Empirical screening heuristic — not prescribed by SPE-PRMS; calibrate cutoffs to core, flow, and test data">
							{sensitivityTargetPct}% HCPV Target
						</span>
					</div>
					<button
						type="button"
						onclick={runCutoffsSensitivity}
						disabled={isAnalyzingSensitivity}
						class="flex items-center gap-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[10px] font-medium text-[var(--text-primary)] hover:bg-slate-200 transition-colors disabled:opacity-50 cursor-pointer"
						title="Run empirical cutoff sensitivity analysis (Vsh, {satB.phi}, {satB.sw} sweeps vs HCPV)"
					>
						{#if isAnalyzingSensitivity}
							<span class="inline-block h-2.5 w-2.5 animate-spin rounded-full border border-current border-t-transparent"></span>
							<span>Analyzing...</span>
						{:else}
							<span>Calibrate</span>
						{/if}
					</button>
				</div>

				<!-- Target Percentile Selector Buttons -->
				<div class="mt-1.5 flex items-center justify-between text-[10px]">
					<span class="text-[var(--text-secondary)]">Recovery Target:</span>
					<div class="flex gap-1">
						{#each [90, 95, 98] as pct}
							<button
								type="button"
								onclick={() => {
									sensitivityTargetPct = pct;
									runCutoffsSensitivity();
								}}
								class="rounded-xs px-1.5 py-0.5 font-medium transition-colors cursor-pointer {sensitivityTargetPct === pct
									? 'bg-[var(--accent-primary)] text-white font-semibold'
									: 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
							>
								{pct}% {pct === 95 ? '(Default)' : ''}
							</button>
						{/each}
					</div>
				</div>

				{#if sensitivityError}
					<div class="mt-1.5 rounded-xs border border-rose-200 bg-rose-50 p-1.5 text-[10px] text-rose-700">
						{sensitivityError}
					</div>
				{/if}

				{#if cutoffsAppliedMessage}
					<div class="mt-1.5 rounded-xs border border-emerald-200 bg-emerald-50 p-1.5 text-[10px] font-semibold text-emerald-800">
						{cutoffsAppliedMessage}
					</div>
				{/if}

				{#if sensitivityData?.optimal_cutoffs}
					<!-- Recommended vs Current Comparison Card -->
					<div class="mt-2 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2 text-xs">
						<div class="flex items-center justify-between pb-1 mb-1 border-b border-[var(--border-hairline)]">
							<div class="flex flex-col">
								<span class="text-[10px] font-bold text-slate-700">Optimal Marginal Cut-offs:</span>
								<span class="mono-num text-[8.5px] text-[var(--text-muted)]">
									{sensitivityData.vsh_curve ?? activeVshCurve ?? 'VCLAY'} · {sensitivityData.porosity_curve ?? satB.phi} · {sensitivityData.saturation_curve ?? satB.sw}{#if sensitivityData.joint_hcpv_pct != null} · Joint {fmtNum(sensitivityData.joint_hcpv_pct, 1)}%{/if}
								</span>
							</div>
							<button
								type="button"
								onclick={applyOptimalCutoffs}
								class="rounded-xs bg-emerald-600 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-emerald-700 transition-colors shadow-2xs cursor-pointer"
							>
								Apply Recommended
							</button>
						</div>

						<div class="grid grid-cols-3 gap-1.5 text-center text-[10px]">
							<div class="rounded-xs bg-[var(--bg-surface)] p-1 border border-[var(--border-hairline)]">
								<div class="text-[9px] text-[var(--text-secondary)]">{sensitivityData.vsh_curve ?? 'VCLAY'},max</div>
								<div class="font-bold text-blue-800">{sensitivityData.optimal_cutoffs.vshale}</div>
								<div class="text-[8.5px] text-[var(--text-muted)]">Cur: {rp.vshMax}</div>
							</div>
							<div class="rounded-xs bg-[var(--bg-surface)] p-1 border border-[var(--border-hairline)]">
								<div class="text-[9px] text-[var(--text-secondary)]">{sensitivityData.porosity_curve ?? satB.phi},min</div>
								<div class="font-bold text-emerald-800">{sensitivityData.optimal_cutoffs.phit}</div>
								<div class="text-[8.5px] text-[var(--text-muted)]">Cur: {rp.phitMin}</div>
							</div>
							<div class="rounded-xs bg-[var(--bg-surface)] p-1 border border-[var(--border-hairline)]">
								<div class="text-[9px] text-[var(--text-secondary)]">{sensitivityData.saturation_curve ?? satB.sw},max</div>
								<div class="font-bold text-purple-800">{sensitivityData.optimal_cutoffs.swt}</div>
								<div class="text-[8.5px] text-[var(--text-muted)]">Cur: {rp.swtMax}</div>
							</div>
						</div>
					</div>

					<!-- Mini SVG Sensitivity Sparkline Curves -->
					<div class="mt-2 space-y-2">
						<!-- 1. Vshale Sparkline -->
						{#if sensitivityData.vsh_sensitivity?.length}
							<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1.5">
								<div class="flex items-center justify-between text-[10px]">
									<span class="font-semibold text-blue-900">{sensitivityData.vsh_curve ?? 'VCLAY'} vs Retained HCPV %</span>
									<span class="text-[9px] text-[var(--text-muted)]">
										Opt: <strong class="text-emerald-700">{sensitivityData.optimal_cutoffs.vshale}</strong> | Cur: {rp.vshMax}
									</span>
								</div>
								<div class="relative mt-1">
									<svg viewBox="0 0 240 55" class="h-14 w-full overflow-visible">
										<defs>
											<linearGradient id="vshGradResSum" x1="0" y1="0" x2="0" y2="1">
												<stop offset="0%" stop-color="#3b82f6" stop-opacity="0.25" />
												<stop offset="100%" stop-color="#3b82f6" stop-opacity="0.02" />
											</linearGradient>
										</defs>
										<!-- Target benchmark dashed line (e.g. 95%) -->
										<line
											x1="6"
											y1={getPctY(sensitivityTargetPct, 55, 6)}
											x2="234"
											y2={getPctY(sensitivityTargetPct, 55, 6)}
											stroke="#94a3b8"
											stroke-dasharray="2,2"
											stroke-width="1"
										/>
										<!-- Area fill -->
										<path
											d={getSparklineArea(sensitivityData.vsh_sensitivity, 240, 55, 6)}
											fill="url(#vshGradResSum)"
										/>
										<!-- Sparkline stroke -->
										<polyline
											fill="none"
											stroke="#2563eb"
											stroke-width="1.8"
											points={getSparklinePoints(sensitivityData.vsh_sensitivity, 240, 55, 6)}
										/>
										<!-- Optimal cutoff vertical line -->
										<line
											x1={getCutoffX(sensitivityData.optimal_cutoffs.vshale, sensitivityData.vsh_sensitivity, 240, 6)}
											y1="4"
											x2={getCutoffX(sensitivityData.optimal_cutoffs.vshale, sensitivityData.vsh_sensitivity, 240, 6)}
											y2="49"
											stroke="#16a34a"
											stroke-width="1.5"
										/>
										<!-- Current cutoff vertical line -->
										<line
											x1={getCutoffX(rp.vshMax, sensitivityData.vsh_sensitivity, 240, 6)}
											y1="4"
											x2={getCutoffX(rp.vshMax, sensitivityData.vsh_sensitivity, 240, 6)}
											y2="49"
											stroke="#f59e0b"
											stroke-dasharray="2,2"
											stroke-width="1.5"
										/>
									</svg>
									<div class="flex items-center justify-between text-[8px] text-[var(--text-muted)]">
										<span>0.05 (Clean)</span>
										<span class="text-emerald-700 font-semibold">{sensitivityTargetPct}% Threshold</span>
										<span>0.95 (Shaly)</span>
									</div>
								</div>
							</div>
						{/if}

						<!-- 2. Porosity Sparkline -->
						{#if sensitivityData.phi_sensitivity?.length}
							<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1.5">
								<div class="flex items-center justify-between text-[10px]">
									<span class="font-semibold text-emerald-900">Porosity vs Retained HCPV %</span>
									<span class="text-[9px] text-[var(--text-muted)]">
										Opt: <strong class="text-emerald-700">{sensitivityData.optimal_cutoffs.phit}</strong> | Cur: {rp.phitMin}
									</span>
								</div>
								<div class="relative mt-1">
									<svg viewBox="0 0 240 55" class="h-14 w-full overflow-visible">
										<defs>
											<linearGradient id="phiGradResSum" x1="0" y1="0" x2="0" y2="1">
												<stop offset="0%" stop-color="#10b981" stop-opacity="0.25" />
												<stop offset="100%" stop-color="#10b981" stop-opacity="0.02" />
											</linearGradient>
										</defs>
										<!-- Target benchmark dashed line -->
										<line
											x1="6"
											y1={getPctY(sensitivityTargetPct, 55, 6)}
											x2="234"
											y2={getPctY(sensitivityTargetPct, 55, 6)}
											stroke="#94a3b8"
											stroke-dasharray="2,2"
											stroke-width="1"
										/>
										<!-- Area fill -->
										<path
											d={getSparklineArea(sensitivityData.phi_sensitivity, 240, 55, 6)}
											fill="url(#phiGradResSum)"
										/>
										<!-- Sparkline stroke -->
										<polyline
											fill="none"
											stroke="#059669"
											stroke-width="1.8"
											points={getSparklinePoints(sensitivityData.phi_sensitivity, 240, 55, 6)}
										/>
										<!-- Optimal cutoff vertical line -->
										<line
											x1={getCutoffX(sensitivityData.optimal_cutoffs.phit, sensitivityData.phi_sensitivity, 240, 6)}
											y1="4"
											x2={getCutoffX(sensitivityData.optimal_cutoffs.phit, sensitivityData.phi_sensitivity, 240, 6)}
											y2="49"
											stroke="#16a34a"
											stroke-width="1.5"
										/>
										<!-- Current cutoff vertical line -->
										<line
											x1={getCutoffX(rp.phitMin, sensitivityData.phi_sensitivity, 240, 6)}
											y1="4"
											x2={getCutoffX(rp.phitMin, sensitivityData.phi_sensitivity, 240, 6)}
											y2="49"
											stroke="#f59e0b"
											stroke-dasharray="2,2"
											stroke-width="1.5"
										/>
									</svg>
									<div class="flex items-center justify-between text-[8px] text-[var(--text-muted)]">
										<span>0.01 (Tight)</span>
										<span class="text-emerald-700 font-semibold">{sensitivityTargetPct}% Threshold</span>
										<span>0.35 (Porous)</span>
									</div>
								</div>
							</div>
						{/if}

						<!-- 3. Water Saturation Sparkline -->
						{#if sensitivityData.sw_sensitivity?.length}
							<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1.5">
								<div class="flex items-center justify-between text-[10px]">
									<span class="font-semibold text-purple-900">Saturation vs Retained HCPV %</span>
									<span class="text-[9px] text-[var(--text-muted)]">
										Opt: <strong class="text-emerald-700">{sensitivityData.optimal_cutoffs.swt}</strong> | Cur: {rp.swtMax}
									</span>
								</div>
								<div class="relative mt-1">
									<svg viewBox="0 0 240 55" class="h-14 w-full overflow-visible">
										<defs>
											<linearGradient id="swGradResSum" x1="0" y1="0" x2="0" y2="1">
												<stop offset="0%" stop-color="#a855f7" stop-opacity="0.25" />
												<stop offset="100%" stop-color="#a855f7" stop-opacity="0.02" />
											</linearGradient>
										</defs>
										<!-- Target benchmark dashed line -->
										<line
											x1="6"
											y1={getPctY(sensitivityTargetPct, 55, 6)}
											x2="234"
											y2={getPctY(sensitivityTargetPct, 55, 6)}
											stroke="#94a3b8"
											stroke-dasharray="2,2"
											stroke-width="1"
										/>
										<!-- Area fill -->
										<path
											d={getSparklineArea(sensitivityData.sw_sensitivity, 240, 55, 6)}
											fill="url(#swGradResSum)"
										/>
										<!-- Sparkline stroke -->
										<polyline
											fill="none"
											stroke="#7e22ce"
											stroke-width="1.8"
											points={getSparklinePoints(sensitivityData.sw_sensitivity, 240, 55, 6)}
										/>
										<!-- Optimal cutoff vertical line -->
										<line
											x1={getCutoffX(sensitivityData.optimal_cutoffs.swt, sensitivityData.sw_sensitivity, 240, 6)}
											y1="4"
											x2={getCutoffX(sensitivityData.optimal_cutoffs.swt, sensitivityData.sw_sensitivity, 240, 6)}
											y2="49"
											stroke="#16a34a"
											stroke-width="1.5"
										/>
										<!-- Current cutoff vertical line -->
										<line
											x1={getCutoffX(rp.swtMax, sensitivityData.sw_sensitivity, 240, 6)}
											y1="4"
											x2={getCutoffX(rp.swtMax, sensitivityData.sw_sensitivity, 240, 6)}
											y2="49"
											stroke="#f59e0b"
											stroke-dasharray="2,2"
											stroke-width="1.5"
										/>
									</svg>
									<div class="flex items-center justify-between text-[8px] text-[var(--text-muted)]">
										<span>0.20 (Hydrocarbon)</span>
										<span class="text-emerald-700 font-semibold">{sensitivityTargetPct}% Threshold</span>
										<span>0.95 (Wet)</span>
									</div>
								</div>
							</div>
						{/if}

						<!-- Legend -->
						<div class="flex items-center justify-center gap-3 pt-1 text-[8.5px] text-[var(--text-secondary)]">
							<span class="flex items-center gap-1">
								<span class="inline-block h-2 w-2 rounded-full bg-emerald-600"></span>
								<span>Recommended ({sensitivityTargetPct}%)</span>
							</span>
							<span class="flex items-center gap-1">
								<span class="inline-block h-2 w-2 rounded-full bg-amber-500"></span>
								<span>Current Cutoff</span>
							</span>
							<span class="flex items-center gap-1">
								<span class="inline-block h-0.5 w-3 border-b border-dashed border-slate-400"></span>
								<span>Target ({sensitivityTargetPct}%)</span>
							</span>
						</div>
					</div>
				{/if}
			</div>
		</ParameterSection>

		<ParameterSection
			title="Log Blocking & Geomodeling Upscaling"
			badge={upscaledCellCount ? `${upscaledCellCount} cells` : undefined}
		>
			<div class="flex items-center justify-between py-0.5 text-xs">
				<label class="flex items-center gap-1.5 font-medium cursor-pointer">
					<input
						type="checkbox"
						bind:checked={rp.includeUpscaling}
						onchange={() => executeResSum(false)}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Block Logs to Grid</span>
				</label>

				{#if rp.includeUpscaling}
					<label class="flex items-center gap-1.5 text-[11px] text-[var(--text-secondary)] cursor-pointer">
						<input
							type="checkbox"
							bind:checked={rp.byZone}
							onchange={() => executeResSum(false)}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>By Zone</span>
					</label>
				{/if}
				{#if hasBlockedCurves}
					<button
						type="button"
						disabled={wellData.isCalculating}
						onclick={clearBlockedCurves}
						title="Clear saved blocked curves (*_BLK) from this well"
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
					>
						↺ Reset *_BLK
					</button>
				{/if}
			</div>

			{#if hasPermTrans}
				<div class="mt-1 flex items-center justify-between text-[11px]">
					<span class="text-[var(--text-secondary)]">Perm Curve Source:</span>
					<div class="flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5 text-[10px]">
						<button
							type="button"
							onclick={() => {
								rp.permSource = 'auto';
								executeResSum(false);
							}}
							class="rounded-xs px-1.5 py-0.5 font-medium {rp.permSource !== 'perm'
								? 'bg-[var(--bg-surface)] font-semibold text-[var(--accent-primary)] shadow-2xs'
								: 'text-[var(--text-secondary)]'}"
						>
							PERM_TRANS (Core)
						</button>
						<button
							type="button"
							onclick={() => {
								rp.permSource = 'perm';
								executeResSum(false);
							}}
							title="Bypass PERM_TRANS and use log-evaluated PERM"
							class="rounded-xs px-1.5 py-0.5 font-medium {rp.permSource === 'perm'
								? 'bg-[var(--bg-surface)] font-semibold text-[var(--accent-primary)] shadow-2xs'
								: 'text-[var(--text-secondary)]'}"
						>
							Log PERM
						</button>
					</div>
				</div>
			{/if}

			{#if rp.includeUpscaling}
				{#if !rp.byZone}
					<NumericScrubber
						label="Grid Cell Thickness"
						value={Number(depthFromMeters(rp.cellSize, depthDisplay.unit).toFixed(2))}
						unit={depthDisplay.unit}
						min={Number(depthFromMeters(0.25, depthDisplay.unit).toFixed(2))}
						max={Number(depthFromMeters(50.0, depthDisplay.unit).toFixed(1))}
						step={depthDisplay.unit === 'ft' ? 1.0 : 0.5}
						onchange={(v) => {
							rp.cellSize = depthToMeters(v, depthDisplay.unit);
						}}
						onrun={() => executeResSum(false)}
					/>
				{/if}

				<div class="mt-1 flex items-center justify-between text-[11px]">
					<span class="text-[var(--text-secondary)]">Perm Averaging:</span>
					<select
						bind:value={rp.permMethod}
						onchange={() => executeResSum(false)}
						class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0 pr-6 pl-1.5 text-[11px] font-medium"
					>
						<option value="geometric">Geometric (2D Iso)</option>
						<option value="arithmetic">Arithmetic (kH Max)</option>
						<option value="harmonic">Harmonic (kV Min)</option>
						<option value="power_law">Cardwell-Parsons (ω)</option>
					</select>
				</div>

				{#if rp.permMethod === 'power_law'}
					<NumericScrubber
						label="Power-Law Exponent (ω)"
						bind:value={rp.omega}
						min={-1.0}
						max={1.0}
						step={0.05}
						onrun={() => executeResSum(false)}
					/>
				{/if}

				{#if permBounds}
					<div class="mt-1.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px]">
						{#if permBounds.perm_curve || permBounds.scope}
							<div class="mb-1 flex items-center justify-between text-[9px] text-[var(--text-muted)]">
								<span class="font-semibold uppercase tracking-wide">Cardwell-Parsons Bounds</span>
								<span class="mono-num">
									{permBounds.perm_curve ?? 'PERM'}{#if permBounds.scope} · {permBounds.scope}{/if}
								</span>
							</div>
						{/if}
						<div class="grid grid-cols-3 gap-1">
							<div>
								<span class="text-[var(--text-muted)]">kH / kV (mD)</span>
								<div class="mono-num font-semibold">
									{fmtNum(permBounds.k_arith, 1)} / {fmtNum(permBounds.k_harm, 1)}
								</div>
							</div>
							<div>
								<span class="text-[var(--text-muted)]">kGeom (mD)</span>
								<div class="mono-num font-semibold">{fmtNum(permBounds.k_geom, 1)}</div>
							</div>
							<div>
								<span class="text-[var(--text-muted)]">kV/kH Ratio</span>
								<div class="mono-num font-semibold">{fmtNum(permBounds.kv_kh_ratio, 3)}</div>
							</div>
						</div>
					</div>
				{/if}

				{#if blockedCells.length > 0}
					<button
						type="button"
						onclick={exportBlockedCsv}
						class="mt-1.5 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[11px] font-semibold text-[var(--text-primary)] hover:bg-slate-200"
					>
						Export Blocked Grid ({blockedCells.length} cells .csv)
					</button>
				{/if}
			{/if}
		</ParameterSection>

		<ParameterSection
			title="Wellbore Uncertainty (LHS)"
			badge={rp.includeUncertainty ? `N=${rp.nSamples}` : '1D HCPV'}
		>
			<div class="flex items-center justify-between gap-1.5 py-0.5">
				<label class="flex items-center gap-1.5 text-xs font-medium cursor-pointer">
					<input
						type="checkbox"
						bind:checked={rp.includeUncertainty}
						onchange={() => {
							if (rp.includeUncertainty) {
								executeResSum(false);
							} else {
								zoneUncertaintySummary = [];
								wellUncertaintyTotals = null;
								uncertaintySensitivity = [];
							}
						}}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Propagate CPI Uncertainty</span>
				</label>
				{#if hasUncCurves}
					<div class="flex items-center gap-1">
						<button
							type="button"
							onclick={() => {
								workbench.logShowUncertainty = !workbench.logShowUncertainty;
							}}
							class="rounded-xs border px-1.5 py-0.5 text-[9.5px] font-medium transition-colors cursor-pointer {workbench.logShowUncertainty
								? 'border-indigo-300 bg-indigo-50 text-indigo-700 hover:bg-indigo-100'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-muted)] hover:bg-slate-100'}"
							title={workbench.logShowUncertainty
								? 'Hide P90–P10 uncertainty bands on the log plot (keeps results)'
								: 'Show P90–P10 uncertainty bands on the log plot'}
						>
							{workbench.logShowUncertainty ? 'Hide Log' : 'Show Log'}
						</button>
						<button
							type="button"
							onclick={clearUncertaintyCurves}
							class="rounded-xs border border-[var(--border-hairline)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-muted)] hover:bg-slate-100 hover:text-[var(--text-primary)] cursor-pointer"
							title="Remove *_P10 / *_P50 / *_P90 curves from log track"
						>
							Clear
						</button>
					</div>
				{/if}
			</div>

			{#if !rp.includeUncertainty}
				<p class="mt-1 text-[10px] leading-snug text-[var(--text-muted)]">
					Propagates Step 3 &amp; Step 4 parameter uncertainty (Rw, m, n, ρma, ρsh) through this
					well's logs &amp; cutoffs to estimate P90/P50/P10 <strong>HCPV thickness</strong>,
					Net Pay, and NTG. For Area/GRV-based STOIIP, use <strong>Multi-Well Field → Volumetrics</strong>.
				</p>
			{:else}
				<!-- Active Well Seeded Centers -->
				<div
					class="mt-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[9.5px] text-[var(--text-secondary)]"
				>
					<div class="flex items-center justify-between font-semibold text-[var(--text-primary)]">
						<span>Seeded from Well Interpretation</span>
						<span class="mono-num text-[var(--text-muted)]">
							{uncSeedSummary.modelLabel} · {uncSeedSummary.satLabel} · {satB.phi}/{satB.sw}
						</span>
					</div>
					<div class="mono-num mt-0.5 flex flex-wrap gap-x-2 gap-y-0.5 text-[9.5px] text-[var(--text-muted)]">
						<span>a={fmtNum(uncSeedSummary.a, 2)}</span>
						<span>m={fmtNum(uncSeedSummary.m, 2)}</span>
						<span>n={fmtNum(uncSeedSummary.n, 2)}</span>
						<span>Rw={uncSeedSummary.rwLabel}</span>
						<span>ρma={fmtNum(uncSeedSummary.rhoMa, 2)}</span>
						<span>ρsh={fmtNum(uncSeedSummary.rhoSh, 2)}</span>
					</div>
				</div>

				<div class="mt-1">
					<NumericScrubber
						label="LHS Realizations"
						bind:value={rp.nSamples}
						min={50}
						max={1000}
						step={50}
						onrun={() => executeResSum(false)}
					/>
				</div>

				<!-- Parameter ± Uncertainty Tolerances & Data-Confidence Presets -->
				<div class="mt-1.5 border-t border-[var(--border-hairline)] pt-1.5">
					<div class="mb-1 flex items-center justify-between">
						<span
							class="text-[9.5px] font-semibold uppercase tracking-wide text-[var(--text-muted)]"
							title="Truncated normal ±2σ half-range (~95% confidence bounds, σ = half-range / 2)"
						>
							Parameter Uncertainty (±2σ Range)
						</span>
						<span
							class="rounded-xs border px-1 py-0.2 text-[8.5px] font-semibold {activeConfidenceTier === 'custom'
								? 'border-amber-200 bg-amber-50 text-amber-700'
								: 'border-indigo-200 bg-indigo-50 text-indigo-700'}"
						>
							{activeConfidenceTier === 'custom' ? 'Custom' : activeConfidenceLabel}
						</span>
					</div>
					<div class="mb-1.5 grid grid-cols-3 gap-1">
						{#each CONFIDENCE_PRESETS as preset}
							<button
								type="button"
								onclick={() => applyConfidencePreset(preset)}
								title={preset.tooltip}
								class="flex flex-col items-center rounded-xs border px-1 py-0.5 text-center transition-colors cursor-pointer {activeConfidenceTier === preset.id
									? 'border-[var(--accent-primary)] bg-[var(--accent-primary)]/10 text-[var(--accent-primary)] shadow-2xs'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
							>
								<span class="text-[9.5px] font-semibold leading-tight">{preset.label}</span>
								<span class="text-[8px] leading-tight opacity-80">{preset.sublabel}</span>
							</button>
						{/each}
					</div>
					<div class="grid grid-cols-2 gap-x-2">
						<NumericScrubber
							label="Rw (±)"
							bind:value={rp.uncRwRelPct}
							unit="%"
							min={0}
							max={50}
							step={5}
							onrun={() => executeResSum(false)}
						/>
						<NumericScrubber
							label="Cementation m (±)"
							bind:value={rp.uncMHalf}
							min={0}
							max={0.4}
							step={0.05}
							onrun={() => executeResSum(false)}
						/>
						<NumericScrubber
							label="Saturation n (±)"
							bind:value={rp.uncNHalf}
							min={0}
							max={0.4}
							step={0.05}
							onrun={() => executeResSum(false)}
						/>
						<NumericScrubber
							label="Matrix ρma (±)"
							bind:value={rp.uncRhoMaHalf}
							unit="g/cc"
							min={0}
							max={0.1}
							step={0.01}
							onrun={() => executeResSum(false)}
						/>
						<NumericScrubber
							label="Shale ρsh (±)"
							bind:value={rp.uncRhoShHalf}
							unit="g/cc"
							min={0}
							max={0.15}
							step={0.01}
							onrun={() => executeResSum(false)}
						/>
					</div>
					<button
						type="button"
						onclick={() => executeResSum(false)}
						disabled={wellData.isCalculating}
						class="mt-1 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[11px] font-semibold text-[var(--text-primary)] hover:bg-slate-200 disabled:opacity-50 cursor-pointer"
					>
						Run CPI Uncertainty ({rp.nSamples} LHS)
					</button>
				</div>

				<!-- Well-Total 1D HCPV Thickness & Net Pay Card -->
				{#if wellUncertaintyTotals}
					<div class="mt-2 rounded-sm border border-blue-200 bg-blue-50/70 p-1.5 text-[10px]">
						<div class="flex items-center justify-between text-[9.5px] font-semibold text-blue-900">
							<span>Well HCPV ({depthDisplay.unit} {wellUncertaintyTotals.thickness_basis ?? activeThicknessBasis ?? 'MD'})</span>
							<span class="mono-num font-normal text-blue-700">
								Mean {fmtNum(depthFromMeters(wellUncertaintyTotals.hcpv_mean, depthDisplay.unit), 2)} ± {fmtNum(depthFromMeters(wellUncertaintyTotals.hcpv_std, depthDisplay.unit), 2)}
							</span>
						</div>
						<div class="mt-1 grid grid-cols-3 gap-1 text-center">
							<div>
								<div class="text-[9px] text-[var(--text-muted)]">P90 (Low)</div>
								<div class="mono-num font-bold text-slate-800">
									{fmtNum(depthFromMeters(wellUncertaintyTotals.hcpv_low, depthDisplay.unit), 2)} {depthDisplay.unit}
								</div>
							</div>
							<div>
								<div class="text-[9px] text-[var(--text-muted)]">P50 (Base)</div>
								<div class="mono-num font-bold text-blue-800">
									{fmtNum(depthFromMeters(wellUncertaintyTotals.hcpv_p50, depthDisplay.unit), 2)} {depthDisplay.unit}
								</div>
							</div>
							<div>
								<div class="text-[9px] text-[var(--text-muted)]">P10 (High)</div>
								<div class="mono-num font-bold text-emerald-800">
									{fmtNum(depthFromMeters(wellUncertaintyTotals.hcpv_high, depthDisplay.unit), 2)} {depthDisplay.unit}
								</div>
							</div>
						</div>
						<div class="mt-1 flex items-center justify-between border-t border-blue-200/70 pt-1 text-[9.5px] text-slate-700">
							<span>
								Net Pay:
								<strong class="mono-num">
									{fmtNum(depthFromMeters(wellUncertaintyTotals.net_low, depthDisplay.unit), 1)} /
									{fmtNum(depthFromMeters(wellUncertaintyTotals.net_p50, depthDisplay.unit), 1)} /
									{fmtNum(depthFromMeters(wellUncertaintyTotals.net_high, depthDisplay.unit), 1)} {depthDisplay.unit}
								</strong>
							</span>
							<span class="mono-num">
								NTG P50: <strong>{fmtNum(wellUncertaintyTotals.ntg_p50, 2)}</strong>
							</span>
						</div>
					</div>
				{/if}

				<!-- Zonal P90/P50/P10 Table -->
				{#if zoneUncertaintySummary.length > 0}
					<div class="mt-2 flex items-center justify-between text-[10px]">
						<span class="font-medium text-[var(--text-secondary)]">Zonal P90/P50/P10:</span>
						<select
							value={activeUncMetric}
							onchange={(e) => {
								rp.uncMetric = (e.currentTarget as HTMLSelectElement).value as ResSumUncMetric;
							}}
							class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0 pr-5 pl-1 text-[10px] font-medium"
						>
							<option value="hcpv">HCPV Thickness ({depthDisplay.unit})</option>
							<option value="net">Net Pay ({depthDisplay.unit})</option>
							<option value="ntg">Net-to-Gross (v/v)</option>
							<option value="phit">Porosity {satB.phi} (v/v)</option>
							<option value="swt">Water Sat {satB.sw} (v/v)</option>
							<option value="bvhc">BVHC (v/v)</option>
						</select>
					</div>
					<div class="mt-1 overflow-x-auto border border-[var(--border-hairline)]">
						<table class="w-full border-collapse text-left text-[10px]">
							<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
								<tr class="h-5 border-b border-[var(--border-hairline)]">
									<th class="px-1 font-semibold">Zone</th>
									<th class="px-1 text-right font-semibold">P90 (Low)</th>
									<th class="px-1 text-right font-semibold">P50 (Base)</th>
									<th class="px-1 text-right font-semibold">P10 (High)</th>
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each zoneUncertaintySummary as z}
									{@const zoneName = z.zones ?? z.ZONE ?? 'ALL'}
									{@const p90Val =
										activeUncMetric === 'hcpv'
											? z.hcpv_p10 != null
												? depthFromMeters(Number(z.hcpv_p10), depthDisplay.unit)
												: null
											: activeUncMetric === 'net'
												? z.net_p10 != null
													? depthFromMeters(Number(z.net_p10), depthDisplay.unit)
													: null
												: activeUncMetric === 'ntg'
													? z.ntg_p10
													: activeUncMetric === 'phit'
														? z.av_phit_p10
														: activeUncMetric === 'swt'
															? z.av_swt_p90
															: z.av_bvhc_p10}
									{@const p50Val =
										activeUncMetric === 'hcpv'
											? z.hcpv_p50 != null
												? depthFromMeters(Number(z.hcpv_p50), depthDisplay.unit)
												: null
											: activeUncMetric === 'net'
												? (z.net_p50 ?? z.net) != null
													? depthFromMeters(Number(z.net_p50 ?? z.net), depthDisplay.unit)
													: null
												: activeUncMetric === 'ntg'
													? (z.ntg_p50 ?? z.ntg)
													: activeUncMetric === 'phit'
														? (z.av_phit_p50 ?? z.av_phit)
														: activeUncMetric === 'swt'
															? (z.av_swt_p50 ?? z.av_swt)
															: (z.av_bvhc_p50 ?? z.av_bvhc)}
									{@const p10Val =
										activeUncMetric === 'hcpv'
											? z.hcpv_p90 != null
												? depthFromMeters(Number(z.hcpv_p90), depthDisplay.unit)
												: null
											: activeUncMetric === 'net'
												? z.net_p90 != null
													? depthFromMeters(Number(z.net_p90), depthDisplay.unit)
													: null
												: activeUncMetric === 'ntg'
													? z.ntg_p90
													: activeUncMetric === 'phit'
														? z.av_phit_p90
														: activeUncMetric === 'swt'
															? z.av_swt_p10
															: z.av_bvhc_p90}
									{@const dec = activeUncMetric === 'hcpv' || activeUncMetric === 'net' ? 2 : 3}
									<tr class="h-5">
										<td class="px-1 font-medium">{zoneName}</td>
										<td class="mono-num px-1 text-right">{fmtNum(p90Val, dec)}</td>
										<td class="mono-num px-1 text-right font-semibold text-blue-700">
											{fmtNum(p50Val, dec)}
										</td>
										<td class="mono-num px-1 text-right">{fmtNum(p10Val, dec)}</td>
									</tr>
								{/each}
							</tbody>
							{#if wellTotalRow && zoneUncertaintySummary.length > 1}
								<tfoot class="border-t-2 border-[var(--border-hairline)] bg-[var(--bg-subtle)] font-semibold text-[var(--text-primary)]">
									<tr class="h-5.5" title="Computed probabilistically per LHS realization across all filtered zones (never by summing zonal P90/P10s)">
										<td class="px-1">{wellTotalRow.label}</td>
										<td class="mono-num px-1 text-right">{fmtNum(wellTotalRow.p90, wellTotalRow.dec)}</td>
										<td class="mono-num px-1 text-right text-blue-800">{fmtNum(wellTotalRow.p50, wellTotalRow.dec)}</td>
										<td class="mono-num px-1 text-right text-emerald-800">{fmtNum(wellTotalRow.p10, wellTotalRow.dec)}</td>
									</tr>
								</tfoot>
							{/if}
						</table>
					</div>
					{#if wellTotalRow && zoneUncertaintySummary.length > 1}
						<div class="mt-0.5 text-[8.5px] leading-tight text-[var(--text-muted)]">
							Overall row aggregated probabilistically per realization (correlated well-scale parameters).
						</div>
					{/if}
				{/if}

				<!-- Parameter Sensitivity Drivers on Well HCPV Thickness -->
				{#if uncertaintySensitivity.length > 0}
					<div class="mt-2 border-t border-[var(--border-hairline)] pt-1.5">
						<div class="mb-1 flex items-center justify-between text-[9.5px]">
							<span class="font-semibold uppercase tracking-wide text-[var(--text-muted)]">
								HCPV Uncertainty Drivers
							</span>
							<span class="text-[9px] text-[var(--text-muted)]">Rank R² share</span>
						</div>
						<div class="space-y-1">
							{#each uncertaintySensitivity as item}
								<div class="text-[9.5px]">
									<div class="flex items-center justify-between">
										<span class="text-[var(--text-secondary)]">{item.label}</span>
										<span class="mono-num font-semibold {item.spearman_r >= 0 ? 'text-emerald-700' : 'text-rose-700'}">
											{item.spearman_r >= 0 ? '+' : '−'} {fmtNum(item.variance_pct, 1)}%
										</span>
									</div>
									<div class="mt-0.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
										<div
											class="h-full rounded-full {item.spearman_r >= 0 ? 'bg-emerald-500' : 'bg-rose-400'}"
											style="width: {Math.min(100, Math.max(2, item.variance_pct))}%"
										></div>
									</div>
								</div>
							{/each}
						</div>
					</div>
				{/if}

				{#if zoneUncertaintySummary.length > 0 || wellUncertaintyTotals}
					<button
						type="button"
						onclick={exportUncertaintyCsv}
						class="mt-2 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[10.5px] font-semibold text-[var(--text-primary)] hover:bg-slate-200 cursor-pointer"
					>
						Export Uncertainty Summary (.csv)
					</button>
				{/if}

				<p class="mt-2 text-[9.5px] leading-snug text-[var(--text-muted)]">
					1D wellbore uncertainty only (no closure area). For prospect/field STOIIP &amp; GIIP with
					Area/GRV &amp; contacts, use <strong>Multi-Well Field → Volumetrics</strong>.
				</p>
			{/if}
		</ParameterSection>

		{#if thinBedSummary?.available}
			<ParameterSection
				title="Thin-Bed Laminated vs. Bulk (TS)"
				badge={thinBedSummary.totals.hcpv_uplift_pct >= 0
					? `+${fmtNum(thinBedSummary.totals.hcpv_uplift_pct, 1)}% HCPV`
					: `${fmtNum(thinBedSummary.totals.hcpv_uplift_pct, 1)}% HCPV`}
			>
				<p class="mb-1.5 text-[10px] text-[var(--text-secondary)]">
					Sand-lamina net thickness (<span class="mono-num font-semibold">∫(1−VSH_LAM)·d{thinBedSummary.thickness_basis === 'TVT' ? 'TVT' : 'MD'}</span>) &amp; HCPV ({depthDisplay.unit}) vs. conventional bulk cutoffs:
				</p>
				<div class="overflow-hidden rounded-xs border border-teal-200 bg-white">
					<table class="w-full table-fixed border-collapse text-[9.5px]">
						<thead>
							<tr class="border-b border-teal-200 bg-teal-50/70 text-[8.5px] font-semibold text-teal-950 uppercase">
								<th class="py-1 pl-1 text-left">Zone</th>
								<th class="w-[50px] py-1 text-right">Bulk Pay</th>
								<th class="w-[50px] py-1 text-right">TS Pay</th>
								<th class="w-[46px] py-1 text-right">Bulk HC</th>
								<th class="w-[48px] py-1 pr-1 text-right">TS HC</th>
							</tr>
						</thead>
						<tbody class="divide-y divide-slate-100">
							{#each thinBedSummary.zones as zRow (zRow.zone)}
								<tr class="hover:bg-teal-50/40">
									<td class="truncate py-0.5 pl-1 font-medium text-slate-800">{zRow.zone}</td>
									<td class="mono-num py-0.5 text-right text-slate-600">
										{fmtNum(depthFromMeters(zRow.bulk_net_pay, depthDisplay.unit), 1)}
									</td>
									<td class="mono-num py-0.5 text-right font-semibold text-teal-800">
										{fmtNum(depthFromMeters(zRow.ts_net_pay, depthDisplay.unit), 1)}
									</td>
									<td class="mono-num py-0.5 text-right text-slate-600">
										{fmtNum(depthFromMeters(zRow.bulk_hcpv, depthDisplay.unit), 2)}
									</td>
									<td class="mono-num py-0.5 pr-1 text-right font-semibold text-teal-900">
										{fmtNum(depthFromMeters(zRow.ts_hcpv, depthDisplay.unit), 2)}
									</td>
								</tr>
							{/each}
							<tr class="border-t border-teal-300 bg-teal-50/60 font-bold">
								<td class="py-1 pl-1 text-teal-950">Total ({depthDisplay.unit})</td>
								<td class="mono-num py-1 text-right text-slate-700">
									{fmtNum(depthFromMeters(thinBedSummary.totals.bulk_net_pay, depthDisplay.unit), 1)}
								</td>
								<td class="mono-num py-1 text-right text-teal-900">
									{fmtNum(depthFromMeters(thinBedSummary.totals.ts_net_pay, depthDisplay.unit), 1)}
								</td>
								<td class="mono-num py-1 text-right text-slate-700">
									{fmtNum(depthFromMeters(thinBedSummary.totals.bulk_hcpv, depthDisplay.unit), 2)}
								</td>
								<td class="mono-num py-1 pr-1 text-right text-teal-950">
									{fmtNum(depthFromMeters(thinBedSummary.totals.ts_hcpv, depthDisplay.unit), 2)}
								</td>
							</tr>
						</tbody>
					</table>
				</div>
				<div class="mt-1 flex items-center justify-between text-[9.5px] text-slate-600">
					<span>TS Laminated Net Sand: <strong class="mono-num text-teal-900">{fmtNum(depthFromMeters(thinBedSummary.totals.ts_net_sand, depthDisplay.unit), 1)} {depthDisplay.unit}</strong></span>
					<span>NTG_TS: <strong class="mono-num text-teal-900">{fmtNum(thinBedSummary.totals.ts_ntg, 3)}</strong></span>
				</div>
			</ParameterSection>
		{/if}

		<ParameterSection
			title="Zonal Summary Export"
			badge={`${uniqueZoneCount} zones (${wellData.zonalSummary.length} rows)`}
		>
			<p class="text-[11px] text-[var(--text-secondary)]">
				Zonal Net-to-Gross, {satB.phi}, {satB.sw}, PERM, and Hydrocarbon Pore Volume (HCPV) are displayed in the Right Pane Data Grid.
			</p>
			<button
				type="button"
				disabled={wellData.zonalSummary.length === 0}
				onclick={exportSummaryCsv}
				class="mt-1.5 h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 text-xs font-semibold text-[var(--text-primary)] hover:bg-slate-200 disabled:opacity-40"
			>
				Export Zonal Table (.csv)
			</button>
		</ParameterSection>

		<div class="m-2">
			<CalculationProvenanceDrawer
				envelope={resSumProvenanceEnvelope}
				title="Reservoir Summary & Cutoffs Provenance"
				draftParams={resSumDraftParams}
				runHistory={wellData.getModuleRunHistory('ressum')}
				onRerun={() => void executeResSum(true)}
			/>
		</div>

		{#if wellData.lastError}
			<div class="m-2 rounded-sm border border-red-200 bg-red-50 p-2 text-xs text-[var(--status-error)]">
				{wellData.lastError}
			</div>
		{/if}
	</div>

	<div
		class="flex h-9 shrink-0 items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5"
	>
		<button
			type="button"
			disabled={wellData.isCalculating || wellData.isSaving}
			onclick={() => executeResSum(false)}
			class="h-7 flex-1 mr-1.5 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
		>
			{wellData.isCalculating ? 'Computing...' : 'Run Summary (⌘+Enter)'}
		</button>
		<button
			type="button"
			disabled={wellData.isCalculating || wellData.isSaving || !wellData.hasPendingComputed('ressum')}
			onclick={saveResSumFlags}
			title={wellData.hasPendingComputed('ressum')
				? wellData.getPendingSaveTooltip('ressum', 'Save computed Pay Flags & blocked curves directly to the well')
				: 'Run Summary first to enable saving'}
			class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
		>
			{wellData.isSaving ? 'Saving...' : 'Save Flags'}
		</button>
	</div>
</div>
