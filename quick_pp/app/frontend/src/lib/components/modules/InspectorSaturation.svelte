<script lang="ts">
	import { tick, untrack } from 'svelte';
	import {
		api,
		postJson,
		saveElectricalZones,
		saveFluidSystems,
		type ElectricalZone,
		type FluidSystem
	} from '$lib/api/client';
	import { projectData } from '$lib/state/projectData.svelte';
	import NumericScrubber from '$lib/components/workbench/NumericScrubber.svelte';
	import InputConditioningBar from '$lib/components/workbench/InputConditioningBar.svelte';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import SavedParamsIndicator from '$lib/components/workbench/SavedParamsIndicator.svelte';
	import CalculationProvenanceDrawer, {
		type CalculationProvenanceEnvelope
	} from '$lib/components/workbench/CalculationProvenanceDrawer.svelte';
	import {
		buildFluidSalinityProvenance,
		computeClippingQc,
		splitStalenessForOutputs
	} from '$lib/utils/provenanceHelpers';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { depthFromMeters, depthToMeters } from '$lib/utils/depthUnits';
	import {
		analyzeOverrides,
		findActiveOverrideAtDepth,
		findZoneForInterval,
		formatIntervalThickness,
		normalizeAndSortOverrides,
		normalizeOverrideInterval
	} from '$lib/utils/manualOverrides';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench, type FluidSwtOverride } from '$lib/state/workbench.svelte';
	import { thomasStieberAvailable } from '$lib/utils/lithology';
	import { satCurvesForMethod } from '$lib/utils/satBasis';
	import { fluidTypingDensityEndpoints } from '$lib/utils/crossplots';
	import {
		calculateWaterLegCalibration,
		resolveDepthToMeters
	} from '$lib/utils/waterLegCalibration';
	import { resolveSampleFlags } from '$lib/utils/crossplotFlags';
	import {
		CARBONATE_M_MODEL_IDS,
		EMPIRICAL_M_MODELS,
		SANDSTONE_M_MODEL_IDS,
		computeAverageEmpiricalM,
		formatEmpiricalFormula,
		isEmpiricalMModel,
		isUnitAContinuousMModel
	} from '$lib/utils/continuousM';
	import {
		buildElectricalParameterProvenance,
		summarizeActiveElectricalZones
	} from '$lib/utils/electricalZones';
	import {
		buildBqvDryClayCurve,
		classifyClayMineralogyCec,
		computeCalibrationMedianDepth,
		diagnoseBqvMStarConsistency,
		estimateBWaxmanSmitsJuhasz,
		fillMissingCurve,
		estimateTempAndRw,
		estimateBqvReferenceRw,
		fitBqvCrossplot,
		fitBqvCrossplotLine,
		fitBqvCrossplotWithFixedIntercept,
		haliteSaturatedRw,
		resolveBqvCalibrationIndices,
		resolveFluidSystemWaterAtDepth
	} from '$lib/utils/saturation';
	import {
		computeHaworthGasAnalysis,
		evaluateMudGasPeaks,
		extractCurveUnitsFromHeader,
		HAWORTH_CLASSES,
		resolveMudGasCurves
	} from '$lib/utils/mudGas';

	// Default reference depth is the bottom of the active filtered interval (or well max depth)
	let spCurveAvailable = $derived.by(() => {
		for (const mnem of ['SP_NORM', 'SP', 'SSP']) {
			const arr = wellData.curves[mnem];
			if (arr && arr.some((v) => typeof v === 'number' && Number.isFinite(v))) return mnem;
		}
		return null;
	});
	let spCalcOpen = $state(false);
	let spCalcSsp = $state(-65);
	let spCalcRmf = $state(0.5);
	let spCalcRmfTempC = $state(25);
	let spCalcBusy = $state(false);
	let spCalcError = $state<string | null>(null);
	let spCalcResult = $state<{
		RW: number;
		RW_75F: number;
		SALINITY_PPM: number;
		warnings: string[];
	} | null>(null);
	let spSaveSystemTarget = $state<string>('');
	let spSaveSystemBusy = $state(false);
	let spSaveSystemMsg = $state<string | null>(null);

	let saturationDraftParams = $derived.by(() => {
		const sp = workbench.saturationParams;
		return {
			method: sp.method ?? 'waxman_smits',
			a: sp.a,
			m_p50: sp.m,
			n: sp.n,
			water_salinity_ppm: sp.waterSalinity,
			cec_clay: sp.cecClay,
			rsh: sp.rsh,
			fluid_typing_method: sp.fluidTypingMethod ?? 'neutron_density'
		};
	});

	let saturationProvenanceEnvelope = $derived.by((): CalculationProvenanceEnvelope => {
		const sp = workbench.saturationParams;
		const method = sp.method ?? 'waxman_smits';
		const swArr = wellData.curves['SWT'] ?? wellData.curves['SWE'] ?? [];
		const { staleUpstream, staleDownstream } = splitStalenessForOutputs(
			['SWT', 'SWE', 'SXOT', 'SXOE', 'BVW', 'BVWE', 'BVHC'],
			wellData.staleCurvesMeta,
			wellData.staleCurveNames
		);
		const backendEnv = wellData.getModuleProvenance('saturation');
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
		const hasFluidSystems = Boolean(
			sp.useFluidSystems && Array.isArray(projectData.fluidSystems) && projectData.fluidSystems.length > 0
		);
		const electricalParams = buildElectricalParameterProvenance({
			summary: activeElectricalZonesSummary,
			defaultA: sp.a,
			defaultM: sp.m,
			defaultN: sp.n,
			useZoneElectrical: sp.useZoneElectrical ?? true,
			applyContinuousM: sp.applyContinuousM,
			fallbackMode: sp.electricalFallbackMode ?? 'auto',
			continuousMModel: sp.continuousMModel ?? 'calibrated'
		});
		const salinityProv = buildFluidSalinityProvenance({
			useFluidSystems: Boolean(sp.useFluidSystems),
			defaultSalinity: sp.waterSalinity,
			fallbackMode: sp.fluidFallbackMode ?? 'default',
			appliedMeta: satFluidSystemsApplied?.water_salinity ?? null,
			fluidSystems: projectData.fluidSystems
		});
		const rwOrigin = hasFluidSystems ? salinityProv.origin : 'user';
		const anchors = ['sw-step-4-saturation', 'method-saturation-models'];
		if (method === 'dual_water' || method === 'waxman_smits') {
			anchors.push('method-dual-water-waxman-smits');
		}
		anchors.push('method-rw-and-sp', 'method-sxo-and-bulk-volumes');
		return {
			module: 'saturation',
			method,
			basis: projectData.poroSatBasis ?? 'total',
			ssot_anchor: anchors[0],
			ssot_anchors: anchors,
			triggered_by: 'ui',
			saved: null,
			params_used: {
				method: { value: method, origin: 'user' },
				a: electricalParams.a,
				m: electricalParams.m,
				n: electricalParams.n,
				rw_mode: { value: sp.rwMode, origin: rwOrigin },
				rw_pickett: { value: sp.rwPickett, origin: rwOrigin },
				water_salinity_ppm: salinityProv,
				...(method === 'waxman_smits'
					? { cec_clay: { value: sp.cecClay, origin: 'user' } }
					: method === 'dual_water'
						? {
								swb_mode: { value: sp.swbMode ?? 'phie_phit', origin: 'user' },
								rwb_mode: { value: sp.rwbMode ?? 'shale', origin: 'user' }
							}
						: method === 'simandoux' || method === 'indonesian'
							? { rsh: { value: sp.rsh, origin: 'user' } }
							: {})
			},
			units: {
				rw_pickett: 'ohm·m',
				water_salinity_ppm: 'ppm NaCl',
				cec_clay: 'meq/g',
				rsh: 'ohm·m'
			},
			qc: computeClippingQc(swArr, 0.0, 1.0),
			warnings: satWarnings,
			stale_upstream: staleUpstream,
			stale_downstream: staleDownstream
		};
	});

	let satFluidSystemsApplied = $state<{
		water_salinity?: {
			rows: number;
			total_rows?: number;
			propagated_rows?: number;
			fallback_rows?: number;
			fallback_mode?: string;
			untagged_zones?: string[];
			systems: Record<
				string,
				{
					value?: number | null;
					rw_ref?: number | null;
					rw_ref_temp_c?: number | null;
					salinity_source?: string | null;
					rw_p50?: number | null;
					rows: number;
				}
			>;
		};
		rw_overridden_by_pickett?: boolean;
	} | null>(null);
	let satTempSource = $state<string | null>(null);
	let satTempRangeC = $state<[number, number] | null>(null);
	let satPerSystemQc = $state<
		Array<{
			system: string;
			rows: number;
			salinity_p50: number | null;
			rw_p50: number | null;
			rwb_p50: number | null;
			rwa_p10: number | null;
			salinity_reversal: boolean;
			low_salinity: boolean;
			above_halite_sat: boolean;
		}>
	>([]);

	// Ensure project Fluid Systems & Electrical Zones are loaded when viewing Saturation
	$effect(() => {
		const pid = workbench.projectId;
		if (pid) {
			untrack(() => {
				void projectData.loadFluidSystems(pid);
				void projectData.loadElectricalZones(pid);
			});
		}
	});

	let wlSaveZoneTarget = $state<string>('');
	let wlSaveZoneBusy = $state(false);
	let wlSaveZoneMsg = $state<string | null>(null);

	async function saveWaterLegMToZoneElectrical(asLinear: boolean) {
		if (!workbench.projectId || waterLegCalibResult.validCount === 0) return;
		const target = (
			wlSaveZoneTarget ||
			workbench.saturationParams.waterLegSelectedZone ||
			availableZoneNames[0] ||
			''
		).trim();
		if (!target) {
			wlSaveZoneMsg = 'Select a target zone first.';
			return;
		}
		wlSaveZoneBusy = true;
		wlSaveZoneMsg = null;
		try {
			const existing = projectData.electricalZones.map((e) => ({ ...e }));
			const idx = existing.findIndex(
				(e) => e.zone_name.toLowerCase() === target.toLowerCase()
			);
			const basis =
				workbench.saturationParams.waterLegMethod === 'dual_water'
					? 'intrinsic'
					: 'apparent';
			const patch: Partial<ElectricalZone> = asLinear
				? {
						m_mode: 'calibrated',
						m: Number(waterLegCalibResult.meanM.toFixed(3)),
						m_slope: Number(waterLegCalibResult.slope.toFixed(3)),
						m_intercept: Number(waterLegCalibResult.intercept.toFixed(3)),
						m_source: 'water_leg_calib',
						exponent_basis: basis
					}
				: {
						m_mode: 'constant',
						m: Number(waterLegCalibResult.meanM.toFixed(3)),
						m_slope: null,
						m_intercept: null,
						m_source: 'water_leg_calib',
						exponent_basis: basis
					};
			if (idx >= 0) {
				existing[idx] = { ...existing[idx], ...patch };
			} else {
				existing.push({
					zone_name: target,
					a: workbench.saturationParams.a,
					n: workbench.saturationParams.n,
					...patch
				});
			}
			await saveElectricalZones(workbench.projectId, existing);
			projectData.setElectricalZones(existing, workbench.projectId);
			wlSaveZoneMsg = asLinear
				? `Saved linear m(Φ) trend to "${target}"`
				: `Saved m = ${waterLegCalibResult.meanM.toFixed(2)} to "${target}"`;
		} catch (e: any) {
			wlSaveZoneMsg = e?.message || 'Failed to save to Electrical Zones';
		} finally {
			wlSaveZoneBusy = false;
		}
	}

	async function saveSpSalinityToPressureSystem() {
		if (!spCalcResult || !workbench.projectId) return;
		const target = (
			spSaveSystemTarget ||
			activeFluidSystemsSummary.systems[0]?.name ||
			projectData.fluidSystems[0]?.name ||
			''
		).trim();
		if (!target) {
			spSaveSystemMsg = 'Select a pressure system first.';
			return;
		}
		spSaveSystemBusy = true;
		spSaveSystemMsg = null;
		try {
			const roundedSal = Math.max(
				100,
				Math.min(315000, Math.round(spCalcResult.SALINITY_PPM / 100) * 100)
			);
			const existing = projectData.fluidSystems.map((f) => ({ ...f }));
			const idx = existing.findIndex((f) => f.name.toLowerCase() === target.toLowerCase());
			if (idx >= 0) {
				existing[idx] = {
					...existing[idx],
					formation_water_salinity_ppm: roundedSal,
					rw_ref: Number(spCalcResult.RW.toFixed(4)),
					rw_ref_temp_c: estimatedRwAtRefDepth.tempC,
					salinity_source: 'sp'
				};
			} else {
				existing.push({
					name: target,
					formation_water_salinity_ppm: roundedSal,
					rw_ref: Number(spCalcResult.RW.toFixed(4)),
					rw_ref_temp_c: estimatedRwAtRefDepth.tempC,
					salinity_source: 'sp',
					oil_api: null,
					gor_scf_stb: null,
					gas_sg: null
				});
			}
			await saveFluidSystems(workbench.projectId, existing as FluidSystem[]);
			projectData.setFluidSystems(existing as FluidSystem[], workbench.projectId);
			spSaveSystemMsg = `Saved ${roundedSal.toLocaleString()} ppm to "${target}"`;
		} catch (e: any) {
			spSaveSystemMsg = e?.message || 'Failed to save to Fluid Systems';
		} finally {
			spSaveSystemBusy = false;
		}
	}

	function autoEstimateSspFromCurve() {
		if (!spCurveAvailable) return;
		const arr = wellData.curves[spCurveAvailable];
		if (!arr) return;
		const indices = wellData.visibleIndices;
		const vals: number[] = [];
		const src = indices.length > 0 ? indices.map((i) => arr[i]) : arr;
		for (const v of src) {
			if (typeof v === 'number' && Number.isFinite(v)) vals.push(v);
		}
		if (vals.length < 4) return;
		vals.sort((a, b) => a - b);
		const p05 = vals[Math.floor((vals.length - 1) * 0.05)];
		const p95 = vals[Math.floor((vals.length - 1) * 0.95)];
		spCalcSsp = Number((p05 - p95).toFixed(1));
	}

	async function runRwFromSp() {
		spCalcBusy = true;
		spCalcError = null;
		try {
			const res = await postJson<{
				RW: number;
				RW_75F: number;
				SALINITY_PPM: number;
				warnings: string[];
			}>('/quick_pp/saturation/rw_from_sp', {
				ssp: spCalcSsp,
				rmf: spCalcRmf,
				rmf_temp_c: spCalcRmfTempC,
				formation_temp_c: estimatedRwAtRefDepth.tempC,
				mud_type: workbench.lithoParams.fluidDensityMudType
			});
			spCalcResult = res;
		} catch (err) {
			spCalcResult = null;
			spCalcError = err instanceof Error ? err.message : 'Failed to estimate Rw from SP';
		} finally {
			spCalcBusy = false;
		}
	}

	let defaultRefDepth = $derived.by(() => {
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const indices = wellData.visibleIndices;
		if (indices.length > 0 && dept.length > 0) {
			let maxD = -Infinity;
			for (const i of indices) {
				const d = dept[i];
				if (typeof d === 'number' && Number.isFinite(d) && d > maxD) {
					maxD = d;
				}
			}
			if (Number.isFinite(maxD)) return Number(maxD.toFixed(1));
		}
		if (workbench.depthFilter && Number.isFinite(workbench.depthFilter.max)) {
			return Number(workbench.depthFilter.max.toFixed(1));
		}
		return Number(wellData.depthRange.max.toFixed(1));
	});

	let refDepth = $derived(workbench.saturationParams.bqvReferenceDepth ?? defaultRefDepth);
	let availableZoneNames = $derived([
		...new Set(wellData.tops.map((t) => t.name).filter(Boolean))
	]);

	let activeTempCurve = $derived.by(() => {
		if (workbench.envCorrParams.useEnvCorrected && wellData.curves['ENV_TEMP_C']?.some((v) => Number.isFinite(v))) {
			return wellData.curves['ENV_TEMP_C'];
		}
		if (wellData.curves['TEMP_C']?.some((v) => Number.isFinite(v))) {
			return wellData.curves['TEMP_C'];
		}
		if (wellData.curves['TEMP']?.some((v) => Number.isFinite(v))) {
			return wellData.curves['TEMP'];
		}
		return undefined;
	});

	let activeFluidSystemsSummary = $derived.by(() => {
		const sp = workbench.saturationParams;
		const useFs = sp.useFluidSystems ?? true;
		const fbMode = sp.fluidFallbackMode ?? 'default';
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const tvd =
			wellData.curves['TVDSS'] ?? wellData.curves['TVD'] ?? wellData.curves['DEPTH'] ?? dept;
		const indices = wellData.visibleIndices;
		const tCurve = activeTempCurve;
		const groups = new Map<
			string,
			{
				name: string;
				salinityPpm: number;
				rwRef: number | null;
				rwRefTempC: number;
				salinitySource: string | null;
				fromFluidSystem: boolean;
				rows: number;
				rwVals: number[];
				tempVals: number[];
			}
		>();
		let matchedRows = 0;
		let propagatedRows = 0;
		let fallbackRows = 0;
		for (const idx of indices) {
			const md = dept[idx];
			if (!Number.isFinite(md)) continue;
			const z = Number.isFinite(tvd[idx]) ? tvd[idx] : md;
			const water = resolveFluidSystemWaterAtDepth(
				md,
				wellData.tops,
				projectData.fluidSystems,
				sp.waterSalinity,
				useFs,
				fbMode
			);
			const tOv = tCurve && Number.isFinite(tCurve[idx]) ? tCurve[idx] : null;
			const est = estimateTempAndRw(z, sp, {
				overrideTempC: tOv,
				overrideSalinityPpm: water.salinityPpm,
				overrideRwRef: water.rwRef,
				overrideRwRefTempC: water.rwRefTempC
			});
			const key = water.fromFluidSystem && water.systemName ? water.systemName : '__fallback__';
			if (water.fromFluidSystem) matchedRows++;
			else if (water.propagated) propagatedRows++;
			else fallbackRows++;
			let entry = groups.get(key);
			if (!entry) {
				entry = {
					name: water.fromFluidSystem && water.systemName ? water.systemName : 'Fallback (untagged)',
					salinityPpm: water.salinityPpm,
					rwRef: water.rwRef,
					rwRefTempC: water.rwRefTempC,
					salinitySource: water.salinitySource,
					fromFluidSystem: water.fromFluidSystem,
					rows: 0,
					rwVals: [],
					tempVals: []
				};
				groups.set(key, entry);
			}
			entry.rows++;
			entry.rwVals.push(est.rw);
			entry.tempVals.push(est.tempC);
		}
		const med = (arr: number[]) => {
			if (!arr.length) return 0;
			const s = [...arr].sort((a, b) => a - b);
			const mid = Math.floor(s.length / 2);
			return s.length % 2 === 0 ? 0.5 * (s[mid - 1] + s[mid]) : s[mid];
		};
		const systems = [...groups.values()]
			.filter((g) => g.fromFluidSystem)
			.map((g) => ({
				name: g.name,
				salinityPpm: g.salinityPpm,
				rwRef: g.rwRef,
				rwRefTempC: g.rwRefTempC,
				salinitySource: g.salinitySource,
				rows: g.rows,
				rwP50: Number(med(g.rwVals).toFixed(4)),
				tempP50: Number(med(g.tempVals).toFixed(1))
			}));
		const untaggedZones = satFluidSystemsApplied?.water_salinity?.untagged_zones ?? [];
		return {
			systems,
			matchedRows,
			propagatedRows,
			fallbackRows,
			untaggedZones,
			totalRows: matchedRows + propagatedRows + fallbackRows,
			allCovered: matchedRows > 0 && fallbackRows === 0 && propagatedRows === 0
		};
	});

	function estimateTempAndRwAtDepth(depthM: number) {
		const sp = workbench.saturationParams;
		const water = resolveFluidSystemWaterAtDepth(
			depthM,
			wellData.tops,
			projectData.fluidSystems,
			sp.waterSalinity,
			sp.useFluidSystems ?? true
		);
		let overrideTempC: number | null = null;
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		if (depthM > 0 && activeTempCurve && dept.length > 0) {
			let bestIdx = -1;
			let bestDist = Infinity;
			for (const idx of wellData.visibleIndices) {
				const d = dept[idx];
				if (Number.isFinite(d) && Math.abs(d - depthM) < bestDist) {
					bestDist = Math.abs(d - depthM);
					bestIdx = idx;
				}
			}
			if (bestIdx >= 0 && Number.isFinite(activeTempCurve[bestIdx])) {
				overrideTempC = activeTempCurve[bestIdx];
			}
		}
		const { tempC, rw } = estimateTempAndRw(depthM, sp, {
			overrideTempC,
			overrideSalinityPpm: water.salinityPpm,
			overrideRwRef: water.rwRef,
			overrideRwRefTempC: water.rwRefTempC
		});
		return {
			tempC: Number(tempC.toFixed(1)),
			rw: Number(rw.toFixed(4)),
			tempCExact: tempC,
			rwExact: rw,
			systemName: water.fromFluidSystem ? water.systemName : null,
			salinityPpm: water.salinityPpm
		};
	}

	let estimatedRwAtSurface = $derived.by(() => estimateTempAndRwAtDepth(0));
	let estimatedRwAtRefDepth = $derived.by(() => estimateTempAndRwAtDepth(refDepth));
	let bqvCalibrationSelection = $derived.by(() => {
		const sp = workbench.saturationParams;
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		return resolveBqvCalibrationIndices(wellData.visibleIndices, {
			mode: sp.bqvIntervalMode ?? 'selection',
			brushedIndices: workbench.brushedDepthIndices,
			pinnedIndices: sp.bqvPinnedIndices,
			selectedZone: sp.bqvSelectedZone,
			topDepthM: resolveDepthToMeters(sp.bqvTopDepth, depthDisplay.unit, dept),
			bottomDepthM: resolveDepthToMeters(sp.bqvBottomDepth, depthDisplay.unit, dept),
			depths: dept,
			resolveZoneAtDepth: (d: number) => wellData.resolveZoneAtDepth(d),
			fwlM: sp.fwl > 0 ? sp.fwl : null,
			belowFwlOnly: sp.bqvBelowFwlOnly ?? true
		});
	});
	let bqvEffectiveRefDepth = $derived.by(() => {
		const sp = workbench.saturationParams;
		if (sp.bqvReferenceDepth !== null && Number.isFinite(sp.bqvReferenceDepth)) {
			return sp.bqvReferenceDepth;
		}
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		return computeCalibrationMedianDepth(bqvCalibrationSelection.indices, dept, defaultRefDepth);
	});
	let bqvReferenceRw = $derived.by(() => {
		const md = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const tvd =
			wellData.curves['TVDSS'] ?? wellData.curves['TVD'] ?? wellData.curves['DEPTH'] ?? md;
		const fallbackTvd = wellData.curves['DEPTH'] ?? md;
		return estimateBqvReferenceRw(
			workbench.saturationParams,
			md,
			tvd,
			fallbackTvd,
			wellData.visibleIndices,
			bqvEffectiveRefDepth,
			{
				tops: wellData.tops,
				fluidSystems: projectData.fluidSystems,
				useFluidSystems: workbench.saturationParams.useFluidSystems ?? true,
				fluidFallbackMode: workbench.saturationParams.fluidFallbackMode ?? 'default',
				tempCurve: activeTempCurve
			}
		);
	});
	let bqvDryClay = $derived.by(() => {
		const rawPhit = wellData.curves['PHIT'] ?? [];
		const phitSand = wellData.curves['PHIT_SAND'];
		const useTs =
			workbench.lithoParams.model !== 'vsh_bulk' &&
			workbench.tsParams.useInSaturation &&
			Boolean(phitSand?.some((value) => Number.isFinite(value)));
		const phiArr = useTs ? fillMissingCurve(phitSand, rawPhit) : rawPhit;
		return buildBqvDryClayCurve({
			vclay: wellData.curves['VCLAY'],
			vshale: wellData.curves['VSHALE'],
			phit: phiArr,
			useTs,
			vshDis: wellData.curves['VSH_DIS'],
			vshLam: wellData.curves['VSH_LAM'],
			phitSh: wellData.curves['PHIT_SH']
		});
	});
	let bqvAutoFit = $derived.by(() => {
		const rawRt = wellData.curves['RT'] ?? [];
		const rawPhit = wellData.curves['PHIT'] ?? [];
		const phitSand = wellData.curves['PHIT_SAND'];
		const useTs =
			workbench.lithoParams.model !== 'vsh_bulk' &&
			workbench.tsParams.useInSaturation &&
			Boolean(phitSand?.some((value) => Number.isFinite(value)));
		const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);
		const fit = fitBqvCrossplot(
			useTs ? fillMissingCurve(wellData.curves['RSAND_TS'], rawRt) : rawRt,
			useTs ? fillMissingCurve(phitSand, rawPhit) : rawPhit,
			bqvDryClay.values,
			wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [],
			bqvCalibrationSelection.indices,
			workbench.saturationParams.m,
			sampleFlags
		);
		const sp = workbench.saturationParams;
		const intercept =
			bqvReferenceRw.rw > 0 && sp.a > 0 ? 1 / (sp.a * bqvReferenceRw.rw) : Number.NaN;
		return fitBqvCrossplotWithFixedIntercept(fit.points, intercept);
	});
	let bqvMStarDiagnostic = $derived.by(() => {
		const rawRt = wellData.curves['RT'] ?? [];
		const rawPhit = wellData.curves['PHIT'] ?? [];
		const phitSand = wellData.curves['PHIT_SAND'];
		const useTs =
			workbench.lithoParams.model !== 'vsh_bulk' &&
			workbench.tsParams.useInSaturation &&
			Boolean(phitSand?.some((value) => Number.isFinite(value)));
		const sp = workbench.saturationParams;
		const targetIntercept =
			bqvReferenceRw.rw > 0 && sp.a > 0 ? 1 / (sp.a * bqvReferenceRw.rw) : Number.NaN;
		const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);
		return diagnoseBqvMStarConsistency(
			useTs ? fillMissingCurve(wellData.curves['RSAND_TS'], rawRt) : rawRt,
			useTs ? fillMissingCurve(phitSand, rawPhit) : rawPhit,
			bqvDryClay.values,
			wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [],
			bqvCalibrationSelection.indices,
			targetIntercept,
			sp.m,
			sp.a,
			sampleFlags
		);
	});
	let bqvFit = $derived.by(() =>
		workbench.saturationParams.bqvFitMode === 'manual'
			? fitBqvCrossplotLine(
					bqvAutoFit.points,
					workbench.saturationParams.bqvManualSlope,
					workbench.saturationParams.bqvManualIntercept
				)
			: bqvAutoFit
	);
	let bqvFitDepthRange = $derived.by(() => {
		const pts = bqvFit.points;
		if (pts.length === 0) return null;
		let minD = Infinity;
		let maxD = -Infinity;
		for (const p of pts) {
			if (p.depth < minD) minD = p.depth;
			if (p.depth > maxD) maxD = p.depth;
		}
		if (!Number.isFinite(minD) || !Number.isFinite(maxD)) return null;
		return {
			min: depthFromMeters(minD, depthDisplay.unit),
			max: depthFromMeters(maxD, depthDisplay.unit)
		};
	});
	let crossplotCalibration = $derived.by(() => {
		const fit = bqvFit;
		if (fit.slope === null || fit.slope <= 0) return null;
		const sp = workbench.saturationParams;
		const rw = sp.rwMode === 'pickett' ? sp.rwPickett : bqvReferenceRw.rw;
		const tempC = bqvReferenceRw.tempC;
		const b = estimateBWaxmanSmitsJuhasz(tempC, rw);
		const cec = (fit.slope * sp.a) / (b * sp.rhoDryClay);
		return Number.isFinite(b) && b > 0 && Number.isFinite(cec) && cec > 0
			? { b, cec, tempC, rw, mineralogy: classifyClayMineralogyCec(cec) }
			: null;
	});
	let isCrossplotCecInRange = $derived(
		Boolean(
			crossplotCalibration &&
				crossplotCalibration.cec >= 0.01 &&
				crossplotCalibration.cec <= 1.5
		)
	);
	const saturationModelLabels: Record<string, string> = {
		archie: 'ARCHIE',
		waxman_smits: 'WAXMAN-SMITS',
		simandoux: 'SIMANDOUX',
		indonesian: 'INDONESIAN',
		dual_water: 'DUAL WATER'
	};

	const fluidTypingLabels: Record<string, string> = {
		neutron_density: 'NEU-DEN CROSSOVER',
		rho_hc: 'APPARENT RHO_HC',
		sonic_vp_vs: 'DIPOLE Vp/Vs',
		mud_gas: 'MUD GAS (HAWORTH)',
		oil_only: 'ALL OIL',
		gas_only: 'ALL GAS',
		none: 'OFF'
	};

	let detectedContacts = $state<Array<{ contact_type: string; depth: number; remarks?: string }>>(
		[]
	);

	let hasDipoleSonic = $derived.by(() => {
		const curves = wellData.curves;
		const hasDtc = ['DTC', 'DT', 'DTCO', 'AC'].some((c) =>
			curves[c]?.some((v: any) => typeof v === 'number' && Number.isFinite(v) && v > 0)
		);
		const hasDts = ['DTS', 'DTSM', 'DT4S', 'DTSH'].some((c) =>
			curves[c]?.some((v: any) => typeof v === 'number' && Number.isFinite(v) && v > 0)
		);
		return Boolean(hasDtc && hasDts);
	});

	let mudGasCurveUnits = $derived.by(() => extractCurveUnitsFromHeader(wellData.header));
	let mudGasDetection = $derived.by(() =>
		resolveMudGasCurves(wellData.curves, mudGasCurveUnits)
	);
	let evaluatedAncillaryPeaks = $derived.by(() =>
		evaluateMudGasPeaks(wellData.mudGasPeaks || [], workbench.saturationParams.mudGasMinTotal ?? 0)
	);
	let validAncillaryPeakCount = $derived.by(
		() => evaluatedAncillaryPeaks.filter((ep) => ep.total !== null && ep.total > 0).length
	);
	let hasAncillaryMudGas = $derived(validAncillaryPeakCount > 0);
	let hasMudGas = $derived(mudGasDetection.available || hasAncillaryMudGas);
	let activeMudGasUsingAncillary = $derived.by(() => {
		const src = workbench.saturationParams.mudGasSource ?? 'auto';
		if (src === 'ancillary') return hasAncillaryMudGas;
		if (src === 'log') return false;
		return !mudGasDetection.available && hasAncillaryMudGas;
	});
	let hasObmHoleSection = $derived.by(() =>
		(wellData.holeSections || []).some((sec) => {
			const mt = String(sec.mud_type ?? '').trim().toUpperCase();
			return mt === 'OBM' || mt === 'SBM';
		})
	);
	let mudGasSummary = $derived.by(() => {
		if (!mudGasDetection.available) return null;
		return computeHaworthGasAnalysis(wellData.curves, wellData.visibleIndices, {
			minTotalGas: workbench.saturationParams.mudGasMinTotal ?? 0,
			curveUnits: mudGasCurveUnits
		});
	});
	let ancillaryPeakClassCounts = $derived.by(() => {
		const counts: Record<number, number> = { 0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0 };
		for (const ep of evaluatedAncillaryPeaks) {
			if (ep.total !== null && ep.total > 0) {
				counts[ep.hcTypeFlag] = (counts[ep.hcTypeFlag] ?? 0) + 1;
			}
		}
		return counts;
	});

	let satWarnings = $state<string[]>([]);
	let modelBasis = $derived(satCurvesForMethod(workbench.saturationParams.method));

	let fluidSummary = $derived.by(() => {
		const gasFlag = wellData.curves['GAS_FLAG'] ?? [];
		const oilFlag = wellData.curves['OIL_FLAG'] ?? [];
		const uncFlag = wellData.curves['UNC_FLAG'] ?? [];
		const fluidType = wellData.curves['FLUID_TYPE'] ?? [];
		// Pay/water split follows the chosen saturation model's native basis (PHIT/SWT or PHIE/SWE).
		const bc = modelBasis;
		const swt = wellData.curves[bc.sw] ?? [];
		const phit = wellData.curves[bc.phi] ?? [];
		const vsh = wellData.curves['VSHALE'] ?? wellData.curves['VCLAY'] ?? [];
		const indices = wellData.visibleIndices;
		if (indices.length === 0) return null;
		let gasCount = 0;
		let oilCount = 0;
		let uncCount = 0;
		let waterCount = 0;
		let nonPayCount = 0;
		const phitCutoff = workbench.saturationParams.phitCutoff ?? 0.05;
		const vshCutoff = workbench.saturationParams.vshCutoff ?? 0.5;
		const swCutoff = workbench.saturationParams.swPayCutoff ?? 0.65;

		for (const i of indices) {
			const ftStr = String(fluidType[i] ?? '');
			if (gasFlag[i] === 1 || ftStr === 'GAS') gasCount++;
			else if (oilFlag[i] === 1 || ftStr === 'OIL') oilCount++;
			else if (uncFlag[i] === 1 || ftStr === 'UNCONFIRMED') uncCount++;
			else {
				const isRes =
					typeof phit[i] === 'number' &&
					phit[i] >= phitCutoff &&
					(typeof vsh[i] !== 'number' || vsh[i] <= vshCutoff);
				if (
					ftStr === 'WATER' ||
					(isRes && typeof swt[i] === 'number' && swt[i] > swCutoff)
				) {
					waterCount++;
				} else {
					nonPayCount++;
				}
			}
		}
		return {
			gasCount,
			oilCount,
			uncCount,
			waterCount,
			nonPayCount
		};
	});

	let activeEmpiricalMeta = $derived(
		isEmpiricalMModel(workbench.saturationParams.continuousMModel)
			? EMPIRICAL_M_MODELS[workbench.saturationParams.continuousMModel]
			: null
	);

	let activeElectricalZonesSummary = $derived.by(() => {
		const sp = workbench.saturationParams;
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const phit = wellData.curves['PHIT'] ?? wellData.curves['PHIE'] ?? [];
		const phis =
			wellData.curves['PHIS'] ?? wellData.curves['PHI_SONIC'] ?? wellData.curves['SPOR'];
		const phiVug =
			wellData.curves['PHI_VUG'] ?? wellData.curves['PHI_SEC'] ?? wellData.curves['SPI'];
		const effSal =
			activeFluidSystemsSummary.systems.length === 1
				? activeFluidSystemsSummary.systems[0].salinityPpm
				: sp.waterSalinity;
		return summarizeActiveElectricalZones({
			indices: wellData.visibleIndices,
			depths: dept,
			phit,
			phis,
			phiVug,
			electricalZones: projectData.electricalZones,
			resolveZoneAtDepth: (d: number) => wellData.resolveZoneAtDepth(d),
			defaultA: sp.a,
			defaultM: sp.m,
			defaultN: sp.n,
			applyContinuousM: sp.applyContinuousM,
			continuousMModel: sp.continuousMModel ?? 'calibrated',
			fallbackMode: sp.electricalFallbackMode ?? 'auto',
			waterSalinity: effSal,
			useZoneElectrical: sp.useZoneElectrical ?? true
		});
	});

	let activeEmpiricalAvgM = $derived.by(() => {
		const model = workbench.saturationParams.continuousMModel;
		if (!isEmpiricalMModel(model)) return 2.0;
		const phit = wellData.curves['PHIT'] ?? wellData.curves['PHIE'] ?? [];
		const phis =
			wellData.curves['PHIS'] ?? wellData.curves['PHI_SONIC'] ?? wellData.curves['SPOR'];
		const phiVug =
			wellData.curves['PHI_VUG'] ?? wellData.curves['PHI_SEC'] ?? wellData.curves['SPI'];
		const effSal =
			activeFluidSystemsSummary.systems.length === 1
				? activeFluidSystemsSummary.systems[0].salinityPpm
				: workbench.saturationParams.waterSalinity;
		return computeAverageEmpiricalM(model, phit, wellData.visibleIndices, effSal, {
			phis,
			phiVug,
			defaultM: workbench.saturationParams.m
		});
	});

	let activeEmpiricalFormula = $derived.by(() => {
		const model = workbench.saturationParams.continuousMModel;
		if (!isEmpiricalMModel(model)) return '';
		const effSal =
			activeFluidSystemsSummary.systems.length === 1
				? activeFluidSystemsSummary.systems[0].salinityPpm
				: workbench.saturationParams.waterSalinity;
		return formatEmpiricalFormula(model, effSal);
	});

	let empiricalUnitAGuardActive = $derived(
		workbench.saturationParams.applyContinuousM &&
			isUnitAContinuousMModel(workbench.saturationParams.continuousMModel) &&
			Math.abs(workbench.saturationParams.a - 1.0) > 1e-3
	);

	let waterLegCalibResult = $derived.by(() => {
		const deptAll = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const phitRaw = wellData.curves['PHIT'] ?? wellData.curves['PHIE'] ?? [];
		const rtRaw =
			wellData.curves['RT'] ??
			wellData.curves['RDEEP'] ??
			wellData.curves['RD'] ??
			wellData.curves['RDEP'] ??
			wellData.curves['LLD'] ??
			wellData.curves['ILD'] ??
			[];
		const vshRaw = wellData.curves['VSHALE'] ?? wellData.curves['VCLAY'] ?? [];
		const rwCurve = wellData.curves['RW'] ?? [];
		const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);
		return calculateWaterLegCalibration(
			deptAll,
			phitRaw,
			rtRaw,
			vshRaw,
			rwCurve,
			wellData.visibleIndices,
			depthDisplay.unit,
			workbench.saturationParams,
			(d: number) => wellData.resolveZoneAtDepth(d),
			sampleFlags,
			{
				phie: wellData.curves['PHIE'],
				phitSh: wellData.curves['PHIT_SH'],
				swb: wellData.curves['SWB'],
				rwb: wellData.curves['RWB']
			},
			{
				tops: wellData.tops,
				fluidSystems: projectData.fluidSystems,
				useFluidSystems: workbench.saturationParams.useFluidSystems ?? true,
				fluidFallbackMode: workbench.saturationParams.fluidFallbackMode ?? 'default',
				tempCurve: activeTempCurve
			}
		);
	});

	let dwSummary = $derived.by(() => {
		const sp = workbench.saturationParams;
		const indices = wellData.visibleIndices;
		const median = (vals: number[]): number | null => {
			if (vals.length === 0) return null;
			const s = [...vals].sort((a, b) => a - b);
			const mid = Math.floor(s.length / 2);
			return s.length % 2 === 0 ? 0.5 * (s[mid - 1] + s[mid]) : s[mid];
		};
		const swbVals: number[] = [];
		const rwbVals: number[] = [];
		const rwVals: number[] = [];
		const rshTrendVals: number[] = [];
		const haliteVals: number[] = [];
		const swbCurve = wellData.curves['SWB'] ?? [];
		const rwbCurve = wellData.curves['RWB'] ?? [];
		const rwCurve = wellData.curves['RW'] ?? [];
		const rshTrendCurve = wellData.curves['RSH_TREND'] ?? [];
		const tempCurve = wellData.curves['TEMP_C'] ?? wellData.curves['TEMP_GRAD'] ?? activeTempCurve ?? [];
		const tvdCurve = wellData.curves['TVDSS'] ?? wellData.curves['TVD'] ?? wellData.curves['DEPTH'] ?? [];
		const phitCurve = wellData.curves['PHIT'] ?? [];
		const phieCurve = wellData.curves['PHIE'] ?? [];
		const coalCurve = wellData.curves['COAL_FLAG'] ?? [];
		let lowRwbCount = 0;
		let minRwb: number | null = null;
		for (const idx of indices) {
			if (Number.isFinite(coalCurve[idx]) && coalCurve[idx] >= 0.5) continue;
			const sv = swbCurve[idx];
			if (Number.isFinite(sv)) {
				swbVals.push(sv);
			} else if (Number.isFinite(phitCurve[idx]) && phitCurve[idx] > 1e-4 && Number.isFinite(phieCurve[idx])) {
				swbVals.push(Math.max(0, Math.min(1, 1 - phieCurve[idx] / phitCurve[idx])));
			}
			const rv = rwbCurve[idx];
			if (Number.isFinite(rv) && rv > 0) {
				rwbVals.push(rv);
				if (minRwb === null || rv < minRwb) minRwb = rv;
				const tVal = Number.isFinite(tempCurve[idx])
					? tempCurve[idx]
					: estimateTempAndRw(Number.isFinite(tvdCurve[idx]) ? tvdCurve[idx] : 2000, sp).tempC;
				const hRw = haliteSaturatedRw(tVal);
				haliteVals.push(hRw);
				if (rv < hRw * 0.95) lowRwbCount++;
			}
			const rwv = rwCurve[idx];
			if (Number.isFinite(rwv) && rwv > 0) rwVals.push(rwv);
			const rshv = rshTrendCurve[idx];
			if (Number.isFinite(rshv) && rshv > 0) rshTrendVals.push(rshv);
		}
		const medSwb = sp.swbMode === 'constant' ? sp.swb : median(swbVals);
		const medRwb = sp.rwbMode === 'constant' ? sp.rwb : median(rwbVals);
		const medRw = median(rwVals) ?? (sp.rwMode === 'pickett' ? sp.rwPickett : null);
		const medRshTrend = median(rshTrendVals);
		const medHaliteRw = median(haliteVals);
		const isReversal =
			medRwb !== null && medRw !== null && medRw > 0 && medRwb > medRw * 1.05;
		const isBelowHalite = lowRwbCount > 0;
		return {
			medSwb,
			medRwb,
			medRw,
			medRshTrend,
			minRwb,
			medHaliteRw,
			lowRwbCount,
			isReversal,
			isBelowHalite
		};
	});

	$effect(() => {
		const res = waterLegCalibResult;
		untrack(() => {
			if (res.validCount > 0) {
				workbench.saturationParams.waterLegCalibratedM = res.meanM;
				workbench.saturationParams.waterLegFitSlope = res.slope;
				workbench.saturationParams.waterLegFitIntercept = res.intercept;
			} else {
				workbench.saturationParams.waterLegCalibratedM = null;
				workbench.saturationParams.waterLegFitSlope = null;
				workbench.saturationParams.waterLegFitIntercept = null;
			}
		});
	});

	let hasTsAvailable = $derived.by(() => {
		const ps = wellData.curves['PHIT_SAND'];
		return thomasStieberAvailable(
			workbench.lithoParams.model,
			Boolean(workbench.tsParams.enabled && ps && ps.some((v) => Number.isFinite(v)))
		);
	});

	async function executeSaturation(persist: boolean = false) {
		if (!workbench.projectId || !workbench.wellId) return;
		const sp = workbench.saturationParams;
		if (sp.method === 'waxman_smits' && sp.qvMethod === 'crossplot') {
			if (bqvFit.slope === null || !crossplotCalibration || !isCrossplotCecInRange) {
				wellData.lastError =
					'Crossplot-calibrated CEC requires a valid BQv fit with implied CEC between 0.01 and 1.50 meq/g.';
				return;
			}
			// Sync active crossplot calibration directly on Run — no separate Apply step required.
			sp.cecClay = Number(crossplotCalibration.cec.toFixed(4));
			sp.bqvAppliedSlope = bqvFit.slope;
			sp.bqvAppliedRefDepth = bqvEffectiveRefDepth;
			sp.bqvAppliedRhoClay = sp.rhoDryClay;
		}
		const selectionIndices = wellData.getBrushedCalculationIndices();
		if (selectionIndices && selectionIndices.size === 0) {
			wellData.lastError = 'The selection contains no rows in the active depth/zone filter.';
			return;
		}
		const selectionMode = selectionIndices !== null;
		wellData.isCalculating = true;
		wellData.lastError = null;
		const deptArr = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const rtArr =
			(!workbench.lithoParams.useEditedLogs ? wellData.curves['RT_ORI'] : undefined) ??
			(workbench.lithoParams.useImputedLogs ? wellData.curves['RT_IMP'] : undefined) ??
			wellData.curves['RT'] ??
			wellData.curves['RDEEP'] ??
			wellData.curves['RD'] ??
			wellData.curves['RDEP'] ??
			wellData.curves['LLD'] ??
			wellData.curves['ILD'] ??
			[];
		const phitArr = wellData.curves['PHIT'] ?? [];
		const phieArr = wellData.curves['PHIE'] ?? [];
		const vclayArr = wellData.curves['VCLAY'] ?? wellData.curves['VSHALE'] ?? [];
		const phitSandArr = wellData.curves['PHIT_SAND'] ?? [];
		const vshLamArr = wellData.curves['VSH_LAM'] ?? [];
		const vshDisArr = wellData.curves['VSH_DIS'] ?? [];
		const vshStrArr = wellData.curves['VSH_STR'] ?? [];
		const rsandTsArr = wellData.curves['RSAND_TS'] ?? [];
		const useTs = hasTsAvailable && workbench.tsParams.useInSaturation;
		const cleanArr = (arr: number[]) =>
			arr.length > 0 ? arr.map((v) => (Number.isFinite(v) ? v : null)) : undefined;

		try {
			const { data, error } = await api.POST(
				'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/saturation',
				{
					params: {
						path: { project_id: workbench.projectId, well_name: workbench.wellId }
					},
					body: {
						method: sp.method,
						lithology_model: workbench.lithoParams.model,
						vshale: cleanArr(wellData.curves['VSHALE'] ?? []),
						rw_mode: sp.rwMode,
						meas_system: sp.measSystem,
						water_salinity: sp.waterSalinity,
						use_fluid_systems: sp.useFluidSystems ?? true,
						fluid_fallback_mode: sp.fluidFallbackMode ?? 'default',
						use_fpt_temp: sp.useFptTemp ?? true,
						rw: sp.rwPickett,
						a: sp.a,
						m: sp.m,
						n: sp.n,
						temp_gradient: sp.tempGradient,
						surface_temp: sp.surfaceTemp,
						b_method: sp.bMethod,
						qv_method: sp.qvMethod,
						cec_clay: sp.cecClay,
						rho_dry_clay: sp.rhoDryClay,
						rsh: sp.rsh,
						swb_mode: sp.swbMode,
						swb: sp.swb,
						rwb_mode: sp.rwbMode,
						rwb: sp.rwb,
						use_thomas_stieber: useTs,
						use_enhanced_logs: workbench.enhanceParams.useEnhancedLogs,
						...workbench.qcInputFlags,
						depths: cleanArr(deptArr) as number[] | undefined,
						rt: cleanArr(rtArr),
						phit: cleanArr(phitArr),
						phie: cleanArr(phieArr),
						sat_basis: satCurvesForMethod(sp.method).basis,
						vclay: cleanArr(vclayArr),
						phit_sand: useTs ? cleanArr(phitSandArr) : undefined,
						vsh_lam: useTs ? cleanArr(vshLamArr) : undefined,
						vsh_dis: useTs ? cleanArr(vshDisArr) : undefined,
						vsh_str: useTs ? cleanArr(vshStrArr) : undefined,
						rsand_ts: useTs ? cleanArr(rsandTsArr) : undefined,
						min_depth: workbench.depthFilter?.min ?? null,
						max_depth: workbench.depthFilter?.max ?? null,
						zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
						fluid_typing_method: sp.fluidTypingMethod,
						gas_crossover_cutoff: sp.gasCrossoverCutoff,
						fluid_typing_rho_ma: fluidTypingDensityEndpoints(workbench.lithoParams).rhoMa,
						fluid_typing_rho_fl: fluidTypingDensityEndpoints(workbench.lithoParams).rhoFl,
						rho_hc_cutoff: sp.rhoHcCutoff,
						vp_vs_cutoff: sp.vpVsCutoff,
						mud_gas_min_total: sp.mudGasMinTotal ?? 0,
						mud_gas_source: sp.mudGasSource ?? 'auto',
						mud_gas_peak_window_m: sp.mudGasPeakWindowM ?? 5.0,
						sw_pay_cutoff: sp.swPayCutoff,
						phit_cutoff: sp.phitCutoff,
						vsh_cutoff: sp.vshCutoff,
						enforce_fluid_segregation: sp.enforceSegregation,
						allow_unconfirmed: sp.allowUnconfirmed,
						enforce_swb_floor: sp.enforceSwbFloor ?? true,
						exclude_source_rock_pay: sp.excludeSourceRockPay ?? true,
						flush_exponent: sp.flushExponent ?? 0.2,
						rxo_curve: sp.rxoCurve || null,
						apply_continuous_m: sp.applyContinuousM,
						continuous_m_model: sp.continuousMModel ?? 'calibrated',
						use_zone_electrical: sp.useZoneElectrical ?? true,
						electrical_fallback_mode: sp.electricalFallbackMode ?? 'auto',
						m_curve: sp.mCurve || null,
						water_leg_slope: sp.applyContinuousM ? sp.waterLegFitSlope : null,
						water_leg_intercept: sp.applyContinuousM ? sp.waterLegFitIntercept : null,
						manual_overrides:
							!sp.bypassManualOverrides &&
							sp.manualOverrides?.filter((o) => o.enabled !== false).length
								? sp.manualOverrides.filter((o) => o.enabled !== false)
								: undefined,
						save: persist && !selectionMode
					} as any
				}
			);
			if (error || !data) {
				throw new Error(String((error as any)?.detail ?? 'Saturation calculation failed'));
			}
			detectedContacts = (data as any)?.contacts ?? [];
			satWarnings = ((data as any)?.warnings as string[] | undefined) ?? [];
			satFluidSystemsApplied = (data as any)?.fluid_systems_applied ?? null;
			satTempSource = (data as any)?.temp_source ?? null;
			satTempRangeC = (data as any)?.temp_range_c ?? null;
			satPerSystemQc = Array.isArray((data as any)?.per_system_qc)
				? (data as any).per_system_qc
				: [];
			wellData.flushedZoneQc = (data as any)?.flushed_zone_qc ?? null;
			if ((data as any)?.provenance) {
				wellData.setModuleProvenance('saturation', (data as any).provenance);
			}
			wellData.mergeComputedCurves(data.data, data.stats, selectionIndices);
			const satOwnedCols = Object.keys(data.data || {}).filter(
				(c) => !['DEPTH', 'DEPT', 'PHIT', 'PHIE', 'VCLAY'].includes(c.toUpperCase())
			);
			wellData.markModuleComputed('saturation', satOwnedCols);
			// Only sync rwPickett to median RW when a single salinity regime is active
			// (multi-pressure-system wells have distinct Rw per system, shown on Pickett directly).
			const appliedSystemsCount = Object.keys(
				satFluidSystemsApplied?.water_salinity?.systems ?? {}
			).length;
			if (sp.rwMode === 'salinity_temp' && appliedSystemsCount <= 1) {
				const rwStat = (data.stats as any)?.RW;
				const medRw = rwStat?.p50 ?? rwStat?.mean;
				if (typeof medRw === 'number' && Number.isFinite(medRw) && medRw > 0) {
					workbench.saturationParams.rwPickett = Number(medRw.toFixed(4));
				}
			}
			if (persist) {
				if (selectionMode) {
					await wellData.saveModuleComputed('saturation', 'Saturation Saved ✓');
				} else {
					wellData.lastSavedMessage = 'Saturation Saved ✓';
					void wellData.refreshStaleCurves();
					void wellData.refreshCalcRunHistory();
				}
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Saturation error';
		} finally {
			wellData.isCalculating = false;
		}
	}

	async function saveSaturation() {
		await wellData.saveModuleComputed('saturation', 'Saturation Saved ✓');
	}

	function pinBqvSelection() {
		if (workbench.brushedDepthIndices.size === 0) return;
		const visibleBrushed = wellData.visibleIndices.filter((idx) =>
			workbench.brushedDepthIndices.has(idx)
		);
		if (visibleBrushed.length === 0) return;
		const sp = workbench.saturationParams;
		sp.bqvPinnedIndices = visibleBrushed;
		sp.bqvIntervalMode = 'selection';
		// Clear global selection so Run computes saturation across the full interval with the pinned fit.
		workbench.setBrushedIndices([]);
	}

	function captureSelectionToBqvDepthRange() {
		if (workbench.brushedDepthIndices.size === 0) return;
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		let minD = Infinity;
		let maxD = -Infinity;
		for (const idx of wellData.visibleIndices) {
			if (!workbench.brushedDepthIndices.has(idx)) continue;
			const d = dept[idx];
			if (typeof d === 'number' && Number.isFinite(d)) {
				if (d < minD) minD = d;
				if (d > maxD) maxD = d;
			}
		}
		if (!Number.isFinite(minD) || !Number.isFinite(maxD)) return;
		const sp = workbench.saturationParams;
		const firstD = dept[0];
		const lastD = dept[dept.length - 1];
		const isCurveInFeet =
			Number.isFinite(firstD) && Number.isFinite(lastD) && Math.min(firstD, lastD) > 5000;
		const displayMin = isCurveInFeet ? minD : depthFromMeters(minD, depthDisplay.unit);
		const displayMax = isCurveInFeet ? maxD : depthFromMeters(maxD, depthDisplay.unit);
		sp.bqvTopDepth = Number(displayMin.toFixed(1));
		sp.bqvBottomDepth = Number(displayMax.toFixed(1));
		sp.bqvIntervalMode = 'depth';
		workbench.setBrushedIndices([]);
	}

	function copyCrossplotCecToManual() {
		if (!crossplotCalibration || !isCrossplotCecInRange) return;
		workbench.saturationParams.cecClay = Number(crossplotCalibration.cec.toFixed(4));
	}

	function useManualBqvFit() {
		const sp = workbench.saturationParams;
		if (sp.bqvFitMode === 'manual') return;
		if (bqvAutoFit.slope !== null) sp.bqvManualSlope = bqvAutoFit.slope;
		if (bqvAutoFit.intercept !== null) sp.bqvManualIntercept = bqvAutoFit.intercept;
		sp.bqvFitMode = 'manual';
	}

	let overrideTableContainer = $state<HTMLDivElement | null>(null);
	let recentlyMovedOverrideId = $state<string | null>(null);
	let confirmClearOverrides = $state(false);
	let flashOverrideTimer: ReturnType<typeof setTimeout> | null = null;
	let clearConfirmTimer: ReturnType<typeof setTimeout> | null = null;

	function flashAndScrollOverrideRow(id: string) {
		recentlyMovedOverrideId = id;
		if (flashOverrideTimer) clearTimeout(flashOverrideTimer);
		flashOverrideTimer = setTimeout(() => {
			if (recentlyMovedOverrideId === id) recentlyMovedOverrideId = null;
		}, 1400);
		void tick().then(() => {
			const row = overrideTableContainer?.querySelector<HTMLTableRowElement>(
				`tr[data-override-id="${id}"]`
			);
			row?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
		});
	}

	function armConfirmClearOverrides() {
		confirmClearOverrides = true;
		if (clearConfirmTimer) clearTimeout(clearConfirmTimer);
		clearConfirmTimer = setTimeout(() => {
			confirmClearOverrides = false;
		}, 4000);
	}

	const brushedDepthBounds = $derived.by(() => {
		if (!workbench.brushedDepthIndices || workbench.brushedDepthIndices.size === 0) return null;
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		let minD = Infinity;
		let maxD = -Infinity;
		for (const idx of workbench.brushedDepthIndices) {
			const d = dept[idx];
			if (typeof d === 'number' && Number.isFinite(d)) {
				if (d < minD) minD = d;
				if (d > maxD) maxD = d;
			}
		}
		if (Number.isFinite(minD) && Number.isFinite(maxD)) {
			return { min: Number(minD.toFixed(1)), max: Number(maxD.toFixed(1)) };
		}
		return null;
	});

	function addManualOverride(partial?: Partial<FluidSwtOverride>) {
		const sp = workbench.saturationParams;
		const list = sp.manualOverrides ? [...sp.manualOverrides] : [];
		let top = wellData.depthRange.min;
		let bottom = wellData.depthRange.max;
		if (brushedDepthBounds) {
			top = brushedDepthBounds.min;
			bottom = brushedDepthBounds.max;
		} else if (
			workbench.depthFilter &&
			Number.isFinite(workbench.depthFilter.min) &&
			Number.isFinite(workbench.depthFilter.max)
		) {
			top = Number(workbench.depthFilter.min.toFixed(1));
			bottom = Number(workbench.depthFilter.max.toFixed(1));
		}

		const normalized = normalizeOverrideInterval(partial?.top ?? top, partial?.bottom ?? bottom);
		const newOv: FluidSwtOverride = {
			id: `ov-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
			top: normalized.top,
			bottom: normalized.bottom,
			fluidType: partial?.fluidType ?? 'AUTO',
			swtMode: partial?.swtMode ?? 'keep',
			swtValue: partial?.swtValue ?? 1.0,
			enabled: true,
			comment: partial?.comment ?? ''
		};
		sp.manualOverrides = normalizeAndSortOverrides([...list, newOv]);
		confirmClearOverrides = false;
		syncOverridesToWell(sp.manualOverrides);
		flashAndScrollOverrideRow(newOv.id);
		executeSaturation(false);
	}

	function syncOverridesToWell(overrides: FluidSwtOverride[]) {
		if (workbench.wellId) {
			void wellData.saveWellManualOverrides(
				'saturation',
				overrides,
				workbench.saturationParams.bypassManualOverrides
			);
		}
	}

	function removeManualOverride(id: string) {
		const sp = workbench.saturationParams;
		sp.manualOverrides = (sp.manualOverrides ?? []).filter((o) => o.id !== id);
		if (sp.manualOverrides.length === 0) confirmClearOverrides = false;
		syncOverridesToWell(sp.manualOverrides);
		executeSaturation(false);
	}

	function toggleManualOverride(id: string) {
		const sp = workbench.saturationParams;
		sp.manualOverrides = (sp.manualOverrides ?? []).map((o) =>
			o.id === id ? { ...o, enabled: o.enabled === false } : o
		);
		syncOverridesToWell(sp.manualOverrides);
		executeSaturation(false);
	}

	function updateManualOverride(
		id: string,
		updates: Partial<FluidSwtOverride>,
		options?: { recompute?: boolean }
	) {
		const sp = workbench.saturationParams;
		const currentList = sp.manualOverrides ?? [];
		const prevIdx = currentList.findIndex((o) => o.id === id);
		const depthChanged = updates.top !== undefined || updates.bottom !== undefined;
		const updated = currentList.map((o) => {
			if (o.id !== id) return o;
			const merged = { ...o, ...updates };
			if (depthChanged) {
				const norm = normalizeOverrideInterval(merged.top, merged.bottom);
				merged.top = norm.top;
				merged.bottom = norm.bottom;
			}
			return merged;
		});
		const nextList = depthChanged ? normalizeAndSortOverrides(updated) : updated;
		sp.manualOverrides = nextList;
		syncOverridesToWell(nextList);
		if (depthChanged) {
			const nextIdx = nextList.findIndex((o) => o.id === id);
			if (nextIdx !== -1 && nextIdx !== prevIdx) {
				flashAndScrollOverrideRow(id);
			}
		}
		if (options?.recompute !== false) {
			executeSaturation(false);
		}
	}

	const allOverridesActive = $derived(
		(workbench.saturationParams.manualOverrides ?? []).length > 0 &&
			(workbench.saturationParams.manualOverrides ?? []).every((o) => o.enabled !== false)
	);

	const satOverrideDiagnostics = $derived(
		analyzeOverrides(workbench.saturationParams.manualOverrides, wellData.depthRange)
	);

	const cursorSatOverrideId = $derived(
		findActiveOverrideAtDepth(
			workbench.saturationParams.manualOverrides,
			workbench.cursorDepth,
			workbench.saturationParams.bypassManualOverrides
		)?.id ?? null
	);

	let expandedOverrideNotes = $state<Record<string, boolean>>({});

	function toggleNoteRow(id: string) {
		expandedOverrideNotes[id] = !expandedOverrideNotes[id];
	}

	function toggleAllOverrides(enabled: boolean) {
		const sp = workbench.saturationParams;
		if (!sp.manualOverrides) return;
		sp.manualOverrides = sp.manualOverrides.map((o) => ({ ...o, enabled }));
		syncOverridesToWell(sp.manualOverrides);
		executeSaturation(false);
	}

	function clearAllOverrides() {
		workbench.saturationParams.manualOverrides = [];
		confirmClearOverrides = false;
		syncOverridesToWell([]);
		executeSaturation(false);
	}

	function forceWaterLegBelowContact() {
		let contactDepth: number | null = null;
		const owc = wellData.contacts.find((c) => /owc|gwc|fwl/i.test(c.type || c.name || ''));
		if (owc && Number.isFinite(owc.depth)) {
			contactDepth = owc.depth;
		} else if (
			workbench.saturationParams.fwl &&
			Number.isFinite(workbench.saturationParams.fwl) &&
			workbench.saturationParams.fwl > 0
		) {
			contactDepth = workbench.saturationParams.fwl;
		} else if (
			detectedContacts &&
			detectedContacts.length > 0 &&
			Number.isFinite(detectedContacts[0]?.depth)
		) {
			contactDepth = detectedContacts[0].depth;
		}
		const wellMax = wellData.depthRange.max;
		const topD =
			contactDepth !== null
				? Number(contactDepth.toFixed(1))
				: Math.round((wellData.depthRange.min + wellMax) / 2);
		addManualOverride({
			top: topD,
			bottom: Number(wellMax.toFixed(1)),
			fluidType: 'WATER',
			swtMode: 'force_water_leg',
			comment: 'Forced Water Leg below Contact'
		});
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<div class="flex-1 overflow-y-auto">
		<SavedParamsIndicator modules={['saturation']} />
		<InputConditioningBar onchange={() => executeSaturation(false)} />
		<ParameterSection
			title="Water Saturation Model"
			badge={saturationModelLabels[workbench.saturationParams.method]}
		>
			<div class="grid grid-cols-[1fr_130px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">Primary Solver</span>
				<select
					bind:value={workbench.saturationParams.method}
					onchange={() => {
						// When switching to Dual Water with an untouched default CEC, harmonize Qv to Swb/vQ
						if (
							workbench.saturationParams.method === 'dual_water' &&
							workbench.saturationParams.qvMethod === 'cec' &&
							Math.abs(workbench.saturationParams.cecClay - 0.1) < 1e-6
						) {
							workbench.saturationParams.qvMethod = 'dual_water';
						}
						executeSaturation(false);
					}}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					<option value="archie">Archie (SWT)</option>
					<option value="waxman_smits">Waxman-Smits (SWT)</option>
					<option value="simandoux">Simandoux (SWE)</option>
					<option value="indonesian">Indonesian (SWE)</option>
					<option value="dual_water">Dual Water (SWT)</option>
				</select>
			</div>
			{#if workbench.saturationParams.method === 'simandoux' || workbench.saturationParams.method === 'indonesian'}
				<NumericScrubber
					label="Shale Resistivity (Rsh)"
					bind:value={workbench.saturationParams.rsh}
					unit="ohm.m"
					min={0.01}
					max={1000}
					step={0.1}
					decimals={2}
				/>
				<div class="text-[10px] text-[var(--text-muted)]">
					Indonesian (and Simandoux) are evaluated on PHIE with the shale correction from
					VCLAY, then mapped to SWT on PHIT so that HCPV is preserved.
				</div>
			{:else if workbench.saturationParams.method === 'dual_water'}
				<div class="grid grid-cols-[1fr_130px] items-center gap-x-2 py-0.5">
					<span class="text-xs font-medium text-[var(--text-primary)]">Swb Source</span>
					<select
						bind:value={workbench.saturationParams.swbMode}
						onchange={() => executeSaturation(false)}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
					>
						<option value="phie_phit">1 − Φe/Φt (Auto)</option>
						<option value="vsh_phish">Vcl·Φsh/Φt</option>
						<option value="constant">Constant</option>
					</select>
				</div>
				{#if workbench.saturationParams.swbMode === 'constant'}
					<NumericScrubber
						label="Bound Water Saturation (Swb)"
						bind:value={workbench.saturationParams.swb}
						unit="v/v"
						min={0}
						max={1}
						step={0.01}
						decimals={2}
					/>
				{/if}
				<div class="grid grid-cols-[1fr_130px] items-center gap-x-2 py-0.5">
					<span class="text-xs font-medium text-[var(--text-primary)]">Rwb Source</span>
					<select
						bind:value={workbench.saturationParams.rwbMode}
						onchange={() => executeSaturation(false)}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
					>
						<option value="shale">Shale (Φsh^m·Rsh/a)</option>
						<option value="shale_trend">Shale Trend (Φsh^m·Rsh(z)/a)</option>
						<option value="clavier_temp">Clavier Temp Rwb(T)</option>
						<option value="constant">Constant</option>
					</select>
				</div>
				{#if workbench.saturationParams.rwbMode === 'shale'}
					<NumericScrubber
						label="Shale Resistivity (Rsh)"
						bind:value={workbench.saturationParams.rsh}
						unit="ohm.m"
						min={0.01}
						max={1000}
						step={0.1}
						decimals={2}
					/>
				{:else if workbench.saturationParams.rwbMode === 'shale_trend'}
					<div class="text-[9.5px] leading-snug text-[var(--text-muted)]">
						Pairs depth-varying <span class="mono-num">Rsh(z)</span> (rolling log-median in clean shales{#if dwSummary.medRshTrend !== null}, P50 <strong class="mono-num text-[var(--text-primary)]">{dwSummary.medRshTrend.toFixed(2)} Ω·m</strong>{/if}) with <span class="mono-num">PHIT_SH(z)</span> across compaction trends.
					</div>
				{:else if workbench.saturationParams.rwbMode === 'constant'}
					<NumericScrubber
						label="Bound Water Resistivity (Rwb)"
						bind:value={workbench.saturationParams.rwb}
						unit="ohm.m"
						min={0.001}
						max={10}
						step={0.005}
						decimals={3}
					/>
				{/if}
				<div
					class="my-1 rounded-xs border px-2 py-1 text-[10px] {dwSummary.isReversal || dwSummary.isBelowHalite
						? 'border-amber-300 bg-amber-50/70 text-amber-900 dark:border-amber-800 dark:bg-amber-950/30 dark:text-amber-200'
						: 'border-[var(--border-hairline)] bg-[var(--bg-muted)]/40 text-[var(--text-muted)]'}"
				>
					<div class="flex items-center justify-between gap-2">
						<span>
							P50 Swb: <strong class="mono-num text-[var(--text-primary)]"
								>{dwSummary.medSwb !== null ? dwSummary.medSwb.toFixed(2) : '—'}</strong
							>
						</span>
						<span>
							P50 Rwb: <strong class="mono-num text-[var(--text-primary)]"
								>{dwSummary.medRwb !== null ? `${dwSummary.medRwb.toFixed(3)} Ω·m` : '—'}</strong
							>
						</span>
					</div>
					{#if dwSummary.isReversal}
						<div class="mt-0.5 text-[9.5px] leading-snug">
							Rwb exceeds Rw ({dwSummary.medRw?.toFixed(3)} Ω·m): DW predicts higher Sw than Archie in
							shaly zones (salinity-reversal regime).
						</div>
					{/if}
					{#if dwSummary.isBelowHalite}
						<div class="mt-1 space-y-1 text-[9.5px] leading-snug">
							<div>
								Rwb drops below halite-saturated brine ({dwSummary.minRwb?.toFixed(4)} &lt;
								{dwSummary.medHaliteRw?.toFixed(4)} Ω·m at T) on {dwSummary.lowRwbCount} sample(s): shales
								will predict artificially low SWT.
							</div>
							{#if workbench.saturationParams.rwbMode === 'shale'}
								<div class="flex flex-wrap gap-1">
									<button
										type="button"
										onclick={() => {
											workbench.saturationParams.rwbMode = 'clavier_temp';
											executeSaturation(false);
										}}
										class="rounded-2xs border border-amber-400 bg-white/80 px-1.5 py-0.5 text-[9px] font-semibold text-amber-900 hover:bg-amber-100 dark:bg-amber-950/60 dark:text-amber-100"
									>
										Use Clavier Temp
									</button>
									<button
										type="button"
										onclick={() => {
											workbench.saturationParams.rwbMode = 'shale_trend';
											executeSaturation(false);
										}}
										class="rounded-2xs border border-amber-400 bg-white/80 px-1.5 py-0.5 text-[9px] font-semibold text-amber-900 hover:bg-amber-100 dark:bg-amber-950/60 dark:text-amber-100"
									>
										Use Shale Trend Rsh(z)
									</button>
								</div>
							{/if}
						</div>
					{/if}
				</div>
			{/if}

			<div class="grid grid-cols-[1fr_130px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">Rw Source Mode</span>
				<select
					bind:value={workbench.saturationParams.rwMode}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					<option value="salinity_temp">Salinity & Temp Rw(z)</option>
					<option value="pickett">Pickett Constant Rw</option>
				</select>
			</div>

			<div class="grid grid-cols-[1fr_130px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">Temp Units</span>
				<select
					bind:value={workbench.saturationParams.measSystem}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					<option value="metric">Metric (°C / km)</option>
					<option value="imperial">Imperial (°F / kft)</option>
				</select>
			</div>

			{#if hasTsAvailable}
				<div
					class="my-1.5 rounded-xs border border-teal-200 bg-teal-50/70 px-2 py-1.5 text-[10.5px]"
				>
					<label
						class="flex cursor-pointer items-center justify-between gap-2 font-medium text-teal-950"
					>
						<span class="flex items-center gap-1.5">
							<input
								type="checkbox"
								bind:checked={workbench.tsParams.useInSaturation}
								onchange={() => executeSaturation(false)}
								class="h-3.5 w-3.5 rounded-xs border-teal-400 text-teal-700"
							/>
							<span>Use Thomas-Stieber Thin-Bed Inputs</span>
						</span>
						<span
							class="rounded-2xs bg-teal-100 px-1 py-0.5 font-mono text-[9px] font-bold text-teal-800"
						>
							{workbench.tsParams.useInSaturation ? 'TS Active' : 'Bulk'}
						</span>
					</label>
					<div class="mt-0.5 text-[9.5px] leading-snug text-teal-800">
						{#if workbench.tsParams.useInSaturation}
							Solves sand-lamina <span class="mono-num">Sw</span> from
							<span class="mono-num">PHIT_SAND</span>, dispersed
							<span class="mono-num">VSH_DIS</span>, and de-shaled
							<span class="mono-num">RSAND_TS</span>, then maps back to bulk
							<span class="mono-num">SWT</span> conserving HCPV.
						{:else}
							Using standard bulk <span class="mono-num">RT</span>,
							<span class="mono-num">PHIT</span>, and total
							<span class="mono-num">VCLAY</span>.
						{/if}
					</div>
				</div>
			{/if}
		</ParameterSection>

		<ParameterSection
			title="Fluid Typing (Log & Crossplot)"
			badge={fluidTypingLabels[workbench.saturationParams.fluidTypingMethod] || 'NEU-DEN'}
		>
			<div class="grid grid-cols-[1fr_130px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">Method</span>
				<select
					bind:value={workbench.saturationParams.fluidTypingMethod}
					onchange={() => executeSaturation(false)}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					<option value="neutron_density">Neutron-Density (ΔΦ)</option>
					<option value="rho_hc">Apparent HC Density (ρ_hc)</option>
					<option value="sonic_vp_vs" disabled={!hasDipoleSonic}>
						Dipole Sonic (Vp / Vs) {hasDipoleSonic ? '' : '[No DTC/DTS]'}
					</option>
					<option value="mud_gas" disabled={!hasMudGas}>
						Mud Gas Ratios (Haworth) {mudGasDetection.available
							? `[${mudGasDetection.completeness === 'full_c1_c5' ? 'C1-C5' : mudGasDetection.completeness === 'c1_c4' ? 'C1-C4' : 'C1-C3'}${hasAncillaryMudGas ? ` + ${validAncillaryPeakCount} Peaks` : ''}]`
							: hasAncillaryMudGas
								? `[${validAncillaryPeakCount} Ancillary Peak${validAncillaryPeakCount === 1 ? '' : 's'}]`
								: '[No C1-C3 / Peaks]'}
					</option>
					<option value="oil_only">All Oil (No Gas)</option>
					<option value="gas_only">All Gas (No Oil)</option>
					<option value="none">Off (No Flags)</option>
				</select>
			</div>

			{#if workbench.saturationParams.fluidTypingMethod === 'neutron_density'}
				<NumericScrubber
					label="Gas Crossover (ΔΦ_ND)"
					bind:value={workbench.saturationParams.gasCrossoverCutoff}
					unit="v/v"
					min={-0.1}
					max={0.25}
					step={0.01}
					decimals={2}
				/>
				<div class="text-[10px] text-[var(--text-muted)]">
					Flags Gas when porosity crossover (Φ_D - Φ_N) ≥ cutoff in pay.
				</div>
			{:else if workbench.saturationParams.fluidTypingMethod === 'rho_hc'}
				<NumericScrubber
					label="Gas ρ_hc Cutoff"
					bind:value={workbench.saturationParams.rhoHcCutoff}
					unit="g/cc"
					min={0.1}
					max={0.8}
					step={0.02}
					decimals={2}
				/>
				<div class="text-[10px] text-[var(--text-muted)]">
					Inverted hydrocarbon density: Gas when ρ_hc ≤ cutoff (&lt; 0.40 g/cc), Oil when
					&gt; cutoff.
				</div>
			{:else if workbench.saturationParams.fluidTypingMethod === 'sonic_vp_vs'}
				<NumericScrubber
					label="Gas Vp/Vs Cutoff"
					bind:value={workbench.saturationParams.vpVsCutoff}
					unit="ratio"
					min={1.3}
					max={2.0}
					step={0.02}
					decimals={2}
				/>
				<div class="text-[10px] text-[var(--text-muted)]">
					Compressional to shear ratio: Gas when Vp/Vs ≤ cutoff (&lt; 1.60 in clastics).
				</div>
			{:else if workbench.saturationParams.fluidTypingMethod === 'mud_gas'}
				<div class="grid grid-cols-[1fr_130px] items-center gap-x-2 py-0.5">
					<span class="text-xs font-medium text-[var(--text-primary)]">Data Source</span>
					<select
						bind:value={workbench.saturationParams.mudGasSource}
						onchange={() => executeSaturation(false)}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
					>
						<option value="auto">Auto (Log → Peaks)</option>
						<option value="log" disabled={!mudGasDetection.available}>
							Log Curves {mudGasDetection.available ? '' : '[None]'}
						</option>
						<option value="ancillary" disabled={!hasAncillaryMudGas}>
							Ancillary Peaks ({validAncillaryPeakCount})
						</option>
					</select>
				</div>
				{#if activeMudGasUsingAncillary}
					<NumericScrubber
						label="Peak Half-Window"
						bind:value={workbench.saturationParams.mudGasPeakWindowM}
						unit="m"
						min={0.5}
						max={25}
						step={0.5}
						decimals={1}
					/>
				{/if}
				<NumericScrubber
					label="Min Total Gas"
					bind:value={workbench.saturationParams.mudGasMinTotal}
					unit="ppm"
					min={0}
					max={50000}
					step={100}
					decimals={0}
				/>
				<div
					class="space-y-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px] text-[var(--text-secondary)]"
				>
					<div class="flex flex-wrap items-center justify-between gap-1">
						<span class="font-semibold text-[var(--text-primary)]">
							{activeMudGasUsingAncillary
								? `Ancillary Peaks (${validAncillaryPeakCount})`
								: 'Haworth (1985) Log Curves'}
						</span>
						<div class="flex items-center gap-1">
							<button
								type="button"
								onclick={() => {
									workbench.singleWellStep = 'ancillary';
									workbench.ancillarySubTab = 'mud_gas';
								}}
								class="rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[9.5px] font-semibold text-[var(--text-secondary)] hover:bg-slate-100"
							>
								Edit Peaks
							</button>
							<button
								type="button"
								onclick={() => (workbench.crossplotTemplateOverride = 'mud-gas')}
								class="rounded-2xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-blue-700 hover:bg-blue-100"
							>
								Open Plot
							</button>
						</div>
					</div>
					{#if !activeMudGasUsingAncillary}
						<div class="flex flex-wrap gap-1 font-mono text-[9px]">
							{#each [
								['TG', mudGasDetection.hasTotalGas],
								['C1', Boolean(mudGasDetection.matched.c1)],
								['C2', Boolean(mudGasDetection.matched.c2)],
								['C3', Boolean(mudGasDetection.matched.c3)],
								[
									mudGasDetection.c4Mode === 'split' ? 'i/nC4' : 'C4',
									mudGasDetection.c4Mode !== 'none'
								],
								[
									mudGasDetection.c5Mode === 'split' ? 'i/nC5' : 'C5',
									mudGasDetection.c5Mode !== 'none'
								]
							] as [lbl, present]}
								<span
									class="rounded-2xs px-1 py-0.5 {present
										? 'bg-emerald-100 text-emerald-800'
										: 'bg-slate-200/70 text-slate-400 line-through'}"
								>
									{lbl}
								</span>
							{/each}
						</div>
						{#if mudGasSummary && mudGasSummary.validSamples > 0}
							<div class="grid grid-cols-3 gap-1 border-t border-[var(--border-hairline)] pt-1 font-mono text-[9px]">
								<div>
									<span class="text-[var(--text-muted)]">Wh</span>
									<span class="font-semibold text-[var(--text-primary)]">
										{mudGasSummary.medianWh != null ? `${mudGasSummary.medianWh.toFixed(1)}%` : '—'}
									</span>
								</div>
								<div>
									<span class="text-[var(--text-muted)]">Bh</span>
									<span class="font-semibold text-[var(--text-primary)]">
										{mudGasSummary.medianBh != null ? mudGasSummary.medianBh.toFixed(1) : '—'}
									</span>
								</div>
								<div>
									<span class="text-[var(--text-muted)]">Ch</span>
									<span class="font-semibold text-[var(--text-primary)]">
										{mudGasSummary.medianCh != null ? mudGasSummary.medianCh.toFixed(2) : '—'}
									</span>
								</div>
							</div>
							{#if mudGasSummary.gqrPassPct !== null}
								<div class="text-[9.5px] text-[var(--text-muted)]">
									GQR QC (0.8–1.2): <span class="mono-num font-semibold text-[var(--text-primary)]">{mudGasSummary.gqrPassPct.toFixed(0)}%</span> valid
								</div>
							{/if}
							<div class="flex flex-wrap gap-1 pt-0.5 text-[9px]">
								{#each [1, 2, 4, 3, 5, 6] as code}
									{@const cnt = mudGasSummary.classCounts[code] ?? 0}
									{#if cnt > 0}
										{@const meta = HAWORTH_CLASSES[code]}
										<span
											class="inline-flex items-center gap-1 rounded-2xs bg-[var(--bg-surface)] px-1 py-0.5 border border-[var(--border-hairline)]"
										>
											<span class="h-1.5 w-1.5 rounded-full" style="background:{meta.color}"></span>
											<span>{meta.shortLabel}: {cnt}</span>
										</span>
									{/if}
								{/each}
							</div>
						{/if}
						{#each mudGasDetection.warnings as mgWarn}
							<div class="rounded-2xs bg-amber-50 px-1.5 py-0.5 text-[9.5px] text-amber-900">
								{mgWarn}
							</div>
						{/each}
					{:else}
						<div class="text-[9.5px] text-[var(--text-muted)]">
							Projecting {validAncillaryPeakCount} PDF/ancillary peak{validAncillaryPeakCount === 1 ? '' : 's'} onto pay depths (intervals fill Top–Bot; point peaks use ±{workbench.saturationParams.mudGasPeakWindowM ?? 5} m).
						</div>
						<div class="flex flex-wrap gap-1 pt-0.5 text-[9px]">
							{#each [1, 2, 4, 3, 5, 6] as code}
								{@const cnt = ancillaryPeakClassCounts[code] ?? 0}
								{#if cnt > 0}
									{@const meta = HAWORTH_CLASSES[code]}
									<span
										class="inline-flex items-center gap-1 rounded-2xs bg-[var(--bg-surface)] px-1 py-0.5 border border-[var(--border-hairline)]"
									>
										<span class="h-1.5 w-1.5 rounded-full" style="background:{meta.color}"></span>
										<span>{meta.shortLabel}: {cnt}</span>
									</span>
								{/if}
							{/each}
						</div>
					{/if}
					{#if hasObmHoleSection}
						<div class="rounded-2xs bg-amber-50 px-1.5 py-0.5 text-[9.5px] text-amber-900">
							OBM/SBM detected in hole sections: heavier gases (C3–C5) can dissolve in base oil and bias Haworth ratios.
						</div>
					{/if}
				</div>
			{/if}

			{#if workbench.saturationParams.fluidTypingMethod !== 'none'}
				{#each satWarnings as w}
					<div class="rounded-xs bg-amber-50 px-1.5 py-1 text-[9.5px] text-amber-900">
						{w}
					</div>
				{/each}
				<NumericScrubber
					label="Pay {modelBasis.sw} Cutoff"
					bind:value={workbench.saturationParams.swPayCutoff}
					unit="v/v"
					min={0.1}
					max={0.95}
					step={0.05}
					decimals={2}
				/>
				<NumericScrubber
					label="Reservoir Min {modelBasis.phi}"
					bind:value={workbench.saturationParams.phitCutoff}
					unit="v/v"
					min={0.01}
					max={0.2}
					step={0.01}
					decimals={2}
				/>
				<NumericScrubber
					label="Reservoir Max Vsh"
					bind:value={workbench.saturationParams.vshCutoff}
					unit="v/v"
					min={0.1}
					max={0.8}
					step={0.05}
					decimals={2}
				/>

				<div
					class="my-1 rounded-xs border border-blue-200 bg-blue-50/70 px-2 py-1 text-[10.5px]"
				>
					<label
						class="flex cursor-pointer items-center justify-between gap-2 font-medium text-blue-950"
					>
						<span class="flex items-center gap-1.5">
							<input
								type="checkbox"
								bind:checked={workbench.saturationParams.enforceSegregation}
								onchange={() => executeSaturation(false)}
								class="h-3.5 w-3.5 rounded-xs border-blue-400 text-blue-700"
							/>
							<span>Enforce Gravity Segregation</span>
						</span>
						<span
							class="rounded-2xs bg-blue-100 px-1 py-0.5 font-mono text-[9px] font-bold text-blue-800"
						>
							Gas above Oil
						</span>
					</label>
				</div>

				<div
					class="my-1 rounded-xs border border-amber-200 bg-amber-50/70 px-2 py-1 text-[10.5px]"
				>
					<label
						class="flex cursor-pointer items-center justify-between gap-2 font-medium text-amber-950"
					>
						<span class="flex items-center gap-1.5">
							<input
								type="checkbox"
								bind:checked={workbench.saturationParams.allowUnconfirmed}
								onchange={() => executeSaturation(false)}
								class="h-3.5 w-3.5 rounded-xs border-amber-400 text-amber-700"
							/>
							<span>Cater for Unconfirmed HC</span>
						</span>
						<span
							class="rounded-2xs bg-amber-100 px-1 py-0.5 font-mono text-[9px] font-bold text-amber-800"
						>
							Buffer Zone
						</span>
					</label>
				</div>

				<div
					class="my-1 space-y-1 rounded-xs border border-slate-200 bg-slate-50/80 px-2 py-1 text-[10.5px]"
				>
					<label
						class="flex cursor-pointer items-center justify-between gap-2 font-medium text-slate-800"
						title="Dual-Water / Waxman-Smits physical constraint: hydrocarbons cannot displace immobile clay-bound water (SWT >= SWB = 1 - PHIE/PHIT), conserving HCPV across Total and Effective bases"
					>
						<span class="flex items-center gap-1.5">
							<input
								type="checkbox"
								bind:checked={workbench.saturationParams.enforceSwbFloor}
								onchange={() => executeSaturation(false)}
								class="h-3.5 w-3.5 rounded-xs border-slate-400 text-slate-700"
							/>
							<span>Enforce CBW Floor (SWT &ge; SWB)</span>
						</span>
						<span
							class="rounded-2xs bg-slate-200 px-1 py-0.5 font-mono text-[9px] font-bold text-slate-700"
						>
							HCPV Safe
						</span>
					</label>
					<label
						class="flex cursor-pointer items-center justify-between gap-2 font-medium text-slate-800"
						title="Exclude organic-rich source rock shales (SOURCE_ROCK_FLAG=1 or high-TOC shale) from conventional reservoir/HC fluid typing so seals are not flagged as pay"
					>
						<span class="flex items-center gap-1.5">
							<input
								type="checkbox"
								bind:checked={workbench.saturationParams.excludeSourceRockPay}
								onchange={() => executeSaturation(false)}
								class="h-3.5 w-3.5 rounded-xs border-slate-400 text-slate-700"
							/>
							<span>Exclude Source Rock from Pay Typing</span>
						</span>
						<span
							class="rounded-2xs bg-slate-200 px-1 py-0.5 font-mono text-[9px] font-bold text-slate-700"
						>
							Non-Res
						</span>
					</label>
				</div>

				{#if fluidSummary}
					<div
						class="mt-1 space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px]"
					>
						<div class="flex items-center justify-between">
							<span class="font-semibold text-[var(--text-primary)]"
								>Fluid Pay Samples:</span
							>
							<span class="font-mono text-[9.5px]">
								<span class="font-bold text-red-600"
									>Gas: {fluidSummary.gasCount}</span
								>
								|
								<span class="font-bold text-emerald-600"
									>Oil: {fluidSummary.oilCount}</span
								>
								{#if fluidSummary.uncCount > 0}
									| <span class="font-bold text-amber-600"
										>Unc: {fluidSummary.uncCount}</span
									>
								{/if}
								|
								<span class="font-bold text-blue-600"
									>Water: {fluidSummary.waterCount}</span
								>
								|
								<span class="text-[var(--text-muted)]"
									>Non-Pay: {fluidSummary.nonPayCount}</span
								>
							</span>
						</div>
						{#if detectedContacts.length > 0}
							<div class="border-t border-[var(--border-hairline)] pt-1 text-[9.5px]">
								<span class="font-medium text-[var(--text-secondary)]"
									>Contacts:
								</span>
								{#each detectedContacts as c}
									<span
										class="rounded-2xs mr-1 inline-block bg-slate-200/80 px-1 py-0.5 font-mono font-bold text-slate-800"
									>
										{c.contact_type}: {c.depth.toFixed(1)}m
									</span>
								{/each}
							</div>
						{/if}
					</div>
				{/if}
			{/if}
		</ParameterSection>

		<ParameterSection
			title="Flushed Zone & Bulk Volumes (Sxo)"
			badge={wellData.flushedZoneQc
				? wellData.flushedZoneQc.tier_counts.obm > 0 &&
					wellData.flushedZoneQc.tier_counts.rxo === 0 &&
					wellData.flushedZoneQc.tier_counts.poupon === 0
					? 'OBM · Total HC'
					: wellData.flushedZoneQc.tier_counts.rxo > 0
						? `Rxo (${wellData.flushedZoneQc.rxo_curve ?? 'T1'})`
						: `Sw^${(workbench.saturationParams.flushExponent ?? 0.2).toFixed(2)}`
				: 'Bulk Vol'}
			defaultOpen={false}
		>
			{@const availableRxo = ['RXO', 'RXOZ', 'MSFL', 'RXO_EST', 'RMLL', 'MLL', 'MCFL', 'RS', 'RSHAL', 'RSHA', 'LLS', 'SFL', 'RLA1'].filter(
				(c) => (wellData.curves[c]?.length ?? 0) > 0
			)}
			<div class="space-y-2">
				<div class="flex items-center justify-between gap-1.5">
					<span class="text-[10px] text-[var(--text-muted)]">
						Partitions pore space into Bound Water, Effective Water, Residual &amp; Movable HC (collapses to Total HC in OBM).
					</span>
					<button
						type="button"
						onclick={() => (workbench.crossplotTemplateOverride = 'bulk-vol-qc')}
						class="rounded-2xs shrink-0 border border-emerald-300 bg-emerald-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-emerald-800 hover:bg-emerald-100"
						title="Open right-pane Buckles Plot & Flushed-Zone Mobility QC"
					>
						Bulk Vol QC ↗
					</button>
				</div>
				<div class="flex flex-col gap-1">
					<label
						for="sat-rxo-curve"
						class="text-[10.5px] font-medium text-[var(--text-secondary)]"
					>
						Shallow Resistivity (Rxo) Source
					</label>
					<select
						id="sat-rxo-curve"
						bind:value={workbench.saturationParams.rxoCurve}
						class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px] font-medium text-[var(--text-primary)]"
					>
						<option value="">
							Auto ({availableRxo.length > 0 ? availableRxo[0] : 'No Rxo — Sw^c fallback'})
						</option>
						{#each availableRxo as c (c)}
							<option value={c}>{c}</option>
						{/each}
						<option value="NONE">Disable Rxo (Force Poupon Sw^c)</option>
					</select>
				</div>
				<NumericScrubber
					label="Poupon Flush Exponent (c in Sxo = Swe^c)"
					bind:value={workbench.saturationParams.flushExponent}
					min={0.05}
					max={0.5}
					step={0.01}
					decimals={2}
				/>
			</div>
		</ParameterSection>

		<ParameterSection
			title="Manual Overrides (Fluid Type & {modelBasis.sw})"
			badge={(workbench.saturationParams.manualOverrides?.length ?? 0) > 0
				? workbench.saturationParams.bypassManualOverrides
					? `Bypassed (${workbench.saturationParams.manualOverrides?.length ?? 0})`
					: `${workbench.saturationParams.manualOverrides?.filter((o) => o.enabled !== false).length ?? 0} Active`
				: 'None'}
		>
			<div class="space-y-2">
				<!-- Quick Actions Bar -->
				<div class="flex flex-wrap items-center gap-1.5">
					<button
						type="button"
						onclick={forceWaterLegBelowContact}
						title="Force 100% Water below detected contact or FWL"
						class="rounded-xs border border-blue-300 bg-blue-50/80 px-2 py-1 text-[10.5px] font-semibold text-blue-800 hover:bg-blue-100/80"
					>
						+ Force Water Leg
					</button>

					{#if brushedDepthBounds}
						<button
							type="button"
							onclick={() => addManualOverride()}
							title="Create an override across the currently brushed depth interval ({depthFromMeters(
								brushedDepthBounds.min,
								depthDisplay.unit
							).toFixed(1)}–{depthFromMeters(
								brushedDepthBounds.max,
								depthDisplay.unit
							).toFixed(1)} {depthDisplay.unit})"
							class="rounded-xs border border-indigo-300 bg-indigo-50/80 px-2 py-1 text-[10.5px] font-semibold text-indigo-800 hover:bg-indigo-100/80"
						>
							+ Override Brushed
						</button>
					{:else}
						<button
							type="button"
							onclick={() => addManualOverride()}
							title="Add a new custom depth interval override"
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10.5px] font-medium text-[var(--text-primary)] hover:border-[var(--border-focus)]"
						>
							+ Add Interval
						</button>
					{/if}

					{#if (workbench.saturationParams.manualOverrides?.length ?? 0) > 0}
						<button
							type="button"
							onclick={() => {
								workbench.saturationParams.bypassManualOverrides =
									!workbench.saturationParams.bypassManualOverrides;
								syncOverridesToWell(workbench.saturationParams.manualOverrides ?? []);
								executeSaturation(false);
							}}
							title={workbench.saturationParams.bypassManualOverrides
								? 'Manual overrides are bypassed (turned off). Click to re-enable.'
								: 'Temporarily turn off all manual fluid/Sw overrides without deleting them'}
							class="rounded-xs border px-2 py-1 text-[10px] font-semibold transition-colors {workbench
								.saturationParams.bypassManualOverrides
								? 'border-amber-400 bg-amber-100 text-amber-900'
								: 'border-[var(--border-hairline)] bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							{workbench.saturationParams.bypassManualOverrides ? '○ Overrides Off' : '✓ Overrides On'}
						</button>
						{#if confirmClearOverrides}
							<span class="ml-auto inline-flex items-center gap-1">
								<button
									type="button"
									onclick={clearAllOverrides}
									class="rounded-xs border border-red-400 bg-red-600 px-1.5 py-0.5 text-[10px] font-semibold text-white hover:bg-red-700"
								>
									Confirm Clear?
								</button>
								<button
									type="button"
									onclick={() => (confirmClearOverrides = false)}
									title="Cancel"
									class="rounded-xs px-1 py-0.5 text-[10px] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
								>
									✕
								</button>
							</span>
						{:else}
							<button
								type="button"
								onclick={armConfirmClearOverrides}
								title="Clear all manual overrides"
								class="ml-auto text-[10px] font-medium text-red-600 hover:underline"
							>
								Clear All
							</button>
						{/if}
					{/if}
				</div>

				{#if workbench.saturationParams.bypassManualOverrides && (workbench.saturationParams.manualOverrides?.length ?? 0) > 0}
					<div
						class="rounded-xs border border-amber-300 bg-amber-50 px-2 py-1 text-[9.5px] font-medium text-amber-900"
					>
						Overrides are currently bypassed — click <strong>Overrides Off</strong> above to re-apply them.
					</div>
				{:else if satOverrideDiagnostics.overlapCount > 0 || satOverrideDiagnostics.outOfRangeCount > 0}
					<div
						class="flex flex-wrap items-center gap-x-2 gap-y-0.5 rounded-xs border border-amber-300 bg-amber-50/80 px-2 py-1 text-[9.5px] text-amber-900"
					>
						{#if satOverrideDiagnostics.overlapCount > 0}
							<span>
								⚠ {satOverrideDiagnostics.overlapCount} overlapping intervals (lower/narrower row wins)
							</span>
						{/if}
						{#if satOverrideDiagnostics.outOfRangeCount > 0}
							<span>
								⚠ {satOverrideDiagnostics.outOfRangeCount} outside well depth range
							</span>
						{/if}
					</div>
				{/if}

				<!-- Overrides Table -->
				{#if (workbench.saturationParams.manualOverrides?.length ?? 0) === 0}
					<div
						class="rounded-xs border border-dashed border-[var(--border-hairline)] bg-[var(--bg-app)] p-2 text-center text-[10.5px] text-[var(--text-muted)]"
					>
						No manual overrides applied. Use buttons above to sculpt fluid phases or
						clamp water saturation across intervals.
					</div>
				{:else}
					<div
						bind:this={overrideTableContainer}
						class="max-h-60 overflow-x-auto overflow-y-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] transition-opacity {workbench
							.saturationParams.bypassManualOverrides
							? 'opacity-50'
							: ''}"
					>
						<table class="w-full border-collapse text-left text-[10px]">
							<thead
								class="sticky top-0 z-10 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] shadow-2xs"
							>
								<tr>
									<th class="w-6 px-1.5 py-1 text-center">
										<input
											type="checkbox"
											checked={allOverridesActive}
											onchange={(e) =>
												toggleAllOverrides(e.currentTarget.checked)}
											title="Toggle all overrides"
											class="rounded-2xs h-3 w-3 text-[var(--accent-primary)]"
										/>
									</th>
									<th
										class="px-1.5 py-1 font-semibold whitespace-nowrap"
										title="Automatically sorted shallow to deep (broader intervals first, narrower sub-intervals win)"
									>
										↑ Depth ({depthDisplay.unit})
									</th>
									<th class="px-1 py-1 font-semibold whitespace-nowrap"
										>Fluid Phase</th
									>
									<th class="px-1 py-1 font-semibold whitespace-nowrap"
										>{modelBasis.sw} Action</th
									>
									<th
										class="w-6 px-1 py-1 text-center font-semibold"
										title="Notes">💬</th
									>
									<th
										class="w-6 px-1 py-1 text-center font-semibold"
										title="Delete">×</th
									>
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each workbench.saturationParams.manualOverrides ?? [] as ov (ov.id)}
									{@const isOverlap = satOverrideDiagnostics.overlappingIds.has(ov.id)}
									{@const isOutOfRange = satOverrideDiagnostics.outOfRangeIds.has(ov.id)}
									{@const isCursorMatch = cursorSatOverrideId === ov.id}
									{@const isFlashed = recentlyMovedOverrideId === ov.id}
									{@const zoneName = findZoneForInterval(ov.top, ov.bottom, wellData.tops)}
									{@const thicknessLabel = formatIntervalThickness(ov.top, ov.bottom, depthDisplay.unit)}
									<tr
										data-override-id={ov.id}
										class="transition-colors hover:bg-slate-500/5 {ov.enabled ===
										false
											? 'bg-slate-100/50 line-through opacity-50'
											: isFlashed
												? 'bg-amber-100/70'
												: isCursorMatch
													? 'bg-indigo-50/75 shadow-[inset_2px_0_0_#4f46e5]'
													: 'bg-[var(--bg-surface)]'}"
									>
										<td class="px-1.5 py-1 text-center align-top">
											<input
												type="checkbox"
												checked={ov.enabled !== false}
												onchange={() => toggleManualOverride(ov.id)}
												title="Enable/disable override"
												class="rounded-2xs mt-0.5 h-3 w-3 text-[var(--accent-primary)]"
											/>
										</td>
										<td class="px-1 py-1 whitespace-nowrap">
											<div class="flex items-center gap-0.5">
												<input
													type="number"
													step="0.5"
													value={Number(
														depthFromMeters(
															ov.top,
															depthDisplay.unit
														).toFixed(2)
													)}
													onchange={(e) => {
														const v = Number(e.currentTarget.value);
														if (Number.isFinite(v)) {
															updateManualOverride(ov.id, {
																top: Number(
																	depthToMeters(
																		v,
																		depthDisplay.unit
																	).toFixed(3)
																)
															});
														}
													}}
													title="Top Depth ({depthDisplay.unit})"
													class="mono-num rounded-2xs h-5 w-14 border border-[var(--border-hairline)] bg-[var(--bg-app)] px-0.5 text-right text-[9.5px] font-semibold"
												/>
												<span class="text-[9px] text-[var(--text-muted)]"
													>-</span
												>
												<input
													type="number"
													step="0.5"
													value={Number(
														depthFromMeters(
															ov.bottom,
															depthDisplay.unit
														).toFixed(2)
													)}
													onchange={(e) => {
														const v = Number(e.currentTarget.value);
														if (Number.isFinite(v)) {
															updateManualOverride(ov.id, {
																bottom: Number(
																	depthToMeters(
																		v,
																		depthDisplay.unit
																	).toFixed(3)
																)
															});
														}
													}}
													title="Bottom Depth ({depthDisplay.unit})"
													class="mono-num rounded-2xs h-5 w-14 border border-[var(--border-hairline)] bg-[var(--bg-app)] px-0.5 text-right text-[9.5px] font-semibold"
												/>
												<button
													type="button"
													onclick={() => workbench.zoomToDepthInterval(ov.top, ov.bottom)}
													title="Zoom well log to this interval"
													class="rounded-2xs ml-0.5 px-0.5 text-[10px] leading-none text-[var(--text-muted)] hover:bg-indigo-100 hover:text-indigo-700"
												>
													⌖
												</button>
											</div>
											<div class="mt-0.5 flex items-center gap-1 text-[8.5px] text-[var(--text-muted)]">
												<span class="mono-num">{thicknessLabel}</span>
												{#if zoneName}
													<span class="max-w-[74px] truncate" title="Zone: {zoneName}">
														· {zoneName}
													</span>
												{/if}
												{#if isOverlap}
													<span
														class="rounded-2xs bg-amber-100 px-1 font-semibold text-amber-800"
														title="Overlaps another enabled override — lower/narrower row takes precedence"
													>
														⚠ overlap
													</span>
												{/if}
												{#if isOutOfRange}
													<span
														class="rounded-2xs bg-red-100 px-1 font-semibold text-red-700"
														title="Interval falls outside the well's logged depth range"
													>
														⚠ range
													</span>
												{/if}
											</div>
										</td>
										<td class="px-1 py-1 align-top">
											<select
												value={ov.fluidType ?? 'AUTO'}
												onchange={(e) =>
													updateManualOverride(ov.id, {
														fluidType: e.currentTarget.value as any
													})}
												class="rounded-2xs h-5.5 w-full border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[9.5px] font-semibold text-[var(--text-primary)]"
											>
												<option value="AUTO">AUTO</option>
												<option value="GAS">🔴 GAS</option>
												<option value="OIL">🟢 OIL</option>
												<option value="WATER">🔵 WATER</option>
												<option value="UNCONFIRMED">🟡 UNC</option>
												<option value="NON_RESERVOIR">⚪ NON_RES</option>
											</select>
										</td>
										<td class="px-1 py-1 align-top">
											<div class="flex items-center gap-1">
												<select
													value={ov.swtMode ?? 'keep'}
													onchange={(e) =>
														updateManualOverride(ov.id, {
															swtMode: e.currentTarget.value as any
														})}
													class="rounded-2xs h-5.5 min-w-[65px] flex-1 border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[9.5px] font-semibold text-[var(--text-primary)]"
												>
													<option value="keep">Keep</option>
													<option value="force_water_leg"
														>Water (1.0)</option
													>
													<option value="fixed_value">Fixed</option>
													<option value="cap_max">Cap Max</option>
													<option value="floor_min">Floor Min</option>
												</select>
												{#if ov.swtMode === 'fixed_value' || ov.swtMode === 'cap_max' || ov.swtMode === 'floor_min'}
													<input
														type="number"
														min="0"
														max="1"
														step="0.01"
														value={ov.swtValue ?? 1.0}
														onchange={(e) =>
															updateManualOverride(ov.id, {
																swtValue: Number(
																	e.currentTarget.value
																)
															})}
														title="Target {modelBasis.sw} value (0 - 1), on the active model's native basis"
														class="mono-num rounded-2xs h-5.5 w-11 border border-[var(--border-hairline)] bg-[var(--bg-app)] px-0.5 text-right text-[9.5px] font-bold text-[var(--accent-primary)]"
													/>
												{/if}
											</div>
										</td>
										<td class="px-1 py-1 text-center align-top">
											<button
												type="button"
												onclick={() => toggleNoteRow(ov.id)}
												title={ov.comment
													? `Comment: ${ov.comment}`
													: 'Add note/reason'}
												class="rounded-2xs p-0.5 text-[10px] hover:bg-slate-200/60 {ov.comment
													? 'font-bold text-indigo-600'
													: 'text-[var(--text-muted)] hover:text-[var(--text-secondary)]'}"
											>
												{ov.comment ? '💬' : '✏️'}
											</button>
										</td>
										<td class="px-1 py-1 text-center align-top">
											<button
												type="button"
												onclick={() => removeManualOverride(ov.id)}
												title="Delete override"
												class="rounded-2xs p-0.5 text-xs font-bold text-[var(--text-muted)] hover:bg-red-50 hover:text-red-600"
											>
												×
											</button>
										</td>
									</tr>
									{#if expandedOverrideNotes[ov.id]}
										<tr
											class="border-b border-[var(--border-hairline)] bg-indigo-50/20"
										>
											<td colspan="6" class="px-2 py-1">
												<div class="flex items-center gap-1.5 text-[9.5px]">
													<span
														class="font-medium text-[var(--text-muted)]"
														>Reason:</span
													>
													<input
														type="text"
														placeholder="Optional comment/reason (e.g. tight streak, low gas peak, known water leg)..."
														value={ov.comment ?? ''}
														onchange={(e) =>
															updateManualOverride(
																ov.id,
																{ comment: e.currentTarget.value },
																{ recompute: false }
															)}
														class="rounded-2xs h-5 flex-1 border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[9.5px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)]"
													/>
												</div>
											</td>
										</tr>
									{/if}
								{/each}
							</tbody>
						</table>
					</div>
				{/if}
			</div>
		</ParameterSection>

		<ParameterSection
			title="Electrical Constants & Pickett Plot"
			badge={workbench.saturationParams.useZoneElectrical && activeElectricalZonesSummary.zones.length > 0
				? `${activeElectricalZonesSummary.zones.length} Zone${activeElectricalZonesSummary.zones.length === 1 ? '' : 's'} Active`
				: 'Live Pickett Line'}
		>
			<div class="mb-1.5 space-y-1">
				<div class="flex items-center justify-between gap-2">
					<label
						class="flex cursor-pointer items-center gap-1.5 text-[10.5px] font-medium text-[var(--text-primary)]"
					>
						<input
							type="checkbox"
							bind:checked={workbench.saturationParams.useZoneElectrical}
							onchange={() => executeSaturation(false)}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>Use Project Zone Electrical (a, m, n)</span>
					</label>
					<button
						type="button"
						onclick={() => {
							workbench.singleWellStep = 'ancillary';
							workbench.ancillarySubTab = 'electrical';
						}}
						class="shrink-0 text-[9.5px] font-semibold text-indigo-700 hover:underline dark:text-indigo-400"
					>
						Edit Electrical →
					</button>
				</div>

				{#if workbench.saturationParams.useZoneElectrical && activeElectricalZonesSummary.zones.length > 0}
					<div
						class="rounded-xs border border-indigo-200 bg-indigo-50/75 px-2 py-1.5 text-[9.5px] text-indigo-950 dark:border-indigo-800 dark:bg-indigo-950/30 dark:text-indigo-100"
					>
						<div class="mb-1 flex items-center justify-between font-semibold">
							<span>
								Active Zone Electrical ({activeElectricalZonesSummary.matchedRows}/{activeElectricalZonesSummary.totalRows} rows)
							</span>
							{#if activeElectricalZonesSummary.allCovered}
								<span class="rounded-2xs bg-indigo-100 px-1 py-0.5 text-[8.5px] text-indigo-800 dark:bg-indigo-900 dark:text-indigo-200">
									100% covered
								</span>
							{/if}
						</div>
						<div class="space-y-0.5">
							{#each activeElectricalZonesSummary.zones as ez (ez.zoneName)}
								<div class="flex items-center justify-between gap-1.5">
									<span class="truncate font-medium">
										{ez.zoneName}
										{#if ez.mMode !== 'constant'}
											<span class="text-[8.5px] opacity-75">({ez.mMode})</span>
										{/if}
									</span>
									<span class="mono-num shrink-0">
										a={ez.a.toFixed(2)} · <strong>m={ez.mP50.toFixed(2)}</strong> · <strong>n={ez.n.toFixed(2)}</strong>
									</span>
								</div>
							{/each}
							{#if activeElectricalZonesSummary.fallbackRows > 0}
								<div class="flex items-center justify-between gap-1.5 border-t border-amber-300/80 pt-0.5 text-amber-900 dark:text-amber-200">
									<span>
										Unset ({activeElectricalZonesSummary.fallbackRows} rows{#if activeElectricalZonesSummary.untaggedZones.length > 0}: {activeElectricalZonesSummary.untaggedZones.slice(0, 3).join(', ')}{activeElectricalZonesSummary.untaggedZones.length > 3 ? '…' : ''}{/if})
									</span>
									<span class="mono-num shrink-0 font-semibold">
										{(workbench.saturationParams.electricalFallbackMode ?? 'auto') === 'correlation' ||
										((workbench.saturationParams.electricalFallbackMode ?? 'auto') === 'auto' && workbench.saturationParams.applyContinuousM)
											? workbench.saturationParams.continuousMModel
											: `m=${workbench.saturationParams.m.toFixed(2)}, n=${workbench.saturationParams.n.toFixed(2)}`}
									</span>
								</div>
							{/if}
						</div>
					</div>
					{#if activeElectricalZonesSummary.fallbackRows > 0}
						<div class="grid grid-cols-[1fr_135px] items-center gap-x-2 py-0.5">
							<span
								class="text-[10.5px] font-medium text-[var(--text-secondary)]"
								title="How unset/untagged zones resolve m and n: Constant uses the scrubbers below; Correlation evaluates the selected continuous m(Φ) model + fallback n."
							>
								Unset Zones
							</span>
							<select
								bind:value={workbench.saturationParams.electricalFallbackMode}
								onchange={() => executeSaturation(false)}
								class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-[10.5px] font-medium text-[var(--text-primary)]"
							>
								<option value="auto">Auto (Follows m(Φ) toggle)</option>
								<option value="constant">Fallback Constant (a, m, n)</option>
								<option value="correlation">Continuous m(Φ) Correlation</option>
							</select>
						</div>
					{/if}
				{/if}
			</div>

			<NumericScrubber
				label={workbench.saturationParams.useZoneElectrical && activeElectricalZonesSummary.zones.length > 0
					? 'Fallback Tortuosity (a)'
					: 'Tortuosity Factor (a)'}
				bind:value={workbench.saturationParams.a}
				min={0.4}
				max={2.5}
				step={0.05}
			/>
			<NumericScrubber
				label={workbench.saturationParams.useZoneElectrical && activeElectricalZonesSummary.zones.length > 0
					? 'Fallback Cementation (m)'
					: 'Cementation Exp (m)'}
				bind:value={workbench.saturationParams.m}
				min={1.1}
				max={3.5}
				step={0.02}
			/>
			<NumericScrubber
				label={workbench.saturationParams.useZoneElectrical && activeElectricalZonesSummary.zones.length > 0
					? 'Fallback Saturation (n)'
					: 'Saturation Exp (n)'}
				bind:value={workbench.saturationParams.n}
				min={1.1}
				max={4.5}
				step={0.02}
			/>
			<NumericScrubber
				label={workbench.saturationParams.rwMode === 'pickett'
					? 'Pickett Rw (Active)'
					: 'Pickett Line Rw'}
				bind:value={workbench.saturationParams.rwPickett}
				unit="ohm.m"
				min={0.005}
				max={2.0}
				step={0.005}
				decimals={3}
			/>
		</ParameterSection>

		<!-- Water-Leg Calibration & Porosity-Dependent Empirical Models -->
		<ParameterSection
			title="Cementation Exponent m(Φ) Models"
			badge={workbench.saturationParams.applyContinuousM
				? activeEmpiricalMeta
					? `${activeEmpiricalMeta.shortLabel} Continuous`
					: 'Calibrated Continuous'
				: activeEmpiricalMeta
					? `${activeEmpiricalMeta.shortLabel} (Avg ${activeEmpiricalAvgM})`
					: workbench.saturationParams.waterLegCalibratedM
						? `Calibrated m = ${workbench.saturationParams.waterLegCalibratedM}`
						: 'Water Leg / Empirical'}
		>
			<div class="space-y-2 text-xs">
				<label class="block space-y-1">
					<span class="block text-[10px] text-[var(--text-muted)]"
						>m(Φ) Determination Model</span
					>
					<select
						class="w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[11px] text-[var(--text-primary)] focus:outline-hidden"
						bind:value={workbench.saturationParams.continuousMModel}
					>
						<optgroup label="Data-Driven">
							<option value="calibrated"
								>Water-Leg Linear Calibration (m = a·Φ + b)</option
							>
							<option value="curve">External Continuous m(z) Log Curve (M_LOG / Dielectric / NMR)</option>
						</optgroup>
						<optgroup label="Sandstone / Clastic (a = 1.0)">
							{#each SANDSTONE_M_MODEL_IDS as id}
								<option value={id}>{EMPIRICAL_M_MODELS[id].optionLabel}</option>
							{/each}
						</optgroup>
						<optgroup label="Carbonate (a = 1.0)">
							{#each CARBONATE_M_MODEL_IDS as id}
								<option value={id}>{EMPIRICAL_M_MODELS[id].optionLabel}</option>
							{/each}
						</optgroup>
					</select>
				</label>

				{#if workbench.saturationParams.continuousMModel === 'calibrated'}
					<div class="flex items-center justify-between gap-1 pt-0.5">
						<span class="text-[11px] font-medium text-[var(--text-secondary)]"
							>Interval</span
						>
						<div
							class="flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[10px]"
						>
							<button
								type="button"
								class="rounded-xs px-2 py-0.5 font-medium transition-colors {workbench
									.saturationParams.waterLegIntervalMode === 'zone'
									? 'bg-blue-600 text-white'
									: 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'}"
								onclick={() =>
									(workbench.saturationParams.waterLegIntervalMode = 'zone')}
							>
								By Zone
							</button>
							<button
								type="button"
								class="rounded-xs px-2 py-0.5 font-medium transition-colors {workbench
									.saturationParams.waterLegIntervalMode === 'depth'
									? 'bg-blue-600 text-white'
									: 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'}"
								onclick={() =>
									(workbench.saturationParams.waterLegIntervalMode = 'depth')}
							>
								By Depth MD
							</button>
						</div>
					</div>

					{#if workbench.saturationParams.waterLegIntervalMode === 'zone'}
						<label class="block space-y-1">
							<span class="block text-[10px] text-[var(--text-muted)]"
								>Water-Bearing Zone / Formation</span
							>
							<select
								class="w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[11px] text-[var(--text-primary)] focus:outline-hidden"
								bind:value={workbench.saturationParams.waterLegSelectedZone}
							>
								<option value={null}>-- Automatic (Below FWL or Filtered) --</option
								>
								{#each availableZoneNames as zName}
									<option value={zName}>{zName}</option>
								{/each}
							</select>
						</label>
					{:else}
						<div class="grid grid-cols-2 gap-1.5">
							<label class="block">
								<span class="block text-[10px] text-[var(--text-muted)]"
									>Top Depth ({depthDisplay.unit})</span
								>
								<input
									type="number"
									step="0.5"
									class="w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] text-[var(--text-primary)]"
									placeholder="e.g. 3400"
									bind:value={workbench.saturationParams.waterLegTopDepth}
								/>
							</label>
							<label class="block">
								<span class="block text-[10px] text-[var(--text-muted)]"
									>Bottom Depth ({depthDisplay.unit})</span
								>
								<input
									type="number"
									step="0.5"
									class="w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] text-[var(--text-primary)]"
									placeholder="e.g. 3600"
									bind:value={workbench.saturationParams.waterLegBottomDepth}
								/>
							</label>
						</div>
					{/if}

					<div class="grid grid-cols-2 gap-1.5 pt-1">
						<label class="block">
							<span class="block text-[10px] text-[var(--text-muted)]"
								>Inversion Model</span
							>
							<select
								class="w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[11px] text-[var(--text-primary)]"
								bind:value={workbench.saturationParams.waterLegMethod}
							>
								<option value="archie">Archie (Clean)</option>
								<option value="indonesian">Indonesian (Shaly)</option>
								<option value="dual_water">Dual Water (m0)</option>
							</select>
						</label>
						<label class="block">
							<span class="block text-[10px] text-[var(--text-muted)]"
								>Max Clean Vsh Cutoff</span
							>
							<input
								type="number"
								step="0.05"
								min="0.05"
								max="0.8"
								class="w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[11px] text-[var(--text-primary)]"
								bind:value={workbench.saturationParams.waterLegVshCutoff}
							/>
						</label>
					</div>

					<!-- Calibrated live metrics display -->
					<div
						class="rounded-xs border border-blue-200/60 bg-blue-50/40 p-2 text-[11px] dark:border-blue-900/60 dark:bg-blue-950/20"
					>
						<div class="flex items-center justify-between text-[11px]">
							<span class="font-medium text-blue-900 dark:text-blue-300">
								Calibrated Mean m:
								{#if waterLegCalibResult.validCount > 0}
									<span
										class="text-[10px] font-normal text-blue-700/80 dark:text-blue-300/80"
										>({waterLegCalibResult.validCount} pts)</span
									>
								{/if}
							</span>
							<span class="mono-num font-bold text-blue-900 dark:text-blue-200"
								>{waterLegCalibResult.validCount > 0
									? waterLegCalibResult.meanM.toFixed(3)
									: '—'}</span
							>
						</div>
						{#if waterLegCalibResult.validCount > 0}
							<div
								class="mt-0.5 flex items-center justify-between text-[10.5px] text-[var(--text-secondary)]"
							>
								<span
									>Trend Fit{#if waterLegCalibResult.r2 > 0}
										(R² = {waterLegCalibResult.r2.toFixed(2)}){/if}:</span
								>
								<span class="mono-num text-[10px]"
									>m = {waterLegCalibResult.slope >= 0
										? '+'
										: ''}{waterLegCalibResult.slope.toFixed(2)}·Φ + {waterLegCalibResult.intercept.toFixed(
										2
									)}</span
								>
							</div>
						{:else}
							<div class="mt-1 text-[10px] text-amber-600 dark:text-amber-400">
								No water-leg samples found in interval (check depth/zone range or
								Vsh cutoff).
							</div>
						{/if}
					</div>

					<div class="flex gap-1.5 pt-1">
						<button
							type="button"
							class="flex-1 rounded-xs border border-blue-500/40 bg-blue-600 px-2 py-1 text-[11px] font-medium text-white shadow-xs hover:bg-blue-700 disabled:opacity-40"
							disabled={waterLegCalibResult.validCount === 0}
							onclick={() => {
								if (waterLegCalibResult.validCount > 0) {
									workbench.saturationParams.m = waterLegCalibResult.meanM;
									workbench.saturationParams.waterLegCalibratedM =
										waterLegCalibResult.meanM;
									workbench.saturationParams.waterLegFitSlope =
										waterLegCalibResult.slope;
									workbench.saturationParams.waterLegFitIntercept =
										waterLegCalibResult.intercept;
								}
							}}
						>
							Apply Calibrated m ({waterLegCalibResult.validCount > 0
								? waterLegCalibResult.meanM
								: 2.0})
						</button>
					</div>
					{#if workbench.projectId && waterLegCalibResult.validCount > 0}
						<div class="flex flex-wrap items-center gap-1 pt-0.5 text-[9.5px]">
							<select
								bind:value={wlSaveZoneTarget}
								class="h-5 min-w-0 flex-1 rounded-2xs border border-indigo-300 bg-[var(--bg-app)] px-1 text-[9.5px] text-[var(--text-primary)]"
							>
								<option value="">
									{workbench.saturationParams.waterLegSelectedZone || availableZoneNames[0] || 'Select zone...'}
								</option>
								{#each availableZoneNames as zn}
									<option value={zn}>{zn}</option>
								{/each}
							</select>
							<button
								type="button"
								disabled={wlSaveZoneBusy}
								onclick={() => saveWaterLegMToZoneElectrical(false)}
								class="rounded-2xs bg-indigo-600 px-1.5 py-0.5 text-[9px] font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
								title="Save calibrated mean m as constant for this zone in Project Electrical Zones"
							>
								Save m to Zone
							</button>
							<button
								type="button"
								disabled={wlSaveZoneBusy}
								onclick={() => saveWaterLegMToZoneElectrical(true)}
								class="rounded-2xs border border-indigo-400 bg-indigo-50 px-1.5 py-0.5 text-[9px] font-semibold text-indigo-800 hover:bg-indigo-100 disabled:opacity-50"
								title="Save calibrated linear m(Φ) = slope·Φ + intercept for this zone"
							>
								Save m(Φ)
							</button>
						</div>
						{#if wlSaveZoneMsg}
							<p class="text-[9.5px] font-medium text-emerald-700 dark:text-emerald-300">{wlSaveZoneMsg}</p>
						{/if}
					{/if}
				{:else if workbench.saturationParams.continuousMModel === 'curve'}
					<div class="space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2 text-[10px]">
						<span class="block font-medium text-[var(--text-secondary)]">
							External m(z) Curve (Dielectric / NMR / Service-Company M_LOG)
						</span>
						<input
							type="text"
							placeholder="Auto (M_LOG, M_DIEL, M_NMR)"
							bind:value={workbench.saturationParams.mCurve}
							class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10.5px] text-[var(--text-primary)]"
						/>
						<p class="text-[9.5px] text-[var(--text-muted)]">
							Uses the selected continuous m(z) log where finite, falling back to scalar m = {workbench.saturationParams.m.toFixed(2)} on null rows.
						</p>
					</div>
				{:else if activeEmpiricalMeta}
					<div
						class="space-y-1.5 rounded-xs border p-2 text-[11px] {activeEmpiricalMeta.group ===
						'sandstone'
							? 'border-sky-200/70 bg-sky-50/40 dark:border-sky-900/60 dark:bg-sky-950/20'
							: activeEmpiricalMeta.cardTone === 'emerald'
								? 'border-emerald-200/60 bg-emerald-50/40 dark:border-emerald-900/60 dark:bg-emerald-950/20'
								: 'border-amber-200/60 bg-amber-50/40 dark:border-amber-900/60 dark:bg-amber-950/20'}"
					>
						<div class="flex items-center justify-between gap-1 text-[11px]">
							<span class="font-semibold text-[var(--text-primary)]"
								>{activeEmpiricalMeta.label}</span
							>
							<span class="mono-num shrink-0 font-bold text-[var(--text-primary)]"
								>Avg m = {activeEmpiricalAvgM}</span
							>
						</div>
						<div class="font-mono text-[10.5px] text-[var(--text-primary)]">
							{activeEmpiricalFormula}
						</div>
						<div class="text-[9.5px] leading-tight text-[var(--text-secondary)]">
							{activeEmpiricalMeta.description}
						</div>
					</div>

					<div class="flex gap-1.5 pt-1">
						<button
							type="button"
							class="flex-1 rounded-xs border px-2 py-1 text-[11px] font-medium text-white shadow-xs {activeEmpiricalMeta.group ===
							'sandstone'
								? 'border-sky-500/40 bg-sky-600 hover:bg-sky-700'
								: activeEmpiricalMeta.cardTone === 'emerald'
									? 'border-emerald-500/40 bg-emerald-600 hover:bg-emerald-700'
									: 'border-amber-500/40 bg-amber-600 hover:bg-amber-700'}"
							onclick={() => {
								workbench.saturationParams.m = activeEmpiricalAvgM;
								if (Math.abs(workbench.saturationParams.a - 1.0) > 1e-3) {
									workbench.saturationParams.a = 1.0;
								}
							}}
						>
							Apply {activeEmpiricalMeta.shortLabel} Avg m ({activeEmpiricalAvgM}, a = 1)
						</button>
					</div>
				{/if}

				<div class="flex flex-col gap-1.5 pt-1">
					<div class="flex gap-1.5">
						<button
							type="button"
							class="w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
							title="Switch right panel to the Water-Leg m vs Porosity crossplot"
							onclick={() => {
								workbench.crossplotTemplateOverride = 'water-leg-m';
							}}
						>
							📈 View m vs Porosity Crossplot
						</button>
					</div>

					<label
						class="flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-[var(--text-primary)]"
					>
						<input
							type="checkbox"
							class="rounded-xs text-blue-600"
							bind:checked={workbench.saturationParams.applyContinuousM}
						/>
						<span>
							{#if activeEmpiricalMeta}
								Use Continuous {activeEmpiricalMeta.shortLabel} m(Φ) in Saturation Models
							{:else}
								Use Continuous Calibrated m(Φ) in Saturation Models
							{/if}
						</span>
					</label>

					{#if empiricalUnitAGuardActive}
						<div
							class="flex items-center justify-between gap-1.5 rounded-xs border border-amber-300/70 bg-amber-50/70 px-2 py-1 text-[10px] text-amber-900 dark:border-amber-800/70 dark:bg-amber-950/30 dark:text-amber-300"
						>
							<span class="leading-tight">
								Empirical m(Φ) models assume <b>a = 1.0</b> (enforced on compute to avoid double-counting a = {workbench.saturationParams.a.toFixed(2)}).
							</span>
							<button
								type="button"
								class="shrink-0 rounded-xs border border-amber-500/50 bg-amber-600 px-1.5 py-0.5 text-[9.5px] font-medium text-white hover:bg-amber-700"
								onclick={() => {
									workbench.saturationParams.a = 1.0;
								}}
							>
								Set a = 1
							</button>
						</div>
					{/if}
				</div>
			</div>
		</ParameterSection>

		<ParameterSection
			title="Salinity & Geothermal Gradient"
			badge={workbench.saturationParams.rwMode === 'salinity_temp'
				? activeFluidSystemsSummary.systems.length > 1
					? `${activeFluidSystemsSummary.systems.length} Systems Rw(z)`
					: `Rw ≈ ${estimatedRwAtRefDepth.rw} Ω·m`
				: 'Pickett Rw Override'}
		>
			<div class="mb-1.5 space-y-1">
				<div class="flex items-center justify-between gap-2">
					<label
						class="flex cursor-pointer items-center gap-1.5 text-[10.5px] font-medium text-[var(--text-primary)]"
					>
						<input
							type="checkbox"
							bind:checked={workbench.saturationParams.useFluidSystems}
							onchange={() => executeSaturation(false)}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>Use Project Fluid Systems (per pressure system)</span>
					</label>
					<button
						type="button"
						onclick={() => {
							workbench.singleWellStep = 'ancillary';
							workbench.ancillarySubTab = 'fluids';
						}}
						class="shrink-0 text-[9.5px] font-semibold text-sky-700 hover:underline dark:text-sky-400"
					>
						Edit Fluids →
					</button>
				</div>

				{#if workbench.saturationParams.useFluidSystems && activeFluidSystemsSummary.systems.length > 0}
					<div
						class="rounded-xs border border-sky-200 bg-sky-50/75 px-2 py-1.5 text-[9.5px] text-sky-950 dark:border-sky-800 dark:bg-sky-950/30 dark:text-sky-100"
					>
						<div class="mb-1 flex items-center justify-between font-semibold">
							<span>
								Active Project Fluids ({activeFluidSystemsSummary.matchedRows}/{activeFluidSystemsSummary.totalRows} rows)
							</span>
							{#if activeFluidSystemsSummary.allCovered}
								<span class="rounded-2xs bg-sky-100 px-1 py-0.5 text-[8.5px] text-sky-800 dark:bg-sky-900 dark:text-sky-200">
									100% covered
								</span>
							{/if}
						</div>
						<div class="space-y-0.5">
							{#each activeFluidSystemsSummary.systems as sys}
								<div class="flex items-center justify-between gap-1.5">
									<span class="truncate font-medium">
										{sys.name}
										{#if sys.salinitySource}
											<span class="text-[8.5px] opacity-75">({sys.salinitySource})</span>
										{/if}
									</span>
									<span class="mono-num shrink-0">
										{#if sys.rwRef != null}
											Rw_ref {sys.rwRef.toFixed(3)}@{sys.rwRefTempC}°C
										{:else}
											{Math.round(sys.salinityPpm).toLocaleString()} ppm
										{/if}
										→ <strong>{sys.rwP50.toFixed(4)} Ω·m</strong>
									</span>
								</div>
							{/each}
							{#if activeFluidSystemsSummary.propagatedRows > 0}
								<div class="flex items-center justify-between gap-1.5 border-t border-sky-200/70 pt-0.5 text-sky-900 dark:text-sky-200">
									<span>Propagated (salinity-only · {activeFluidSystemsSummary.propagatedRows} rows)</span>
									<span class="mono-num text-[8.5px]">Nearest system</span>
								</div>
							{/if}
							{#if activeFluidSystemsSummary.fallbackRows > 0}
								<div class="flex items-center justify-between gap-1.5 border-t border-amber-300/80 pt-0.5 text-amber-900 dark:text-amber-200">
									<span>
										Fallback (untagged · {activeFluidSystemsSummary.fallbackRows} rows{#if activeFluidSystemsSummary.untaggedZones.length > 0}: {activeFluidSystemsSummary.untaggedZones.slice(0, 3).join(', ')}{activeFluidSystemsSummary.untaggedZones.length > 3 ? '…' : ''}{/if})
									</span>
									<span class="mono-num shrink-0 font-semibold">
										{Math.round(workbench.saturationParams.waterSalinity).toLocaleString()} ppm
									</span>
								</div>
							{/if}
						</div>
					</div>
					{#if activeFluidSystemsSummary.fallbackRows > 0 || activeFluidSystemsSummary.propagatedRows > 0}
						<div class="grid grid-cols-[1fr_130px] items-center gap-x-2 py-0.5">
							<span
								class="text-[10.5px] font-medium text-[var(--text-secondary)]"
								title="Salinity-only propagation applies ffill/bfill to water salinity / Rw_ref without propagating hydrocarbon PVT (oil API, GOR, gas SG) across stratigraphic boundaries."
							>
								Untagged Zones
							</span>
							<select
								bind:value={workbench.saturationParams.fluidFallbackMode}
								onchange={() => executeSaturation(false)}
								class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-[10.5px] font-medium text-[var(--text-primary)]"
							>
								<option value="default">Fixed Fallback Salinity</option>
								<option value="nearest_salinity">Nearest System (Salinity Only)</option>
							</select>
						</div>
					{/if}
				{:else if workbench.saturationParams.useFluidSystems && projectData.fluidSystems.length === 0}
					<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[9.5px] text-[var(--text-muted)]">
						No project Fluid Systems defined yet — using fallback salinity below.
					</div>
				{/if}

				{#if workbench.saturationParams.rwMode === 'pickett' && activeFluidSystemsSummary.systems.length > 0}
					<div
						class="rounded-xs border border-amber-300 bg-amber-50/80 px-2 py-1 text-[9.5px] leading-snug text-amber-950 dark:border-amber-800 dark:bg-amber-950/30 dark:text-amber-200"
					>
						<strong>Pickett constant Rw active:</strong> overrides per-pressure-system salinities ({activeFluidSystemsSummary.systems.map((s) => s.name).join(', ')}). Switch Rw Source Mode to <em>Salinity &amp; Temp Rw(z)</em> to apply Fluid Systems.
					</div>
				{/if}

				<div class="flex items-center justify-between gap-2">
					<label
						class="flex cursor-pointer items-center gap-1.5 text-[10px] text-[var(--text-secondary)]"
					>
						<input
							type="checkbox"
							bind:checked={workbench.saturationParams.useFptTemp}
							onchange={() => executeSaturation(false)}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>Calibrate Temp to FPT/MDT static T</span>
					</label>
					{#if satTempSource}
						<span class="mono-num rounded-2xs bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[9px] text-[var(--text-muted)]">
							T: {satTempSource}{#if satTempRangeC} ({satTempRangeC[0]}–{satTempRangeC[1]}°C){/if}
						</span>
					{/if}
				</div>
			</div>

			<NumericScrubber
				label={workbench.saturationParams.useFluidSystems && activeFluidSystemsSummary.systems.length > 0
					? 'Fallback Salinity'
					: 'Water Salinity'}
				bind:value={workbench.saturationParams.waterSalinity}
				unit="ppm"
				min={100}
				max={315000}
				step={500}
				decimals={0}
			/>
			{#if workbench.saturationParams.useFluidSystems && activeFluidSystemsSummary.allCovered}
				<p class="mt-0.5 text-[9px] text-[var(--text-muted)]">
					All visible rows are covered by Project Fluids; uncheck above to test manual salinity overrides.
				</p>
			{/if}
			<NumericScrubber
				label="Temp Gradient"
				bind:value={workbench.saturationParams.tempGradient}
				unit={workbench.saturationParams.measSystem === 'imperial' ? '°F/kft' : '°C/km'}
				min={5}
				max={80}
				step={1.0}
			/>
			<NumericScrubber
				label="Surface Temp"
				bind:value={workbench.saturationParams.surfaceTemp}
				unit={workbench.saturationParams.measSystem === 'imperial' ? '°F' : '°C'}
				min={0}
				max={120}
				step={1.0}
			/>
			<div
				class="mt-1 space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1.5 text-[10px] text-[var(--text-secondary)]"
			>
				<div class="flex items-center justify-between gap-1.5">
					<span>
						At Surface: <strong class="mono-num">{estimatedRwAtSurface.tempC}°C</strong>
						→
						<strong class="mono-num text-[var(--accent-primary)]"
							>Rw = {estimatedRwAtSurface.rw} ohm.m</strong
						>
					</span>
					{#if workbench.saturationParams.rwMode === 'pickett'}
						<button
							type="button"
							onclick={() => {
								workbench.saturationParams.rwPickett = estimatedRwAtSurface.rw;
							}}
							class="shrink-0 font-semibold text-blue-700 hover:underline"
						>
							Copy to Rw
						</button>
					{/if}
				</div>
				<div
					class="flex items-center justify-between gap-1.5 border-t border-[var(--border-hairline)] pt-1"
				>
					<span class="flex flex-wrap items-center gap-1">
						<span>At</span>
						<input
							type="number"
							step="1"
							min="0"
							value={refDepth}
							oninput={(event) => {
								const value = Number(event.currentTarget.value);
								workbench.saturationParams.bqvReferenceDepth = Number.isFinite(
									value
								)
									? value
									: null;
							}}
							title="Reference depth for Rw calculation (defaults to bottom of filtered interval)"
							class="mono-num rounded-2xs h-5 w-16 border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0 text-right text-[10px] font-semibold text-[var(--text-primary)] focus:border-[var(--border-focus)] focus:ring-1 focus:ring-[var(--border-focus)] focus:outline-none"
						/>
						<span>m:</span>
						<strong class="mono-num">{estimatedRwAtRefDepth.tempC}°C</strong>
						<span>→</span>
						<strong class="mono-num text-[var(--accent-primary)]"
							>Rw = {estimatedRwAtRefDepth.rw} ohm.m</strong
						>
						{#if estimatedRwAtRefDepth.systemName}
							<span class="rounded-2xs bg-sky-100 px-1 text-[9px] font-medium text-sky-800 dark:bg-sky-900/60 dark:text-sky-200">
								{estimatedRwAtRefDepth.systemName}
							</span>
						{/if}
						{#if Math.abs((refDepth ?? 0) - defaultRefDepth) > 0.1}
							<button
								type="button"
								onclick={() => {
									workbench.saturationParams.bqvReferenceDepth = null;
								}}
								title="Reset to bottom of filtered interval ({defaultRefDepth} m)"
								class="ml-0.5 text-[9.5px] font-medium text-[var(--text-muted)] hover:text-[var(--accent-primary)]"
							>
								↺
							</button>
						{/if}
					</span>
					{#if workbench.saturationParams.rwMode === 'pickett'}
						<button
							type="button"
							onclick={() => {
								workbench.saturationParams.rwPickett = estimatedRwAtRefDepth.rw;
							}}
							class="shrink-0 font-semibold text-blue-700 hover:underline"
						>
							Copy to Rw
						</button>
					{/if}
				</div>
			</div>
			{#if spCurveAvailable}
				<div
					class="mt-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5"
				>
					<button
						type="button"
						onclick={() => {
							spCalcOpen = !spCalcOpen;
							if (spCalcOpen && spCalcResult === null) {
								if (workbench.lithoParams.fluidDensityRmf > 0) {
									spCalcRmf = workbench.lithoParams.fluidDensityRmf;
									spCalcRmfTempC = workbench.lithoParams.fluidDensityRmfTempC;
								}
								autoEstimateSspFromCurve();
							}
						}}
						class="flex w-full items-center justify-between text-left text-[10.5px] font-semibold text-violet-700 dark:text-violet-400"
					>
						<span>Estimate Rw from SP ({spCurveAvailable})</span>
						<span class="text-[9.5px] text-[var(--text-muted)]">{spCalcOpen ? '▲' : '▼'}</span>
					</button>
					{#if spCalcOpen}
						<div class="mt-1.5 space-y-1.5 border-t border-[var(--border-hairline)] pt-1.5 text-[10px]">
							<div class="grid grid-cols-3 gap-1.5">
								<label class="flex flex-col gap-0.5 text-[var(--text-secondary)]">
									<span>SSP (mV)</span>
									<input
										type="number"
										step="1"
										bind:value={spCalcSsp}
										class="mono-num h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[11px] text-[var(--text-primary)]"
									/>
								</label>
								<label class="flex flex-col gap-0.5 text-[var(--text-secondary)]">
									<span>Rmf (Ω·m)</span>
									<input
										type="number"
										step="0.05"
										min="0.01"
										bind:value={spCalcRmf}
										class="mono-num h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[11px] text-[var(--text-primary)]"
									/>
								</label>
								<label class="flex flex-col gap-0.5 text-[var(--text-secondary)]">
									<span>Rmf T (°C)</span>
									<input
										type="number"
										step="1"
										bind:value={spCalcRmfTempC}
										class="mono-num h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[11px] text-[var(--text-primary)]"
									/>
								</label>
							</div>
							<div class="flex items-center justify-between gap-1.5">
								<button
									type="button"
									onclick={autoEstimateSspFromCurve}
									class="text-[9.5px] font-medium text-[var(--text-muted)] hover:text-violet-700 hover:underline"
								>
									Pick P05−P95
								</button>
								<button
									type="button"
									disabled={spCalcBusy}
									onclick={runRwFromSp}
									class="rounded-sm bg-violet-600 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-violet-700 disabled:opacity-50"
								>
									{spCalcBusy ? 'Computing…' : `Compute @ ${estimatedRwAtRefDepth.tempC}°C`}
								</button>
							</div>
							{#if spCalcError}
								<p class="text-[10px] text-red-600">{spCalcError}</p>
							{/if}
							{#if spCalcResult}
								<div
									class="space-y-1 rounded-xs border border-violet-200 bg-violet-50/60 px-2 py-1 text-[10px] dark:border-violet-800 dark:bg-violet-950/30"
								>
									<div class="flex items-center justify-between">
										<span>
											Rw = <strong class="mono-num">{spCalcResult.RW.toFixed(4)} Ω·m</strong>
											· Sal ≈ <strong class="mono-num">{Math.round(spCalcResult.SALINITY_PPM).toLocaleString()} ppm</strong>
										</span>
									</div>
									<div class="flex flex-wrap items-center gap-2">
										<button
											type="button"
											onclick={() => {
												if (!spCalcResult) return;
												workbench.saturationParams.waterSalinity = Math.max(
													100,
													Math.min(315000, Math.round(spCalcResult.SALINITY_PPM / 100) * 100)
												);
											}}
											class="font-semibold text-violet-700 hover:underline dark:text-violet-300"
										>
											Apply to Fallback
										</button>
										{#if workbench.projectId}
											<span class="inline-flex items-center gap-1">
												<select
													bind:value={spSaveSystemTarget}
													class="h-5 rounded-2xs border border-violet-300 bg-[var(--bg-app)] px-1 text-[9.5px] text-[var(--text-primary)]"
												>
													<option value="">
														{activeFluidSystemsSummary.systems[0]?.name || projectData.fluidSystems[0]?.name || 'Select system...'}
													</option>
													{#each [...new Set([...projectData.allPressureSystems, ...projectData.fluidSystems.map((f) => f.name)])] as psOpt}
														<option value={psOpt}>{psOpt}</option>
													{/each}
												</select>
												<button
													type="button"
													disabled={spSaveSystemBusy}
													onclick={saveSpSalinityToPressureSystem}
													class="rounded-2xs bg-violet-600 px-1.5 py-0.5 text-[9.5px] font-semibold text-white hover:bg-violet-700 disabled:opacity-50"
												>
													{spSaveSystemBusy ? 'Saving…' : 'Save to Fluids'}
												</button>
											</span>
										{/if}
										{#if workbench.saturationParams.rwMode === 'pickett'}
											<button
												type="button"
												onclick={() => {
													if (!spCalcResult) return;
													workbench.saturationParams.rwPickett = Number(spCalcResult.RW.toFixed(4));
												}}
												class="font-semibold text-blue-700 hover:underline"
											>
												Copy to Rw
											</button>
										{/if}
									</div>
									{#if spSaveSystemMsg}
										<p class="text-[9.5px] font-medium text-emerald-700 dark:text-emerald-300">{spSaveSystemMsg}</p>
									{/if}
									{#if spCalcResult.warnings.length > 0}
										{#each spCalcResult.warnings as w}
											<p class="text-[9.5px] text-amber-700 dark:text-amber-400">⚠ {w}</p>
										{/each}
									{/if}
								</div>
							{/if}
						</div>
					{/if}
				</div>
			{/if}
		</ParameterSection>

		{#if workbench.saturationParams.method === 'waxman_smits' || workbench.saturationParams.method === 'dual_water'}
			<ParameterSection
				title="Shale Conductivity (B & Qv)"
				badge={workbench.saturationParams.qvMethod === 'qvn'
					? 'JUHASZ Qvn'
					: workbench.saturationParams.qvMethod === 'dual_water'
						? 'DW Swb/vQ'
						: workbench.saturationParams.qvMethod === 'crossplot'
							? 'CROSSPLOT CEC'
							: 'CLAY CEC Qv'}
			>
				{#if workbench.saturationParams.method === 'dual_water'}
					<div class="mb-1.5 rounded-xs border border-sky-200 bg-sky-50/70 px-2 py-1 text-[9.5px] leading-snug text-sky-950 dark:border-sky-800 dark:bg-sky-950/30 dark:text-sky-100">
						Used by the <strong>Waxman-Smits</strong> comparison curve and <strong>Qv</strong> track in
						<em>Sw Composite</em>.
						{#if workbench.saturationParams.qvMethod !== 'dual_water'}
							<button
								type="button"
								onclick={() => {
									workbench.saturationParams.qvMethod = 'dual_water';
									executeSaturation(false);
								}}
								class="mt-1 block rounded-2xs border border-sky-400 bg-white/80 px-1.5 py-0.5 text-[9px] font-semibold text-sky-900 hover:bg-sky-100 dark:bg-sky-950/60 dark:text-sky-100"
							>
								Sync Qv to Dual Water (Swb / vQ)
							</button>
						{/if}
					</div>
				{/if}
				<div class="mb-1 grid grid-cols-[1fr_130px] items-center gap-x-2 py-0.5">
					<span class="text-xs font-medium text-[var(--text-primary)]">Qv Method</span>
					<select
						bind:value={workbench.saturationParams.qvMethod}
						onchange={() => executeSaturation(false)}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
					>
						<option value="dual_water">Dual Water (Swb / vQ)</option>
						<option value="cec">Clay CEC & Density</option>
						<option value="qvn">Juhasz Normalized Qvn</option>
						<option value="crossplot">Crossplot-calibrated CEC</option>
					</select>
				</div>

				{#if workbench.saturationParams.qvMethod === 'dual_water'}
					<div
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px] leading-snug text-[var(--text-secondary)]"
					>
						Matches Dual-Water excess clay conductivity directly:
						<strong class="mono-num">Qv = Swb·(1/Rwb − 1/Rw) / B</strong> (Clavier et al., 1984),
						harmonizing Waxman-Smits with your calibrated <span class="mono-num">Swb</span> &amp;
						<span class="mono-num">Rwb</span> without requiring core CEC.
					</div>
				{:else if workbench.saturationParams.qvMethod === 'cec'}
					<NumericScrubber
						label="Clay CEC"
						bind:value={workbench.saturationParams.cecClay}
						unit="meq/g"
						min={0.01}
						max={1.5}
						step={0.01}
					/>
				{:else if workbench.saturationParams.qvMethod === 'crossplot'}
					<div
						class="rounded-xs border p-1.5 text-[10.5px] {isCrossplotCecInRange
							? 'border-blue-200 bg-blue-50/70 text-blue-950'
							: 'border-amber-200 bg-amber-50/70 text-amber-950'}"
					>
						<div class="flex items-center justify-between gap-2 font-semibold">
							<span>Effective clay CEC (used on Run)</span>
							<span class="mono-num">
								{crossplotCalibration
									? `${crossplotCalibration.cec.toFixed(4)} meq/g`
									: '—'}
							</span>
						</div>
						<div class="mt-0.5 text-[9.5px] opacity-85">
							{bqvCalibrationSelection.label}{#if bqvFitDepthRange}
								({bqvFitDepthRange.min.toFixed(1)}–{bqvFitDepthRange.max.toFixed(1)}
								{depthDisplay.unit}){/if} · n = {bqvFit.points.length}{#if bqvFit.r2 !== null},
								R² = {bqvFit.r2.toFixed(3)}{/if}
						</div>
						{#if bqvCalibrationSelection.source === 'brush' && workbench.useBrushedCalculationFilter}
							<div class="mt-1 text-[9.5px] font-medium text-amber-800">
								Tip: Pin this selection below to lock the calibration and run
								saturation across the full interval.
							</div>
						{/if}
					</div>
				{:else}
					<div
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10.5px] text-[var(--text-secondary)]"
					>
						Computes normalized <strong class="mono-num"
							>Qvn = Vsh,wet × PHIT_SH / PHIT</strong
						> from log-derived shale porosity (Juhasz, 1981).
					</div>
				{/if}

				{#if workbench.saturationParams.qvMethod === 'cec' || workbench.saturationParams.qvMethod === 'crossplot'}
					<NumericScrubber
						label="Dry Clay Density"
						bind:value={workbench.saturationParams.rhoDryClay}
						unit="g/cc"
						min={2.4}
						max={2.95}
						step={0.01}
					/>
				{/if}

				<div
					class="mt-1 space-y-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px] text-[var(--text-secondary)]"
				>
					<!-- Calibration Interval Selector -->
					<div class="flex items-center justify-between gap-1.5">
						<span class="font-semibold text-[var(--text-primary)]"
							>Calibration Interval</span
						>
						<div
							class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[9.5px]"
						>
							{#each [
								['selection', 'Selection'],
								['zone', 'By Zone'],
								['depth', 'By Depth MD']
							] as const as [modeKey, modeLbl]}
								<button
									type="button"
									class="rounded-xs px-1.5 py-0.5 font-medium transition-colors {(workbench
										.saturationParams.bqvIntervalMode ?? 'selection') === modeKey
										? 'bg-blue-600 text-white'
										: 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'}"
									onclick={() =>
										(workbench.saturationParams.bqvIntervalMode = modeKey)}
								>
									{modeLbl}
								</button>
							{/each}
						</div>
					</div>

					{#if (workbench.saturationParams.bqvIntervalMode ?? 'selection') === 'selection'}
						{#if workbench.brushedDepthIndices.size > 0}
							<div
								class="flex items-center justify-between gap-2 rounded-xs border border-blue-200 bg-blue-50/70 px-1.5 py-1 text-[10px] text-blue-950"
							>
								<span>
									Live selection:
									<strong class="mono-num">{bqvFit.points.length}</strong> valid
									pts{#if bqvFitDepthRange}
										({bqvFitDepthRange.min.toFixed(1)}–{bqvFitDepthRange.max.toFixed(
											1
										)}
										{depthDisplay.unit}){/if}
								</span>
								<button
									type="button"
									disabled={bqvFit.points.length < 2}
									onclick={pinBqvSelection}
									title="Lock the BQv calibration to these samples and clear the global interval selection so Run applies to the whole well"
									class="shrink-0 rounded-xs border border-blue-600 bg-blue-600 px-1.5 py-0.5 text-[9.5px] font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-45"
								>
									Pin &amp; Clear Selection
								</button>
							</div>
						{:else if workbench.saturationParams.bqvPinnedIndices?.length}
							<div
								class="flex items-center justify-between gap-2 rounded-xs border border-emerald-200 bg-emerald-50/70 px-1.5 py-1 text-[10px] text-emerald-950"
							>
								<span>
									Pinned calibration:
									<strong class="mono-num">{bqvFit.points.length}</strong> pts{#if bqvFitDepthRange}
										({bqvFitDepthRange.min.toFixed(1)}–{bqvFitDepthRange.max.toFixed(
											1
										)}
										{depthDisplay.unit}){/if}
								</span>
								<button
									type="button"
									onclick={() =>
										(workbench.saturationParams.bqvPinnedIndices = null)}
									title="Unpin selection and revert calibration to all visible samples"
									class="shrink-0 font-semibold text-emerald-800 hover:underline"
								>
									Unpin
								</button>
							</div>
						{:else}
							<div class="text-[9.5px] text-[var(--text-muted)]">
								Using all visible samples. Drag <strong>Select Interval</strong> on
								water-bearing sand (or lasso on the BQv plot) and click
								<strong>Pin &amp; Clear Selection</strong> to lock the fit while
								running saturation on the full well.
							</div>
						{/if}
					{:else if workbench.saturationParams.bqvIntervalMode === 'zone'}
						<label class="block space-y-0.5">
							<span class="block text-[9.5px] text-[var(--text-muted)]"
								>Water-Bearing Zone / Formation</span
							>
							<select
								class="w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 text-[11px] text-[var(--text-primary)] focus:outline-hidden"
								bind:value={workbench.saturationParams.bqvSelectedZone}
							>
								<option value={null}>-- All Visible Samples --</option>
								{#each availableZoneNames as zName}
									<option value={zName}>{zName}</option>
								{/each}
							</select>
						</label>
					{:else}
						<div class="space-y-1">
							<div class="grid grid-cols-2 gap-1.5">
								<label class="block">
									<span class="block text-[9.5px] text-[var(--text-muted)]"
										>Top Depth ({depthDisplay.unit})</span
									>
									<input
										type="number"
										step="0.5"
										class="mono-num w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[11px] text-[var(--text-primary)]"
										placeholder="e.g. 2400"
										bind:value={workbench.saturationParams.bqvTopDepth}
									/>
								</label>
								<label class="block">
									<span class="block text-[9.5px] text-[var(--text-muted)]"
										>Bottom Depth ({depthDisplay.unit})</span
									>
									<input
										type="number"
										step="0.5"
										class="mono-num w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[11px] text-[var(--text-primary)]"
										placeholder="e.g. 2500"
										bind:value={workbench.saturationParams.bqvBottomDepth}
									/>
								</label>
							</div>
							<div class="flex items-center justify-between gap-2">
								{#if workbench.brushedDepthIndices.size > 0}
									<button
										type="button"
										onclick={captureSelectionToBqvDepthRange}
										title="Populate Top and Bottom MD from the current interval selection and clear the global selection"
										class="rounded-xs border border-blue-300 bg-blue-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-blue-800 hover:bg-blue-100"
									>
										← Use Selected Interval
									</button>
								{:else}
									<span class="text-[9.5px] text-[var(--text-muted)]"
										>Leave blank to fit all visible depths.</span
									>
								{/if}
								{#if workbench.saturationParams.bqvTopDepth !== null || workbench.saturationParams.bqvBottomDepth !== null}
									<button
										type="button"
										onclick={() => {
											workbench.saturationParams.bqvTopDepth = null;
											workbench.saturationParams.bqvBottomDepth = null;
										}}
										class="text-[9.5px] font-semibold text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:underline"
									>
										Clear range
									</button>
								{/if}
							</div>
						</div>
					{/if}

					<!-- Fit Mode & Metrics -->
					<div
						class="flex items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-1.5"
					>
						<span class="font-semibold text-[var(--text-primary)]">Fit line</span>
						<div class="flex items-center gap-1">
							<button
								type="button"
								onclick={() => (workbench.saturationParams.bqvFitMode = 'auto')}
								class="rounded-xs border px-1.5 py-0.5 font-semibold {workbench
									.saturationParams.bqvFitMode === 'auto'
									? 'border-blue-600 bg-blue-600 text-white'
									: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)]'}"
							>
								Autofit
							</button>
							<button
								type="button"
								disabled={bqvAutoFit.points.length < 2}
								onclick={useManualBqvFit}
								class="rounded-xs border px-1.5 py-0.5 font-semibold {workbench
									.saturationParams.bqvFitMode === 'manual'
									? 'border-blue-600 bg-blue-600 text-white'
									: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)]'} disabled:cursor-not-allowed disabled:opacity-45"
							>
								Manual
							</button>
						</div>
					</div>
					{#if workbench.saturationParams.bqvFitMode === 'manual'}
						<NumericScrubber
							label="Fit slope (BQv/a)"
							bind:value={workbench.saturationParams.bqvManualSlope}
							min={0}
							step={0.001}
							decimals={5}
						/>
						<NumericScrubber
							label="Y-intercept (1/aRw)"
							bind:value={workbench.saturationParams.bqvManualIntercept}
							step={0.001}
							decimals={5}
						/>
					{/if}
					<div>
						{#if bqvFit.slope !== null && bqvFit.intercept !== null}
							{workbench.saturationParams.bqvFitMode === 'manual'
								? 'Manual fit'
								: 'Autofit'}:
							<strong class="mono-num">{bqvFit.slope.toFixed(4)}</strong>
							(<span class="mono-num">BQv/a</span>), intercept
							<strong class="mono-num">{bqvFit.intercept?.toFixed(4)}</strong>,
							<strong class="mono-num"
								>a × slope = {(bqvFit.slope * workbench.saturationParams.a).toFixed(
									4
								)}</strong
							>,
							<strong class="mono-num"
								>R² = {bqvFit.r2 === null ? '—' : bqvFit.r2.toFixed(3)}</strong
							>,
							<strong class="mono-num">n = {bqvFit.points.length}</strong>.
							{#if crossplotCalibration}
								At {bqvEffectiveRefDepth.toFixed(1)} m ({crossplotCalibration.tempC.toFixed(1)} °C),
								B = {crossplotCalibration.b.toFixed(3)} and implied CEC =
								<strong class="mono-num">{crossplotCalibration.cec.toFixed(4)} meq/g</strong>
								({crossplotCalibration.mineralogy.label}, {crossplotCalibration.mineralogy.rangeHint}).
							{:else}
								A positive slope and valid reference-depth inputs are required for
								CEC.
							{/if}
						{:else}
							Select a calibration interval with at least two valid crossplot samples
							and a positive fitted slope.
						{/if}
					</div>
					<!-- Guardrail 1: Dry-clay basis indicator / VSHALE fallback warning -->
					{#if bqvDryClay.usedVshaleFallback}
						<div class="rounded-xs border border-amber-300 bg-amber-50/80 px-1.5 py-1 text-[9.5px] text-amber-900">
							Using <strong>VSHALE</strong> fallback (no E2 <code>VCLAY</code> curve). Run E2 lithology to avoid GR mica bias on the BQv slope.
						</div>
					{/if}
					<!-- Guardrail 3a: FWL water-leg filter -->
					{#if workbench.saturationParams.fwl > 0}
						<label class="flex items-center justify-between gap-2 text-[9.5px]">
							<span class="flex items-center gap-1.5">
								<input
									type="checkbox"
									bind:checked={workbench.saturationParams.bqvBelowFwlOnly}
									class="h-3 w-3 rounded-xs border-[var(--border-hairline)] accent-blue-600"
								/>
								<span>
									Water-leg only below FWL ({depthFromMeters(workbench.saturationParams.fwl, depthDisplay.unit).toFixed(1)} {depthDisplay.unit})
								</span>
							</span>
							{#if bqvCalibrationSelection.excludedAboveFwlCount > 0}
								<span class="mono-num text-[var(--text-muted)]">
									−{bqvCalibrationSelection.excludedAboveFwlCount} above FWL
								</span>
							{/if}
						</label>
					{:else if bqvCalibrationSelection.source === 'all'}
						<div class="rounded-xs border border-amber-300 bg-amber-50/80 px-1.5 py-1 text-[9.5px] text-amber-900">
							Fitting all visible depths with no FWL set. Pin a verified water-leg interval or set FWL to prevent oil-leg / transition-zone bias.
						</div>
					{/if}
					<!-- Guardrail 3b: m* clean-sand & free-intercept consistency check -->
					{#if bqvMStarDiagnostic.status !== 'insufficient' && bqvMStarDiagnostic.freeIntercept !== null && bqvMStarDiagnostic.targetIntercept !== null}
						<div
							class="rounded-xs border px-1.5 py-1 text-[9.5px] {bqvMStarDiagnostic.status === 'ok'
								? 'border-emerald-200 bg-emerald-50/60 text-emerald-950'
								: 'border-amber-300 bg-amber-50/80 text-amber-950'}"
						>
							<div class="flex flex-wrap items-center justify-between gap-1">
								<span>
									m* check (m = {workbench.saturationParams.m.toFixed(2)}): free intercept
									<strong class="mono-num">{bqvMStarDiagnostic.freeIntercept.toFixed(2)}</strong>
									vs 1/(a·Rw)
									<strong class="mono-num">{bqvMStarDiagnostic.targetIntercept.toFixed(2)}</strong>
									{#if bqvMStarDiagnostic.interceptPctDiff !== null}
										(<span class="mono-num">{bqvMStarDiagnostic.interceptPctDiff >= 0 ? '+' : ''}{bqvMStarDiagnostic.interceptPctDiff.toFixed(0)}%</span>)
									{/if}
								</span>
								{#if bqvMStarDiagnostic.status === 'warn' && bqvMStarDiagnostic.suggestedM !== null}
									<button
										type="button"
										onclick={() => {
											if (bqvMStarDiagnostic.suggestedM !== null) {
												workbench.saturationParams.m = Number(
													bqvMStarDiagnostic.suggestedM.toFixed(3)
												);
											}
										}}
										class="shrink-0 rounded-xs border border-amber-500 bg-white px-1.5 py-0.5 text-[9.5px] font-semibold text-amber-900 hover:bg-amber-100"
										title="Set m* so the free-intercept Cwa line matches 1/(a·Rw)"
									>
										Set m* = {bqvMStarDiagnostic.suggestedM.toFixed(2)}
									</button>
								{/if}
							</div>
							{#if bqvMStarDiagnostic.cleanSandM !== null}
								<div class="mt-0.5 flex items-center justify-between gap-1 opacity-90">
									<span>
										Clean-sand water-leg anchor (n = {bqvMStarDiagnostic.cleanSandCount}, Vcl,dry ≤ 0.10):
										<strong class="mono-num">m* = {bqvMStarDiagnostic.cleanSandM.toFixed(2)}</strong>
									</span>
									{#if Math.abs(bqvMStarDiagnostic.cleanSandM - workbench.saturationParams.m) >= 0.03}
										<button
											type="button"
											onclick={() => {
												if (bqvMStarDiagnostic.cleanSandM !== null) {
													workbench.saturationParams.m = Number(
														bqvMStarDiagnostic.cleanSandM.toFixed(3)
													);
												}
											}}
											class="shrink-0 font-semibold text-blue-800 hover:underline"
										>
											Use clean m*
										</button>
									{/if}
								</div>
							{/if}
						</div>
					{/if}
					<div class="flex items-start justify-between gap-2">
						<span class="text-[9.5px]">
							Autofit fixes the intercept at 1/(a·Rw) from the active Rw source and
							optimizes slope only. Manual mode lets you edit both; neither mode
							changes the configured Rw.
						</span>
						{#if workbench.saturationParams.qvMethod === 'cec'}
							<button
								type="button"
								disabled={!isCrossplotCecInRange}
								onclick={copyCrossplotCecToManual}
								class="shrink-0 rounded-xs border border-blue-300 bg-white px-1.5 py-0.5 font-semibold text-blue-800 hover:bg-blue-50 disabled:cursor-not-allowed disabled:opacity-45"
								title="Copy the crossplot-implied CEC into the manual Clay CEC field"
							>
								Copy CEC
							</button>
						{/if}
					</div>
					{#if crossplotCalibration && !isCrossplotCecInRange}
						<div class="text-[var(--status-error)]">
							Implied CEC is outside the supported 0.01–1.5 meq/g range; adjust the
							calibration interval or reference depth.
						</div>
					{/if}
					<button
						type="button"
						class="w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[10.5px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
						title="Switch right panel to the BQv Clay Conductivity crossplot"
						onclick={() => {
							workbench.crossplotTemplateOverride = 'bqv';
						}}
					>
						📈 View BQv Crossplot
					</button>
				</div>
			</ParameterSection>
		{/if}

		<div class="m-2">
			<CalculationProvenanceDrawer
				envelope={saturationProvenanceEnvelope}
				title="Saturation Equation & Provenance"
				draftParams={saturationDraftParams}
				runHistory={wellData.getModuleRunHistory('saturation')}
				onRerun={() => void executeSaturation(true)}
			/>
		</div>

		{#if wellData.lastError}
			<div
				class="m-2 rounded-sm border border-red-200 bg-red-50 p-2 text-xs text-[var(--status-error)]"
			>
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
			onclick={() => executeSaturation(false)}
			class="mr-1.5 h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
		>
			{wellData.isCalculating ? 'Running...' : 'Run (⌘+Enter)'}
		</button>
		<button
			type="button"
			disabled={wellData.isCalculating ||
				wellData.isSaving ||
				!wellData.hasPendingComputed('saturation')}
			onclick={saveSaturation}
			title={wellData.hasPendingComputed('saturation')
				? wellData.getPendingSaveTooltip(
						'saturation',
						'Save computed Water Saturation curves directly to the well'
					)
				: 'Run the calculation first to enable saving'}
			class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
		>
			{wellData.isSaving ? 'Saving...' : 'Save'}
		</button>
	</div>
</div>
