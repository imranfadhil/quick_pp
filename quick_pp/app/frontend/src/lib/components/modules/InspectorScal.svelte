<script lang="ts">
	import { postJson, saveAncillaryItems } from '$lib/api/client';
	import CoreDepthShiftPanel from '$lib/components/workbench/CoreDepthShiftPanel.svelte';
	import NumericScrubber from '$lib/components/workbench/NumericScrubber.svelte';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import CalculationProvenanceDrawer, {
		type CalculationProvenanceEnvelope
	} from '$lib/components/workbench/CalculationProvenanceDrawer.svelte';
	import {
		computeClippingQc,
		splitStalenessForOutputs
	} from '$lib/utils/provenanceHelpers';
	import SavedParamsIndicator from '$lib/components/workbench/SavedParamsIndicator.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { zoneSelectionKey, zoneSelectionLabel } from '$lib/state/projectParams.svelte';
	import { appStatus } from '$lib/state/status.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { summarizeCoreShift } from '$lib/utils/coreDepthShift';
	import { METERS_PER_FOOT } from '$lib/utils/depthUnits';
	import { fmtNum } from '$lib/utils/formatters';
	import { satBasisCurves } from '$lib/utils/satBasis';

	let scalBasis = $derived(satBasisCurves(projectData.poroSatBasis));

	type StressProfileRow = {
		DEPTH: number | null;
		SV_EST: number | null;
		PP_EST: number | null;
		NU_DYN: number | null;
		NCS_EST: number | null;
	};

	let scalPendingSave = $state(false);
	let stressProfile = $state<StressProfileRow[] | null>(null);
	const stressProfileNcsRange = $derived.by(() => {
		if (!stressProfile) return null;
		let min = Infinity;
		let max = -Infinity;
		for (const row of stressProfile) {
			if (typeof row.NCS_EST !== 'number' || !Number.isFinite(row.NCS_EST)) continue;
			min = Math.min(min, row.NCS_EST);
			max = Math.max(max, row.NCS_EST);
		}
		return Number.isFinite(min) && Number.isFinite(max) ? { min, max } : null;
	});

	const stressDepthCurves = $derived(
		['TVD', 'TVDSS', 'DEPT', 'DEPTH'].filter((curve) => curve in wellData.curves)
	);
	const stressRhobCurves = $derived(
		Object.keys(wellData.curves).filter(
			(curve) => /RHOB|DEN/i.test(curve) && !/(FLAG|QC_|DELTA|SIGMA|STATUS|CONF)/i.test(curve)
		)
	);
	const stressDtcCurves = $derived(
		Object.keys(wellData.curves).filter((curve) => /^(DTC|DTCO|DT|AC)$/i.test(curve))
	);
	const stressDtsCurves = $derived(
		Object.keys(wellData.curves).filter((curve) => /^(DTS|DTSM|DTSS)$/i.test(curve))
	);

	$effect(() => {
		void workbench.projectId;
		void workbench.wellId;
		stressProfile = null;
	});

	$effect(() => {
		const sp = workbench.scalParams;
		if (stressDepthCurves.length > 0 && !stressDepthCurves.includes(sp.stress_tvd_curve)) {
			sp.stress_tvd_curve = stressDepthCurves.includes('TVD') ? 'TVD' : stressDepthCurves[0];
		}
		if (stressRhobCurves.length > 0 && !stressRhobCurves.includes(sp.stress_rhob_curve)) {
			sp.stress_rhob_curve = stressRhobCurves.includes('RHOB') ? 'RHOB' : stressRhobCurves[0];
		}
		if (sp.stress_dtc_curve && !stressDtcCurves.includes(sp.stress_dtc_curve)) {
			sp.stress_dtc_curve = stressDtcCurves[0] ?? '';
		}
		if (sp.stress_dts_curve && !stressDtsCurves.includes(sp.stress_dts_curve)) {
			sp.stress_dts_curve = stressDtsCurves[0] ?? '';
		}
	});

	const canSaveScal = $derived(
		Boolean(workbench.projectId && workbench.wellId) &&
			(scalPendingSave || wellData.hasPendingComputed('scal'))
	);

	const activeCorePlugCount = $derived.by(() => {
		if (wellData.coreSamples.length > 0) {
			if (!wellData.hasActiveFilter) return wellData.coreSamples.length;
			return wellData.coreSamples.filter((s, idx) => {
				const origS = wellData.originalCoreSamples[idx];
				const dCur = Number(s.depth ?? s.DEPTH ?? origS?.depth);
				const dRaw = Number(s.raw_depth ?? origS?.raw_depth ?? dCur);
				return wellData.isCorePlugInActiveFilter(dRaw, dCur);
			}).length;
		}
		return wellData.getActiveBaseCorePlugs().length;
	});

	const totalCorePlugCount = $derived(
		wellData.coreSamples.length > 0
			? wellData.coreSamples.length
			: wellData.getBaseCorePlugs().length
	);

	const coreShiftSectionBadge = $derived.by(() => {
		if (wellData.coreShiftDirty || wellData.coreShiftApplied) {
			return summarizeCoreShift({
				mode: wellData.coreShiftMode,
				deltaM: wellData.coreShiftDelta,
				stretchFactor: wellData.coreStretchFactor,
				tiePoints: wellData.coreTiePoints,
				unit: depthDisplay.unit
			}).shortBadge;
		}
		return `${totalCorePlugCount} PLUGS`;
	});

	function setCoreLithology(lith: 'sandstone' | 'friable_sandstone' | 'carbonate') {
		workbench.scalParams.core_lithology = lith;
		workbench.scalParams.compaction_coeff =
			lith === 'carbonate' ? 2.5e-6 : lith === 'friable_sandstone' ? 8.0e-6 : 4.5e-6;
		workbench.scalParams.perm_compaction_coeff =
			lith === 'carbonate' ? 1.5e-5 : lith === 'friable_sandstone' ? 4.0e-5 : 3.0e-5;
		scalPendingSave = true;
	}

	function setStressDepthUnit(unit: 'm' | 'ft') {
		const sp = workbench.scalParams;
		if (sp.stress_depth_unit === unit) return;
		const nextGrad =
			unit === 'ft'
				? sp.stress_pore_pressure_gradient * METERS_PER_FOOT
				: sp.stress_pore_pressure_gradient / METERS_PER_FOOT;
		sp.stress_pore_pressure_gradient = Number(nextGrad.toFixed(4));
		sp.stress_depth_unit = unit;
		scalPendingSave = true;
	}

	async function estimateStressProfile(): Promise<StressProfileRow[]> {
		const sp = workbench.scalParams;
		const md = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const tvd = wellData.curves[sp.stress_tvd_curve] ?? md;
		const rhob = wellData.curves[sp.stress_rhob_curve];
		if (md.length < 2 || tvd.length !== md.length || !rhob || rhob.length !== md.length) {
			throw new Error('Select aligned MD/TVD and RHOB curves with at least two rows.');
		}

		const dtcSelected = sp.stress_dtc_curve ? wellData.curves[sp.stress_dtc_curve] : undefined;
		const dtsSelected = sp.stress_dts_curve ? wellData.curves[sp.stress_dts_curve] : undefined;
		const hasSonicPair = Boolean(dtcSelected && dtsSelected);
		const dtc = hasSonicPair ? dtcSelected : undefined;
		const dts = hasSonicPair ? dtsSelected : undefined;
		if ((dtc && dtc.length !== md.length) || (dts && dts.length !== md.length)) {
			throw new Error('Selected sonic curves must align with the well depth grid.');
		}

		const porePressureGradientPsiPerM =
			sp.stress_depth_unit === 'ft'
				? sp.stress_pore_pressure_gradient / METERS_PER_FOOT
				: sp.stress_pore_pressure_gradient;

		const nullable = (values: number[]) =>
			values.map((value) => (Number.isFinite(value) ? value : null));
		const result = await postJson<{ data: StressProfileRow[] }>(
			'/quick_pp/scal/stress_profile',
			{
				md: nullable(md),
				tvd: nullable(tvd),
				rhob: nullable(rhob),
				dtc: dtc ? nullable(dtc) : null,
				dts: dts ? nullable(dts) : null,
				// Well depth curves in wellData.curves are always stored internally in meters.
				depth_unit: 'm',
				pore_pressure_gradient: porePressureGradientPsiPerM,
				biot_coefficient: sp.stress_biot_coefficient,
				poisson_ratio: sp.stress_poisson_ratio
			}
		);
		const rows = result.data ?? [];
		const uniqueStressDepths = new Set<number>();
		for (const row of rows) {
			if (
				typeof row.DEPTH === 'number' &&
				Number.isFinite(row.DEPTH) &&
				typeof row.NCS_EST === 'number' &&
				Number.isFinite(row.NCS_EST)
			) {
				uniqueStressDepths.add(row.DEPTH);
			}
		}
		if (uniqueStressDepths.size < 2) {
			throw new Error(
				'At least two valid depth/density samples are required for a stress profile.'
			);
		}

		stressProfile = rows;
		wellData.mergeComputedCurves({
			DEPTH: md,
			SV_EST: rows.map((row) => row.SV_EST),
			PP_EST: rows.map((row) => row.PP_EST),
			NU_DYN: rows.map((row) => row.NU_DYN),
			NCS_EST: rows.map((row) => row.NCS_EST)
		});
		wellData.markModuleComputed('scal', ['SV_EST', 'PP_EST', 'NU_DYN', 'NCS_EST']);
		scalPendingSave = true;
		return rows;
	}

	function makeStressInterpolator(rows: StressProfileRow[]) {
		const samples = rows
			.filter(
				(row): row is StressProfileRow & { DEPTH: number; NCS_EST: number } =>
					typeof row.DEPTH === 'number' &&
					Number.isFinite(row.DEPTH) &&
					typeof row.NCS_EST === 'number' &&
					Number.isFinite(row.NCS_EST)
			)
			.sort((a, b) => a.DEPTH - b.DEPTH);
		return (depth: number): number | null => {
			if (
				samples.length < 2 ||
				depth < samples[0].DEPTH ||
				depth > samples[samples.length - 1].DEPTH
			) {
				return null;
			}
			for (let i = 1; i < samples.length; i++) {
				const upper = samples[i];
				if (depth > upper.DEPTH) continue;
				const lower = samples[i - 1];
				const span = upper.DEPTH - lower.DEPTH;
				if (span <= 0) continue;
				const fraction = (depth - lower.DEPTH) / span;
				return lower.NCS_EST + fraction * (upper.NCS_EST - lower.NCS_EST);
			}
			return null;
		};
	}

	async function estimateStressProfileFromButton() {
		wellData.isCalculating = true;
		wellData.lastError = null;
		try {
			await estimateStressProfile();
			appStatus.success('Log-based stress profile estimated and added to the well curves');
		} catch (e: any) {
			wellData.lastError = e?.message || 'Failed to estimate log-based stress profile';
		} finally {
			wellData.isCalculating = false;
		}
	}

	async function runCoreCorrections() {
		const selectionIndices = wellData.getBrushedCalculationIndices();
		if (selectionIndices && selectionIndices.size === 0) {
			wellData.lastError = 'The selection contains no rows in the active depth/zone filter.';
			return;
		}
		wellData.isCalculating = true;
		wellData.lastError = null;
		const sp = workbench.scalParams;
		try {
			const stressRows = sp.use_log_stress_profile ? await estimateStressProfile() : null;
			const interpolateStress = stressRows ? makeStressInterpolator(stressRows) : null;
			const stressForRecord = (depth: number) => {
				if (!interpolateStress) return {};
				const value = interpolateStress(depth);
				if (value === null) {
					throw new Error(
						`Core depth ${depth} is outside the estimated stress profile coverage.`
					);
				}
				return { NCS_EST: value };
			};
			const hasCoreSamples = wellData.coreSamples.length > 0;
			const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
			const cporeBaseCurve =
				wellData.curves['CPORE_AMB'] ??
				wellData.curves['CPORE_ORI'] ??
				wellData.originalCurves['CPORE'] ??
				wellData.curves['CPORE'] ??
				[];
			const cpermBaseCurve =
				wellData.curves['CPERM_AIR'] ??
				wellData.curves['CPERM_ORI'] ??
				wellData.originalCurves['CPERM'] ??
				wellData.curves['CPERM'] ??
				[];
			const isDepthInSelection = (depth: number) => {
				if (!selectionIndices) return true;
				let closestIndex = -1;
				let closestDelta = Infinity;
				for (const idx of selectionIndices) {
					const selectedDepth = dept[idx];
					if (!Number.isFinite(selectedDepth)) continue;
					const delta = Math.abs(selectedDepth - depth);
					if (delta < closestDelta) {
						closestIndex = idx;
						closestDelta = delta;
					}
				}
				return closestIndex >= 0 && closestDelta <= 0.5;
			};

			const records: Array<{
				DEPTH: number;
				CPORE: number | null;
				CPERM: number | null;
				NCS_EST?: number;
			}> = [];
			const validSampleIndices: number[] = [];
			const validCurveIndices: number[] = [];

			if (hasCoreSamples) {
				wellData.coreSamples.forEach((s, idx) => {
					const origS = wellData.originalCoreSamples[idx];
					const dCur = Number(s.depth ?? s.DEPTH ?? origS?.depth ?? idx + 1);
					const dRaw = Number(s.raw_depth ?? origS?.raw_depth ?? dCur);
					if (
						!wellData.isCorePlugInActiveFilter(dRaw, dCur) ||
						!isDepthInSelection(dCur)
					) {
						return;
					}
					// Always read from ambient/uncorrected baseline so repeated Compute runs never double-correct
					const pRaw = Number(
						s.porosity_amb ??
							s.CPORE_AMB ??
							s.CPORE_ORI ??
							origS?.porosity_amb ??
							origS?.porosity ??
							s.porosity ??
							s.CPORE ??
							s.poro
					);
					const kRaw = Number(
						s.perm_air ??
							s.CPERM_AIR ??
							s.CPERM_ORI ??
							origS?.perm_air ??
							origS?.permeability ??
							origS?.perm ??
							s.permeability ??
							s.perm ??
							s.CPERM
					);
					const hasPoro = Number.isFinite(pRaw) && pRaw > 0;
					const hasPerm = Number.isFinite(kRaw) && kRaw > 0;
					if (hasPoro || hasPerm) {
						records.push({
							DEPTH: dCur,
							CPORE: hasPoro ? (pRaw > 1 ? pRaw / 100 : pRaw) : null,
							CPERM: hasPerm ? kRaw : null,
							...stressForRecord(dCur)
						});
						validSampleIndices.push(idx);
					}
				});
			} else if (
				dept.length > 0 &&
				(cporeBaseCurve.length > 0 || cpermBaseCurve.length > 0)
			) {
				for (const i of wellData.visibleIndices) {
					if (selectionIndices && !selectionIndices.has(i)) continue;
					const dRaw = dept[i];
					const pRaw = cporeBaseCurve[i];
					const kRaw = cpermBaseCurve[i];
					const hasPoro = Number.isFinite(pRaw) && pRaw > 0;
					const hasPerm = Number.isFinite(kRaw) && kRaw > 0;
					if (Number.isFinite(dRaw) && (hasPoro || hasPerm)) {
						records.push({
							DEPTH: dRaw,
							CPORE: hasPoro ? (pRaw > 1 ? pRaw / 100 : pRaw) : null,
							CPERM: hasPerm ? kRaw : null,
							...stressForRecord(dRaw)
						});
						validCurveIndices.push(i);
					}
				}
			} else if (!selectionIndices && !stressRows) {
				// Fallback synthetic plugs when well has no core samples loaded
				[
					{ depth: 2010, porosity: 0.18, perm: 45 },
					{ depth: 2025, porosity: 0.22, perm: 120 },
					{ depth: 2040, porosity: 0.14, perm: 12 }
				].forEach((s) => {
					records.push({
						DEPTH: s.depth,
						CPORE: s.porosity,
						CPERM: s.perm
					});
				});
			}

			if (records.length === 0) {
				throw new Error('No valid core porosity/permeability samples available.');
			}

			const compactionCoeff =
				sp.core_lithology === 'carbonate'
					? 2.5e-6
					: sp.core_lithology === 'friable_sandstone'
						? 8.0e-6
						: 4.5e-6;
			const permCompactionCoeff =
				sp.core_lithology === 'carbonate'
					? 1.5e-5
					: sp.core_lithology === 'friable_sandstone'
						? 4.0e-5
						: 3.0e-5;
			sp.compaction_coeff = compactionCoeff;
			sp.perm_compaction_coeff = permCompactionCoeff;

			const res = await postJson<{
				data: Array<Record<string, any>>;
			}>('/quick_pp/scal/core_corrections', {
				net_confining_stress: stressRows ? 'NCS_EST' : sp.net_confining_stress,
				mean_pore_pressure: sp.mean_pore_pressure,
				compaction_coeff: compactionCoeff,
				perm_compaction_coeff: permCompactionCoeff,
				klinkenberg_method: sp.klinkenberg_method,
				replace_ori: false,
				data: records
			});

			const corrRows = res.data || [];
			const meanFinite = (arr: Array<number | null>) => {
				const valid = arr.filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
				return valid.length ? valid.reduce((a, b) => a + b, 0) / valid.length : 0;
			};

			const poroAmb = records.map((r) => r.CPORE);
			const permGas = records.map((r) => r.CPERM);
			const poroRes = corrRows.map((r, i) => {
				if (poroAmb[i] === null) return null;
				const v = Number(r.CPORE ?? poroAmb[i]);
				return Number.isFinite(v) ? v : poroAmb[i];
			});
			const permLiq = corrRows.map((r, i) => {
				if (permGas[i] === null) return null;
				const v = Number(r.CPERM ?? permGas[i]);
				return Number.isFinite(v) ? v : permGas[i];
			});

			sp.core_poro_amb_mean = Number(meanFinite(poroAmb).toFixed(4));
			sp.core_poro_res_mean = Number(meanFinite(poroRes).toFixed(4));
			sp.core_perm_air_mean = Number(meanFinite(permGas).toFixed(3));
			sp.core_perm_liq_mean = Number(meanFinite(permLiq).toFixed(3));
			sp.core_corrected = true;

			const zoneSuffix =
				workbench.selectedZones.length > 0
					? ` [${workbench.selectedZones.join(', ')}]`
					: wellData.hasActiveFilter
						? ' [Active Interval]'
						: '';
			const stressLabel = stressRows
				? 'log-derived equivalent NCS'
				: `${Math.round(sp.net_confining_stress)}psi NCS`;
			const lineageTag = `NOB=${stressLabel}, Pm=${Math.round(sp.mean_pore_pressure)}psi (${sp.core_lithology})${zoneSuffix}`;

			// 1. Update discrete core samples in-memory (preserving porosity_amb & perm_air baseline)
			if (hasCoreSamples && validSampleIndices.length > 0) {
				const updated = [...wellData.coreSamples];
				validSampleIndices.forEach((sampleIdx, i) => {
					const nextRow: Record<string, any> = {
						...updated[sampleIdx],
						remark: lineageTag
					};
					if (poroAmb[i] !== null && poroRes[i] !== null) {
						const ambPhi = Number(poroAmb[i]!.toFixed(4));
						const resPhi = Number(poroRes[i]!.toFixed(4));
						nextRow.porosity_amb = ambPhi;
						nextRow.porosity_res = resPhi;
						nextRow.porosity = resPhi;
					}
					if (permGas[i] !== null && permLiq[i] !== null) {
						const airK = Number(permGas[i]!.toFixed(3));
						const liqK = Number(permLiq[i]!.toFixed(3));
						nextRow.perm_air = airK;
						nextRow.perm_liquid = liqK;
						nextRow.permeability = liqK;
						nextRow.perm = liqK;
					}
					updated[sampleIdx] = nextRow;
				});
				wellData.coreSamples = updated;
			}

			// 2. Update depth-indexed CPORE / CPERM curves while preserving CPORE_AMB / CPERM_AIR / _ORI
			if (dept.length > 0) {
				const newCpore = hasCoreSamples
					? new Array(dept.length).fill(Number.NaN)
					: wellData.curves['CPORE']
						? [...wellData.curves['CPORE']]
						: new Array(dept.length).fill(Number.NaN);
				const newCperm = hasCoreSamples
					? new Array(dept.length).fill(Number.NaN)
					: wellData.curves['CPERM']
						? [...wellData.curves['CPERM']]
						: new Array(dept.length).fill(Number.NaN);
				const newCporeAmb = hasCoreSamples
					? new Array(dept.length).fill(Number.NaN)
					: wellData.curves['CPORE_AMB']
						? [...wellData.curves['CPORE_AMB']]
						: wellData.curves['CPORE_ORI']
							? [...wellData.curves['CPORE_ORI']]
							: wellData.curves['CPORE']
								? [...wellData.curves['CPORE']]
								: new Array(dept.length).fill(Number.NaN);
				const newCpermAir = hasCoreSamples
					? new Array(dept.length).fill(Number.NaN)
					: wellData.curves['CPERM_AIR']
						? [...wellData.curves['CPERM_AIR']]
						: wellData.curves['CPERM_ORI']
							? [...wellData.curves['CPERM_ORI']]
							: wellData.curves['CPERM']
								? [...wellData.curves['CPERM']]
								: new Array(dept.length).fill(Number.NaN);

				if (hasCoreSamples) {
					// Rebuild cleanly from all depth-matched coreSamples so stale unshifted rows never linger
					const bestDist = new Array(dept.length).fill(Number.POSITIVE_INFINITY);
					for (const s of wellData.coreSamples) {
						const sd = Number(s.depth ?? s.DEPTH);
						if (!Number.isFinite(sd)) continue;
						let lo = 0;
						let hi = dept.length - 1;
						while (lo < hi) {
							const mid = (lo + hi) >> 1;
							if (dept[mid] < sd) lo = mid + 1;
							else hi = mid;
						}
						if (lo > 0 && Math.abs(dept[lo - 1] - sd) < Math.abs(dept[lo] - sd)) {
							lo = lo - 1;
						}
						const dist = Math.abs(dept[lo] - sd);
						if (dist <= 0.5 && dist <= bestDist[lo]) {
							bestDist[lo] = dist;
							const pCur = Number(s.porosity ?? s.CPORE ?? s.poro);
							const pAmb = Number(s.porosity_amb ?? s.CPORE_AMB ?? pCur);
							const kCur = Number(s.permeability ?? s.CPERM ?? s.perm);
							const kAir = Number(s.perm_air ?? s.CPERM_AIR ?? kCur);
							if (Number.isFinite(pCur) && pCur > 0) {
								newCpore[lo] = Number((pCur > 1 ? pCur / 100 : pCur).toFixed(4));
							}
							if (Number.isFinite(pAmb) && pAmb > 0) {
								newCporeAmb[lo] = Number((pAmb > 1 ? pAmb / 100 : pAmb).toFixed(4));
							}
							if (Number.isFinite(kCur) && kCur > 0) {
								newCperm[lo] = Number(kCur.toFixed(3));
							}
							if (Number.isFinite(kAir) && kAir > 0) {
								newCpermAir[lo] = Number(kAir.toFixed(3));
							}
						}
					}
				} else if (validCurveIndices.length > 0) {
					validCurveIndices.forEach((curveIdx, i) => {
						if (poroAmb[i] !== null && poroRes[i] !== null) {
							newCporeAmb[curveIdx] = Number(poroAmb[i]!.toFixed(4));
							newCpore[curveIdx] = Number(poroRes[i]!.toFixed(4));
						}
						if (permGas[i] !== null && permLiq[i] !== null) {
							newCpermAir[curveIdx] = Number(permGas[i]!.toFixed(3));
							newCperm[curveIdx] = Number(permLiq[i]!.toFixed(3));
						}
					});
				}

				wellData.mergeComputedCurves(
					{
						DEPTH: dept,
						CPORE: newCpore,
						CPERM: newCperm,
						CPORE_AMB: newCporeAmb,
						CPERM_AIR: newCpermAir,
						CPORE_ORI: newCporeAmb,
						CPERM_ORI: newCpermAir
					},
					undefined,
					selectionIndices
				);
				wellData.markModuleComputed('scal', [
					'CPORE',
					'CPERM',
					'CPORE_AMB',
					'CPERM_AIR',
					'CPORE_ORI',
					'CPERM_ORI'
				]);
			}

			scalPendingSave = true;
			wellData.lastSavedMessage =
				'Core Overburden & Klinkenberg Previewed (Click Save to Persist)';
			appStatus.info(
				wellData.hasActiveFilter
					? `Previewed Core Overburden & Klinkenberg on ${records.length} active-zone plugs — click Save to persist`
					: `Previewed Core Overburden & Klinkenberg on ${records.length} plugs — click Save to persist`,
				workbench.wellId ?? undefined
			);
		} catch (e: any) {
			wellData.lastError = e?.message || 'Core corrections error';
		} finally {
			wellData.isCalculating = false;
		}
	}

	function restoreCoreBaseline() {
		const sp = workbench.scalParams;
		if (wellData.coreSamples.length > 0) {
			wellData.coreSamples = wellData.coreSamples.map((s, idx) => {
				const origS = wellData.originalCoreSamples[idx];
				const dCur = Number(s.depth ?? s.DEPTH ?? origS?.depth);
				const dRaw = Number(s.raw_depth ?? origS?.raw_depth ?? dCur);
				if (!wellData.isCorePlugInActiveFilter(dRaw, dCur)) {
					return s;
				}
				const ambPhi =
					s.porosity_amb ?? origS?.porosity_amb ?? origS?.porosity ?? s.porosity;
				const airK = s.perm_air ?? origS?.perm_air ?? origS?.permeability ?? s.permeability;
				return {
					...s,
					porosity: ambPhi,
					permeability: airK,
					perm: airK,
					remark: 'Ambient / Uncorrected'
				};
			});
		}
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const ambCurve = wellData.curves['CPORE_AMB'] ?? wellData.curves['CPORE_ORI'];
		const airCurve = wellData.curves['CPERM_AIR'] ?? wellData.curves['CPERM_ORI'];
		if (dept.length > 0 && (ambCurve || airCurve)) {
			const restored: Record<string, number[]> = { DEPTH: dept };
			if (ambCurve) {
				const nextCpore = wellData.curves['CPORE']
					? [...wellData.curves['CPORE']]
					: [...ambCurve];
				for (const i of wellData.visibleIndices) {
					nextCpore[i] = ambCurve[i];
				}
				restored.CPORE = nextCpore;
			}
			if (airCurve) {
				const nextCperm = wellData.curves['CPERM']
					? [...wellData.curves['CPERM']]
					: [...airCurve];
				for (const i of wellData.visibleIndices) {
					nextCperm[i] = airCurve[i];
				}
				restored.CPERM = nextCperm;
			}
			wellData.mergeComputedCurves(restored);
			wellData.markModuleComputed('scal', ['CPORE', 'CPERM']);
		}
		sp.core_corrected = false;
		scalPendingSave = true;
		appStatus.info(
			wellData.hasActiveFilter
				? 'Restored active-zone CPORE / CPERM to ambient / air baseline (Click Save to persist)'
				: 'Restored CPORE / CPERM to ambient / air baseline (Click Save to persist)'
		);
	}

	async function runPcScaling() {
		const sp = workbench.scalParams;
		try {
			// Gather all lab Pc values: first element is the reference calculator input, followed by active-zone scalPc plug rows
			const plugLabValues: number[] = [];
			const validPlugIndices: number[] = [];

			wellData.scalPc.forEach((row, idx) => {
				const origRow = wellData.originalScalPc[idx];
				const dCur = Number(row.depth ?? row.DEPTH ?? origRow?.depth);
				const dRaw = Number(row.raw_depth ?? origRow?.raw_depth ?? dCur);
				if (Number.isFinite(dCur) && !wellData.isCorePlugInActiveFilter(dRaw, dCur)) {
					return;
				}
				const basePc = Number(row.pc_lab ?? origRow?.pc_lab ?? origRow?.pc ?? row.pc);
				if (Number.isFinite(basePc) && basePc >= 0) {
					plugLabValues.push(basePc);
					validPlugIndices.push(idx);
				}
			});

			const allLabPc = [sp.pc_lab_input, ...plugLabValues];
			const hasStressRatio =
				sp.core_corrected &&
				sp.core_poro_amb_mean !== null &&
				sp.core_poro_res_mean !== null &&
				sp.core_perm_air_mean !== null &&
				sp.core_perm_liq_mean !== null &&
				sp.core_poro_amb_mean > 0 &&
				sp.core_perm_air_mean > 0;

			const res = await postJson<{ pc_res: number[]; scale_factor?: number }>(
				'/quick_pp/scal/pc_lab_to_reservoir',
				{
					pc_lab: allLabPc,
					ift_lab: sp.ift_lab,
					theta_lab: sp.theta_lab,
					ift_res: sp.ift_res,
					theta_res: sp.theta_res,
					...(hasStressRatio
						? {
								phi_amb: allLabPc.map(() => sp.core_poro_amb_mean!),
								phi_res: allLabPc.map(() => sp.core_poro_res_mean!),
								k_amb: allLabPc.map(() => sp.core_perm_air_mean!),
								k_res: allLabPc.map(() => sp.core_perm_liq_mean!)
							}
						: {})
				}
			);

			const scaledArr = res.pc_res || [];
			sp.pc_res_output = scaledArr[0] !== undefined ? Number(scaledArr[0].toFixed(4)) : null;
			if (typeof res.scale_factor === 'number' && Number.isFinite(res.scale_factor)) {
				sp.pc_scale_factor = Number(res.scale_factor.toFixed(6));
			} else if (sp.pc_lab_input > 0 && sp.pc_res_output !== null) {
				sp.pc_scale_factor = Number((sp.pc_res_output / sp.pc_lab_input).toFixed(6));
			}
			sp.pc_scaling_applied = true;

			// Also update loaded SCAL capillary pressure plug dataset in-memory (preserving pc_lab)
			if (validPlugIndices.length > 0 && scaledArr.length === validPlugIndices.length + 1) {
				const updatedPc = [...wellData.scalPc];
				validPlugIndices.forEach((rowIdx, k) => {
					const labVal = Number(plugLabValues[k].toFixed(4));
					const resVal = Number(scaledArr[k + 1].toFixed(4));
					const baseExp = String(
						updatedPc[rowIdx].experiment_type_ori ??
							updatedPc[rowIdx].experiment_type ??
							'MICP'
					);
					updatedPc[rowIdx] = {
						...updatedPc[rowIdx],
						pc_lab: labVal,
						pc_res: resVal,
						pc: resVal,
						experiment_type_ori: baseExp,
						experiment_type: baseExp.includes('RES_SCALED')
							? baseExp
							: `${baseExp}_RES_SCALED`
					};
				});
				wellData.scalPc = updatedPc;
			}

			scalPendingSave = true;
			appStatus.info(
				validPlugIndices.length > 0
					? `Scaled ${validPlugIndices.length} SCAL Pc points (factor ${fmtNum(sp.pc_scale_factor, 4)}×) — click Save to persist`
					: `Converted Lab Pc → Reservoir Pc (${fmtNum(sp.pc_res_output, 3)} psi) — click Save to persist`,
				workbench.wellId ?? undefined
			);
		} catch (e: any) {
			wellData.lastError = e?.message || 'Pc scaling error';
		}
	}

	function restorePcBaseline() {
		const sp = workbench.scalParams;
		if (wellData.scalPc.length > 0) {
			wellData.scalPc = wellData.scalPc.map((row, idx) => {
				const origRow = wellData.originalScalPc[idx];
				const dCur = Number(row.depth ?? row.DEPTH ?? origRow?.depth);
				const dRaw = Number(row.raw_depth ?? origRow?.raw_depth ?? dCur);
				if (Number.isFinite(dCur) && !wellData.isCorePlugInActiveFilter(dRaw, dCur)) {
					return row;
				}
				const labVal = row.pc_lab ?? origRow?.pc_lab ?? origRow?.pc ?? row.pc;
				return {
					...row,
					pc: labVal,
					experiment_type: row.experiment_type_ori ?? 'MICP'
				};
			});
		}
		sp.pc_scaling_applied = false;
		scalPendingSave = true;
		appStatus.info(
			wellData.hasActiveFilter
				? 'Restored active-zone SCAL Pc points to lab baseline (Click Save to persist)'
				: 'Restored SCAL Pc points to lab baseline (Click Save to persist)'
		);
	}

	// ---- Grain / Matrix Density Correlation (project-scoped) ----
		// Multi-log ridge/Huber fit is the default: gamma is heteroscedastic (GR/CGR/SGR mix
		// K/Th/U sources), so joint drivers (RHOB, NPHI, M-parameter, AI) stabilize the trend.
	const GD_DRIVER_FALLBACKS = ['CGR', 'SGR', 'GR', 'GAMMA'];
		const GD_CANDIDATE_PATTERN = /^(CGR|SGR|GR|GAMMA|RHOB|RHOB_HC|NPHI|NPHI_HC|M_LITH|N_LITH|AI|DPHI)$/i;
	const GD_CGD_SAMPLE_KEYS = [
		'grain_density',
		'CGD',
		'grainDensity',
		'GRDEN',
		'RHOG',
		'rho_g',
		'rhog'
	];
		const GD_CGD_CURVES = ['CGD', 'GRDEN', 'RHOMAA', 'CGRAIN_DENSITY', 'RHOMA'];
	// Burke M-N lithology parameters are derived (not stored) curves: offer them as drivers and
	// generate them on demand from RHOB/NPHI (+sonic, else a Gardner estimate).
		const GD_GENERATED_DRIVERS = ['M_LITH', 'N_LITH'];
	const GD_DTC_ALIASES = ['DTC', 'DT', 'DTCO', 'AC', 'DT4P'];

	const gdDriverCurves = $derived(
			Object.keys(wellData.curves).filter((c) => GD_CANDIDATE_PATTERN.test(c))
		);
		/** Burke M/N chips, shown even before they exist so they can be generated on demand. */
		const gdGeneratedDriverCurves = $derived(
			wellData.curves['RHOB'] && wellData.curves['NPHI'] ? GD_GENERATED_DRIVERS : []
		);
		const gdDriverChips = $derived(
			[...new Set([...gdDriverCurves, ...gdGeneratedDriverCurves])].sort((a, b) => {
				const ga = GD_CANDIDATE_PATTERN.test(a) ? 0 : 1;
				const gb = GD_CANDIDATE_PATTERN.test(b) ? 0 : 1;
				return ga - gb || a.localeCompare(b);
			})
		);
		const gdSingleDriverCurves = $derived(
		Object.keys(wellData.curves).filter((c) => /^(CGR|SGR|GR|GAMMA)$/i.test(c))
	);

	/**
	 * Generate Burke M/N lithology parameters from RHOB/NPHI (sonic optional, Gardner fallback)
	 * and merge them into the well curves so they become selectable/spottable drivers. Mirrors
	 * `quick_pp.machine_learning.feature_engineering.mn_lithology_parameters`.
	 */
	function ensureGdGeneratedDrivers() {
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const rhob = wellData.curves['RHOB'];
		const nphi = wellData.curves['NPHI'];
		if (!rhob || !nphi || dept.length === 0) return;
		let dtc: number[] | null = null;
		for (const alias of GD_DTC_ALIASES) {
			const c = wellData.curves[alias];
			if (c && c.some((v) => Number.isFinite(v) && v > 20)) {
				dtc = c;
				break;
			}
		}
		const dtFluid = 189.0;
		const rhoFluid = 1.0;
		const gardnerDtc = (r: number) => {
			const safe = Math.min(Math.max(r, 1.5), 3.1);
			const vp = Math.pow(safe / 0.23, 4);
			return Math.min(Math.max(1e6 / Math.min(Math.max(vp, 3500), 25000), 40), 220);
		};
		const m = new Array<number>(dept.length).fill(Number.NaN);
		const n = new Array<number>(dept.length).fill(Number.NaN);
		for (let i = 0; i < dept.length; i++) {
			const r = Number(rhob[i]);
			const phi = Number(nphi[i]);
			if (!Number.isFinite(r) || !Number.isFinite(phi)) continue;
			const raw = dtc ? Number(dtc[i]) : Number.NaN;
			const dt = Number.isFinite(raw) && raw > 20 ? raw : gardnerDtc(r);
			let denom = r - rhoFluid;
			if (Math.abs(denom) < 0.1) denom = denom >= 0 ? 0.1 : -0.1;
			m[i] = Math.min(Math.max(((dtFluid - dt) / denom) * 0.01, -0.5), 2.0);
			n[i] = Math.min(Math.max((1.0 - phi) / denom, -0.5), 2.0);
		}
		if (!m.some(Number.isFinite)) return;
		wellData.mergeComputedCurves({ DEPTH: dept, M_LITH: m, N_LITH: n });
	}

	function isGdGeneratedDriver(curve: string): boolean {
		return GD_GENERATED_DRIVERS.some((c) => c.toUpperCase() === curve.toUpperCase());
	}

	function resolveGdDriverCol(): string | null {
		const curveNames = Object.keys(wellData.curves);
		const upper = new Map(curveNames.map((c) => [c.toUpperCase(), c]));
		const preferred = (workbench.scalParams.gd_driver_col || 'CGR').toUpperCase();
		for (const cand of [preferred, ...GD_DRIVER_FALLBACKS]) {
			const hit = upper.get(cand.toUpperCase());
			if (hit) return hit;
		}
		return null;
	}

		/** Resolve the requested multi-log driver columns against available well curves. */
		function resolveGdDriverCols(): string[] {
			const upper = new Map(Object.keys(wellData.curves).map((c) => [c.toUpperCase(), c]));
			const resolved: string[] = [];
			for (const name of workbench.scalParams.gd_driver_cols) {
				const hit = upper.get(String(name || '').toUpperCase());
				if (hit && !resolved.includes(hit)) resolved.push(hit);
			}
			return resolved;
		}

		function toggleGdDriverCol(curve: string) {
			if (isGdGeneratedDriver(curve) && !wellData.curves[curve]) ensureGdGeneratedDrivers();
			const cols = [...workbench.scalParams.gd_driver_cols];
			const idx = cols.findIndex((c) => c.toUpperCase() === curve.toUpperCase());
			if (idx >= 0) cols.splice(idx, 1);
			else cols.push(curve);
			workbench.scalParams.gd_driver_cols = cols;
			if (
				!cols.some(
					(c) =>
						c.toUpperCase() ===
						(workbench.scalParams.gd_plot_driver_col ?? '').toUpperCase()
				)
			) {
				workbench.scalParams.gd_plot_driver_col = cols[0] ?? null;
			}
			scalPendingSave = true;
		}

		/**
		 * Per-driver impact on ρ_ma in g/cc: the swing in predicted matrix density across the
		 * observed interquartile range of that driver, |β_j·(q75−q25)|/scale_j. Ranks the drivers
		 * by how much they actually move the prediction (VIF tells you collinearity, this tells
		 * you weightage).
		 */
	function gdDriverImpacts(): Array<{ name: string; impulse: number; share: number }> {
		const sp = workbench.scalParams;
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const raw = sp.gd_driver_cols.map((name, j) => {
			const curve = wellData.curves[name] ?? [];
			const vals: number[] = [];
			if (curve.length === dept.length) {
				for (const i of wellData.visibleIndices) {
					const v = Number(curve[i]);
					if (Number.isFinite(v)) vals.push(v);
				}
			}
			let iqr = 1;
			if (vals.length >= 4) {
				vals.sort((a, b) => a - b);
				const q = (p: number) =>
					vals[Math.min(vals.length - 1, Math.max(0, Math.round(p * (vals.length - 1))))];
				iqr = Math.abs(q(0.75) - q(0.25)) || 0;
			}
			const scale = sp.gd_scale[j] || 1;
			const beta = sp.gd_coef[j] ?? 0;
			return { name, impulse: Math.abs((beta * iqr) / scale) };
		});
		const total = raw.reduce((acc, r) => acc + r.impulse, 0);
		return raw
			.map((r) => ({ ...r, share: total > 1e-12 ? r.impulse / total : 0 }))
			.sort((a, b) => b.impulse - a.impulse);
	}

		/** Build paired core grain-density records with all selected driver values. */
		function buildGrainDensityRecords(driverCols: string[]): Array<Record<string, number>> {
		const records: Array<Record<string, number>> = [];
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
			const driverCurves = driverCols.map((col) => wellData.curves[col] ?? []);

			const nearestDriverValues = (depth: number): number[] | null => {
				if (dept.length === 0) return null;
				if (driverCurves.some((c) => c.length !== dept.length)) return null;
			let lo = 0;
			let hi = dept.length - 1;
			while (lo < hi) {
				const mid = (lo + hi) >> 1;
				if (dept[mid] < depth) lo = mid + 1;
				else hi = mid;
			}
			if (lo > 0 && Math.abs(dept[lo - 1] - depth) < Math.abs(dept[lo] - depth)) lo = lo - 1;
				if (Math.abs(dept[lo] - depth) > 0.5) return null;
				return driverCurves.map((c) => Number(c[lo]));
		};

		const readCgd = (s: Record<string, any>): number => {
			for (const key of GD_CGD_SAMPLE_KEYS) {
				const v = Number(s[key]);
				if (Number.isFinite(v) && v > 0) return v;
			}
			return Number.NaN;
		};

			const pushRecord = (cgd: number, values: number[]): boolean => {
				if (!Number.isFinite(cgd) || values.some((v) => !Number.isFinite(v))) return false;
				const rec: Record<string, number> = { CGD: cgd };
				driverCols.forEach((col, j) => (rec[col] = values[j]));
				records.push(rec);
				return true;
			};

		// Prefer discrete core plug samples (respecting the active filter).
		if (wellData.coreSamples.length > 0) {
			wellData.coreSamples.forEach((s, idx) => {
				const origS = wellData.originalCoreSamples[idx];
				const dCur = Number(s.depth ?? s.DEPTH ?? origS?.depth);
				const dRaw = Number(s.raw_depth ?? origS?.raw_depth ?? dCur);
				if (wellData.hasActiveFilter && !wellData.isCorePlugInActiveFilter(dRaw, dCur)) return;
				const cgd = readCgd(s);
				if (!Number.isFinite(cgd)) return;
					const sampled = driverCols.map((col) => Number(s[col]));
					const values = sampled.every((v) => Number.isFinite(v))
						? sampled
						: (nearestDriverValues(dCur) ?? sampled);
					pushRecord(cgd, values);
			});
		}

			// Fallback / supplement from a continuous CGD curve aligned with the driver curves.
		if (records.length === 0) {
				const cgdCurve = GD_CGD_CURVES.map((n) => wellData.curves[n]).find(
					(c) => c && c.length === dept.length
				);
				if (cgdCurve && driverCurves.every((c) => c.length === dept.length)) {
				for (const i of wellData.visibleIndices) {
						pushRecord(
							Number(cgdCurve[i]),
							driverCurves.map((c) => Number(c[i]))
						);
				}
			}
		}
		return records;
	}

	async function calibrateGrainDensity() {
		const sp = workbench.scalParams;
		wellData.isCalculating = true;
		wellData.lastError = null;
		try {
				const multivariate = sp.gd_mode !== 'single';
				if (multivariate) {
					if (
						sp.gd_driver_cols.some((c) => isGdGeneratedDriver(c) && !wellData.curves[c])
					) {
						ensureGdGeneratedDrivers();
					}
					const driverCols = resolveGdDriverCols();
					if (driverCols.length === 0) {
						throw new Error(
							'Select at least one driver log (GR/CGR/SGR, RHOB, NPHI, M_LITH, N_LITH, AI).'
						);
					}
					const records = buildGrainDensityRecords(driverCols);
					if (records.length < 3) {
						throw new Error(
							'Need at least three core plugs with grain density and all selected driver logs to calibrate.'
						);
					}

					const res = await postJson<{ fit: Record<string, any>; driver_cols: string[] }>(
						'/quick_pp/scal/grain_density_correlation_multivariate',
						{
							driver_cols: driverCols,
							grain_density_col: 'CGD',
							rho_ma_clean: sp.gd_rho_ma_clean,
							alpha: sp.gd_alpha,
							robust: sp.gd_robust,
							rho_ma_min: sp.gd_rho_ma_min,
							rho_ma_max: sp.gd_rho_ma_max,
							data: records
						}
					);

					const fit = res.fit;
					sp.gd_mode = 'multivariate';
					sp.gd_driver_cols = driverCols;
					sp.gd_coef = fit.coef;
					sp.gd_native_slopes = Array.isArray(fit.native_slopes)
						? fit.native_slopes.map(Number)
						: [];
					sp.gd_plot_driver_col = driverCols.includes(sp.gd_plot_driver_col ?? '')
						? sp.gd_plot_driver_col
						: driverCols[0];
					sp.gd_center = fit.center;
					sp.gd_scale = fit.scale;
					sp.gd_intercept = fit.intercept;
					sp.gd_vif = fit.vif ?? {};
					sp.gd_breusch_pagan_p = fit.breusch_pagan_p ?? null;
					sp.gd_resid_mad = fit.resid_mad ?? null;
					sp.gd_rho_ma_min = fit.rho_ma_min;
					sp.gd_rho_ma_max = fit.rho_ma_max;
					sp.gd_r2 = fit.r2;
					sp.gd_rmse = fit.robust_rmse ?? fit.rmse;
					sp.gd_count = fit.count;
					sp.gd_calibrated = true;
					sp.gd_enabled = true;
					scalPendingSave = true;

					await saveGrainDensityToProject();
					appStatus.success(
						`Multi-log grain density fit on ${fit.count} plugs (${driverCols.length} drivers, R²=${fmtNum(fit.r2, 3)}, BP p=${fmtNum(fit.breusch_pagan_p, 2)}) — project-wide`,
						workbench.wellId ?? undefined
					);
					return;
				}

			const driverCol = resolveGdDriverCol();
			if (!driverCol) {
				throw new Error(
						`No gamma driver found. Expected one of ${GD_DRIVER_FALLBACKS.join(', ')} in the well curves.`
				);
			}
				const records = buildGrainDensityRecords([driverCol]);
			if (records.length < 2) {
				throw new Error(
					'Need at least two core plugs with grain density and a driver (CGR/GR) reading to calibrate.'
				);
			}

			const res = await postJson<{
				fit: {
					rho_ma_clean: number;
					k: number;
					driver_clean: number;
					r2: number;
					rmse: number;
					count: number;
					rho_ma_min: number;
					rho_ma_max: number;
				};
				driver_col: string;
			}>('/quick_pp/scal/grain_density_correlation', {
				driver_col: driverCol,
				grain_density_col: 'CGD',
				rho_ma_clean: sp.gd_rho_ma_clean,
				driver_clean: null,
				data: records
			});

			const fit = res.fit;
				sp.gd_mode = 'single';
			sp.gd_driver_col = driverCol;
			sp.gd_rho_ma_clean = fit.rho_ma_clean;
			sp.gd_k = fit.k;
			sp.gd_driver_clean = fit.driver_clean;
			sp.gd_rho_ma_min = fit.rho_ma_min;
			sp.gd_rho_ma_max = fit.rho_ma_max;
			sp.gd_r2 = fit.r2;
			sp.gd_rmse = fit.rmse;
			sp.gd_count = fit.count;
			sp.gd_calibrated = true;
			sp.gd_enabled = true;
			scalPendingSave = true;

			await saveGrainDensityToProject();
			appStatus.success(
				`Grain density correlation calibrated on ${fit.count} plugs (k=${fmtNum(fit.k, 5)}, R²=${fmtNum(fit.r2, 3)}) — applies project-wide`,
				workbench.wellId ?? undefined
			);
		} catch (e: any) {
			wellData.lastError = e?.message || 'Failed to calibrate grain density correlation';
		} finally {
			wellData.isCalculating = false;
		}
	}

	/** Persist the calibrated correlation to project-level module params (shared across wells). */
	async function saveGrainDensityToProject() {
		const pid = workbench.projectId;
		if (!pid) return;
		const sp = workbench.scalParams;
		try {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/module_params`,
				{
					entries: [
						{
							module: 'grain_density',
							key: zoneSelectionKey(),
							label: zoneSelectionLabel(),
							selection: { zones: workbench.selectedZones },
							params: {
								gd_enabled: sp.gd_enabled,
															gd_mode: sp.gd_mode,
								gd_driver_col: sp.gd_driver_col,
															gd_driver_cols: sp.gd_driver_cols,
															gd_plot_driver_col: sp.gd_plot_driver_col,
															gd_coef: sp.gd_coef,
															gd_native_slopes: sp.gd_native_slopes,
															gd_center: sp.gd_center,
															gd_scale: sp.gd_scale,
															gd_intercept: sp.gd_intercept,
															gd_alpha: sp.gd_alpha,
															gd_robust: sp.gd_robust,
															gd_vif: sp.gd_vif,
															gd_breusch_pagan_p: sp.gd_breusch_pagan_p,
															gd_resid_mad: sp.gd_resid_mad,
								gd_rho_ma_clean: sp.gd_rho_ma_clean,
								gd_k: sp.gd_k,
								gd_driver_clean: sp.gd_driver_clean,
								gd_rho_ma_min: sp.gd_rho_ma_min,
								gd_rho_ma_max: sp.gd_rho_ma_max,
								gd_r2: sp.gd_r2,
								gd_rmse: sp.gd_rmse,
								gd_count: sp.gd_count,
								gd_calibrated: sp.gd_calibrated
							}
						}
					]
				}
			);
			if (res?.module_params) projectData.projectModuleParams = res.module_params;
		} catch {
			// Non-fatal: the correlation still lives in scal_params on the well config.
		}
	}

	async function toggleGrainDensityEnabled() {
		workbench.scalParams.gd_enabled = !workbench.scalParams.gd_enabled;
		scalPendingSave = true;
		await saveGrainDensityToProject();
	}

	async function saveScalToWell() {
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		if (!pid || !wid) return;

		wellData.isCalculating = true;
		wellData.lastError = null;
		const sp = workbench.scalParams;
		try {
			// 1. Save pending computed log curves (CPORE, CPERM, CPORE_AMB, CPERM_AIR, CPORE_ORI, CPERM_ORI)
			if (wellData.hasPendingComputed('scal')) {
				await wellData.saveModuleComputed('scal', 'SCAL & Core Curves Saved ✓');
			}

			// 2. Save updated discrete core plugs (including porosity_amb, perm_air, and remark lineage)
			if (wellData.coreSamples.length > 0) {
				await saveAncillaryItems(pid, wid, 'core_samples', 'samples', wellData.coreSamples);
				wellData.originalCoreSamples = wellData.coreSamples.map((s) => ({ ...s }));
			}

			// 3. Save updated SCAL capillary pressure rows (if present)
			if (wellData.scalPc.length > 0) {
				await saveAncillaryItems(pid, wid, 'scal_pc', 'pc_data', wellData.scalPc);
				wellData.originalScalPc = wellData.scalPc.map((s) => ({ ...s }));
			}

			// 4. Persist SCAL, Core Overburden/Klinkenberg & Lab-to-Reservoir Pc parameters into well config
			const extraConfig: Record<string, any> = {
				scal_params: { ...sp },
				core_corrected: sp.core_corrected,
				core_lithology: sp.core_lithology,
				net_confining_stress: sp.net_confining_stress,
				mean_pore_pressure: sp.mean_pore_pressure,
				compaction_coeff: sp.compaction_coeff,
				perm_compaction_coeff: sp.perm_compaction_coeff,
				klinkenberg_method: sp.klinkenberg_method,
				core_poro_amb_mean: sp.core_poro_amb_mean,
				core_poro_res_mean: sp.core_poro_res_mean,
				core_perm_air_mean: sp.core_perm_air_mean,
				core_perm_liq_mean: sp.core_perm_liq_mean,
				pc_scaling_applied: sp.pc_scaling_applied,
				pc_scale_factor: sp.pc_scale_factor,
				ift_lab: sp.ift_lab,
				theta_lab: sp.theta_lab,
				ift_res: sp.ift_res,
				theta_res: sp.theta_res,
				ift: sp.ift_res,
				theta: sp.theta_res,
				pc_lab_input: sp.pc_lab_input,
				pc_res_output: sp.pc_res_output,
				pc_lab_ref: sp.pc_lab_input,
				pc_res_ref: sp.pc_res_output
			};

			const cfgRes = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/config`,
				{ extra: extraConfig }
			);
			if (cfgRes?.config) {
				wellData.config = { ...wellData.config, ...cfgRes.config };
			} else {
				wellData.config = { ...wellData.config, ...extraConfig };
			}

			// 5. Persist SCAL parameters keyed by the active zone / depth selection for auto-restore
			await wellData.persistModuleParams([], ['scal']);

			scalPendingSave = false;
			wellData.lastSavedMessage = 'SCAL, CPORE/CPERM & Pc Saved ✓';
			appStatus.success(
				'Saved CPORE/CPERM curves, core plugs, Pc scaling & SCAL parameters to well',
				wid
			);
		} catch (e: any) {
			wellData.lastError = e?.message || 'Failed to save SCAL & core updates';
		} finally {
			wellData.isCalculating = false;
		}
	}
	let scalProvenanceEnvelope = $derived.by((): CalculationProvenanceEnvelope => {
		const sp = workbench.scalParams;
		const cporeArr = wellData.curves['CPORE'] ?? [];
		const { staleUpstream, staleDownstream } = splitStalenessForOutputs(
			['CPORE', 'CPERM', 'RHOM'],
			wellData.staleCurvesMeta,
			wellData.staleCurveNames
		);
		const shiftSummary = summarizeCoreShift({
			mode: wellData.coreShiftMode,
			deltaM: wellData.coreShiftDelta,
			stretchFactor: wellData.coreStretchFactor,
			tiePoints: wellData.coreTiePoints,
			unit: depthDisplay.unit
		});
		const warnings: string[] = [];
		if (wellData.coreSamples.length > 0 && !wellData.coreShiftApplied && Math.abs(wellData.coreShiftDelta) < 1e-4) {
			warnings.push('Core plugs have no recorded depth shift; verify core-to-log depth alignment before calibration.');
		}
		if (wellData.coreSamples.length > 0 && !sp.core_corrected) {
			warnings.push('Overburden stress & Klinkenberg corrections have not been applied (ambient core basis).');
		}
		const anchors = [
			'sw-standalone-core-pc',
			'method-core-depth-shift',
			'method-core-overburden-klinkenberg',
			'method-grain-density-correlation'
		];
		return {
			module: 'scal',
			method: sp.core_corrected ? 'nobp_klinkenberg_corrected' : 'ambient_core_prep',
			basis: projectData.poroSatBasis ?? 'total',
			ssot_anchor: anchors[0],
			ssot_anchors: anchors,
			triggered_by: 'ui',
			saved: wellData.hasPendingComputed('scal') ? false : sp.core_corrected || sp.pc_scaling_applied ? true : null,
			params_used: {
				core_shift: {
					value: shiftSummary,
					origin: wellData.coreShiftApplied ? 'calibrated' : 'default'
				},
				stress_klinkenberg: {
					value: sp.core_corrected ? 'NOBP + Klinkenberg' : 'Ambient (uncorrected)',
					origin: sp.core_corrected ? 'calibrated' : 'default'
				},
				pc_scaling: {
					value: sp.pc_scaling_applied ? 'Lab → Reservoir IFT scaled' : 'Unscaled lab Pc',
					origin: sp.pc_scaling_applied ? 'calibrated' : 'default'
				},
				grain_density_corr: {
					value: sp.gd_enabled
						? `enabled (R²=${sp.gd_r2 != null ? Number(sp.gd_r2).toFixed(2) : '—'})`
						: 'disabled',
					origin: sp.gd_enabled ? 'calibrated' : 'default'
				}
			},
			qc: computeClippingQc(cporeArr, 0.0, 0.5),
			warnings,
			stale_upstream: staleUpstream,
			stale_downstream: staleDownstream
		};
	});
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<!-- Module Header -->
	<div
		class="flex h-8 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 text-xs"
	>
		<span class="font-semibold text-[var(--text-primary)]">
			Core Depth Shift, Stress &amp; Pc Prep
		</span>
		<span
			class="mono-num rounded-xs border border-slate-300 bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold text-slate-700"
		>
			SINGLE-WELL LAB
		</span>
	</div>

	<div class="flex-1 overflow-y-auto">
		<SavedParamsIndicator modules={['scal']} />
		<ParameterSection
			title="1. Core Depth Shift & Alignment"
			badge={coreShiftSectionBadge}
			defaultOpen={false}
		>
			<CoreDepthShiftPanel defaultTarget="combined" />
		</ParameterSection>

		<ParameterSection
			title="2. Core Overburden & Klinkenberg"
			badge={wellData.hasActiveFilter
				? `${activeCorePlugCount}/${totalCorePlugCount} PLUGS • ZONE`
				: workbench.scalParams.core_corrected
					? `${totalCorePlugCount} PLUGS • RES`
					: `${totalCorePlugCount} PLUGS`}
			defaultOpen={false}
		>
			<div class="grid grid-cols-3 gap-1">
				{#each [['sandstone', 'Consolidated Sand', '4.5e-6 (1/psi) — well-consolidated sandstone'], ['friable_sandstone', 'Friable Sand', '8.0e-6 (1/psi) — friable / poorly cemented sandstone'], ['carbonate', 'Carbonate', '2.5e-6 (1/psi) — stiff / well-cemented limestone or dolomite']] as [l, lbl, tip]}
					<button
						type="button"
						title={tip}
						onclick={() =>
							setCoreLithology(l as 'sandstone' | 'friable_sandstone' | 'carbonate')}
						class="h-6 rounded-sm border px-1 text-[10.5px] font-medium {workbench
							.scalParams.core_lithology === l
							? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
					>
						{lbl}
					</button>
				{/each}
			</div>
			<div
				class="mt-0.5 flex items-center justify-between text-[9.5px] text-[var(--text-muted)]"
			>
				<span>Compaction Coeff (c<sub>φ</sub> / c<sub>k</sub>):</span>
				<span class="mono-num font-semibold text-[var(--text-secondary)]">
					{workbench.scalParams.compaction_coeff.toExponential(1)} / {workbench.scalParams.perm_compaction_coeff.toExponential(
						1
					)} psi⁻¹
				</span>
			</div>

			<div
				class="mt-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
			>
				<label
					class="flex items-center gap-1.5 text-[10px] font-semibold text-[var(--text-primary)]"
				>
					<input
						type="checkbox"
						bind:checked={workbench.scalParams.use_log_stress_profile}
					/>
					Estimate stress profile from logs
				</label>
				{#if workbench.scalParams.use_log_stress_profile}
					<div class="mt-1 grid grid-cols-2 gap-1">
						<label class="text-[9px] text-[var(--text-muted)]">
							TVD curve
							<select
								bind:value={workbench.scalParams.stress_tvd_curve}
								class="mt-0.5 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] text-[var(--text-primary)]"
							>
								{#each stressDepthCurves as curve (curve)}
									<option value={curve}>{curve}</option>
								{/each}
							</select>
						</label>
						<label class="text-[9px] text-[var(--text-muted)]">
							Bulk density (g/cm³)
							<select
								bind:value={workbench.scalParams.stress_rhob_curve}
								class="mt-0.5 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] text-[var(--text-primary)]"
							>
								{#each stressRhobCurves as curve (curve)}
									<option value={curve}>{curve}</option>
								{/each}
							</select>
						</label>
						<label class="text-[9px] text-[var(--text-muted)]">
							DTC (optional)
							<select
								bind:value={workbench.scalParams.stress_dtc_curve}
								class="mt-0.5 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] text-[var(--text-primary)]"
							>
								<option value="">Use fixed ν</option>
								{#each stressDtcCurves as curve (curve)}
									<option value={curve}>{curve}</option>
								{/each}
							</select>
						</label>
						<label class="text-[9px] text-[var(--text-muted)]">
							DTS (optional)
							<select
								bind:value={workbench.scalParams.stress_dts_curve}
								class="mt-0.5 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] text-[var(--text-primary)]"
							>
								<option value="">Use fixed ν</option>
								{#each stressDtsCurves as curve (curve)}
									<option value={curve}>{curve}</option>
								{/each}
							</select>
						</label>
					</div>
					<div class="mt-1 grid grid-cols-2 gap-1">
						<label class="text-[9px] text-[var(--text-muted)]">
							Gradient units
							<select
								value={workbench.scalParams.stress_depth_unit}
								onchange={(event) =>
									setStressDepthUnit(
										(event.currentTarget as HTMLSelectElement).value as
											| 'm'
											| 'ft'
									)}
								class="mt-0.5 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] text-[var(--text-primary)]"
							>
								<option value="m">meters (psi/m)</option>
								<option value="ft">feet (psi/ft)</option>
							</select>
						</label>
						<label class="text-[9px] text-[var(--text-muted)]">
							Pore-pressure gradient (psi/{workbench.scalParams.stress_depth_unit})
							<input
								type="number"
								min="0"
								step="0.01"
								bind:value={workbench.scalParams.stress_pore_pressure_gradient}
								class="mt-0.5 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[10px] text-[var(--text-primary)]"
							/>
						</label>
						<label class="text-[9px] text-[var(--text-muted)]">
							Biot coefficient α
							<input
								type="number"
								min="0"
								max="1"
								step="0.05"
								bind:value={workbench.scalParams.stress_biot_coefficient}
								class="mt-0.5 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[10px] text-[var(--text-primary)]"
							/>
						</label>
						<label class="text-[9px] text-[var(--text-muted)]">
							Fallback Poisson’s ratio ν
							<input
								type="number"
								min="0"
								max="0.49"
								step="0.01"
								bind:value={workbench.scalParams.stress_poisson_ratio}
								class="mt-0.5 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[10px] text-[var(--text-primary)]"
							/>
						</label>
					</div>
					<p class="mt-1 text-[9px] leading-snug text-[var(--text-muted)]">
						Use positive-down TVD from the surface; DEPT is only an MD-as-TVD
						approximation. This assumes an onshore/surface datum, integrates RHOB to
						depth, and uses the selected pore-pressure gradient. DTC/DTS provide dynamic
						ν when both are valid; NCS is the mean effective stress under a
						uniaxial-strain assumption.
					</p>
					<button
						type="button"
						disabled={wellData.isCalculating || stressRhobCurves.length === 0}
						onclick={estimateStressProfileFromButton}
						class="mt-1 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 text-[10px] font-semibold text-[var(--text-primary)] hover:bg-slate-200 disabled:opacity-50"
					>
						Estimate &amp; Add Stress Curves
					</button>
					{#if stressProfile && stressProfileNcsRange}
						<div class="mt-1 text-[9px] text-emerald-700">
							Profile ready: {stressProfile.length} rows • NCS {fmtNum(
								stressProfileNcsRange.min,
								0
							)}–{fmtNum(stressProfileNcsRange.max, 0)} psi
						</div>
					{/if}
				{:else}
					<NumericScrubber
						label="Net Confining Stress"
						bind:value={workbench.scalParams.net_confining_stress}
						unit="psi"
						min={500}
						max={12000}
						step={250}
						onrun={runCoreCorrections}
					/>
				{/if}
			</div>
			<NumericScrubber
				label="Lab Mean Gas Pressure"
				bind:value={workbench.scalParams.mean_pore_pressure}
				unit="psi"
				min={15}
				max={200}
				step={5}
				onrun={runCoreCorrections}
			/>

			<div class="mt-1 flex gap-1.5">
				<button
					type="button"
					disabled={wellData.isCalculating}
					onclick={runCoreCorrections}
					class="h-7 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 text-xs font-semibold text-[var(--text-primary)] hover:bg-slate-200 disabled:opacity-50"
				>
					Apply Stress & Klinkenberg Corrections
				</button>
				<button
					type="button"
					disabled={wellData.isCalculating || !canSaveScal}
					onclick={saveScalToWell}
					title="Persist reservoir-corrected CPORE/CPERM curves, core plugs (preserving CPORE_AMB & CPERM_AIR lineage), and stress parameters to well"
					class="h-7 shrink-0 rounded-sm border border-emerald-600 bg-emerald-600 px-2.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:border-[var(--border-hairline)] disabled:bg-[var(--bg-surface)] disabled:text-[var(--text-muted)] disabled:opacity-45"
				>
					Save
				</button>
			</div>

			<div
				class="mt-1.5 rounded-sm border border-[var(--accent-primary)]/25 bg-blue-50/60 px-2 py-1.5 text-[9.5px] leading-snug text-slate-700"
				title="Controlled globally from the Top Bar Basis Contract toggle"
			>
				<div class="flex items-center justify-between font-semibold text-[var(--accent-primary)]">
					<span>Basis Contract (SSOT): {scalBasis.basisLabel}</span>
					<span class="text-[9px] text-[var(--text-muted)]">Top Bar</span>
				</div>
				<div class="mt-0.5 text-[var(--text-secondary)]">{scalBasis.coreDryingNote}</div>
				<div class="mt-0.5 text-[var(--text-secondary)]">{scalBasis.scalNote}</div>
			</div>

			{#if workbench.scalParams.core_poro_amb_mean !== null && workbench.scalParams.core_poro_res_mean !== null}
				<div
					class="mt-1.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px]"
				>
					<div class="grid grid-cols-2 gap-1">
						<div>
							<span class="text-[var(--text-muted)]">Mean Φ (Amb → Res):</span>
							<div class="mono-num font-semibold">
								{fmtNum(workbench.scalParams.core_poro_amb_mean, 3)} → {fmtNum(
									workbench.scalParams.core_poro_res_mean,
									3
								)}
							</div>
						</div>
						<div>
							<span class="text-[var(--text-muted)]">Mean K (Gas → Liq):</span>
							<div class="mono-num font-semibold">
								{fmtNum(workbench.scalParams.core_perm_air_mean, 1)} → {fmtNum(
									workbench.scalParams.core_perm_liq_mean,
									1
								)} mD
							</div>
						</div>
					</div>
					<div
						class="mt-1 flex items-center justify-between border-t border-[var(--border-hairline)] pt-1 text-[9px] text-[var(--text-muted)]"
					>
						<span>Lineage: CPORE_AMB → CPORE • CPERM_AIR → CPERM</span>
						{#if workbench.scalParams.core_corrected}
							<button
								type="button"
								onclick={restoreCoreBaseline}
								class="font-semibold text-amber-700 hover:underline"
							>
								Restore Ambient
							</button>
						{/if}
					</div>
				</div>
			{/if}
		</ParameterSection>

		<ParameterSection
			title="3. Lab-to-Reservoir Pc Scaling"
			badge={workbench.scalParams.pc_scaling_applied
				? `×${fmtNum(workbench.scalParams.pc_scale_factor, 4)}`
				: wellData.scalPc.length > 0
					? `${wellData.scalPc.length} PTS`
					: undefined}
			defaultOpen={false}
		>
			<NumericScrubber
				label="Lab Capillary Pressure"
				bind:value={workbench.scalParams.pc_lab_input}
				unit="psi"
				min={0.1}
				max={2000}
				step={5.0}
				onrun={runPcScaling}
			/>
			<div class="grid grid-cols-2 gap-x-2">
				<NumericScrubber
					label="σ Lab (Hg/Air=480)"
					bind:value={workbench.scalParams.ift_lab}
					unit="dyn/cm"
					min={10}
					max={500}
					step={5}
					onrun={runPcScaling}
				/>
				<NumericScrubber
					label="θ Lab (Hg/Air=140)"
					bind:value={workbench.scalParams.theta_lab}
					unit="deg"
					min={0}
					max={180}
					step={5}
					onrun={runPcScaling}
				/>
				<NumericScrubber
					label="σ Reservoir"
					bind:value={workbench.scalParams.ift_res}
					unit="dyn/cm"
					min={1}
					max={80}
					step={1}
					onrun={runPcScaling}
				/>
				<NumericScrubber
					label="θ Reservoir"
					bind:value={workbench.scalParams.theta_res}
					unit="deg"
					min={0}
					max={90}
					step={1}
					onrun={runPcScaling}
				/>
			</div>
			<div class="mt-1 flex gap-1.5">
				<button
					type="button"
					onclick={runPcScaling}
					class="h-6 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[11px] font-semibold text-[var(--text-primary)] hover:bg-slate-200"
				>
					Convert Lab Pc → Reservoir Pc
				</button>
				<button
					type="button"
					disabled={wellData.isCalculating || !canSaveScal}
					onclick={saveScalToWell}
					title="Persist scaled Pc dataset (preserving pc_lab lineage) and IFT/contact-angle parameters to well"
					class="h-6 shrink-0 rounded-sm border border-emerald-600 bg-emerald-600 px-2.5 text-[11px] font-semibold text-white hover:bg-emerald-700 disabled:border-[var(--border-hairline)] disabled:bg-[var(--bg-surface)] disabled:text-[var(--text-muted)] disabled:opacity-45"
				>
					Save
				</button>
			</div>
			{#if workbench.scalParams.pc_res_output !== null}
				<div
					class="mt-1 rounded-sm border border-blue-200 bg-blue-50 px-2 py-1 text-xs text-blue-900"
				>
					<div class="mono-num flex items-center justify-between font-semibold">
						<span
							>Reservoir Pc = {fmtNum(workbench.scalParams.pc_res_output, 3)} psi</span
						>
						{#if workbench.scalParams.pc_scale_factor !== null}
							<span class="text-[10px] text-blue-700">
								Factor = {fmtNum(workbench.scalParams.pc_scale_factor, 4)}×
							</span>
						{/if}
					</div>
					{#if wellData.scalPc.length > 0}
						<div
							class="mt-0.5 flex items-center justify-between border-t border-blue-200/70 pt-0.5 text-[9px] text-blue-800"
						>
							<span>Scaled {wellData.scalPc.length} SCAL Pc pts (pc_lab → pc)</span>
							{#if workbench.scalParams.pc_scaling_applied}
								<button
									type="button"
									onclick={restorePcBaseline}
									class="font-semibold text-amber-800 hover:underline"
								>
									Restore Lab Pc
								</button>
							{/if}
						</div>
					{/if}
				</div>
			{/if}
		</ParameterSection>

		<ParameterSection
			title="4. Grain Density Correlation"
			badge={workbench.scalParams.gd_calibrated
				? workbench.scalParams.gd_enabled
							? `${workbench.scalParams.gd_mode === 'multivariate' ? `${workbench.scalParams.gd_driver_cols.length} DRV` : `k=${fmtNum(workbench.scalParams.gd_k, 5)}`} • ON`
							: `${workbench.scalParams.gd_mode === 'multivariate' ? `${workbench.scalParams.gd_driver_cols.length} DRV` : `k=${fmtNum(workbench.scalParams.gd_k, 5)}`} • OFF`
				: 'PROJECT'}
			defaultOpen={false}
		>
			<p class="mb-1 text-[9.5px] leading-snug text-[var(--text-muted)]">
						Calibrate a project-wide matrix density trend from core grain density. Gamma logs
						are heteroscedastic (GR/CGR/SGR mix K/Th/U and heavy-mineral outliers), so the
						<strong>multi-log</strong> ridge/Huber fit is the default and jointly regresses RHOB,
						NPHI, Burke M-parameter or AI alongside gamma:
				<span class="mono-num text-[var(--text-secondary)]">
							ρ<sub>ma</sub> = b<sub>0</sub> + Σ β<sub>j</sub>·(log<sub>j</sub> − c<sub>j</sub>)/s<sub>j</sub>
				</span>. When enabled, this overrides the mineral-model ρ<sub>ma</sub> in the
				Lithology &amp; Porosity density-porosity calculation.
			</p>

					<div class="flex gap-1">
						{#each [['multivariate', 'Multi-log'], ['single', 'Single gamma']] as [m, lbl]}
							<button
								type="button"
								onclick={() => {
									workbench.scalParams.gd_mode = m as 'single' | 'multivariate';
									scalPendingSave = true;
								}}
								class="h-6 flex-1 rounded-sm border px-1 text-[10px] font-medium {workbench
									.scalParams.gd_mode === m
									? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
					>
								{lbl}
							</button>
						{/each}
					</div>

					{#if workbench.scalParams.gd_mode === 'multivariate'}
						<div class="mt-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
							<div class="flex items-center justify-between text-[9px] text-[var(--text-muted)]">
								<span class="font-semibold text-[var(--text-secondary)]">Driver logs</span>
								<span>{resolveGdDriverCols().length} selected</span>
							</div>
							<div class="mt-1 flex flex-wrap gap-1">
								{#each gdDriverChips as curve (curve)}
									{@const active = workbench.scalParams.gd_driver_cols.some(
										(c) => c.toUpperCase() === curve.toUpperCase()
									)}
									{@const pending = isGdGeneratedDriver(curve) && !wellData.curves[curve]}
									<button
										type="button"
										title={pending
											? `${curve} is not stored yet — clicking generates it from RHOB/NPHI (+sonic or Gardner estimate)`
											: curve}
										onclick={() => toggleGdDriverCol(curve)}
										class="h-5 rounded-xs border px-1.5 text-[9.5px] font-medium transition-colors {active
											? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
											: pending
												? 'border-dashed border-amber-400 bg-amber-50 text-amber-800'
												: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
									>
										{curve}{pending ? '+' : ''}
									</button>
								{/each}
						{#if gdDriverChips.length === 0}
									<span class="text-[9px] text-amber-700"
										>No driver curves loaded (GR/CGR/SGR, RHOB, NPHI, M_LITH, N_LITH, AI).</span
									>
						{/if}
							</div>
							{#if gdDriverChips.some((c) => isGdGeneratedDriver(c))}
								<p class="mt-0.5 text-[8.5px] leading-snug text-[var(--text-muted)]">
									<span class="text-amber-700">M_LITH+/N_LITH+</span>: Burke M-N parameters, generated
									from RHOB/NPHI with a Gardner sonic estimate when DTC is absent.
								</p>
							{/if}
							<div class="mt-1 grid grid-cols-3 gap-1">
								<NumericScrubber
									label="Ridge α"
									bind:value={workbench.scalParams.gd_alpha}
									min={0}
									max={20}
									step={0.5}
									decimals={1}
									onchange={() => {
										scalPendingSave = true;
									}}
								/>
								<label class="text-[9px] text-[var(--text-muted)]">
									Huber robust
									<button
										type="button"
										onclick={() => {
											workbench.scalParams.gd_robust = !workbench.scalParams.gd_robust;
											scalPendingSave = true;
										}}
										class="mt-0.5 h-6 w-full rounded-sm border px-1 text-[10px] font-semibold {workbench
											.scalParams.gd_robust
											? 'border-emerald-600 bg-emerald-50 text-emerald-700'
											: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-muted)]'}"
									>
										{workbench.scalParams.gd_robust ? 'IRLS ON' : 'Off (OLS)'}
									</button>
								</label>
								<div class="text-[9px] text-[var(--text-muted)]">
									<NumericScrubber
										label="Clean anchor ρclean"
										unit="g/cc"
										bind:value={workbench.scalParams.gd_rho_ma_clean}
										min={2.5}
										max={2.9}
										step={0.01}
										decimals={2}
										onchange={() => {
											scalPendingSave = true;
										}}
									/>
								</div>
							</div>
				</div>
					{:else}
						<div class="grid grid-cols-2 gap-1">
							<label class="text-[9px] text-[var(--text-muted)]">
								Driver log
								<select
									bind:value={workbench.scalParams.gd_driver_col}
									class="mt-0.5 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] text-[var(--text-primary)]"
								>
									{#if gdSingleDriverCurves.length === 0}
										<option value="CGR">CGR (auto)</option>
									{/if}
									{#each gdSingleDriverCurves as curve (curve)}
										<option value={curve}>{curve}</option>
									{/each}
								</select>
							</label>
							<div class="text-[9px] text-[var(--text-muted)]">
								<NumericScrubber
									label="Clean-sand anchor ρclean"
									unit="g/cc"
									bind:value={workbench.scalParams.gd_rho_ma_clean}
									min={2.5}
									max={2.9}
									step={0.01}
									decimals={2}
									onchange={() => {
										scalPendingSave = true;
									}}
								/>
							</div>
						</div>
					{/if}

			<button
				type="button"
				disabled={wellData.isCalculating}
				onclick={calibrateGrainDensity}
						title="Fit the correlation from core grain density across the active interval, then persist project-wide"
				class="mt-1.5 h-7 w-full rounded-sm bg-[var(--accent-primary)] px-2.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
			>
				{wellData.isCalculating ? 'Calibrating...' : 'Calibrate from Core'}
			</button>

			{#if workbench.scalParams.gd_calibrated}
				<div
					class="mt-1 rounded-sm border border-blue-200 bg-blue-50 px-2 py-1 text-xs text-blue-900"
				>
					<div class="mono-num flex items-center justify-between font-semibold">
								{#if workbench.scalParams.gd_mode === 'multivariate'}
									<span>ρ<sub>ma</sub> = {fmtNum(workbench.scalParams.gd_intercept ?? workbench.scalParams.gd_rho_ma_clean, 3)} + Σ β<sub>j</sub>·z<sub>j</sub></span>
								{:else}
									<span>
										ρ<sub>ma</sub> = {fmtNum(workbench.scalParams.gd_rho_ma_clean, 2)} + {fmtNum(
											workbench.scalParams.gd_k,
											5
										)}·(driver − {fmtNum(workbench.scalParams.gd_driver_clean, 1)})
									</span>
								{/if}
					</div>
					<div
						class="mt-0.5 flex items-center justify-between border-t border-blue-200/70 pt-0.5 text-[9px] text-blue-800"
					>
						<span>
							R² = {fmtNum(workbench.scalParams.gd_r2 ?? 0, 3)} • RMSE = {fmtNum(
								workbench.scalParams.gd_rmse ?? 0,
								4
							)} • n = {workbench.scalParams.gd_count ?? 0}
									{#if workbench.scalParams.gd_breusch_pagan_p !== null}
										• BP p = {fmtNum(workbench.scalParams.gd_breusch_pagan_p, 2)}
									{/if}
						</span>
						<button
							type="button"
							onclick={toggleGrainDensityEnabled}
							class="font-semibold {workbench.scalParams.gd_enabled
								? 'text-emerald-700'
								: 'text-amber-800'} hover:underline"
						>
							{workbench.scalParams.gd_enabled ? 'Applied in Porosity ✓' : 'Enable in Porosity'}
						</button>
					</div>
							{#if workbench.scalParams.gd_mode === 'multivariate'}
								<div class="mt-0.5 space-y-0.5 border-t border-blue-200/70 pt-0.5 text-[9px] text-blue-800">
									<div
										class="mono-num break-words font-semibold text-blue-900"
										title="Same model expressed in raw log units: ρma = b₀ + Σ (native slope)·log"
									>
										ρ<sub>ma</sub> = {fmtNum(workbench.scalParams.gd_intercept ?? workbench.scalParams.gd_rho_ma_clean, 3)}
										{#each workbench.scalParams.gd_driver_cols as name, j (name)}
											{@const raw = workbench.scalParams.gd_native_slopes[j] ?? 0}
											{raw >= 0 ? ' + ' : ' − '}{fmtNum(Math.abs(raw), Math.abs(raw) < 0.01 ? 5 : 4)}·{name}
										{/each}
									</div>
									{#each gdDriverImpacts() as row (row.name)}
										{@const j = workbench.scalParams.gd_driver_cols.indexOf(row.name)}
										<div class="mono-num flex items-center justify-between gap-1">
											<span class="truncate">{row.name}</span>
											<span class="flex shrink-0 items-center gap-1">
												<span class="inline-block h-1 w-10 overflow-hidden rounded-full bg-blue-200/70">
													<span
														class="block h-full rounded-full bg-[var(--accent-primary)]"
														style="width: {Math.round(row.share * 100)}%"
													></span>
												</span>
												<span>
													β = {fmtNum(workbench.scalParams.gd_coef[j] ?? 0, 4)}{#if Object.keys(workbench.scalParams.gd_vif).length > 0} · VIF = {fmtNum(
														workbench.scalParams.gd_vif[row.name] ?? 1,
														1
													)}{/if}{row.impulse > 0 ? ` · Δρ ${fmtNum(row.impulse, 3)}` : ''}
												</span>
											</span>
										</div>
									{/each}
									<p class="text-[8.5px] leading-snug text-blue-700/80">
										Native equation uses raw log units. Bar/Δρ = swing in ρ<sub>ma</sub> across each
										driver's observed IQR — the actual weightage; β is the standardized coefficient.
									</p>
									{#if (workbench.scalParams.gd_r2 ?? 1) < 0.15}
										<p class="text-[8.5px] leading-snug font-semibold text-amber-800">
											⚠ R² is near zero — none of the selected logs control grain density in this
											interval (common in carbonates). The correlation is effectively a constant
											ρ<sub>ma</sub> ≈ {fmtNum(workbench.scalParams.gd_intercept ?? 2.65, 3)} g/cc; consider
											disabling it or a different driver set.
										</p>
									{/if}
								</div>
							{/if}
				</div>
			{/if}
		</ParameterSection>

		<div class="m-2">
			<CalculationProvenanceDrawer
				envelope={scalProvenanceEnvelope}
				title="Core & Pc Prep Equation & Provenance"
				runHistory={wellData.getModuleRunHistory(['scal', 'core_prep'])}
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
		class="flex h-9 shrink-0 items-center gap-1.5 border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5"
	>
		<button
			type="button"
			disabled={wellData.isCalculating || wellData.isSaving}
			onclick={async () => {
				await runCoreCorrections();
				await runPcScaling();
			}}
			class="h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-2.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
		>
			{wellData.isCalculating ? 'Applying...' : 'Apply Core & Pc Corrections'}
		</button>
		<button
			type="button"
			disabled={wellData.isCalculating || wellData.isSaving || !canSaveScal}
			onclick={saveScalToWell}
			title={wellData.getPendingSaveTooltip(
				'scal',
				'Save CPORE/CPERM curves, core plugs, scaled Pc & SCAL parameters to well'
			)}
			class="h-7 shrink-0 rounded-sm border border-emerald-600 bg-emerald-600 px-3 text-xs font-semibold text-white hover:bg-emerald-700 disabled:border-[var(--border-hairline)] disabled:bg-[var(--bg-surface)] disabled:text-[var(--text-muted)] disabled:opacity-45"
		>
			{wellData.isSaving ? 'Saving...' : 'Save Core & Pc'}
		</button>
	</div>
</div>
