<script lang="ts">
	import { onMount } from 'svelte';
	import { postJson } from '$lib/api/client';
	import NumericScrubber from '$lib/components/workbench/NumericScrubber.svelte';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import SavedParamsIndicator from '$lib/components/workbench/SavedParamsIndicator.svelte';
	import { appStatus } from '$lib/state/status.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { projectParams } from '$lib/state/projectParams.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { fmtNum } from '$lib/utils/formatters';

	// Multi-well FWL & Contact Optimizer state
	// Optimizer settings live in shared project state so they are saved/restored per zone selection
	const so = projectData.shfOptParams;
	let fwlOptResult = $state<any>(null);

	let calculatedZones = $derived.by(() => {
		const sr = projectData.shfResult;
		const allowedZones =
			workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
		const minD = workbench.depthFilter?.min ?? -Infinity;
		const maxD = workbench.depthFilter?.max ?? Infinity;
		const found = new Set<string>();

		if (sr?.zones && sr?.shf) {
			for (let i = 0; i < sr.zones.length; i++) {
				const zn = sr.zones[i]?.trim();
				if (!zn || zn === 'Unknown' || zn === 'None' || zn === 'nan') continue;
				if (allowedZones && !allowedZones.has(zn)) continue;
				const d = sr.depths?.[i];
				if (typeof d === 'number' && (d < minD || d > maxD)) continue;
				const shfVal = sr.shf[i];
				if (typeof shfVal === 'number' && Number.isFinite(shfVal)) {
					found.add(zn);
				}
			}
		}

		for (const zn of Object.keys(projectData.shfParams.fwlByZone)) {
			if (!allowedZones || allowedZones.has(zn)) {
				found.add(zn);
			}
		}

		return Array.from(found).sort();
	});

	let contactHeaderLabel = $derived.by(() => {
		const fs = projectData.shfParams.fluidSystem ?? 'auto';
		if (fs === 'gas_water' || fs === 'gas') return 'GWC / TTZ';
		if (fs === 'oil_water' || fs === 'oil') return 'OWC / TTZ';
		const hasGas = projectData.stickPlotResult?.wells.some(
			(w) =>
				w.gas_flag?.some((f) => f === 1) ||
				(w.bvg && w.bvg.some((v) => v !== null && Number(v) > 0.005)) ||
				w.contacts?.some(
					(c) => c.type.toUpperCase() === 'GWC' || c.type.toUpperCase() === 'GOC'
				)
		);
		return hasGas ? 'GWC / TTZ' : 'Contact / TTZ';
	});

	const MODEL_META: Record<
		'leverett_j' | 'skelt_harrison' | 'cuddy',
		{ label: string; badge: string; fitTitle: string; formula: string }
	> = {
		leverett_j: {
			label: 'Leverett-J',
			badge: 'J-Curve Fit',
			fitTitle: 'SCAL Leverett-J Curve Fit',
			formula: 'J = a · Swn^(-b)'
		},
		skelt_harrison: {
			label: 'Skelt-Harrison',
			badge: 'Pc Curve Fit',
			fitTitle: 'SCAL Skelt-Harrison Pc Fit',
			formula: 'Sw = 1 - a·exp(-(b/(h+d))^c)'
		},
		cuddy: {
			label: 'Cuddy Bvw',
			badge: 'BVW Fit',
			fitTitle: 'SCAL Cuddy BVW Fit',
			formula: 'BVW = φ·Sw = a · Pc^(-b)'
		}
	};

	const ROCK_COLORS = ['#2563eb', '#16a34a', '#d97706', '#dc2626', '#9333ea', '#0891b2'];

	onMount(() => {
		// Initialize sensible default FWL (TVDSS) based on current well TVDSS range or contact if still at default 2500m
		if (wellData.depthRange.max > 0 && projectData.shfParams.fwl === 2500.0) {
			const tvdssArr = (wellData.curves['TVDSS'] ?? wellData.curves['TVD'] ?? []).filter(
				(v): v is number => typeof v === 'number' && Number.isFinite(v)
			);
			const contactFwl = wellData.contacts.find(
				(c) => c.type === 'FWL' || c.type === 'OWC' || c.type === 'GWC'
			);
			if (contactFwl) {
				const deptArr = wellData.deptCurve;
				const rawTvdss = wellData.curves['TVDSS'] ?? wellData.curves['TVD'];
				let contactTvdss = contactFwl.depth;
				if (rawTvdss && deptArr.length === rawTvdss.length && deptArr.length > 0) {
					let bestIdx = -1;
					let bestDist = Infinity;
					for (let i = 0; i < deptArr.length; i++) {
						const d = deptArr[i];
						const t = rawTvdss[i];
						if (typeof d === 'number' && typeof t === 'number' && Number.isFinite(t)) {
							const dist = Math.abs(d - contactFwl.depth);
							if (dist < bestDist) {
								bestDist = dist;
								bestIdx = i;
							}
						}
					}
					if (bestIdx >= 0) {
						contactTvdss = Number(
							(rawTvdss[bestIdx] + (contactFwl.depth - deptArr[bestIdx])).toFixed(1)
						);
					}
				}
				projectData.shfParams.fwl = contactTvdss;
			} else if (tvdssArr.length >= 2) {
				const minTvdss = Math.min(...tvdssArr);
				const maxTvdss = Math.max(...tvdssArr);
				projectData.shfParams.fwl = Number(
					(minTvdss + 0.72 * (maxTvdss - minTvdss)).toFixed(1)
				);
			} else {
				projectData.shfParams.fwl = Number(
					(
						wellData.depthRange.min +
						0.72 * (wellData.depthRange.max - wellData.depthRange.min)
					).toFixed(1)
				);
			}
		}
		if (!projectData.shfResult) {
			if (projectData.swirrResult) {
				projectData.recomputeScalFitsFromPlugs(false);
			} else {
				void projectData.ensureSwirrDataLoaded();
			}
		}
	});

	function selectCalibrationSource(src: 'scal' | 'pseudo_j') {
		if (projectData.shfParams.calibrationSource === src) return;
		projectData.shfParams.calibrationSource = src;
		if (src === 'pseudo_j') {
			projectData.shfParams.model = 'leverett_j';
			projectData.shfParams.jSatMode = 'sw';
		} else {
			if (projectData.swirrResult) {
				projectData.recomputeScalFitsFromPlugs(true);
			}
		}
	}

	function selectShfModel(m: 'leverett_j' | 'skelt_harrison' | 'cuddy') {
		if (projectData.shfParams.model === m && projectData.shfResult?.model === m) return;
		projectData.shfParams.model = m;
		if (projectData.shfParams.calibrationSource !== 'pseudo_j' && projectData.swirrResult) {
			projectData.recomputeScalFitsFromPlugs(true);
		}
	}

	function updatePseudoJFitParam(rf: string, paramKey: 'a' | 'b', rawVal: string) {
		const num = Number(rawVal);
		const sr = projectData.shfResult;
		const existingFits = sr?.fits;
		if (!Number.isFinite(num) || num <= 0 || !existingFits || !sr) return;
		const isGlobalScope = (projectData.shfParams.fitScope ?? 'per_rt') === 'global';
		const baseEntry = existingFits[rf] ?? existingFits['1'] ?? Object.values(existingFits)[0];
		if (!baseEntry) return;
		const nextFits = isGlobalScope
			? Object.fromEntries(
					Object.entries(existingFits).map(([k, entry]) => [k, { ...entry, [paramKey]: num }])
				)
			: {
					...existingFits,
					[rf]: { ...baseEntry, [paramKey]: num }
				};
		const isSwMode = (projectData.shfParams.jSatMode ?? 'sw') === 'sw';
		projectData.shfResult = {
			...sr,
			fits: nextFits,
			fits_sw: isSwMode ? nextFits : sr.fits_sw,
			fits_swn: isSwMode ? sr.fits_swn : nextFits
		};
		projectData.shfSavedFits = {
			model: 'leverett_j',
			calibration_source: 'pseudo_j',
			pseudo_j_form: projectData.shfParams.pseudoJForm,
			pseudo_j_pair: projectData.shfParams.pseudoJPair,
			fit_scope: projectData.shfParams.fitScope ?? 'per_rt',
			j_sat_mode: projectData.shfParams.jSatMode ?? 'sw',
			fits: { ...nextFits }
		};
		void projectData.persistProjectParams([], ['shf']);
	}

	function updateZoneFwl(zone: string, rawVal: string) {
		const num = Number(rawVal);
		if (!Number.isFinite(num)) return;
		projectData.shfParams.fwlByZone = {
			...projectData.shfParams.fwlByZone,
			[zone]: Number(num.toFixed(2))
		};
	}

	function clearZoneFwls() {
		projectData.shfParams.fwlByZone = {};
	}

	async function executeShf(resetFits: boolean = false, markDirty: boolean = true) {
		if (!workbench.projectId) return;
		const validTvdWells = projectData.wellsWithTvd.map((w) => w.name);
		if (validTvdWells.length === 0) {
			projectData.error =
				'TVD is required for Saturation Height Function (SHF). None of the selected wells have a TVD curve or directional survey (TVD is never assumed equal to MD).';
			return;
		}
		projectData.isComputingMultiWell = true;
		projectData.error = null;
		try {
			const sp = projectData.shfParams;
			const calSource = sp.calibrationSource ?? 'scal';
			const pjForm = sp.pseudoJForm ?? 'leverett_pc';
			const pjPair = sp.pseudoJPair ?? 'phie_swe';
			const effModel = calSource === 'pseudo_j' ? 'leverett_j' : sp.model;
			const fitScope = sp.fitScope ?? 'per_rt';
			const jSatMode = sp.jSatMode ?? (calSource === 'pseudo_j' ? 'sw' : 'swn');
			// Prefer active in-memory fits only if calibration source, formulation, pair, scope, and sat mode all match
			const sr = projectData.shfResult;
			const inMemoryFits =
				!resetFits &&
				sr?.model === effModel &&
				(sr?.calibration_source ?? 'scal') === calSource &&
				(calSource !== 'pseudo_j' ||
					((sr?.pseudo_j_form ?? 'leverett_pc') === pjForm &&
						(sr?.pseudo_j_pair ?? 'phie_swe') === pjPair)) &&
				(sr?.fit_scope ?? 'per_rt') === fitScope &&
				(effModel !== 'leverett_j' || (sr?.j_sat_mode ?? 'swn') === jSatMode) &&
				sr?.fits &&
				Object.keys(sr.fits).length > 0
					? sr.fits
					: null;
			const saved = projectData.shfSavedFits;
			const restoredFits =
				!resetFits &&
				saved &&
				saved.model === effModel &&
				(saved.calibration_source ?? 'scal') === calSource &&
				(calSource !== 'pseudo_j' ||
					((saved.pseudo_j_form ?? 'leverett_pc') === pjForm &&
						(saved.pseudo_j_pair ?? 'phie_swe') === pjPair)) &&
				(saved.fit_scope ?? 'per_rt') === fitScope &&
				(effModel !== 'leverett_j' || (saved.j_sat_mode ?? 'swn') === jSatMode) &&
				Object.keys(saved.fits ?? {}).length > 0
					? saved.fits
					: null;
			const customFits = inMemoryFits ?? restoredFits;
			const fwlByZonePayload =
				sp.fwlByZone && Object.keys(sp.fwlByZone).length > 0 ? sp.fwlByZone : null;
			const data = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/shf/compute`,
				{
					well_names: validTvdWells,
					zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					model: effModel,
					calibration_source: calSource,
					pseudo_j_form: pjForm,
					pseudo_j_pair: pjPair,
					pseudo_j_vsh_max: sp.pseudoJVshMax ?? 0.45,
					pseudo_j_phi_min: sp.pseudoJPhiMin ?? 0.03,
					pseudo_j_perm_min: sp.pseudoJPermMin ?? 0.01,
					pseudo_j_sw_min: sp.pseudoJSwMin ?? 0.03,
					pseudo_j_sw_max: sp.pseudoJSwMax ?? 0.92,
					pseudo_j_h_min: sp.pseudoJHMin ?? 0.5,
					pseudo_j_use_binning: sp.pseudoJUseBinning ?? true,
					pseudo_j_n_bins: sp.pseudoJNBins ?? 25,
					fit_scope: fitScope,
					j_sat_mode: jSatMode,
					unit: sp.unit ?? 'metric',
					drt_method: projectData.drtMethod,
					cutoffs: [...projectData.activeDrtCutoffs].sort((a, b) => a - b),
					fwl: sp.fwl,
					fwl_by_zone: fwlByZonePayload,
					ift: sp.ift,
					theta: sp.theta,
					gw: sp.gw,
					ghc: sp.ghc,
					fluid_system: sp.fluidSystem ?? 'auto',
					ggas: sp.ggas ?? 0.15,
					ift_gas: sp.iftGas ?? 70.0,
					use_fluid_typing: sp.useFluidTyping ?? true,
					swirr_source: sp.swirrSource ?? 'lab_min',
					swirr_config: projectData.swirrConfig,
					fits: customFits,
					save: false
				}
			);
			const mergedFits = {
				...(customFits ?? {}),
				...(data.fits ?? {})
			};
			projectData.shfResult = {
				model: data.model ?? effModel,
				calibration_source: data.calibration_source ?? calSource,
				pseudo_j_form: data.pseudo_j_form ?? pjForm,
				pseudo_j_pair: data.pseudo_j_pair ?? pjPair,
				has_real_scal: data.has_real_scal ?? false,
				fit_scope: data.fit_scope ?? fitScope,
				j_sat_mode: data.j_sat_mode ?? jSatMode,
				fits: mergedFits,
				fits_swn: data.fits_swn ?? (jSatMode === 'swn' ? mergedFits : undefined),
				fits_sw: data.fits_sw ?? (jSatMode === 'sw' ? mergedFits : undefined),
				fwl_by_zone: data.fwl_by_zone ?? sp.fwlByZone,
				scal_data: data.scal_data,
				pseudo_j_data: data.pseudo_j_data ?? null,
				...data.data
			};
			projectData.shfSavedFits = {
				model: data.model ?? effModel,
				calibration_source: data.calibration_source ?? calSource,
				pseudo_j_form: data.pseudo_j_form ?? pjForm,
				pseudo_j_pair: data.pseudo_j_pair ?? pjPair,
				fit_scope: data.fit_scope ?? fitScope,
				j_sat_mode: data.j_sat_mode ?? jSatMode,
				fits: { ...mergedFits }
			};
			if (markDirty) {
				projectData.markMultiWellComputed('shf');
				// Auto-persist SHF parameters & fits for the active zone selection
				void projectData.persistProjectParams([], ['shf']);
			}

			// Live-merge SHF curve into active well so LogTrackCanvas Track 6 updates in real time!
			if (workbench.wellId && data.data?.well_names) {
				const wnArr = data.data.well_names;
				const dArr = data.data.depths;
				const shfArr = data.data.shf;
				const wDepths: number[] = [];
				const wShf: (number | null)[] = [];
				for (let i = 0; i < wnArr.length; i++) {
					if (wnArr[i] === workbench.wellId) {
						wDepths.push(dArr[i]);
						wShf.push(shfArr[i] ?? null);
					}
				}
				if (wDepths.length > 0) {
					wellData.mergeComputedCurves({
						DEPTH: wDepths,
						SHF: wShf
					});
				}
			}
		} catch (e: any) {
			projectData.error = e?.message || 'SHF error';
		} finally {
			projectData.isComputingMultiWell = false;
		}
	}

	async function saveShf() {
		await projectData.saveMultiWellComputed('shf');
	}

	async function runOptimizeFwl() {
		if (!workbench.projectId) return;
		const validTvdWells = projectData.wellsWithTvd.map((w) => w.name);
		if (validTvdWells.length === 0) {
			projectData.error =
				'TVD is required for FWL optimization. None of the selected wells have a TVD curve or directional survey (TVD is never assumed equal to MD).';
			return;
		}
		projectData.isComputingMultiWell = true;
		projectData.error = null;
		try {
			const sp = projectData.shfParams;
			const activeZonesPayload =
				workbench.selectedZones.length > 0
					? workbench.selectedZones
					: calculatedZones.length > 0
						? calculatedZones
						: null;
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/optimize_fwl`,
				{
					well_names: validTvdWells,
					zones: activeZonesPayload,
					model: sp.calibrationSource === 'pseudo_j' ? 'leverett_j' : sp.model,
					shm_params: projectData.shfResult?.fits ?? null,
					loss: so.optLoss,
					solve_per_zone: so.solvePerZone,
					pay_weighted: so.payWeighted ?? true,
					ift: sp.ift,
					theta: sp.theta,
					gw: sp.gw,
					ghc: sp.ghc,
					fluid_system: sp.fluidSystem ?? 'auto',
					ggas: sp.ggas ?? 0.15,
					ift_gas: sp.iftGas ?? 70.0,
					use_fluid_typing: sp.useFluidTyping ?? true,
					mdt_fwl: so.useMdtPrior ? so.mdtFwl : null,
					mdt_weight: so.mdtWeight,
					pore_volume_weighted: so.poreVolumeWeighted,
					equal_well_weights: so.equalWellWeights,
					pseudo_j_pair: sp.calibrationSource === 'pseudo_j' ? sp.pseudoJPair : null,
					unit: sp.unit ?? 'metric'
				}
			);
			fwlOptResult = res;
			if (typeof res?.fwl === 'number' && Number.isFinite(res.fwl)) {
				projectData.shfParams.fwl = Number(res.fwl.toFixed(2));
			}
			if (
				so.solvePerZone &&
				res?.fwl_by_zone &&
				typeof res.fwl_by_zone === 'object' &&
				Object.keys(res.fwl_by_zone).length > 0
			) {
				projectData.shfParams.fwlByZone = { ...res.fwl_by_zone };
			} else {
				projectData.shfParams.fwlByZone = {};
			}
		} catch (e: any) {
			projectData.error = e?.message || 'FWL optimization error';
		} finally {
			projectData.isComputingMultiWell = false;
		}
	}

	let isSavingContacts = $state(false);
	async function saveContactsToAncillary() {
		if (!workbench.projectId) return;
		isSavingContacts = true;
		try {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/contacts/extract_and_save`,
				{
					well_names: projectData.wellsWithTvd.map((w) => w.name),
					zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
					save: true,
					clean_slate: true,
					replace: false,
					fluid_system: projectData.shfParams.fluidSystem ?? 'auto',
					fwl: projectData.shfParams.fwl,
					fwl_by_zone:
						projectData.shfParams.fwlByZone &&
						Object.keys(projectData.shfParams.fwlByZone).length > 0
							? projectData.shfParams.fwlByZone
							: null
				}
			);
			const count = res.saved_count ?? res.contacts_count ?? 0;
			appStatus.success(
				`Saved ${count} fluid contacts (ODT, OWC, FWL, etc.) to well ancillary data.`
			);
			if (workbench.projectId) {
				await projectData.selectProject(workbench.projectId);
			}
		} catch (e: any) {
			projectData.error = e?.message || 'Failed to save fluid contacts';
		} finally {
			isSavingContacts = false;
		}
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<div class="flex-1 overflow-y-auto">
		<SavedParamsIndicator modules={['shf']} />
		{#if projectData.activeWells.length > 0 && projectData.wellsWithoutTvd.length > 0}
			{#if projectData.wellsWithTvd.length === 0}
				<div
					class="m-2 rounded-sm border border-red-300 bg-red-50 p-2 text-[11px] leading-snug text-red-900"
				>
					<div class="font-bold">TVDSS Required — SHF &amp; Stick Plot Disabled</div>
					<div class="mt-0.5 text-[10.5px] text-red-800">
						None of the {projectData.activeWells.length} selected well(s) have a
						<span class="mono-num font-semibold">TVDSS</span> /
						<span class="mono-num font-semibold">TVD</span> curve or directional survey (&ge;
						2 stations). True Vertical Depth Subsea is never assumed equal to Measured Depth
						(MD). Import directional surveys or TVDSS/TVD curves to enable SHF &amp; FWL optimization.
					</div>
				</div>
			{:else}
				<div
					class="m-2 rounded-sm border border-amber-300 bg-amber-50 p-2 text-[10.5px] leading-snug text-amber-900"
				>
					<div class="font-semibold">
						{projectData.wellsWithoutTvd.length} well(s) without TVDSS excluded (TVDSS &ne;
						MD):
					</div>
					<div class="mono-num mt-0.5 text-[10px] text-amber-800">
						{projectData.wellsWithoutTvd.map((w) => w.name).join(', ')}
					</div>
				</div>
			{/if}
		{/if}

		<ParameterSection
			title="SHF Method & Multi-Well FWL Optimizer"
			badge={fwlOptResult
				? `FWL=${fmtNum(fwlOptResult.fwl, 1)}m`
				: projectData.shfParams.calibrationSource === 'pseudo_j'
					? 'Pseudo-J (Logs)'
					: MODEL_META[projectData.shfParams.model].badge}
		>
			<!-- Calibration Source Switcher: Lab SCAL vs Log-Derived Pseudo-J -->
			<div class="mb-2">
				<div class="mb-1 flex items-center justify-between text-[10px]">
					<span class="font-semibold tracking-wider text-[var(--text-muted)] uppercase">
						Calibration Source
					</span>
					<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
						{projectData.shfParams.calibrationSource === 'pseudo_j'
							? 'Open-Hole Logs (PERM_TRANS)'
							: 'Laboratory Core Pc'}
					</span>
				</div>
				<div
					class="grid grid-cols-2 gap-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5"
				>
					{#each [['scal', 'Lab SCAL (Core Pc)'], ['pseudo_j', 'Pseudo-J (Logs)']] as [srcKey, srcLbl]}
						<button
							type="button"
							onclick={() => selectCalibrationSource(srcKey as 'scal' | 'pseudo_j')}
							class="h-6 rounded-xs px-1.5 text-[10.5px] font-semibold transition-colors {(projectData
								.shfParams.calibrationSource ?? 'scal') === srcKey
								? 'bg-[var(--accent-primary)] text-white shadow-2xs'
								: 'text-[var(--text-secondary)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)]'}"
						>
							{srcLbl}
						</button>
					{/each}
				</div>
			</div>

			{#if (projectData.shfParams.calibrationSource ?? 'scal') === 'scal'}
				{#if projectData.shfResult && projectData.shfResult.has_real_scal === false}
					<div
						class="mb-2 flex items-center justify-between gap-1.5 rounded-xs border border-amber-300 bg-amber-50 px-2 py-1 text-[10px] text-amber-900"
					>
						<span>No lab SCAL Pc plugs loaded (using synthetic preview).</span>
						<button
							type="button"
							onclick={() => selectCalibrationSource('pseudo_j')}
							class="shrink-0 rounded-xs border border-amber-500 bg-white px-1.5 py-0.5 font-semibold text-amber-900 hover:bg-amber-100"
						>
							Use Pseudo-J →
						</button>
					</div>
				{/if}
				<div class="grid grid-cols-3 gap-1">
					{#each [['leverett_j', 'Leverett-J'], ['skelt_harrison', 'Skelt-Harrison'], ['cuddy', 'Cuddy Bvw']] as [m, lbl]}
						<button
							type="button"
							onclick={() => selectShfModel(m as any)}
							class="h-6 rounded-sm border text-[10px] font-medium {projectData.shfParams
								.model === m
								? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
						>
							{lbl}
						</button>
					{/each}
				</div>
			{:else}
				<!-- Pseudo-J Configuration Panel -->
				<div
					class="mb-2 space-y-2 rounded-sm border border-blue-200 bg-blue-50/40 p-2 text-[10px]"
				>
					<div>
						<div class="mb-1 flex items-center justify-between">
							<span class="font-semibold text-[var(--text-primary)]">
								Pseudo-J Formulation
							</span>
							<span class="mono-num text-[9px] text-blue-800">
								{projectData.shfParams.pseudoJForm === 'height'
									? 'J = h · √(k/φ)'
									: 'J = 0.217·(Pc/σcosθ)·√(k/φ)'}
							</span>
						</div>
						<div class="grid grid-cols-2 gap-1">
							{#each [['leverett_pc', 'Buoyancy J (Pc / σcosθ)'], ['height', 'Simplified (h · √(k/φ))']] as [fKey, fLbl]}
								<button
									type="button"
									onclick={() => {
										projectData.shfParams.pseudoJForm = fKey as
											| 'leverett_pc'
											| 'height';
									}}
									class="h-6 rounded-sm border px-1 text-[10px] font-medium transition-colors {(projectData
										.shfParams.pseudoJForm ?? 'leverett_pc') === fKey
										? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
								>
									{fLbl}
								</button>
							{/each}
						</div>
					</div>

					<div>
						<div class="mb-1 flex items-center justify-between">
							<span class="font-semibold text-[var(--text-primary)]">
								Porosity – Saturation Pair
							</span>
							<span class="mono-num text-[9px] text-[var(--text-muted)]">
								k = PERM_TRANS only
							</span>
						</div>
						<div class="grid grid-cols-2 gap-1">
							{#each [['phie_swe', 'PHIE – SWE (Effective)'], ['phit_swt', 'PHIT – SWT (Total)']] as [pKey, pLbl]}
								<button
									type="button"
									onclick={() => {
										projectData.shfParams.pseudoJPair = pKey as
											| 'phie_swe'
											| 'phit_swt';
									}}
									class="h-6 rounded-sm border px-1 text-[10px] font-medium transition-colors {(projectData
										.shfParams.pseudoJPair ?? 'phie_swe') === pKey
										? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
								>
									{pLbl}
								</button>
							{/each}
						</div>
					</div>

					<div class="flex flex-wrap items-center justify-between gap-1.5 pt-0.5">
						<div
							class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
						>
							{#each [['sw', 'J vs Sw'], ['swn', 'J vs Swn']] as [sKey, sLbl]}
								<button
									type="button"
									onclick={() => projectData.setShfJSatMode(sKey as 'sw' | 'swn')}
									class="h-5 px-1.5 text-[9.5px] font-medium first:border-r first:border-[var(--border-hairline)] {(projectData
										.shfParams.jSatMode ?? 'sw') === sKey
										? 'bg-[var(--accent-primary)] font-semibold text-white'
										: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{sLbl}
								</button>
							{/each}
						</div>
						<label
							class="flex cursor-pointer items-center gap-1 text-[10px] text-[var(--text-primary)]"
							title="Overlay real laboratory SCAL capillary pressure J-points on the Pseudo-J crossplot for QC"
						>
							<input
								type="checkbox"
								bind:checked={projectData.shfParams.pseudoJOverlayScal}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							/>
							<span>Overlay Lab SCAL</span>
						</label>
					</div>

					<details class="border-t border-blue-200/70 pt-1.5">
						<summary
							class="cursor-pointer text-[9.5px] font-semibold text-blue-900 select-none hover:underline"
						>
							Log QC Cutoffs &amp; Quantile Binning
						</summary>
						<div class="mt-1.5 space-y-0.5">
							<NumericScrubber
								label="HAFWL Min"
								bind:value={projectData.shfParams.pseudoJHMin}
								unit="m"
								min={0}
								max={50}
								step={0.5}
								decimals={1}
							/>
							<NumericScrubber
								label="Vshale Max"
								bind:value={projectData.shfParams.pseudoJVshMax}
								unit="v/v"
								min={0.05}
								max={1.0}
								step={0.05}
								decimals={2}
							/>
							<NumericScrubber
								label="Porosity Min"
								bind:value={projectData.shfParams.pseudoJPhiMin}
								unit="v/v"
								min={0.005}
								max={0.25}
								step={0.005}
								decimals={3}
							/>
							<NumericScrubber
								label="PERM_TRANS Min"
								bind:value={projectData.shfParams.pseudoJPermMin}
								unit="mD"
								min={0.001}
								max={50}
								step={0.01}
								decimals={3}
							/>
							<NumericScrubber
								label="Sw Min"
								bind:value={projectData.shfParams.pseudoJSwMin}
								unit="v/v"
								min={0.005}
								max={0.5}
								step={0.01}
								decimals={2}
							/>
							<NumericScrubber
								label="Sw Max"
								bind:value={projectData.shfParams.pseudoJSwMax}
								unit="v/v"
								min={0.3}
								max={1.0}
								step={0.02}
								decimals={2}
							/>
						</div>
						<div class="mt-1.5 space-y-1 border-t border-blue-200/60 pt-1.5">
							<label class="flex cursor-pointer items-center gap-1.5 text-[10px]">
								<input
									type="checkbox"
									bind:checked={projectData.shfParams.pseudoJUseBinning}
									class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
								/>
								<span class="font-medium text-[var(--text-primary)]"
									>Log-J Quantile Binning</span
								>
							</label>
							{#if projectData.shfParams.pseudoJUseBinning}
								<NumericScrubber
									label="Quantile Bins"
									bind:value={projectData.shfParams.pseudoJNBins}
									unit="bins"
									min={8}
									max={50}
									step={1}
									decimals={0}
								/>
							{/if}
						</div>
					</details>
				</div>

				{#if projectData.shfResult?.pseudo_j_data?.warnings && projectData.shfResult.pseudo_j_data.warnings.length > 0}
					<div
						class="mb-2 space-y-0.5 rounded-xs border border-amber-300 bg-amber-50 p-1.5 text-[9.5px] leading-snug text-amber-900"
					>
						{#each projectData.shfResult.pseudo_j_data.warnings as warnMsg}
							<div>⚠ {warnMsg}</div>
						{/each}
					</div>
				{/if}
			{/if}

			<div class="mt-1.5 flex items-center justify-between text-[11px]">
				<span class="text-[var(--text-secondary)]">Loss Objective:</span>
				<select
					bind:value={so.optLoss}
					class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0 pr-6 pl-1.5 text-[11px] font-medium"
				>
					<option value="bvw">BVHC / BVW (Bulk Volume)</option>
					<option value="rmse">RMSE (L2, Sw)</option>
					<option value="huber">Huber Robust (Sw)</option>
					<option value="mae">MAE (L1, Sw)</option>
				</select>
			</div>

			<div class="mt-1 flex flex-wrap items-center justify-between gap-y-1 text-[11px]">
				<label class="flex cursor-pointer items-center gap-1">
					<input
						type="checkbox"
						bind:checked={so.solvePerZone}
						onchange={() => {
							if (
								!so.solvePerZone &&
								Object.keys(projectData.shfParams.fwlByZone).length > 0
							) {
								void clearZoneFwls();
							}
						}}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span class="font-semibold text-[var(--text-primary)]">Per-Zone FWL</span>
				</label>
				<label class="flex cursor-pointer items-center gap-1">
					<input
						type="checkbox"
						bind:checked={so.poreVolumeWeighted}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Φ-Weighted</span>
				</label>
				<label
					class="flex cursor-pointer items-center gap-1"
					title="Weight residuals by hydrocarbon pore volume (Phi * (1 - Sw)) so oil pay samples drive the FWL depth"
				>
					<input
						type="checkbox"
						bind:checked={so.payWeighted}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Pay-Weighted</span>
				</label>
				<label class="flex cursor-pointer items-center gap-1">
					<input
						type="checkbox"
						bind:checked={so.equalWellWeights}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Equal Well Wt</span>
				</label>
				<label class="flex cursor-pointer items-center gap-1">
					<input
						type="checkbox"
						bind:checked={so.useMdtPrior}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>MDT Prior</span>
				</label>
			</div>

			{#if so.useMdtPrior}
				<div class="grid grid-cols-2 gap-x-2">
					<NumericScrubber
						label="MDT FWL (TVDSS)"
						bind:value={so.mdtFwl}
						unit="m TVDSS"
						min={0}
						max={10000}
						step={5.0}
					/>
					<NumericScrubber
						label="Prior Weight"
						bind:value={so.mdtWeight}
						min={0.1}
						max={10.0}
						step={0.2}
					/>
				</div>
			{/if}

			<button
				type="button"
				disabled={projectData.isComputingMultiWell || projectData.wellsWithTvd.length === 0}
				onclick={runOptimizeFwl}
				title={projectData.wellsWithTvd.length === 0
					? 'Disabled: No selected wells have TVDSS/TVD or directional survey (TVDSS is never assumed equal to MD)'
					: 'Optimize Free Water Level (FWL) & fluid contacts in TVDSS using wells with valid TVDSS'}
				class="mt-1.5 h-7 w-full rounded-sm border border-blue-600 bg-blue-50 px-2 text-xs font-semibold text-blue-800 hover:bg-blue-100 disabled:cursor-not-allowed disabled:opacity-50"
			>
				{so.solvePerZone
					? 'Optimize Per-Zone FWL & Contacts (TVDSS)'
					: 'Optimize Field FWL & Contacts (TVDSS)'}
			</button>

			{#if fwlOptResult}
				<div
					class="mt-1.5 grid grid-cols-2 gap-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px]"
				>
					<div>
						<span class="text-[var(--text-muted)]">Field Fallback FWL (TVDSS):</span>
						<div class="mono-num font-bold text-blue-700">
							{fmtNum(fwlOptResult.fwl, 2)} m TVDSS
						</div>
					</div>
					<div>
						<span class="text-[var(--text-muted)]">{contactHeaderLabel} (TVDSS):</span>
						<div class="mono-num font-semibold">
							{fmtNum(fwlOptResult.owc, 1)} / {fmtNum(fwlOptResult.ttz, 1)} m
						</div>
					</div>
					<div>
						<span class="text-[var(--text-muted)]">Transition Zone:</span>
						<div class="mono-num font-semibold">
							{fmtNum(fwlOptResult.transition_zone_thickness, 1)} m
						</div>
					</div>
					<div>
						<span class="text-[var(--text-muted)]">Fit RMSE / R²:</span>
						<div class="mono-num font-semibold">
							{fmtNum(fwlOptResult.rmse, 3)} / {fmtNum(
								fwlOptResult.r2 ?? fwlOptResult.r_squared,
								3
							)}
						</div>
					</div>
				</div>
			{/if}

			{#if (so.solvePerZone || Object.keys(projectData.shfParams.fwlByZone).length > 0) && ((fwlOptResult?.zone_metrics && fwlOptResult.zone_metrics.length > 0) || calculatedZones.length > 0)}
				{@const zoneRows =
					fwlOptResult?.zone_metrics && fwlOptResult.zone_metrics.length > 0
						? fwlOptResult.zone_metrics.filter(
								(zr: any) =>
									calculatedZones.length === 0 ||
									calculatedZones.includes(zr.zone)
							)
						: calculatedZones.map((zn) => ({
								zone: zn,
								fwl:
									projectData.shfParams.fwlByZone[zn] ??
									projectData.shfParams.fwl,
								owc: null,
								ttz: null,
								rmse: null
							}))}
				{#if zoneRows.length > 0}
					<div class="mt-2">
						<div
							class="mb-1 flex items-center justify-between text-[10px] text-[var(--text-secondary)]"
						>
							<span class="font-semibold text-[var(--text-primary)]"
								>Per-Zone FWL & Contacts (TVDSS)</span
							>
							{#if Object.keys(projectData.shfParams.fwlByZone).length > 0}
								<button
									type="button"
									onclick={clearZoneFwls}
									class="text-[10px] font-medium text-blue-700 hover:underline"
								>
									Use Single Global FWL
								</button>
							{/if}
						</div>
						<div class="overflow-x-auto border border-[var(--border-hairline)]">
							<table class="w-full border-collapse text-left text-[10px]">
								<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
									<tr class="h-5 border-b border-[var(--border-hairline)]">
										<th class="px-1.5 font-semibold">Zone</th>
										<th class="px-1 text-right font-semibold">FWL (m TVDSS)</th>
										<th class="px-1 text-right font-semibold"
											>{contactHeaderLabel} (TVDSS)</th
										>
										<th class="px-1.5 text-right font-semibold">RMSE</th>
									</tr>
								</thead>
								<tbody class="divide-y divide-[var(--border-hairline)]">
									{#each zoneRows as zRow}
										{@const activeZfwl =
											projectData.shfParams.fwlByZone[zRow.zone] ??
											zRow.fwl ??
											projectData.shfParams.fwl}
										<tr class="h-6">
											<td
												class="max-w-[90px] truncate px-1.5 font-semibold"
												title={zRow.zone}
											>
												{zRow.zone}
											</td>
											<td class="px-1 text-right">
												<input
													type="number"
													step="1.0"
													value={activeZfwl}
													onchange={(e) =>
														updateZoneFwl(
															zRow.zone,
															(e.currentTarget as HTMLInputElement)
																.value
														)}
													class="mono-num h-5 w-16 rounded-xs border border-[var(--border-hairline)] px-1 text-right text-[10px] font-semibold text-blue-700"
												/>
											</td>
											<td
												class="mono-num px-1 text-right text-[var(--text-secondary)]"
											>
												{zRow.owc != null
													? `${fmtNum(zRow.owc, 0)} / ${fmtNum(zRow.ttz, 0)}`
													: '—'}
											</td>
											<td class="mono-num px-1.5 text-right">
												{zRow.rmse != null ? fmtNum(zRow.rmse, 3) : '—'}
											</td>
										</tr>
									{/each}
								</tbody>
							</table>
						</div>
					</div>
				{/if}
			{/if}
			<button
				type="button"
				onclick={saveContactsToAncillary}
				disabled={isSavingContacts || projectData.isComputingMultiWell}
				class="mt-2.5 flex w-full items-center justify-center gap-1.5 rounded-sm border border-emerald-600 bg-emerald-50 px-2 py-1 text-[11px] font-semibold text-emerald-800 hover:bg-emerald-100 disabled:opacity-50"
				title="Extract and commit discrete zonal contacts (ODT, OUT, OWC, FWL, WUT, GOC, GWC) with full lineage to well ancillary data"
			>
				{#if isSavingContacts}
					Saving Contacts...
				{:else}
					Commit Contacts to Well Ancillary
				{/if}
			</button>
		</ParameterSection>

		<ParameterSection
			title="Capillary Pressure & Fluid Parameters"
			badge={MODEL_META[projectData.shfParams.model].label}
		>
			<div class="mb-2">
				<div class="mb-1 flex items-center justify-between text-[10px]">
					<span class="font-semibold text-[var(--text-primary)]">Fluid System</span>
					<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
						{projectData.shfParams.fluidSystem === 'gas'
							? 'Gas–Water (GWC)'
							: projectData.shfParams.fluidSystem === 'oil'
								? 'Oil–Water (OWC)'
								: 'Auto (From Logs)'}
					</span>
				</div>
				<div class="grid grid-cols-3 gap-1">
					{#each [['auto', 'Auto (Logs)'], ['gas', 'Gas–Water'], ['oil', 'Oil–Water']] as [sysKey, sysLabel]}
						<button
							type="button"
							onclick={() => {
								projectData.shfParams.fluidSystem = sysKey as any;
								if (sysKey === 'gas') {
									projectData.shfParams.ift =
										projectData.shfParams.iftGas ?? 70.0;
								}
							}}
							class="h-6 rounded-sm border px-1 text-[10px] font-medium {projectData
								.shfParams.fluidSystem === sysKey
								? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
						>
							{sysLabel}
						</button>
					{/each}
				</div>

				<label class="mt-1.5 flex cursor-pointer items-center gap-1.5 text-[10.5px]">
					<input
						type="checkbox"
						bind:checked={projectData.shfParams.useFluidTyping}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span class="text-[var(--text-secondary)]"
						>Inherit Single-Well FLUID_TYPE / Gas Flags</span
					>
				</label>
			</div>

			<NumericScrubber
				label={projectData.shfParams.fluidSystem === 'gas'
					? 'Free Water Level — GWC (TVDSS)'
					: 'Free Water Level — FWL (TVDSS)'}
				bind:value={projectData.shfParams.fwl}
				unit="m TVDSS"
				min={0}
				max={10000}
				step={1.0}
			/>

			{#if projectData.shfParams.fluidSystem === 'gas' || projectData.shfParams.fluidSystem === 'auto'}
				<NumericScrubber
					label={projectData.shfParams.fluidSystem === 'auto'
						? 'Gas IFT (Gas intervals)'
						: 'Gas IFT (σ_gw)'}
					bind:value={projectData.shfParams.iftGas}
					unit="dyn/cm"
					min={20.0}
					max={85.0}
					step={1.0}
				/>
				<NumericScrubber
					label={projectData.shfParams.fluidSystem === 'auto'
						? 'Gas Gradient (ggas)'
						: 'Gas Gradient (ghc)'}
					bind:value={projectData.shfParams.ggas}
					unit="g/cc"
					min={0.05}
					max={0.5}
					step={0.01}
				/>
			{/if}

			{#if projectData.shfParams.fluidSystem === 'oil' || projectData.shfParams.fluidSystem === 'auto'}
				<NumericScrubber
					label={projectData.shfParams.fluidSystem === 'auto'
						? 'Oil IFT (Oil intervals)'
						: 'Oil IFT (σ_ow)'}
					bind:value={projectData.shfParams.ift}
					unit="dyn/cm"
					min={1.0}
					max={60.0}
					step={0.5}
				/>
				<NumericScrubber
					label={projectData.shfParams.fluidSystem === 'auto'
						? 'Oil Gradient (goil)'
						: 'Oil Gradient (ghc)'}
					bind:value={projectData.shfParams.ghc}
					unit="g/cc"
					min={0.5}
					max={0.98}
					step={0.01}
				/>
			{/if}

			<NumericScrubber
				label="Contact Angle (θ)"
				bind:value={projectData.shfParams.theta}
				unit="deg"
				min={0}
				max={90}
				step={1.0}
			/>
			<NumericScrubber
				label="Water Gradient (gw)"
				bind:value={projectData.shfParams.gw}
				unit="g/cc"
				min={0.9}
				max={1.3}
				step={0.01}
			/>

			{#if projectData.shfParams.model === 'leverett_j' && (projectData.shfParams.jSatMode ?? 'swn') === 'swn'}
				<div class="mt-2 border-t border-[var(--border-hairline)] pt-2">
					<div class="mb-1 flex items-center justify-between text-[10px]">
						<span class="font-semibold text-[var(--text-primary)]">
							Swirr Normalization Method
						</span>
						<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
							{(projectData.shfParams.swirrSource ?? 'lab_min') === 'poro_perm'
								? 'Swn uses modeled Swirr(k, φ)'
								: 'Swn uses plug min(Sw)'}
						</span>
					</div>
					<div class="grid grid-cols-2 gap-1">
						{#each [['lab_min', 'Lab Terminal Sw (Per-Plug)'], ['poro_perm', 'Poro-Perm Correlation (Modeled)']] as [srcKey, srcLabel]}
							<button
								type="button"
								onclick={() =>
									projectData.setShfSwirrSource(
										srcKey as 'lab_min' | 'poro_perm'
									)}
								class="h-6 rounded-sm border px-1.5 text-[10px] font-medium {(projectData
									.shfParams.swirrSource ?? 'lab_min') === srcKey
									? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
							>
								{srcLabel}
							</button>
						{/each}
					</div>
				</div>
			{/if}
		</ParameterSection>

		{#if true}
			{@const isPseudoJ = (projectData.shfParams.calibrationSource ?? 'scal') === 'pseudo_j'}
			{@const activeModel = isPseudoJ
				? 'leverett_j'
				: (projectData.shfResult?.model ?? projectData.shfParams.model)}
			{@const meta = MODEL_META[activeModel]}
			{@const isSwMode = (projectData.shfParams.jSatMode ?? (isPseudoJ ? 'sw' : 'swn')) === 'sw'}
			{@const activeFormula = isPseudoJ
				? isSwMode
					? 'J_pseudo = a · Sw^(-b)'
					: 'J_pseudo = a · Swn^(-b)'
				: activeModel === 'leverett_j'
					? isSwMode
						? 'J = a · Sw^(-b)'
						: 'J = a · Swn^(-b)'
					: meta.formula}
			{@const activeFits =
				projectData.shfResult?.fits && Object.keys(projectData.shfResult.fits).length > 0
					? projectData.shfResult.fits
					: (projectData.shfSavedFits?.fits ?? {})}
			{@const isGlobalFit =
				(projectData.shfResult?.fit_scope ??
					projectData.shfParams.fitScope ??
					'per_rt') === 'global'}
			{@const fitEntries = Object.entries(activeFits)}
			{@const displayedFitEntries = isGlobalFit ? fitEntries.slice(0, 1) : fitEntries}
			<ParameterSection
				title={isPseudoJ
					? 'Resultant Pseudo-J Fit Parameters'
					: 'Resultant SCAL Fit Parameters'}
				badge={activeFormula}
			>
				<div
					class="mb-1.5 flex items-center justify-between text-[10px] text-[var(--text-secondary)]"
				>
					<span>
						{#if isPseudoJ}
							Log pts ({projectData.shfResult?.pseudo_j_data?.poro_col ??
								(projectData.shfParams.pseudoJPair === 'phit_swt'
									? 'PHIT'
									: 'PHIE')}–{projectData.shfResult?.pseudo_j_data?.sw_col ??
								(projectData.shfParams.pseudoJPair === 'phit_swt'
									? 'SWT'
									: 'SWE')}):
							<strong class="mono-num text-[var(--text-primary)]">
								{(
									projectData.shfResult?.pseudo_j_data?.total_valid_points ?? 0
								).toLocaleString()}
							</strong>
						{:else}
							SCAL points:
							<strong class="mono-num text-[var(--text-primary)]">
								{projectData.shfResult?.scal_data?.pc?.length ?? 0}
							</strong>
						{/if}
					</span>
					<div class="flex items-center gap-1">
						{#if isPseudoJ}
							<button
								type="button"
								disabled={projectData.isComputingMultiWell}
								onclick={() => executeShf(true, true)}
								title="Re-fit Pseudo-J parameters automatically from logs"
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-primary)] hover:bg-blue-50 hover:text-[var(--accent-primary)] disabled:opacity-50"
							>
								Refit
							</button>
						{/if}
						<div class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
							{#each [['global', 'Global Fit'], ['per_rt', 'Per-RT']] as [sKey, sLbl]}
								<button
									type="button"
									onclick={() => projectData.setShfFitScope(sKey as 'global' | 'per_rt')}
									class="px-1.5 py-0.5 text-[9.5px] font-medium first:border-r first:border-[var(--border-hairline)] {(projectData.shfParams.fitScope ?? 'per_rt') === sKey
										? 'bg-[var(--accent-primary)] font-semibold text-white'
										: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{sLbl}
								</button>
							{/each}
						</div>
					</div>
				</div>

				{#if displayedFitEntries.length > 0}
					<div class="overflow-x-auto border border-[var(--border-hairline)]">
						<table class="w-full border-collapse text-left text-[11px]">
							<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
								<tr class="h-6 border-b border-[var(--border-hairline)]">
									<th class="px-1.5 font-semibold"
										>{isGlobalFit ? 'Scope' : 'RT'}</th
									>
									<th class="px-1.5 text-right font-semibold">a</th>
									<th class="px-1.5 text-right font-semibold">b</th>
									{#if activeModel === 'skelt_harrison'}
										<th class="px-1.5 text-right font-semibold">c</th>
										<th class="px-1.5 text-right font-semibold">d</th>
									{/if}
									<th class="px-1.5 text-right font-semibold"
										>{isPseudoJ ? 'Sw RMSE' : 'RMSE'}</th
									>
									{#if activeModel !== 'skelt_harrison'}
										<th class="px-1.5 text-right font-semibold">R²</th>
									{/if}
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each displayedFitEntries as [rf, fit]}
									{@const rtColor = isGlobalFit
										? '#0F172A'
										: (ROCK_COLORS[(Number(rf) - 1) % ROCK_COLORS.length] ??
											'#2563eb')}
									<tr class="h-6">
										<td class="px-1.5 font-semibold whitespace-nowrap">
											<span
												class="mr-1 inline-block h-2 w-2 rounded-full"
												style="background:{rtColor}"
											></span
											>{isGlobalFit
												? `Global (RT 1..${fitEntries.length})`
												: `RT ${rf}`}
										</td>
										<td
											class="mono-num px-1 text-right text-[10px] font-medium text-[var(--text-primary)]"
										>
											{#if isPseudoJ}
												<input
													type="number"
													step={projectData.shfParams.pseudoJForm ===
													'height'
														? '1.0'
														: '0.01'}
													value={fit.a}
													onchange={(e) =>
														updatePseudoJFitParam(
															rf,
															'a',
															e.currentTarget.value
														)}
													class="mono-num h-5 w-16 rounded-xs border border-[var(--border-hairline)] px-1 text-right text-[10px]"
												/>
											{:else}
												{fmtNum(fit.a, 4)}
											{/if}
										</td>
										<td
											class="mono-num px-1 text-right text-[10px] font-medium text-[var(--text-primary)]"
										>
											{#if isPseudoJ}
												<input
													type="number"
													step="0.05"
													value={fit.b}
													onchange={(e) =>
														updatePseudoJFitParam(
															rf,
															'b',
															e.currentTarget.value
														)}
													class="mono-num h-5 w-14 rounded-xs border border-[var(--border-hairline)] px-1 text-right text-[10px]"
												/>
											{:else}
												{fmtNum(fit.b, 3)}
											{/if}
										</td>
										{#if activeModel === 'skelt_harrison'}
											<td
												class="mono-num px-1.5 text-right text-[10px] font-medium text-[var(--text-primary)]"
											>
												{fmtNum(fit.c ?? 1.5, 2)}
											</td>
											<td
												class="mono-num px-1.5 text-right text-[10px] font-medium text-[var(--text-primary)]"
											>
												{fmtNum(fit.d ?? 1.5, 2)}
											</td>
										{/if}
										<td class="mono-num px-1.5 text-right text-[10px]"
											>{fmtNum(fit.rmse, 3)}</td
										>
										{#if activeModel !== 'skelt_harrison'}
											<td class="mono-num px-1.5 text-right text-[10px]"
												>{fmtNum(fit.r2, 3)}</td
											>
										{/if}
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				{:else}
					<div
						class="rounded-xs border border-dashed border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2 text-[10px] text-[var(--text-secondary)]"
					>
						{#if isPseudoJ}
							No Pseudo-J curve fits computed yet. Click <strong>Compute SHF</strong> to
							invert open-hole logs (<span class="mono-num font-semibold"
								>{projectData.shfParams.pseudoJPair === 'phit_swt'
									? 'PHIT–SWT'
									: 'PHIE–SWE'}</span
							>
							+ <span class="mono-num font-semibold">PERM_TRANS</span>) above FWL and
							fit power-law curves per rock type.
						{:else}
							No SCAL curve fits cached yet. Click <strong>Compute SHF</strong> to auto-fit
							curves directly from project SCAL plugs and compute Saturation Height across all
							wells.
						{/if}
					</div>
				{/if}
			</ParameterSection>
		{/if}

		{#if projectData.error}
			<div
				class="m-2 rounded-sm border border-red-200 bg-red-50 p-2 text-xs text-[var(--status-error)]"
			>
				{projectData.error}
			</div>
		{/if}
	</div>

	<div
		class="flex items-center justify-between gap-1.5 border-t border-[var(--border-hairline)] bg-[var(--bg-app)] p-2"
	>
		<button
			type="button"
			disabled={projectData.isComputingMultiWell ||
				projectData.isSavingMultiWell ||
				projectData.wellsWithTvd.length === 0}
			onclick={() => executeShf(false, true)}
			title={projectData.wellsWithTvd.length === 0
				? 'Disabled: No selected wells have TVD or directional survey (TVD is never assumed equal to MD)'
				: `Compute SHF across ${projectData.wellsWithTvd.length} well(s) with valid TVD`}
			class="h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
		>
			{projectData.isComputingMultiWell
				? 'Computing...'
				: projectData.wellsWithTvd.length === 0
					? 'Compute SHF (No TVD)'
					: 'Compute SHF (⌘+Enter)'}
		</button>
		<button
			type="button"
			disabled={projectData.isComputingMultiWell ||
				projectData.isSavingMultiWell ||
				!projectData.hasPendingMultiWell('shf')}
			onclick={saveShf}
			title={projectData.hasPendingMultiWell('shf')
				? 'Save computed SHF curves (and any pending upstream Rock Type & Swirr curves) across all project wells'
				: 'Compute or adjust SHF parameters first to enable saving'}
			class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
		>
			{projectData.isSavingMultiWell ? 'Saving...' : 'Save All Wells'}
		</button>
	</div>
</div>
