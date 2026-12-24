<script lang="ts">
	import { onDestroy, untrack } from 'svelte';
	import {
		cancelProjectJob,
		downloadDeliverablesPackage,
		runDeliverablesPreflight,
		type DeliverablesExportPayload,
		type DeliverablesPreflightResponse,
		type ExportProfileId
	} from '$lib/api/client';
	import { projectData } from '$lib/state/projectData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import {
		applyJobProgressUpdate,
		createIdleJobProgress,
		createStartingJobProgress,
		selectDisplayedJobProgress,
		type TrackedJobProgress
	} from '$lib/utils/exportJobProgress';
	import { satBasisCurves } from '$lib/utils/satBasis';

	type ProfileId = Exclude<ExportProfileId, 'petrophysics_archive'>;
	type PrmsClass = 'RESERVES' | 'CONTINGENT' | 'PROSPECTIVE';
	type ModalTab = 'preflight' | 'satnum' | 'rock_dst';

	let activeTab = $state<ModalTab>('preflight');
	let profile = $state<ProfileId>('project_archive');
	let unitSystem = $state<'FIELD' | 'METRIC'>('FIELD');
	let tvdssSign = $state<'positive_down' | 'negative_down'>('positive_down');
	let simulator = $state<'eclipse' | 'cmg'>('eclipse');
	let curveSet = $state<'all' | 'cpi_clean' | 'interpretation'>('all');
	let basisContract = $derived(satBasisCurves(projectData.poroSatBasis));
	let poroSatBasis = $derived(projectData.poroSatBasis);
	let cellSize = $state<number>(2.0);
	let permUpscaleMethod = $state<'geometric' | 'arithmetic' | 'harmonic' | 'power_law'>(
		'geometric'
	);
	let includeRawLogs = $state<boolean>(true);
	let includeBlockedLogs = $state<boolean>(true);
	let includeQcPlots = $state<boolean>(true);
	let includeUncertainty = $state<boolean>(true);
	let includeResourceAssessment = $state<boolean>(true);
	let prmsClassification = $state<PrmsClass>('CONTINGENT');
	let prmsSubclass = $state<string>('Development Pending');
	let persistSettings = $state<boolean>(true);

	const PRMS_SUBCLASSES: Record<PrmsClass, string[]> = {
		RESERVES: ['On Production', 'Approved for Development', 'Justified for Development'],
		CONTINGENT: [
			'Development Pending',
			'Development on Hold',
			'Development Unclarified',
			'Development Not Viable'
		],
		PROSPECTIVE: ['Prospect', 'Lead', 'Play']
	};

	// Interactive overrides
	let satnumMapping = $state<Record<string, number>>({});
	let rockCompRows = $state<
		Array<{
			rocknum: number;
			label: string;
			p_ref: number;
			cr: number;
			source: string;
		}>
	>([]);
	let dstRows = $state<
		Array<{
			well_name: string;
			interval: string;
			kh_dst: number;
			remarks: string;
		}>
	>([]);

	let preflight = $state<DeliverablesPreflightResponse | null>(null);
	let isChecking = $state<boolean>(false);
	let isExporting = $state<boolean>(false);
	let preflightJob = $state<TrackedJobProgress>(createIdleJobProgress());
	let exportJob = $state<TrackedJobProgress>(createIdleJobProgress());
	let errorMsg = $state<string | null>(null);

	// Non-reactive lifecycle & cancellation guards so mutations never re-trigger $effect.
	let initializedForProject: string | null = null;
	let wasOpen = false;
	let lastOpenProjectId: string | null = null;
	let preflightRunSeq = 0;
	let preflightAbort: AbortController | null = null;
	let exportRunSeq = 0;
	let exportAbort: AbortController | null = null;

	let displayedJob = $derived(
		selectDisplayedJobProgress({
			isExporting,
			exportJob,
			isChecking,
			preflightJob
		})
	);

	type ProfileGroup = 'data' | 'deliverables';
	const PROFILES: Array<{
		id: ProfileId;
		group: ProfileGroup;
		title: string;
		subtitle: string;
	}> = [
		{
			id: 'project_archive',
			group: 'data',
			title: 'Project Archive',
			subtitle: 'Backup / round-trip: raw + interpreted LAS, all ancillaries, parameters'
		},
		{
			id: 'interpretation',
			group: 'data',
			title: 'Interpretation',
			subtitle: 'Interpreted curves, parameters, tops & contacts. Overlays an existing project'
		},
		{
			id: 'static_model',
			group: 'deliverables',
			title: 'Static Model',
			subtitle: 'Geomodeler: CPI/Blocked LAS, TVT Ressum, SHF by RT, Petrel ASCII'
		},
		{
			id: 'dynamic_model',
			group: 'deliverables',
			title: 'Dynamic Model',
			subtitle: 'Reservoir Eng: SWOF/SGOF/JFUNC/EQUIL/ROCK/CMG, k-phi, kh Recon'
		},
		{
			id: 'resource_assessment',
			group: 'deliverables',
			title: 'PRMS Resources',
			subtitle: 'Reserves Audit: SPE-PRMS PIIP/Recoverable, LKH Contacts, Cutoffs'
		},
		{
			id: 'full_handover',
			group: 'deliverables',
			title: 'Complete',
			subtitle: 'Everything: data + interpretation + all deliverables'
		}
	];

	let isDataPackage = $derived(profile === 'project_archive' || profile === 'interpretation');

	function normalizeProfile(p: ExportProfileId | null | undefined): ProfileId | null {
		if (!p) return null;
		return p === 'petrophysics_archive' ? 'project_archive' : p;
	}

	function selectProfile(p: ProfileId, triggerPreflight = true) {
		if (isExporting && triggerPreflight) return;
		profile = p;
		// Interpretation ships interpreted curves only by default; other packages ship all curves
		if (p === 'interpretation' && curveSet === 'all') curveSet = 'interpretation';
		if (p !== 'interpretation' && curveSet === 'interpretation') curveSet = 'all';
		// Automatically run full deliverables pre-flight when switching from lightweight archive mode
		const needsFull = p !== 'project_archive' && p !== 'interpretation';
		if (
			triggerPreflight &&
			needsFull &&
			workbench.projectId &&
			!isExporting &&
			(!preflight || preflight.lightweight_mode)
		) {
			void runPreflight(false, true);
		}
	}

	// Scope: whole project vs selected wells (from the well selection in the inventory)
	let selectedCount = $derived(selectedWellsSubset()?.length ?? projectData.wells.length);
	let isWellsScope = $derived(selectedWellsSubset() !== undefined);

	function selectedWellsSubset(): string[] | undefined {
		if (
			projectData.selectedWellNames.length > 0 &&
			projectData.selectedWellNames.length < projectData.wells.length
		) {
			return [...projectData.selectedWellNames];
		}
		return undefined;
	}

	function buildPayload(): DeliverablesExportPayload {
		const satMapClean: Record<string, number> = {};
		for (const [k, v] of Object.entries(satnumMapping)) {
			const n = Math.max(1, Math.round(Number(v) || 1));
			satMapClean[k] = n;
		}
		const rockClean = rockCompRows
			.filter((r) => Number.isFinite(Number(r.cr)) && Number(r.cr) > 0)
			.map((r, idx) => ({
				rocknum: r.rocknum || idx + 1,
				label: r.label || `ROCKNUM_${idx + 1}`,
				p_ref: Number(r.p_ref) || (unitSystem === 'METRIC' ? 200 : 3000),
				p_ref_uom: unitSystem === 'METRIC' ? 'bar' : 'psi',
				cr: Number(r.cr),
				cr_uom: unitSystem === 'METRIC' ? '1/bar' : '1/psi',
				source: r.source || 'USER_LAB_CORE'
			}));
		const dstClean = dstRows
			.filter((d) => d.well_name.trim() && Number.isFinite(Number(d.kh_dst)) && Number(d.kh_dst) > 0)
			.map((d) => ({
				well_name: d.well_name.trim(),
				interval: d.interval.trim() || undefined,
				kh_dst: Number(d.kh_dst),
				kh_uom: unitSystem === 'METRIC' ? 'mD.m' : 'mD.ft',
				remarks: d.remarks.trim() || undefined
			}));

		return {
			profile,
			wells: selectedWellsSubset(),
			unit_system: unitSystem,
			tvdss_sign: tvdssSign,
			simulator,
			curve_set: curveSet,
			poro_sat_basis: poroSatBasis,
			include_las: true,
			include_raw_logs: includeRawLogs,
			include_excel: true,
			include_blocked_logs: includeBlockedLogs,
			include_qc_plots: includeQcPlots,
			include_uncertainty_scenarios: includeUncertainty,
			include_resource_assessment:
				profile === 'resource_assessment' || includeResourceAssessment,
			prms_classification: prmsClassification,
			prms_subclass: prmsSubclass,
			cell_size: Number(cellSize) > 0 ? Number(cellSize) : 2.0,
			perm_upscale_method: permUpscaleMethod,
			satnum_mapping: Object.keys(satMapClean).length > 0 ? satMapClean : undefined,
			rock_compressibility: rockClean.length > 0 ? rockClean : undefined,
			dst_well_tests: dstClean.length > 0 ? dstClean : undefined,
			persist_settings: persistSettings
		};
	}

	function isAbortError(err: unknown): boolean {
		return (
			typeof err === 'object' &&
			err !== null &&
			'name' in err &&
			(err as { name?: unknown }).name === 'AbortError'
		);
	}

	function abortPreflight(cancelRemote = true) {
		const prevJobId = preflightJob.jobId;
		const prevActive = preflightJob.status === 'queued' || preflightJob.status === 'running';
		const projectId = workbench.projectId;

		preflightRunSeq += 1;
		if (preflightAbort) {
			preflightAbort.abort();
			preflightAbort = null;
		}
		isChecking = false;
		preflightJob = createIdleJobProgress();

		if (cancelRemote && projectId && prevJobId && prevActive) {
			void cancelProjectJob(projectId, prevJobId).catch(() => {
				// Best-effort cleanup of superseded pre-flight job.
			});
		}
	}

	async function runPreflight(hydrateFromSaved = false, fullValidation = false) {
		if (!workbench.projectId || isExporting) return;
		abortPreflight(true);

		const projectId = workbench.projectId;
		const runId = ++preflightRunSeq;
		const controller = new AbortController();
		preflightAbort = controller;

		const initialStage = fullValidation
			? 'Running full subsurface pre-flight checks...'
			: 'Validating package inventory...';
		isChecking = true;
		errorMsg = null;
		preflightJob = createStartingJobProgress(initialStage);
		try {
			const payload = hydrateFromSaved
				? {
						profile,
						wells: selectedWellsSubset(),
						poro_sat_basis: projectData.poroSatBasis,
						full_validation: fullValidation
					}
				: { ...buildPayload(), full_validation: fullValidation };
			const res = await runDeliverablesPreflight(projectId, payload, {
				signal: controller.signal,
				onJobStarted: (jid) => {
					if (runId !== preflightRunSeq) return;
					preflightJob = { ...preflightJob, jobId: jid };
				},
				onProgress: (st) => {
					if (runId !== preflightRunSeq) return;
					preflightJob = applyJobProgressUpdate(preflightJob, st, initialStage);
				}
			});
			if (runId !== preflightRunSeq) return;
			preflight = res;

			if (hydrateFromSaved) {
				const saved = res.saved_deliverables_config || {};
				if (saved.unit_system === 'METRIC' || saved.unit_system === 'FIELD') {
					unitSystem = saved.unit_system;
				}
				if (saved.tvdss_sign === 'negative_down' || saved.tvdss_sign === 'positive_down') {
					tvdssSign = saved.tvdss_sign;
				}
				if (saved.simulator === 'cmg' || saved.simulator === 'eclipse') {
					simulator = saved.simulator;
				}
				if (saved.curve_set === 'cpi_clean' || saved.curve_set === 'all') {
					curveSet = saved.curve_set;
				}
				if (profile === 'interpretation' && curveSet === 'all') {
					curveSet = 'interpretation';
				}
				if (saved.cell_size && Number(saved.cell_size) > 0) {
					cellSize = Number(saved.cell_size);
				}
				if (
					saved.prms_classification === 'RESERVES' ||
					saved.prms_classification === 'CONTINGENT' ||
					saved.prms_classification === 'PROSPECTIVE'
				) {
					prmsClassification = saved.prms_classification;
				}
				if (typeof saved.prms_subclass === 'string' && saved.prms_subclass.trim()) {
					prmsSubclass = saved.prms_subclass.trim();
				}
				satnumMapping = { ...(res.satnum_map || {}) };

				if (Array.isArray(saved.rock_compressibility) && saved.rock_compressibility.length > 0) {
					rockCompRows = saved.rock_compressibility.map((r: any, i: number) => ({
						rocknum: Number(r.rocknum ?? i + 1),
						label: String(r.label ?? `ROCKNUM_${i + 1}`),
						p_ref: Number(r.p_ref ?? 3000),
						cr: Number(r.cr ?? 4.5e-6),
						source: String(r.source ?? 'USER_LAB_CORE')
					}));
				} else if (Array.isArray(res.rock_compressibility) && res.rock_compressibility.length > 0) {
					rockCompRows = res.rock_compressibility.map((r: any, i: number) => ({
						rocknum: Number(r.ROCKNUM ?? i + 1),
						label: String(r.ROCK_LABEL ?? `ROCKNUM_${i + 1}`),
						p_ref: Number(r.P_REF ?? 3000),
						cr: Number(r.CR ?? 4.5e-6),
						source: String(r.SOURCE ?? 'EMPIRICAL_CORRELATION')
					}));
				}

				if (Array.isArray(saved.dst_well_tests)) {
					dstRows = saved.dst_well_tests.map((d: any) => ({
						well_name: String(d.well_name ?? ''),
						interval: String(d.interval ?? ''),
						kh_dst: Number(d.kh_dst ?? 0),
						remarks: String(d.remarks ?? '')
					}));
				} else {
					dstRows = [];
				}
			} else if (Object.keys(satnumMapping).length === 0 && res.satnum_map) {
				satnumMapping = { ...res.satnum_map };
			}
		} catch (e: any) {
			if (runId !== preflightRunSeq || isAbortError(e)) return;
			errorMsg = e?.message || 'Failed to run pre-flight validation';
		} finally {
			if (runId === preflightRunSeq) {
				isChecking = false;
				preflightAbort = null;
				preflightJob = createIdleJobProgress();
			}
		}
	}

	// GATE-09: interpretation missing or older than unsaved parameter edits
	let freshnessCheck = $derived(
		preflight?.validation?.checks?.find((c) => c.code === 'GATE-09' && c.status !== 'PASS') ??
			null
	);

	async function handleExport() {
		if (!workbench.projectId || isExporting) return;
		// A backup is valid regardless of interpretation state; warn for everything else
		if (
			profile !== 'project_archive' &&
			freshnessCheck &&
			!confirm(
				`Interpretation may be stale:\n\n${freshnessCheck.message}\n\nExport deliverables anyway?`
			)
		) {
			return;
		}
		// Immediately stop any in-flight/queued pre-flight so it never contends with or overwrites export progress.
		abortPreflight(true);

		const projectId = workbench.projectId;
		const runId = ++exportRunSeq;
		const controller = new AbortController();
		exportAbort = controller;

		isExporting = true;
		errorMsg = null;
		exportJob = createStartingJobProgress('Queuing archive build...');
		try {
			await downloadDeliverablesPackage(projectId, buildPayload(), {
				signal: controller.signal,
				onJobStarted: (jid) => {
					if (runId !== exportRunSeq) return;
					exportJob = { ...exportJob, jobId: jid };
				},
				onProgress: (st) => {
					if (runId !== exportRunSeq) return;
					exportJob = applyJobProgressUpdate(exportJob, st, 'Building archive...');
				}
			});
		} catch (e: any) {
			if (runId !== exportRunSeq || isAbortError(e)) return;
			errorMsg = e?.message || 'Failed to export deliverables package';
		} finally {
			if (runId === exportRunSeq) {
				isExporting = false;
				exportAbort = null;
				exportJob = createIdleJobProgress();
			}
		}
	}

	async function handleCancelActiveJob() {
		const target = displayedJob;
		if (!workbench.projectId || !target?.jobId) return;
		const targetJobId = target.jobId;
		if (target.kind === 'export') {
			exportJob = { ...exportJob, stage: 'Cancelling...' };
		} else {
			preflightJob = { ...preflightJob, stage: 'Cancelling...' };
		}
		try {
			await cancelProjectJob(workbench.projectId, targetJobId);
		} catch {
			// Poll loop will report final status
		}
	}

	function addRockRow() {
		rockCompRows = [
			...rockCompRows,
			{
				rocknum: rockCompRows.length + 1,
				label: `ROCKNUM_${rockCompRows.length + 1}`,
				p_ref: unitSystem === 'METRIC' ? 200 : 3000,
				cr: unitSystem === 'METRIC' ? 6.5e-5 : 4.5e-6,
				source: 'USER_LAB_CORE'
			}
		];
	}

	function removeRockRow(idx: number) {
		rockCompRows = rockCompRows.filter((_, i) => i !== idx);
	}

	function addDstRow() {
		const defaultWell = preflight?.well_names?.[0] || projectData.wells?.[0]?.name || '';
		dstRows = [
			...dstRows,
			{ well_name: defaultWell, interval: '', kh_dst: 10000, remarks: '' }
		];
	}

	function removeDstRow(idx: number) {
		dstRows = dstRows.filter((_, i) => i !== idx);
	}

	function closeModal() {
		workbench.deliverablesExportOpen = false;
	}

	onDestroy(() => {
		abortPreflight(false);
		exportRunSeq += 1;
		if (exportAbort) {
			exportAbort.abort();
			exportAbort = null;
		}
	});

	$effect(() => {
		const isOpen = workbench.deliverablesExportOpen;
		const projectId = workbench.projectId ? String(workbench.projectId) : null;
		untrack(() => {
			if (!isOpen) {
				wasOpen = false;
				abortPreflight(true);
				return;
			}
			if (!projectId) return;
			const justOpened = !wasOpen || lastOpenProjectId !== projectId;
			wasOpen = true;
			lastOpenProjectId = projectId;
			if (!justOpened || isExporting) return;

			const def = normalizeProfile(workbench.deliverablesExportDefaultProfile);
			if (def) selectProfile(def, false);
			if (initializedForProject !== projectId) {
				initializedForProject = projectId;
				void runPreflight(true);
			} else {
				void runPreflight(false);
			}
		});
	});

	function statusBadgeClass(st: string): string {
		if (st === 'PASS') return 'bg-emerald-100 text-emerald-800 border-emerald-300';
		if (st === 'WARN') return 'bg-amber-100 text-amber-800 border-amber-300';
		return 'bg-red-100 text-red-800 border-red-300';
	}
</script>

{#if workbench.deliverablesExportOpen}
	<div
		class="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/55 p-4 backdrop-blur-[1px]"
		role="dialog"
		aria-modal="true"
		aria-label="Export Static & Dynamic Model Deliverables"
	>
		<div
			class="flex max-h-[90vh] w-full max-w-4xl flex-col overflow-hidden rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] shadow-2xl"
		>
			<!-- Header -->
			<div
				class="flex items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4 py-2.5"
			>
				<div>
					<h2 class="text-sm font-bold text-[var(--text-primary)]">
						📦 Export Package
					</h2>
					<p class="text-[11px] text-[var(--text-secondary)]">
						Data packages re-import into quick_pp (Archive first, then Interpretation updates).
						Deliverables target Petrel/RMS and Eclipse/Intersect/tNavigator/CMG, with pre-flight
						QA/QC gates.
					</p>
				</div>
				<button
					type="button"
					onclick={closeModal}
					class="rounded-xs px-2 py-1 text-xs font-semibold text-[var(--text-secondary)] hover:bg-slate-200"
					aria-label="Close"
				>
					✕
				</button>
			</div>

			<!-- Body -->
			<div class="flex-1 space-y-3 overflow-y-auto p-4 text-xs">
				<!-- 1. Export Package Selector: data packages vs. consumer deliverables -->
				<div class="grid grid-cols-1 gap-2 sm:grid-cols-[2fr_4fr]">
					{#each [{ g: 'data', label: 'Data Packages (re-importable)' }, { g: 'deliverables', label: 'Deliverables' }] as grp}
						<div class="flex flex-col gap-1">
							<span
								class="text-[10px] font-semibold tracking-wide text-[var(--text-muted)] uppercase"
								>{grp.label}</span
							>
							<div
								class="grid gap-2 {grp.g === 'data' ? 'grid-cols-2' : 'grid-cols-2 sm:grid-cols-4'}"
							>
								{#each PROFILES.filter((p) => p.group === grp.g) as p}
									<button
										type="button"
										disabled={isExporting}
										onclick={() => selectProfile(p.id)}
										class="flex flex-col items-start rounded-sm border p-2 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-60 {profile ===
										p.id
											? 'border-[var(--accent-primary)] bg-blue-50/70 ring-1 ring-[var(--accent-primary)]'
											: 'border-[var(--border-hairline)] bg-[var(--bg-app)] hover:bg-[var(--bg-subtle)]'}"
									>
										<span class="text-xs font-bold text-[var(--text-primary)]">{p.title}</span>
										<span class="mt-0.5 text-[10px] leading-tight text-[var(--text-secondary)]">
											{p.subtitle}
										</span>
									</button>
								{/each}
							</div>
						</div>
					{/each}
				</div>

				<!-- Scope: whole project vs. selected wells -->
				<div
					class="flex flex-wrap items-center gap-2 rounded-sm border px-3 py-1.5 text-[11px] {isWellsScope &&
					!isDataPackage
						? 'border-amber-300 bg-amber-50 text-amber-900'
						: 'border-[var(--border-hairline)] bg-[var(--bg-app)] text-[var(--text-secondary)]'}"
				>
					<strong>Scope:</strong>
					{#if isWellsScope}
						<span>Selected wells ({selectedCount} of {projectData.wells.length})</span>
						{#if isDataPackage}
							<span class="text-[var(--text-muted)]">
								· Merges into the same project on import; project-level settings only fill gaps.
							</span>
						{:else}
							<span>
								· Zone summaries, SHF/SATNUM fits and volumes are project-level and will reflect
								only these wells. Clear the well selection to export the whole project.
							</span>
						{/if}
					{:else}
						<span>Whole project ({projectData.wells.length} wells)</span>
					{/if}
				</div>

				<!-- 2. Unit System, Basis & Options Bar -->
				<div
					class="grid grid-cols-2 gap-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2.5 sm:grid-cols-6"
				>
					<label class="flex flex-col gap-0.5">
						<span class="text-[10px] font-semibold text-[var(--text-secondary)]">Unit System</span>
						<select
							bind:value={unitSystem}
							class="h-7 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[11px]"
						>
							<option value="FIELD">FIELD (ft, psi)</option>
							<option value="METRIC">METRIC (m, bar)</option>
						</select>
					</label>

					<label class="flex flex-col gap-0.5">
						<span class="text-[10px] font-semibold text-[var(--text-secondary)]">TVDSS Sign</span>
						<select
							bind:value={tvdssSign}
							class="h-7 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[11px]"
						>
							<option value="positive_down">Positive Down</option>
							<option value="negative_down">Negative Down (Petrel)</option>
						</select>
					</label>

					<div class="flex flex-col gap-0.5">
						<span class="text-[10px] font-semibold text-[var(--text-secondary)]"
							>Basis Contract (SSOT)</span
						>
						<div
							class="mono-num flex h-7 items-center justify-between rounded-xs border border-[var(--accent-primary)]/30 bg-blue-50/70 px-2 text-[11px] font-semibold text-[var(--accent-primary)]"
							title="Controlled globally by the Project Basis Contract in the Top Bar"
						>
							<span>{basisContract.basisLabel}</span>
						</div>
					</div>

					<label class="flex flex-col gap-0.5">
						<span class="text-[10px] font-semibold text-[var(--text-secondary)]">LAS Curves</span>
						<select
							bind:value={curveSet}
							class="h-7 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[11px]"
						>
							<option value="all">All Curves</option>
							<option value="interpretation">Interpreted Only (no raw logs)</option>
							<option value="cpi_clean">Clean CPI Only</option>
						</select>
					</label>

					{#if !isDataPackage}
					<label class="flex flex-col gap-0.5">
						<span class="text-[10px] font-semibold text-[var(--text-secondary)]">
							Cell Size ({unitSystem === 'METRIC' ? 'm' : 'ft'})
						</span>
						<input
							type="number"
							min="0.5"
							step="0.5"
							bind:value={cellSize}
							class="h-7 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 font-mono text-[11px]"
						/>
					</label>

					<label class="flex flex-col gap-0.5">
						<span class="text-[10px] font-semibold text-[var(--text-secondary)]">Perm Upscale</span>
						<select
							bind:value={permUpscaleMethod}
							class="h-7 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[11px]"
						>
							<option value="geometric">Geometric</option>
							<option value="arithmetic">Arithmetic (kh)</option>
							<option value="power_law">Cardwell-Parsons</option>
							<option value="harmonic">Harmonic (kv)</option>
						</select>
					</label>
					{/if}

					<div class="col-span-2 flex flex-wrap items-center gap-4 pt-1 text-[11px] sm:col-span-6">
						{#if profile === 'dynamic_model' || profile === 'resource_assessment'}
							<label class="flex items-center gap-1.5" title="Per-well LAS with raw and interpreted curves">
								<input type="checkbox" bind:checked={includeRawLogs} />
								<span>Include Well Logs (LAS)</span>
							</label>
						{/if}
						{#if !isDataPackage}
							<label class="flex items-center gap-1.5">
								<input type="checkbox" bind:checked={includeBlockedLogs} />
								<span>Blocked Logs &amp; Bias QC</span>
							</label>
							<label class="flex items-center gap-1.5">
								<input type="checkbox" bind:checked={includeQcPlots} />
								<span>QC &amp; Tornado PNGs</span>
							</label>
							<label class="flex items-center gap-1.5">
								<input type="checkbox" bind:checked={includeUncertainty} />
								<span>Uncertainty Matrix &amp; Dual Tornado</span>
							</label>
						{/if}
						{#if profile === 'full_handover'}
							<label class="flex items-center gap-1.5">
								<input type="checkbox" bind:checked={includeResourceAssessment} />
								<span>PRMS Resource Assessment</span>
							</label>
						{/if}
						<label class="flex items-center gap-1.5">
							<input type="checkbox" bind:checked={persistSettings} />
							<span>Save Settings to Project</span>
						</label>
					</div>

					{#if profile === 'resource_assessment' || (profile === 'full_handover' && includeResourceAssessment)}
						<div
							class="col-span-2 grid grid-cols-1 gap-2 border-t border-[var(--border-hairline)] pt-2 sm:col-span-6 sm:grid-cols-3"
						>
							<label class="flex flex-col gap-0.5">
								<span class="text-[10px] font-semibold text-[var(--text-secondary)]">
									SPE-PRMS Classification
								</span>
								<select
									bind:value={prmsClassification}
									onchange={() => {
										prmsSubclass = PRMS_SUBCLASSES[prmsClassification][0];
									}}
									class="h-7 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[11px]"
								>
									<option value="RESERVES">Reserves (1P / 2P / 3P)</option>
									<option value="CONTINGENT">Contingent Resources (1C / 2C / 3C)</option>
									<option value="PROSPECTIVE">Prospective Resources (1U / 2U / 3U)</option>
								</select>
							</label>
							<label class="flex flex-col gap-0.5">
								<span class="text-[10px] font-semibold text-[var(--text-secondary)]">
									PRMS Maturity Sub-Class
								</span>
								<select
									bind:value={prmsSubclass}
									class="h-7 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[11px]"
								>
									{#each PRMS_SUBCLASSES[prmsClassification] as sc}
										<option value={sc}>{sc}</option>
									{/each}
								</select>
							</label>
							<div class="flex flex-col justify-end gap-0.5">
								{#if preflight?.prms_readiness}
									<div
										class="rounded-xs border px-2 py-1 text-[10.5px] {preflight.prms_readiness
											.has_volumetrics
											? 'border-emerald-200 bg-emerald-50 text-emerald-900'
											: 'border-amber-200 bg-amber-50 text-amber-900'}"
									>
										<strong>
											{preflight.prms_readiness.has_volumetrics ? 'PRMS Ready:' : 'HCPT Audit Mode:'}
										</strong>
										{preflight.prms_readiness.message}
									</div>
								{/if}
							</div>
						</div>
					{/if}
				</div>

				<!-- Basis Contract Banner -->
				{#if preflight?.basis_contract_banner}
					<div
						class="flex flex-wrap items-center justify-between gap-2 rounded-sm border border-blue-200 bg-blue-50 px-3 py-1.5 text-[11px] text-blue-950"
					>
						<span><strong>Contract:</strong> {preflight.basis_contract_banner}</span>
						<span
							class="rounded-xs border px-1.5 py-0.5 text-[10px] font-bold {statusBadgeClass(
								preflight.validation.overall_status
							)}"
						>
							Gates: {preflight.validation.pass_count} PASS · {preflight.validation.warn_count} WARN · {preflight
								.validation.fail_count} FAIL
						</span>
					</div>
				{/if}

				{#if freshnessCheck}
					<div
						class="rounded-sm border border-amber-300 bg-amber-50 px-3 py-1.5 text-[11px] text-amber-900"
						role="alert"
					>
						<strong>⚠ Interpretation may be stale:</strong>
						{freshnessCheck.message}
						{#if freshnessCheck.mitigation}
							<span class="italic"> {freshnessCheck.mitigation}</span>
						{/if}
					</div>
				{/if}

				<!-- Sub-tabs -->
				<div class="flex items-center gap-1 border-b border-[var(--border-hairline)]">
					<button
						type="button"
						onclick={() => (activeTab = 'preflight')}
						class="border-b-2 px-3 py-1.5 text-[11px] font-semibold {activeTab === 'preflight'
							? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
							: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						Pre-Flight Gates &amp; STOIIP Recon
					</button>
					<button
						type="button"
						onclick={() => (activeTab = 'satnum')}
						class="border-b-2 px-3 py-1.5 text-[11px] font-semibold {activeTab === 'satnum'
							? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
							: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						RT → SATNUM Lumping ({preflight?.rt_satnum_rows?.length ?? 0})
					</button>
					<button
						type="button"
						onclick={() => (activeTab = 'rock_dst')}
						class="border-b-2 px-3 py-1.5 text-[11px] font-semibold {activeTab === 'rock_dst'
							? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
							: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						ROCK cr &amp; DST kh Inputs
					</button>
				</div>

				<!-- Tab 1: Pre-Flight Gates & Reconciliation -->
				{#if activeTab === 'preflight'}
					{#if isChecking && !preflight}
						<div class="py-8 text-center text-xs text-[var(--text-muted)]">
							Running subsurface pre-flight gate checks...
						</div>
					{:else if preflight}
						<div class="space-y-2">
							<div class="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
								{#each preflight.validation.checks as chk}
									<div
										class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2"
									>
										<div class="flex items-center justify-between gap-2">
											<span class="font-bold text-[var(--text-primary)]">
												{chk.code} · {chk.category}
											</span>
											<span
												class="rounded-xs border px-1.5 py-0.2 text-[10px] font-bold {statusBadgeClass(
													chk.status
												)}"
											>
												{chk.status}
											</span>
										</div>
										<p class="mt-1 text-[11px] leading-snug text-[var(--text-secondary)]">
											{chk.message}
										</p>
										{#if chk.mitigation}
											<p class="mt-0.5 text-[10px] text-amber-800 italic">
												Action: {chk.mitigation}
											</p>
										{/if}
									</div>
								{/each}
							</div>

							{#if preflight.validation.reconciliation_rows?.length > 0}
								<div class="rounded-sm border border-[var(--border-hairline)]">
									<div
										class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 text-[11px] font-bold text-[var(--text-primary)]"
									>
										4-Stage Static vs. Dynamic STOIIP (HCPV) Reconciliation
									</div>
									<div class="overflow-x-auto">
										<table class="w-full text-left text-[10.5px]">
											<thead class="bg-[var(--bg-app)] text-[var(--text-secondary)]">
												<tr>
													<th class="px-2 py-1">Well</th>
													<th class="px-2 py-1 text-right">Log HCPV</th>
													<th class="px-2 py-1 text-right">SHF Fine</th>
													<th class="px-2 py-1 text-right">SHF Blk</th>
													<th class="px-2 py-1 text-right">Dyn SWOF</th>
													<th class="px-2 py-1 text-right">Dyn JFUNC</th>
													<th class="px-2 py-1 text-right">Δ SWOF %</th>
													<th class="px-2 py-1 text-center">Gate</th>
													<th class="px-2 py-1">Root Cause</th>
												</tr>
											</thead>
											<tbody>
												{#each preflight.validation.reconciliation_rows as rr}
													<tr class="border-t border-[var(--border-hairline)]">
														<td class="px-2 py-1 font-semibold">{rr.WELL_NAME}</td>
														<td class="px-2 py-1 text-right font-mono">{rr.HCPV_LOG ?? '—'}</td>
														<td class="px-2 py-1 text-right font-mono">{rr.HCPV_SHF_FINE ?? '—'}</td>
														<td class="px-2 py-1 text-right font-mono">{rr.HCPV_SHF_BLOCKED ?? '—'}</td>
														<td class="px-2 py-1 text-right font-mono">{rr.HCPV_DYNAMIC_SWOF ?? '—'}</td>
														<td class="px-2 py-1 text-right font-mono">{rr.HCPV_DYNAMIC_JFUNC ?? '—'}</td>
														<td class="px-2 py-1 text-right font-mono">
															{rr.DELTA_STATIC_VS_SWOF_PCT != null
																? `${rr.DELTA_STATIC_VS_SWOF_PCT > 0 ? '+' : ''}${rr.DELTA_STATIC_VS_SWOF_PCT}%`
																: '—'}
														</td>
														<td class="px-2 py-1 text-center">
															<span
																class="rounded-xs border px-1 py-0.2 text-[9.5px] font-bold {statusBadgeClass(
																	rr.STATUS
																)}"
															>
																{rr.STATUS}
															</span>
														</td>
														<td class="px-2 py-1 text-[10px] text-[var(--text-secondary)]">
															{rr.ROOT_CAUSE_DIAGNOSIS}
														</td>
													</tr>
												{/each}
											</tbody>
										</table>
									</div>
								</div>
							{/if}
						</div>
					{/if}
				{/if}

				<!-- Tab 2: RT -> SATNUM Lumping -->
				{#if activeTab === 'satnum'}
					<div class="space-y-2">
						<p class="text-[11px] text-[var(--text-secondary)]">
							Assign static <code>ROCK_FLAG</code> codes to simulator <code>SATNUM</code> regions
							(typically 3–6 regions). Assign the same integer to lump rock types together, then
							click <strong>Re-Run Pre-Flight</strong> to verify Static↔Dynamic impact.
						</p>
						{#if preflight?.rt_satnum_rows?.length}
							<div class="overflow-x-auto rounded-sm border border-[var(--border-hairline)]">
								<table class="w-full text-left text-[11px]">
									<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
										<tr>
											<th class="px-2.5 py-1.5">Static RT</th>
											<th class="px-2.5 py-1.5">Target SATNUM</th>
											<th class="px-2.5 py-1.5 text-right">Samples</th>
											<th class="px-2.5 py-1.5 text-right">Net Pay %</th>
											<th class="px-2.5 py-1.5 text-right">Mean φ</th>
											<th class="px-2.5 py-1.5 text-right">Geom K (mD)</th>
											<th class="px-2.5 py-1.5 text-right">Rep Swirr</th>
										</tr>
									</thead>
									<tbody>
										{#each preflight.rt_satnum_rows as r}
											{@const rtKey = String(r.STATIC_RT)}
											<tr class="border-t border-[var(--border-hairline)]">
												<td class="px-2.5 py-1.5 font-mono font-bold">RT {r.STATIC_RT}</td>
												<td class="px-2.5 py-1">
													<input
														type="number"
														min="1"
														max="20"
														value={satnumMapping[rtKey] ?? r.SATNUM}
														oninput={(e) => {
															const val = Math.max(
																1,
																parseInt((e.currentTarget as HTMLInputElement).value || '1', 10)
															);
															satnumMapping = { ...satnumMapping, [rtKey]: val };
														}}
														class="h-6 w-16 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 font-mono text-[11px]"
													/>
												</td>
												<td class="px-2.5 py-1.5 text-right font-mono">{r.N_SAMPLES}</td>
												<td class="px-2.5 py-1.5 text-right font-mono">{r.NET_PAY_SHARE_PCT}%</td>
												<td class="px-2.5 py-1.5 text-right font-mono">
													{r.MEAN_PHIE ?? r.MEAN_PHIT ?? '—'}
												</td>
												<td class="px-2.5 py-1.5 text-right font-mono">{r.GEOM_K_MD ?? '—'}</td>
												<td class="px-2.5 py-1.5 text-right font-mono">{r.SWIRR_REP ?? '—'}</td>
											</tr>
										{/each}
									</tbody>
								</table>
							</div>
						{:else}
							<div class="py-4 text-center text-[var(--text-muted)]">
								No discrete rock types detected yet (default SATNUM 1 will be used).
							</div>
						{/if}
					</div>
				{/if}

				<!-- Tab 3: ROCK cr & DST kh -->
				{#if activeTab === 'rock_dst'}
					<div class="space-y-3">
						<!-- ROCK compressibility -->
						<div class="rounded-sm border border-[var(--border-hairline)] p-2.5">
							<div class="mb-2 flex items-center justify-between">
								<span class="font-bold text-[var(--text-primary)]">
									Pore Volume Compressibility (ROCK Keyword · {unitSystem === 'METRIC' ? 'bar, 1/bar' : 'psi, 1/psi'})
								</span>
								<button
									type="button"
									onclick={addRockRow}
									class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[10.5px] font-semibold hover:bg-slate-200"
								>
									+ Add ROCKNUM
								</button>
							</div>
							<div class="space-y-1.5">
								{#each rockCompRows as row, i}
									<div class="grid grid-cols-12 items-center gap-1.5">
										<input
											type="text"
											bind:value={row.label}
											placeholder="Label"
											class="col-span-3 h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[11px]"
										/>
										<input
											type="number"
											step="10"
											bind:value={row.p_ref}
											placeholder="P_ref"
											class="col-span-3 h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 font-mono text-[11px]"
										/>
										<input
											type="number"
											step="1e-7"
											bind:value={row.cr}
											placeholder="cr (e.g. 4.5e-6)"
											class="col-span-3 h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 font-mono text-[11px]"
										/>
										<select
											bind:value={row.source}
											class="col-span-2 h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-[10.5px]"
										>
											<option value="USER_LAB_CORE">Lab Core</option>
											<option value="SCAL_COMPACTION_COEFF">SCAL</option>
											<option value="EMPIRICAL_CORRELATION">Correlation</option>
										</select>
										<button
											type="button"
											onclick={() => removeRockRow(i)}
											class="col-span-1 text-center text-red-600 hover:text-red-800"
											title="Remove"
										>
											✕
										</button>
									</div>
								{/each}
							</div>
						</div>

						<!-- DST kh Reconciliation -->
						<div class="rounded-sm border border-[var(--border-hairline)] p-2.5">
							<div class="mb-2 flex items-center justify-between">
								<span class="font-bold text-[var(--text-primary)]">
									Well Test / DST kh Reconciliation ({unitSystem === 'METRIC' ? 'mD.m' : 'mD.ft'})
								</span>
								<button
									type="button"
									onclick={addDstRow}
									class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[10.5px] font-semibold hover:bg-slate-200"
								>
									+ Add DST Interval
								</button>
							</div>
							{#if dstRows.length === 0}
								<p class="text-[11px] text-[var(--text-muted)]">
									Optional: add DST/PTA kh values to compute dynamic permeability multipliers
									(<code>kh_DST / kh_Log</code>) automatically.
								</p>
							{:else}
								<div class="space-y-1.5">
									{#each dstRows as d, i}
										<div class="grid grid-cols-12 items-center gap-1.5">
											<input
												type="text"
												bind:value={d.well_name}
												placeholder="Well Name"
												class="col-span-3 h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[11px]"
											/>
											<input
												type="text"
												bind:value={d.interval}
												placeholder="Zone / Interval"
												class="col-span-3 h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[11px]"
											/>
											<input
												type="number"
												step="100"
												bind:value={d.kh_dst}
												placeholder="kh_DST"
												class="col-span-2 h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 font-mono text-[11px]"
											/>
											<input
												type="text"
												bind:value={d.remarks}
												placeholder="Notes (optional)"
												class="col-span-3 h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[11px]"
											/>
											<button
												type="button"
												onclick={() => removeDstRow(i)}
												class="col-span-1 text-center text-red-600 hover:text-red-800"
												title="Remove"
											>
												✕
											</button>
										</div>
									{/each}
								</div>
							{/if}
						</div>
					</div>
				{/if}

				{#if displayedJob}
					<div
						class="space-y-1.5 rounded-sm border border-blue-200 bg-blue-50/70 px-3 py-2 text-[11px] text-blue-950"
						aria-live="polite"
					>
						<div class="flex items-center justify-between gap-2">
							<div class="flex min-w-0 items-center gap-1.5">
								<span
									class="shrink-0 rounded-xs border border-blue-300 bg-white/90 px-1.5 py-0.2 text-[9.5px] font-bold tracking-wide text-blue-800 uppercase"
								>
									{displayedJob.badgeLabel}
								</span>
								<span class="truncate font-semibold">
									{displayedJob.stage ||
										(displayedJob.kind === 'export'
											? 'Building archive (.zip)...'
											: 'Running pre-flight checks...')}
								</span>
							</div>
							<div class="flex shrink-0 items-center gap-2">
								<span class="mono-num text-[10.5px] font-bold">{displayedJob.percentText}</span>
								{#if displayedJob.jobId}
									<button
										type="button"
										disabled={displayedJob.stage === 'Cancelling...'}
										onclick={handleCancelActiveJob}
										class="rounded-xs border border-blue-300 bg-white px-2 py-0.5 text-[10px] font-semibold text-blue-900 hover:bg-blue-100 disabled:opacity-50"
									>
										Cancel
									</button>
								{/if}
							</div>
						</div>
						{#if displayedJob.isQueued}
							<div
								class="h-1.5 w-full overflow-hidden rounded-full bg-blue-200/80"
								role="progressbar"
								aria-label="{displayedJob.badgeLabel} job queued"
								aria-valuetext={displayedJob.percentText}
							>
								<div class="h-full w-full animate-pulse bg-blue-400/75"></div>
							</div>
						{:else}
							<div
								class="h-1.5 w-full overflow-hidden rounded-full bg-blue-200/80"
								role="progressbar"
								aria-label="{displayedJob.badgeLabel} job progress"
								aria-valuemin={0}
								aria-valuemax={100}
								aria-valuenow={displayedJob.progress}
							>
								<div
									class="h-full bg-[var(--accent-primary)] transition-all duration-300"
									style="width: {displayedJob.barWidthPct}%"
								></div>
							</div>
						{/if}
					</div>
				{/if}

				{#if errorMsg}
					<div
						class="rounded-sm border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800"
					>
						{errorMsg}
					</div>
				{/if}
			</div>

			<!-- Footer -->
			<div
				class="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4 py-2.5"
			>
				<div class="text-[11px] text-[var(--text-secondary)]">
					{#if preflight}
						<strong>{preflight.wells_count}</strong> well(s) ·
						<code>{unitSystem}</code> · <code>{tvdssSign}</code>
					{:else}
						Ready to validate &amp; export
					{/if}
				</div>
				<div class="flex items-center gap-2">
					<button
						type="button"
						disabled={isChecking || isExporting}
						onclick={() => runPreflight(false, true)}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-slate-100 disabled:opacity-50"
					>
						{isChecking ? 'Checking...' : '↻ Re-Run Pre-Flight'}
					</button>
					<button
						type="button"
						disabled={isExporting || !workbench.projectId}
						onclick={handleExport}
						class="h-7 rounded-sm bg-[var(--accent-primary)] px-3.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
					>
						{isExporting
							? 'Building Archive (.zip)...'
							: `⬇ Export ${PROFILES.find((p) => p.id === profile)?.title ?? 'Package'} (.zip)`}
					</button>
				</div>
			</div>
		</div>
	</div>
{/if}
