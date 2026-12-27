<script lang="ts">
	import { onMount, untrack } from 'svelte';
	import logo from '$lib/assets/logo.png';
	import { authState } from '$lib/state/auth.svelte';
	import { demoSession } from '$lib/state/demoSession.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { type SatBasis } from '$lib/utils/satBasis';
	import { downloadCsv, fmtDepth } from '$lib/utils/formatters';
	import {
		convertDepthInputDraft,
		depthFromMeters,
		depthToMeters,
		formatDepthInput
	} from '$lib/utils/depthUnits';
	import {
		apiPost,
		downloadDeliverablesPackage,
		downloadWellLas,
		type ExportProfileId
	} from '$lib/api/client';
	import ZoneFilterPicker from '$lib/components/ZoneFilterPicker.svelte';
	import {
		buildOrderedZones,
		collectTopMetadataValues,
		extractZoneNamesFromKeys,
		formatZoneFilterSummary,
		formatZoneFilterTooltip,
		getZoneItemDisplayLabel,
		getZoneItemKey,
		resolveSelectedZoneKeys
	} from '$lib/utils/zoneFilter';

	let isResettingDemo = $state(false);
	async function resetDemoSession() {
		if (!workbench.projectId) return;
		isResettingDemo = true;
		try {
			await apiPost(`/quick_pp/workspace/projects/${workbench.projectId}/demo/reset`, {});
			await projectData.selectProject(workbench.projectId, workbench.wellId);
		} finally {
			isResettingDemo = false;
		}
	}

	let showFilterPopover = $state(false);
	let showNewProjectPopover = $state(false);
	let showManageProjectPopover = $state(false);
	let showManageWellPopover = $state(false);
	let showDataMenu = $state(false);
	let showProjectMenu = $state(false);
	let showUserMenu = $state(false);

	function closeAllMenus() {
		showDataMenu = false;
		showProjectMenu = false;
		showUserMenu = false;
	}
	let newProjName = $state('');
	let newProjDesc = $state('');
	let newProjBasis = $state<SatBasis>('total');
	let editProjName = $state('');
	let editProjDesc = $state('');
	let editProjBasis = $state<SatBasis>('total');
	let confirmDeleteProject = $state(false);
	let editWellName = $state('');
	let confirmDeleteWell = $state(false);
	let mgmtError = $state<string | null>(null);
	let minDepthInput = $state<string>('');
	let maxDepthInput = $state<string>('');
	let initialMinDepthInput = '';
	let initialMaxDepthInput = '';
	let previousDepthUnit = depthDisplay.unit;
	onMount(() => depthDisplay.initialize());

	$effect(() => {
		const unit = depthDisplay.unit;
		if (unit === previousDepthUnit) return;
		const oldUnit = previousDepthUnit;
		previousDepthUnit = unit;
		untrack(() => {
			if (!showFilterPopover) return;
			const df = workbench.depthFilter;
			if (minDepthInput === initialMinDepthInput) {
				minDepthInput = df ? formatDepthInput(df.min, unit) : '';
				initialMinDepthInput = minDepthInput;
			} else {
				minDepthInput = convertDepthInputDraft(minDepthInput, oldUnit, unit);
			}
			if (maxDepthInput === initialMaxDepthInput) {
				maxDepthInput = df ? formatDepthInput(df.max, unit) : '';
				initialMaxDepthInput = maxDepthInput;
			} else {
				maxDepthInput = convertDepthInputDraft(maxDepthInput, oldUnit, unit);
			}
		});
	});

	function openManageProjectPopover() {
		showNewProjectPopover = false;
		showManageWellPopover = false;
		confirmDeleteProject = false;
		mgmtError = null;
		const activeProj = projectData.projects.find(
			(p) => String(p.project_id) === String(workbench.projectId)
		);
		editProjName = activeProj?.name ?? projectData.summary?.name ?? '';
		editProjDesc = activeProj?.description ?? projectData.summary?.description ?? '';
		editProjBasis = projectData.poroSatBasis;
		showManageProjectPopover = !showManageProjectPopover;
	}

	async function handleSaveProjectEdit() {
		if (!workbench.projectId || !editProjName.trim()) return;
		mgmtError = null;
		try {
			await projectData.renameProject(
				workbench.projectId,
				editProjName,
				editProjDesc,
				editProjBasis
			);
			showManageProjectPopover = false;
		} catch (e: any) {
			mgmtError = e?.message || 'Failed to rename project';
		}
	}

	async function handleDeleteActiveProject() {
		if (!workbench.projectId) return;
		mgmtError = null;
		try {
			await projectData.deleteProject(workbench.projectId);
			confirmDeleteProject = false;
			showManageProjectPopover = false;
		} catch (e: any) {
			mgmtError = e?.message || 'Failed to delete project';
		}
	}

	function openManageWellPopover() {
		showNewProjectPopover = false;
		showManageProjectPopover = false;
		confirmDeleteWell = false;
		mgmtError = null;
		editWellName = workbench.wellId ?? '';
		showManageWellPopover = !showManageWellPopover;
	}

	async function handleSaveWellRename() {
		if (!workbench.wellId || !editWellName.trim()) return;
		mgmtError = null;
		try {
			await projectData.renameWell(workbench.wellId, editWellName);
			showManageWellPopover = false;
		} catch (e: any) {
			mgmtError = e?.message || 'Failed to rename well';
		}
	}

	async function handleDeleteActiveWell() {
		if (!workbench.wellId) return;
		mgmtError = null;
		try {
			await projectData.deleteWell(workbench.wellId);
			confirmDeleteWell = false;
			showManageWellPopover = false;
		} catch (e: any) {
			mgmtError = e?.message || 'Failed to delete well';
		}
	}

	function handleProjectChange(e: Event) {
		const target = e.currentTarget as HTMLSelectElement;
		if (target.value) {
			projectData.selectProject(target.value);
		} else {
			projectData.clearProject();
		}
	}

	function handleWellChange(e: Event) {
		const target = e.currentTarget as HTMLSelectElement;
		if (target.value) {
			projectData.selectWell(target.value);
		}
	}

	async function createNewProject() {
		if (!newProjName.trim()) return;
		await projectData.createProject(newProjName.trim(), newProjDesc.trim(), newProjBasis);
		newProjName = '';
		newProjDesc = '';
		newProjBasis = 'total';
		showNewProjectPopover = false;
	}

	async function applyFilterInput() {
		if (minDepthInput === initialMinDepthInput && maxDepthInput === initialMaxDepthInput) {
			showFilterPopover = false;
			return;
		}
		const minV = parseFloat(minDepthInput);
		const maxV = parseFloat(maxDepthInput);
		if (workbench.scope === 'multi-well') {
			if (Number.isFinite(minV) || Number.isFinite(maxV)) {
				const dr = wellData.depthRange;
				const rawMin = Number.isFinite(minV) ? depthToMeters(minV, depthDisplay.unit) : dr.min;
				const rawMax = Number.isFinite(maxV) ? depthToMeters(maxV, depthDisplay.unit) : dr.max;
				workbench.depthFilter = {
					min: Number(Math.min(rawMin, rawMax).toFixed(2)),
					max: Number(Math.max(rawMin, rawMax).toFixed(2))
				};
			} else {
				workbench.depthFilter = null;
			}
			showFilterPopover = false;
			return;
		}
		if (Number.isFinite(minV) || Number.isFinite(maxV)) {
			const dr = wellData.depthRange;
			await wellData.saveWellFocusDepth(
				Number.isFinite(minV) ? depthToMeters(minV, depthDisplay.unit) : dr.min,
				Number.isFinite(maxV) ? depthToMeters(maxV, depthDisplay.unit) : dr.max,
				true
			);
		} else {
			await wellData.saveWellFocusDepth(null, null, true);
		}
		showFilterPopover = false;
	}

	function toggleWellFilter(wellName: string) {
		if (projectData.selectedWellNames.includes(wellName)) {
			projectData.selectedWellNames = projectData.selectedWellNames.filter(
				(w) => w !== wellName
			);
		} else {
			projectData.selectedWellNames = [...projectData.selectedWellNames, wellName];
		}
	}

	function exportWellCurvesCsv() {
		const cols = Object.keys(wellData.curves);
		const indices = wellData.visibleIndices;
		const rows = indices.map((i) => {
			const r: Record<string, any> = {};
			for (const c of cols) {
				const v = wellData.curves[c]?.[i];
				r[c] = Number.isFinite(v) ? v : '';
			}
			return r;
		});
		downloadCsv(`${workbench.wellId || 'well'}_evaluated.csv`, cols, rows);
		showDataMenu = false;
	}

	function exportZonalSummaryCsv() {
		if (!wellData.zonalSummary.length) return;
		const headers = Object.keys(wellData.zonalSummary[0]);
		downloadCsv(
			`${workbench.wellId || 'well'}_reservoir_summary.csv`,
			headers,
			wellData.zonalSummary
		);
		showDataMenu = false;
	}

	async function exportActiveWellArchiveZip() {
		if (!workbench.projectId || !workbench.wellId) return;
		showDataMenu = false;
		await downloadDeliverablesPackage(workbench.projectId, {
			profile: 'project_archive',
			wells: [workbench.wellId],
			persist_settings: false
		});
	}

	async function exportActiveWellLasFile() {
		if (!workbench.projectId || !workbench.wellId) return;
		showDataMenu = false;
		await downloadWellLas(workbench.projectId, workbench.wellId);
	}

	let activeProjectItem = $derived(
		projectData.projects.find((p) => String(p.project_id) === String(workbench.projectId)) ?? null
	);
	let activeProjectRole = $derived(
		activeProjectItem?.user_role ?? authState.getProjectRole(workbench.projectId)
	);
	let isActiveProjectAdmin = $derived(
		authState.isAdmin || activeProjectRole === 'admin'
	);
	let isActiveProjectLocked = $derived(Boolean(activeProjectItem?.is_locked));
	let canOpenProjectMenu = $derived(
		!authState.isDemoMode && (authState.canCreateProject || (Boolean(workbench.projectId) && isActiveProjectAdmin))
	);

	let hasWellFilter = $derived(
		projectData.wells.length > 0 &&
			projectData.selectedWellNames.length < projectData.wells.length
	);

	// In single-well scope only the active well's tops are offered, preserving every distinct
	// depth occurrence so fault-repeated picks stay in true borehole depth order.
	// In multi-well scope, zones are ordered by cross-well stratigraphic consensus over activeWells.
	let orderedZones = $derived.by(() => {
		if (workbench.scope === 'single-well') {
			const activeSummary = projectData.wells.find((w) => w.name === workbench.wellId);
			const tops = wellData.tops?.length
				? wellData.tops
				: (activeSummary?.formation_tops?.length
						? activeSummary.formation_tops
						: (activeSummary?.zones ?? []).map((name) => ({ name, depth: null })));
			return buildOrderedZones({
				scope: 'single-well',
				wellTops: tops,
				projectWells: activeSummary ? [activeSummary] : [],
				includeProjectZones: false,
				preserveRepeatedTops: true
			});
		}
		return buildOrderedZones({
			scope: workbench.scope,
			wellTops: wellData.tops,
			projectWells: projectData.activeWells,
			allZones: hasWellFilter ? [] : projectData.allZones
		});
	});

	let orderedZoneNames = $derived(orderedZones.map((z) => z.name));
	let orderedZoneKeys = $derived(orderedZones.map(getZoneItemKey));
	let orderedZoneLabelMap = $derived(
		new Map(orderedZones.map((z) => [getZoneItemKey(z), getZoneItemDisplayLabel(z)]))
	);

	let activeZonePickerSelection = $derived.by(() => {
		if (workbench.scope === 'single-well') {
			const ownKeys =
				workbench.selectedZoneKeysWellId === workbench.wellId
					? workbench.selectedZoneKeys
					: [];
			return resolveSelectedZoneKeys(orderedZones, workbench.selectedZones, ownKeys);
		}
		return workbench.selectedZones;
	});

	function handleZonePickerChange(nextKeys: string[]) {
		if (workbench.scope === 'single-well') {
			const nextNames = extractZoneNamesFromKeys(orderedZones, nextKeys);
			workbench.setSingleWellZoneSelection(workbench.wellId, nextKeys, nextNames);
		} else {
			workbench.setZoneNames(nextKeys);
		}
	}

	let scopedTopMeta = $derived.by(() => {
		if (workbench.scope === 'single-well') {
			const activeSummary = projectData.wells.find((w) => w.name === workbench.wellId);
			const tops = wellData.tops?.length
				? wellData.tops
				: (activeSummary?.formation_tops ?? []);
			return collectTopMetadataValues({
				wellTops: tops,
				projectWells: [],
				includeProjectWells: false
			});
		}
		return collectTopMetadataValues({
			wellTops: wellData.tops,
			projectWells: projectData.wells,
			includeProjectWells: true
		});
	});

	let blockOptions = $derived(
		scopedTopMeta.hasUnassignedBlock
			? [...scopedTopMeta.blocks, 'Unassigned']
			: scopedTopMeta.blocks
	);
	let pressureSystemOptions = $derived(
		scopedTopMeta.hasUnassignedSystem
			? [...scopedTopMeta.pressureSystems, 'Unassigned']
			: scopedTopMeta.pressureSystems
	);

	function toggleBlockFilter(block: string) {
		if (workbench.selectedBlocks.includes(block)) {
			workbench.selectedBlocks = workbench.selectedBlocks.filter((b) => b !== block);
		} else {
			workbench.selectedBlocks = [...workbench.selectedBlocks, block];
		}
	}

	function togglePressureSystemFilter(sys: string) {
		if (workbench.selectedPressureSystems.includes(sys)) {
			workbench.selectedPressureSystems = workbench.selectedPressureSystems.filter(
				(s) => s !== sys
			);
		} else {
			workbench.selectedPressureSystems = [...workbench.selectedPressureSystems, sys];
		}
	}

	// Drop stale zone/block/system selections when switching scope/well so they don't filter on
	// items the active well doesn't have.
	$effect(() => {
		if (workbench.scope !== 'single-well') return;
		if (
			workbench.selectedZoneKeys.length > 0 &&
			workbench.selectedZoneKeysWellId !== workbench.wellId
		) {
			workbench.selectedZoneKeys = [];
			workbench.selectedZoneKeysWellId = null;
		}
		if (orderedZoneKeys.length > 0) {
			if (
				workbench.selectedZoneKeys.length > 0 &&
				workbench.selectedZoneKeysWellId === workbench.wellId
			) {
				const validKeys = new Set(orderedZoneKeys);
				const keptKeys = workbench.selectedZoneKeys.filter((k) => validKeys.has(k));
				if (keptKeys.length !== workbench.selectedZoneKeys.length) {
					const keptNames = extractZoneNamesFromKeys(orderedZones, keptKeys);
					workbench.setSingleWellZoneSelection(workbench.wellId, keptKeys, keptNames);
				}
			}
			const valid = new Set(orderedZoneNames);
			const current = workbench.selectedZones;
			const kept = current.filter((z) => valid.has(z));
			if (kept.length !== current.length) workbench.selectedZones = kept;
		}
		if (workbench.selectedBlocks.length > 0) {
			const validB = new Set(blockOptions);
			const keptB = workbench.selectedBlocks.filter((b) => validB.has(b));
			if (keptB.length !== workbench.selectedBlocks.length) {
				workbench.selectedBlocks = keptB;
			}
		}
		if (workbench.selectedPressureSystems.length > 0) {
			const validS = new Set(pressureSystemOptions);
			const keptS = workbench.selectedPressureSystems.filter((s) => validS.has(s));
			if (keptS.length !== workbench.selectedPressureSystems.length) {
				workbench.selectedPressureSystems = keptS;
			}
		}
	});

	let filterSummaryText = $derived.by(() => {
		const parts: string[] = [];
		if (hasWellFilter) {
			const sel = projectData.selectedWellNames;
			parts.push(
				sel.length > 0 && sel.length <= 2
					? `Wells: ${sel.join(', ')}`
					: `Wells: ${sel.length}/${projectData.wells.length}`
			);
		}
		if (workbench.selectedBlocks.length > 0) {
			const sel = workbench.selectedBlocks;
			parts.push(
				sel.length <= 2 ? `Block: ${sel.join(', ')}` : `Blocks: ${sel.length}`
			);
		}
		if (workbench.selectedPressureSystems.length > 0) {
			const sel = workbench.selectedPressureSystems;
			parts.push(
				sel.length <= 2 ? `Sys: ${sel.join(', ')}` : `Systems: ${sel.length}`
			);
		}
		if (activeZonePickerSelection.length > 0) {
			parts.push(
				formatZoneFilterSummary(
					orderedZoneKeys,
					activeZonePickerSelection,
					orderedZoneLabelMap
				)
			);
		}
		if (workbench.depthFilter) {
			parts.push(
				`${fmtDepth(depthFromMeters(workbench.depthFilter.min, depthDisplay.unit), depthDisplay.unit)}–${fmtDepth(depthFromMeters(workbench.depthFilter.max, depthDisplay.unit), depthDisplay.unit)}`
			);
		}
		if (parts.length > 0) return parts.join(' | ');
		return workbench.scope === 'multi-well'
			? 'All Wells, Zones & Depths'
			: 'All Zones & Depths';
	});

	let filterSummaryTooltip = $derived.by(() => {
		const lines: string[] = [];
		if (hasWellFilter) {
			lines.push(
				`Wells (${projectData.selectedWellNames.length}/${projectData.wells.length}): ${projectData.selectedWellNames.join(', ') || 'None'}`
			);
		}
		if (workbench.selectedBlocks.length > 0) {
			lines.push(`Fault Blocks (${workbench.selectedBlocks.length}): ${workbench.selectedBlocks.join(', ')}`);
		}
		if (workbench.selectedPressureSystems.length > 0) {
			lines.push(
				`Pressure Systems (${workbench.selectedPressureSystems.length}): ${workbench.selectedPressureSystems.join(', ')}`
			);
		}
		if (activeZonePickerSelection.length > 0) {
			lines.push(
				formatZoneFilterTooltip(
					orderedZoneKeys,
					activeZonePickerSelection,
					orderedZoneLabelMap
				)
			);
		}
		if (workbench.depthFilter) {
			lines.push(
				`Depth: ${fmtDepth(depthFromMeters(workbench.depthFilter.min, depthDisplay.unit), depthDisplay.unit)}–${fmtDepth(depthFromMeters(workbench.depthFilter.max, depthDisplay.unit), depthDisplay.unit)}`
			);
		}
		return lines.length > 0 ? lines.join('\n') : filterSummaryText;
	});

	let hasActiveFilter = $derived(
		hasWellFilter ||
			workbench.selectedZones.length > 0 ||
			workbench.selectedBlocks.length > 0 ||
			workbench.selectedPressureSystems.length > 0 ||
			workbench.depthFilter !== null
	);

	let sortedProjects = $derived.by(() => {
		const items = [...projectData.projects];
		const summary = projectData.summary;
		if (
			summary?.project_id != null &&
			!items.some((p) => String(p.project_id) === String(summary.project_id))
		) {
			items.push({
				project_id: Number(summary.project_id),
				name: summary.name,
				description: summary.description ?? undefined
			});
		}
		return items.sort((a, b) =>
			(a.name || '').localeCompare(b.name || '', undefined, {
				numeric: true,
				sensitivity: 'base'
			})
		);
	});

	let sortedWells = $derived(
		[...projectData.wells].sort((a, b) =>
			(a.name || '').localeCompare(b.name || '', undefined, {
				numeric: true,
				sensitivity: 'base'
			})
		)
	);
</script>

<svelte:window
	onkeydown={(e) => {
		if (e.key === 'Escape') closeAllMenus();
	}}
/>

<!-- Never scrolls horizontally: groups shrink and labels collapse at lg / xl breakpoints -->
<header
	class="flex h-10 shrink-0 flex-nowrap items-center justify-between gap-2 border-b border-[var(--border-chrome)] bg-[var(--bg-chrome)] px-3 text-[var(--text-chrome)] select-none"
>
	<!-- Left Group: Brand, Project Combobox, Scope Toggle, Well Switcher -->
	<div class="flex min-w-0 items-center gap-2">
		<div class="flex shrink-0 items-center gap-1.5 pr-1">
			<img src={logo} alt="quick_pp logo" class="h-6 w-6 shrink-0 rounded-xs object-contain" />
			<span class="hidden text-xs font-bold tracking-tight text-white md:inline">quick_pp</span
			>
			{#if authState.appVersion}
				<span
					title="quick_pp v{authState.appVersion}"
					class="mono-num hidden rounded-xs border border-[var(--border-chrome)] bg-[var(--bg-chrome-elevated)] px-1 py-0.5 text-[9px] font-medium text-[var(--text-chrome-muted)] xl:inline"
				>
					v{authState.appVersion}
				</span>
			{/if}
			{#if authState.isDemoMode}
				<span
					title="Ephemeral Demo Session — Pre-seeded Volve & Costa SQLite DB is read-only"
					class="rounded-xs border border-emerald-500/50 bg-emerald-500/20 px-1.5 py-0.5 text-[9px] font-bold tracking-wider text-emerald-300 uppercase"
				>
					LIVE DEMO
				</span>
				<span
					title={demoSession.lagWarning
						? `${demoSession.onlineUsers}/${demoSession.maxUsers} visitors online (${demoSession.activeComputeJobs} compute active). Shared 1-vCPU demo server may feel slightly laggy during simultaneous calculations.`
						: `${demoSession.onlineUsers}/${demoSession.maxUsers} visitors currently online on the shared demo server (idle sessions pause after ${Math.round(demoSession.idleTimeoutSeconds / 60)} min).`}
					class="mono-num inline-flex items-center gap-1 rounded-xs border px-1.5 py-0.5 text-[9px] font-semibold {demoSession.lagWarning
						? 'border-amber-400/50 bg-amber-500/20 text-amber-200'
						: 'border-[var(--border-chrome)] bg-[var(--bg-chrome-elevated)] text-[var(--text-chrome-secondary)]'}"
				>
					<span
						class="inline-block h-1.5 w-1.5 rounded-full {demoSession.lagWarning
							? 'animate-pulse bg-amber-400'
							: 'bg-emerald-400'}"
					></span>
					<span>
						{demoSession.onlineUsers} online{demoSession.lagWarning
							? ' · Shared CPU (may lag)'
							: ''}
					</span>
				</span>
			{/if}
		</div>

		<span class="text-slate-600">/</span>

		<!-- Project Selector -->
		<div class="relative flex min-w-0 items-center gap-1">
			<span class="hidden text-[11px] font-medium text-[var(--text-chrome-muted)] xl:inline">Project:</span>
			<select
				aria-label="Project"
				title="Project"
				value={workbench.projectId != null ? String(workbench.projectId) : ''}
				onchange={handleProjectChange}
				class="h-7 w-[150px] min-w-[96px] shrink rounded-sm border border-[var(--border-chrome)] bg-[var(--bg-chrome-elevated)] px-2 py-0 text-xs font-medium text-[var(--text-chrome)] focus:border-blue-400 focus:outline-none"
			>
				{#if sortedProjects.length === 0}
					<option value="">No Projects</option>
				{:else}
					<option value="">— Select Project —</option>
				{/if}
				{#each sortedProjects as proj (proj.project_id)}
					<option
						value={String(proj.project_id)}
						selected={String(proj.project_id) === String(workbench.projectId)}
					>
						{proj.name}
					</option>
				{/each}
			</select>
			{#if workbench.projectId && !authState.isDemoMode}
				{#if isActiveProjectLocked}
					<span
						title="This project is frozen (read-only submission lock)"
						class="hidden shrink-0 rounded-xs border border-amber-400/50 bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-bold text-amber-200 uppercase sm:inline"
					>
						Frozen
					</span>
				{:else if activeProjectRole === 'viewer'}
					<span
						title="You have Viewer (read-only) access on this project"
						class="hidden shrink-0 rounded-xs border border-slate-500 bg-slate-700 px-1.5 py-0.5 text-[10px] font-semibold text-slate-200 uppercase sm:inline"
					>
						Read-Only
					</span>
				{/if}
			{/if}
			{#if canOpenProjectMenu}
				<!-- Project actions: one labelled menu instead of unlabelled + / ✎ glyph buttons -->
				<div class="relative">
					<button
						type="button"
						title="Project actions"
						aria-label="Project actions"
						aria-haspopup="menu"
						aria-expanded={showProjectMenu}
						onclick={() => {
							showDataMenu = false;
							showUserMenu = false;
							showProjectMenu = !showProjectMenu;
						}}
						class="flex h-7 w-7 items-center justify-center rounded-sm transition-colors {showProjectMenu ||
						showManageProjectPopover ||
						showNewProjectPopover
							? 'bg-blue-500/25 text-blue-300'
							: 'text-[var(--text-chrome-secondary)] hover:bg-[var(--bg-chrome-hover)] hover:text-white'}"
					>
						<svg viewBox="0 0 16 16" class="h-4 w-4" fill="currentColor" aria-hidden="true">
							<circle cx="3" cy="8" r="1.4" /><circle cx="8" cy="8" r="1.4" /><circle cx="13" cy="8" r="1.4" />
						</svg>
					</button>
					{#if showProjectMenu}
						<button
							type="button"
							aria-label="Close project menu"
							tabindex="-1"
							class="fixed inset-0 z-40 cursor-default"
							onclick={() => (showProjectMenu = false)}
						></button>
						<div
							role="menu"
							class="absolute top-8 left-0 z-50 w-52 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-surface)] py-1 text-[var(--text-primary)] shadow-xl"
						>
							{#if authState.canCreateProject}
								<button
									type="button"
									role="menuitem"
									onclick={() => {
										showProjectMenu = false;
										showManageProjectPopover = false;
										showNewProjectPopover = true;
									}}
									class="block w-full px-3 py-1.5 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
								>
									New project…
								</button>
							{/if}
							{#if workbench.projectId && isActiveProjectAdmin}
								<button
									type="button"
									role="menuitem"
									onclick={() => {
										showProjectMenu = false;
										authState.projectMembersModalProjectId = Number(workbench.projectId);
									}}
									class="block w-full px-3 py-1.5 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
								>
									Manage project members…
								</button>
								<button
									type="button"
									role="menuitem"
									disabled={isActiveProjectLocked && !authState.isAdmin}
									onclick={() => {
										showProjectMenu = false;
										showManageProjectPopover = false;
										openManageProjectPopover();
									}}
									class="block w-full px-3 py-1.5 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-40"
								>
									Rename / delete project…
								</button>
							{/if}
						</div>
					{/if}
				</div>
			{/if}

			{#if showNewProjectPopover}
				<div
					class="absolute top-8 left-0 z-50 w-64 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-surface)] p-2.5 text-[var(--text-primary)] shadow-xl"
				>
					<div class="mb-1.5 text-xs font-semibold text-[var(--text-primary)]">
						Create New Project
					</div>
					<input
						type="text"
						placeholder="Project name (e.g. Volve)"
						bind:value={newProjName}
						class="mb-1.5 h-7 w-full rounded-sm border border-[var(--border-hairline)] px-2 text-xs"
					/>
					<input
						type="text"
						placeholder="Description (optional)"
						bind:value={newProjDesc}
						class="mb-2 h-7 w-full rounded-sm border border-[var(--border-hairline)] px-2 text-xs"
					/>
					<div class="mb-2">
						<span class="mb-0.5 block text-[10px] font-medium text-[var(--text-muted)]">
							Basis Contract (SSOT)
						</span>
						<div class="flex overflow-hidden rounded-xs border border-[var(--border-hairline)]">
							{#each [['total', 'Total · PHIT / SWT'], ['effective', 'Effective · PHIE / SWE']] as [bKey, bLbl]}
								<button
									type="button"
									onclick={() => (newProjBasis = bKey as SatBasis)}
									class="flex-1 px-1.5 py-1 text-[10px] font-semibold transition-colors {newProjBasis ===
									bKey
										? 'bg-[var(--accent-primary)] text-white'
										: 'bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
								>
									{bLbl}
								</button>
							{/each}
						</div>
					</div>
					<div class="flex justify-end gap-1.5">
						<button
							type="button"
							onclick={() => (showNewProjectPopover = false)}
							class="h-6 rounded-sm border border-[var(--border-hairline)] px-2 text-[11px]"
						>
							Cancel
						</button>
						<button
							type="button"
							onclick={createNewProject}
							class="h-6 rounded-sm bg-[var(--accent-primary)] px-2.5 text-[11px] font-medium text-white"
						>
							Create
						</button>
					</div>
				</div>
			{/if}

			{#if showManageProjectPopover && workbench.projectId}
				<div
					class="absolute top-8 left-0 z-50 w-72 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-surface)] p-2.5 text-[var(--text-primary)] shadow-xl"
				>
					<div class="mb-1.5 flex items-center justify-between">
						<span class="text-xs font-semibold text-[var(--text-primary)]">
							Manage Project
						</span>
						<span class="mono-num text-[10px] text-[var(--text-muted)]">
							ID #{workbench.projectId}
						</span>
					</div>

					<label class="mb-1.5 block">
						<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]"
							>Project Name</span
						>
						<input
							type="text"
							bind:value={editProjName}
							onkeydown={(e) => e.key === 'Enter' && handleSaveProjectEdit()}
							class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-medium"
						/>
					</label>

					<label class="mb-2 block">
						<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]"
							>Description</span
						>
						<input
							type="text"
							placeholder="Field / asset description"
							bind:value={editProjDesc}
							onkeydown={(e) => e.key === 'Enter' && handleSaveProjectEdit()}
							class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs"
						/>
					</label>

					<div class="mb-2">
						<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">
							Basis Contract (Project SSOT)
						</span>
						<div class="flex overflow-hidden rounded-xs border border-[var(--border-hairline)]">
							{#each [['total', 'Total · PHIT / SWT'], ['effective', 'Effective · PHIE / SWE']] as [bKey, bLbl]}
								<button
									type="button"
									onclick={() => (editProjBasis = bKey as SatBasis)}
									class="flex-1 px-1.5 py-1 text-[10px] font-semibold transition-colors {editProjBasis ===
									bKey
										? 'bg-[var(--accent-primary)] text-white'
										: 'bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
								>
									{bLbl}
								</button>
							{/each}
						</div>
					</div>

					{#if mgmtError}
						<div
							class="mb-2 rounded-xs border border-red-200 bg-red-50 px-2 py-1 text-[10px] text-red-700"
						>
							{mgmtError}
						</div>
					{/if}

					<div
						class="flex items-center justify-between border-t border-[var(--border-hairline)] pt-2"
					>
						{#if !confirmDeleteProject}
							<button
								type="button"
								onclick={() => (confirmDeleteProject = true)}
								class="h-6 rounded-sm border border-red-200 bg-red-50 px-2 text-[10px] font-semibold text-red-700 hover:bg-red-100"
							>
								Delete Project...
							</button>
						{:else}
							<div class="flex items-center gap-1">
								<button
									type="button"
									onclick={handleDeleteActiveProject}
									class="h-6 rounded-sm bg-red-600 px-2 text-[10px] font-bold text-white hover:bg-red-700"
								>
									Confirm Delete
								</button>
								<button
									type="button"
									onclick={() => (confirmDeleteProject = false)}
									class="h-6 rounded-sm border border-[var(--border-hairline)] px-1.5 text-[10px]"
								>
									×
								</button>
							</div>
						{/if}

						<div class="flex items-center gap-1">
							<button
								type="button"
								onclick={() => (showManageProjectPopover = false)}
								class="h-6 rounded-sm border border-[var(--border-hairline)] px-2 text-[11px]"
							>
								Close
							</button>
							<button
								type="button"
								disabled={!editProjName.trim()}
								onclick={handleSaveProjectEdit}
								class="h-6 rounded-sm bg-[var(--accent-primary)] px-2.5 text-[11px] font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
							>
								Save
							</button>
						</div>
					</div>
				</div>
			{/if}
		</div>

		<span class="text-slate-600">/</span>

		<!-- Scope Segmented Toggle (Blue = Single-Well, Teal = Multi-Well Field) -->
		<div
			role="group"
			aria-label="Workbench scope"
			class="flex h-7 shrink-0 items-center rounded-sm border border-[var(--border-chrome)] bg-[var(--bg-chrome-elevated)] p-0.5"
		>
			<button
				type="button"
				onclick={() => (workbench.scope = 'single-well')}
				class="h-6 rounded-xs px-2 text-[11px] font-medium transition-colors {workbench.scope ===
				'single-well'
					? 'bg-[var(--accent-primary)] font-semibold text-white shadow-2xs'
					: 'text-[var(--text-chrome-secondary)] hover:bg-[var(--bg-chrome-hover)] hover:text-white'}"
			>
				Single<span class="hidden xl:inline"> Well</span>
			</button>
			<button
				type="button"
				onclick={() => {
					workbench.scope = 'multi-well';
					workbench.collapseExpandedSectionWell();
				}}
				class="h-6 rounded-xs px-2 text-[11px] font-medium transition-colors {workbench.scope ===
				'multi-well'
					? 'bg-[var(--accent-multi)] font-semibold text-white shadow-2xs'
					: 'text-[var(--text-chrome-secondary)] hover:bg-[var(--bg-chrome-hover)] hover:text-white'}"
			>
				Multi<span class="hidden xl:inline">-Well Field</span>
			</button>
		</div>

		<!-- Well Switcher (< Well Dropdown >) -->
		{#if sortedWells.length > 0}
			<span class="text-slate-600">/</span>
			<div class="relative flex min-w-0 items-center gap-0.5">
				<button
					type="button"
					title="Previous well"
					aria-label="Previous well"
					onclick={() => projectData.stepWell(-1)}
					class="flex h-7 w-6 shrink-0 items-center justify-center rounded-l-sm border border-[var(--border-chrome)] bg-[var(--bg-chrome-elevated)] text-sm text-[var(--text-chrome-secondary)] hover:bg-[var(--bg-chrome-hover)] hover:text-white"
				>
					‹
				</button>
				<select
					aria-label="Active well"
					title="Active well"
					value={workbench.wellId ?? ''}
					onchange={handleWellChange}
					class="mono-num h-7 w-[130px] min-w-[84px] shrink border-y border-[var(--border-chrome)] bg-[var(--bg-chrome-elevated)] px-2 py-0 text-xs font-semibold text-[var(--text-chrome)] focus:border-blue-400 focus:outline-none"
				>
					{#each sortedWells as w (w.name)}
						<option value={w.name}>{w.name}</option>
					{/each}
				</select>
				<button
					type="button"
					title="Next well"
					aria-label="Next well"
					onclick={() => projectData.stepWell(1)}
					class="flex h-7 w-6 shrink-0 items-center justify-center rounded-r-sm border border-[var(--border-chrome)] bg-[var(--bg-chrome-elevated)] text-sm text-[var(--text-chrome-secondary)] hover:bg-[var(--bg-chrome-hover)] hover:text-white"
				>
					›
				</button>
				{#if workbench.wellId && !authState.isDemoMode}
					<button
						type="button"
						title="Rename / delete well {workbench.wellId}"
						aria-label="Rename or delete active well"
						onclick={openManageWellPopover}
						class="ml-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-sm transition-colors {showManageWellPopover
							? 'bg-blue-500/25 text-blue-300'
							: 'text-[var(--text-chrome-secondary)] hover:bg-[var(--bg-chrome-hover)] hover:text-white'}"
					>
						<svg viewBox="0 0 16 16" class="h-3.5 w-3.5" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round" aria-hidden="true">
							<path d="M10.5 2.5l3 3L6 13H3v-3l7.5-7.5Z" />
						</svg>
					</button>
				{/if}

				{#if showManageWellPopover && workbench.wellId}
					<div
						class="absolute top-8 left-0 z-50 w-68 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-surface)] p-2.5 text-[var(--text-primary)] shadow-xl"
					>
						<div class="mb-1.5 flex items-center justify-between">
							<span class="text-xs font-semibold text-[var(--text-primary)]">
								Manage Well
							</span>
							<span
								class="mono-num text-[10px] font-semibold text-[var(--accent-primary)]"
							>
								{workbench.wellId}
							</span>
						</div>

						<label class="mb-2 block">
							<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]"
								>Well Name / UWI</span
							>
							<input
								type="text"
								bind:value={editWellName}
								onkeydown={(e) => e.key === 'Enter' && handleSaveWellRename()}
								class="mono-num h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-semibold"
							/>
						</label>

						{#if mgmtError}
							<div
								class="mb-2 rounded-xs border border-red-200 bg-red-50 px-2 py-1 text-[10px] text-red-700"
							>
								{mgmtError}
							</div>
						{/if}

						<div
							class="flex items-center justify-between border-t border-[var(--border-hairline)] pt-2"
						>
							{#if !confirmDeleteWell}
								<button
									type="button"
									onclick={() => (confirmDeleteWell = true)}
									class="h-6 rounded-sm border border-red-200 bg-red-50 px-2 text-[10px] font-semibold text-red-700 hover:bg-red-100"
								>
									Delete Well...
								</button>
							{:else}
								<div class="flex items-center gap-1">
									<button
										type="button"
										onclick={handleDeleteActiveWell}
										class="h-6 rounded-sm bg-red-600 px-2 text-[10px] font-bold text-white hover:bg-red-700"
									>
										Confirm Delete
									</button>
									<button
										type="button"
										onclick={() => (confirmDeleteWell = false)}
										class="h-6 rounded-sm border border-[var(--border-hairline)] px-1.5 text-[10px]"
									>
										×
									</button>
								</div>
							{/if}

							<div class="flex items-center gap-1">
								<button
									type="button"
									onclick={() => (showManageWellPopover = false)}
									class="h-6 rounded-sm border border-[var(--border-hairline)] px-2 text-[11px]"
								>
									Close
								</button>
								<button
									type="button"
									disabled={!editWellName.trim() ||
										editWellName.trim() === workbench.wellId}
									onclick={handleSaveWellRename}
									class="h-6 rounded-sm bg-[var(--accent-primary)] px-2.5 text-[11px] font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
								>
									Rename
								</button>
							</div>
						</div>
					</div>
				{/if}
			</div>
		{/if}
	</div>

	<!-- Center Group: Global Depth & Zone Filter Pill -->
	<div class="relative flex min-w-0 items-center gap-1">
		<button
			type="button"
			aria-label="Filter: {filterSummaryText}"
			title={filterSummaryTooltip}
			onclick={() => {
				minDepthInput = workbench.depthFilter
					? formatDepthInput(workbench.depthFilter.min, depthDisplay.unit)
					: '';
				maxDepthInput = workbench.depthFilter
					? formatDepthInput(workbench.depthFilter.max, depthDisplay.unit)
					: '';
				initialMinDepthInput = minDepthInput;
				initialMaxDepthInput = maxDepthInput;
				showFilterPopover = !showFilterPopover;
			}}
			class="flex h-7 min-w-0 items-center gap-1.5 rounded-sm border px-2 text-xs transition-colors {hasActiveFilter
				? 'border-blue-400 bg-blue-500/25 font-medium text-blue-100'
				: 'border-[var(--border-chrome)] bg-[var(--bg-chrome-elevated)] text-[var(--text-chrome-secondary)] hover:bg-[var(--bg-chrome-hover)] hover:text-white'}"
		>
			<svg viewBox="0 0 16 16" class="h-3.5 w-3.5 shrink-0" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round" aria-hidden="true">
				<path d="M2 3h12L9.5 8.5V13l-3-1.5v-3L2 3Z" />
			</svg>
			<span class="hidden text-[10px] text-[var(--text-chrome-muted)] uppercase 2xl:inline">Filter:</span>
			<span class="mono-num hidden min-w-0 max-w-[140px] truncate lg:inline xl:max-w-[200px] 2xl:max-w-[260px]">{filterSummaryText}</span>
		</button>

		{#if hasActiveFilter}
			<button
				type="button"
				title="Clear Well, Zone & Depth Filters"
				aria-label="Clear filters"
				onclick={() => {
					workbench.clearFilters();
					projectData.selectedWellNames = projectData.wells.map((w) => w.name);
					if (workbench.scope === 'single-well') {
						wellData.saveWellFocusDepth(null, null, true);
					}
				}}
				class="flex h-7 w-6 items-center justify-center rounded-sm border border-blue-400/60 bg-blue-500/25 text-xs font-bold text-blue-200 hover:bg-blue-500/40"
			>
				×
			</button>
		{/if}

		<!-- Always-visible Global Project SSOT Basis Contract Toggle (PHIT/SWT | PHIE/SWE) -->
		<div
			role="group"
			aria-label="Global porosity-saturation basis contract"
			title="Project-level SSOT Porosity–Saturation Basis Contract enforced across Core Parity, Permeability, DRT, SHF, Reservoir Summary, Volumetrics, Reports, and Deliverables"
			class="flex h-7 shrink-0 items-center rounded-sm border border-[var(--border-chrome)] bg-[var(--bg-chrome-elevated)] p-0.5 text-[11px]"
		>
			<span class="hidden px-1.5 text-[10px] font-medium text-[var(--text-chrome-muted)] uppercase xl:inline"
				>Basis</span
			>
			<button
				type="button"
				disabled={projectData.isUpdatingBasis}
				aria-pressed={projectData.poroSatBasis === 'total'}
				onclick={() => projectData.setProjectBasis('total')}
				class="mono-num h-5.5 rounded-xs px-1.5 font-semibold transition-colors {projectData.poroSatBasis ===
				'total'
					? 'bg-[var(--scope-accent)] text-white'
					: 'text-[var(--text-chrome-secondary)] hover:bg-[var(--bg-chrome-hover)] hover:text-white'}"
			>
				PHIT/SWT
			</button>
			<button
				type="button"
				disabled={projectData.isUpdatingBasis}
				aria-pressed={projectData.poroSatBasis === 'effective'}
				onclick={() => projectData.setProjectBasis('effective')}
				class="mono-num h-5.5 rounded-xs px-1.5 font-semibold transition-colors {projectData.poroSatBasis ===
				'effective'
					? 'bg-[var(--scope-accent)] text-white'
					: 'text-[var(--text-chrome-secondary)] hover:bg-[var(--bg-chrome-hover)] hover:text-white'}"
			>
				PHIE/SWE
			</button>
		</div>

		<!-- Always-visible Global Depth Display Unit Toggle (m / ft) -->
		<div
			role="group"
			aria-label="Global depth display unit"
			title="Global depth display unit across all logs, headers, tables, and plots"
			class="flex h-7 shrink-0 items-center rounded-sm border border-[var(--border-chrome)] bg-[var(--bg-chrome-elevated)] p-0.5 text-[11px]"
		>
			<span class="hidden px-1.5 text-[10px] font-medium text-[var(--text-chrome-muted)] uppercase xl:inline"
				>Depth</span
			>
			<button
				type="button"
				aria-pressed={depthDisplay.unit === 'm'}
				onclick={() => depthDisplay.setUnit('m')}
				class="mono-num h-5.5 rounded-xs px-1.5 font-semibold transition-colors {depthDisplay.unit ===
				'm'
					? 'bg-[var(--scope-accent)] text-white'
					: 'text-[var(--text-chrome-secondary)] hover:bg-[var(--bg-chrome-hover)] hover:text-white'}"
			>
				m
			</button>
			<button
				type="button"
				aria-pressed={depthDisplay.unit === 'ft'}
				onclick={() => depthDisplay.setUnit('ft')}
				class="mono-num h-5.5 rounded-xs px-1.5 font-semibold transition-colors {depthDisplay.unit ===
				'ft'
					? 'bg-[var(--scope-accent)] text-white'
					: 'text-[var(--text-chrome-secondary)] hover:bg-[var(--bg-chrome-hover)] hover:text-white'}"
			>
				ft
			</button>
		</div>

		{#if showFilterPopover}
			<div
				class="absolute top-8 left-0 z-50 w-80 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-surface)] p-3 text-[var(--text-primary)] shadow-xl"
			>
				<div class="mb-2 flex items-center justify-between">
					<span class="text-xs font-semibold text-[var(--text-primary)]">
						{workbench.scope === 'multi-well'
							? 'Multi-Well, Zone & Depth Filter'
							: 'Well Working Depth & Zone Filter'}
					</span>
					<button
						type="button"
						onclick={() => {
							workbench.clearFilters();
							projectData.selectedWellNames = projectData.wells.map((w) => w.name);
							if (workbench.scope === 'single-well') {
								wellData.saveWellFocusDepth(null, null, true);
							}
							minDepthInput = '';
							maxDepthInput = '';
							initialMinDepthInput = '';
							initialMaxDepthInput = '';
							showFilterPopover = false;
						}}
						class="text-[11px] text-blue-600 hover:underline"
					>
						Reset All
					</button>
				</div>

				{#if (workbench.scope === 'multi-well' || hasWellFilter) && projectData.wells.length > 0}
					<div class="mb-2.5">
						<div class="mb-1 flex items-center justify-between">
							<span
								class="text-[10px] font-semibold text-[var(--text-muted)] uppercase"
							>
								Wells ({projectData.selectedWellNames.length}/{projectData.wells
									.length})
							</span>
							<div class="flex items-center gap-1.5 text-[10px]">
								<button
									type="button"
									onclick={() => {
										projectData.selectedWellNames = projectData.wells.map(
											(w) => w.name
										);
									}}
									class="font-medium text-blue-600 hover:underline"
								>
									All
								</button>
								<span class="text-[var(--text-muted)]">·</span>
								<button
									type="button"
									onclick={() => {
										projectData.selectedWellNames = [];
									}}
									class="font-medium text-slate-600 hover:underline"
								>
									None
								</button>
							</div>
						</div>
						<div
							class="max-h-32 space-y-1 overflow-y-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
						>
							{#each sortedWells as w (w.name)}
								<label
									class="flex cursor-pointer items-center justify-between gap-1.5 rounded-xs px-1 py-0.5 text-xs hover:bg-[var(--bg-subtle)]"
								>
									<span class="flex min-w-0 items-center gap-1.5">
										<input
											type="checkbox"
											checked={projectData.selectedWellNames.includes(w.name)}
											onchange={() => toggleWellFilter(w.name)}
											class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
										/>
										<span
											class="mono-num truncate font-medium text-[var(--text-primary)]"
											>{w.name}</span
										>
									</span>
									<span
										class="mono-num shrink-0 text-[10px] text-[var(--text-muted)]"
									>
										{(
											w.depth_count ?? (w as any).row_count
										)?.toLocaleString() ?? ''}
									</span>
								</label>
							{/each}
						</div>
					</div>
				{/if}

				<div class="mb-2.5 grid grid-cols-2 gap-2">
					<label class="block">
						<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]"
							>Min Depth ({depthDisplay.unit})</span
						>
						<input
							type="number"
							step="any"
							placeholder={formatDepthInput(wellData.depthRange.min, depthDisplay.unit)}
							bind:value={minDepthInput}
							class="mono-num h-7 w-full rounded-sm border border-[var(--border-hairline)] px-2 text-xs"
						/>
					</label>
					<label class="block">
						<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]"
							>Max Depth ({depthDisplay.unit})</span
						>
						<input
							type="number"
							step="any"
							placeholder={formatDepthInput(wellData.depthRange.max, depthDisplay.unit)}
							bind:value={maxDepthInput}
							class="mono-num h-7 w-full rounded-sm border border-[var(--border-hairline)] px-2 text-xs"
						/>
					</label>
				</div>

				{#if blockOptions.length > 0}
					<div class="mb-2.5">
						<div class="mb-1 flex items-center justify-between">
							<span class="text-[10px] font-semibold text-[var(--text-muted)] uppercase">
								Fault Block / Compartment
								{#if workbench.selectedBlocks.length > 0}
									<span class="mono-num text-[var(--accent-primary)]">
										({workbench.selectedBlocks.length}/{blockOptions.length})
									</span>
								{/if}
							</span>
							{#if workbench.selectedBlocks.length > 0}
								<button
									type="button"
									onclick={() => (workbench.selectedBlocks = [])}
									class="text-[10px] font-medium text-slate-600 hover:underline"
								>
									Clear
								</button>
							{/if}
						</div>
						<div class="flex flex-wrap gap-1">
							{#each blockOptions as blk (blk)}
								{@const active = workbench.selectedBlocks.includes(blk)}
								<button
									type="button"
									onclick={() => toggleBlockFilter(blk)}
									class="rounded-xs border px-1.5 py-0.5 text-[10px] font-medium transition-colors {active
										? 'border-indigo-500 bg-indigo-600 text-white'
										: blk === 'Unassigned'
											? 'border-dashed border-[var(--border-hairline)] bg-[var(--bg-app)] text-[var(--text-muted)] hover:bg-[var(--bg-subtle)]'
											: 'border-[var(--border-hairline)] bg-[var(--bg-app)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
								>
									{blk}
								</button>
							{/each}
						</div>
					</div>
				{/if}

				{#if pressureSystemOptions.length > 0}
					<div class="mb-2.5">
						<div class="mb-1 flex items-center justify-between">
							<span class="text-[10px] font-semibold text-[var(--text-muted)] uppercase">
								Pressure System
								{#if workbench.selectedPressureSystems.length > 0}
									<span class="mono-num text-[var(--accent-primary)]">
										({workbench.selectedPressureSystems.length}/{pressureSystemOptions.length})
									</span>
								{/if}
							</span>
							{#if workbench.selectedPressureSystems.length > 0}
								<button
									type="button"
									onclick={() => (workbench.selectedPressureSystems = [])}
									class="text-[10px] font-medium text-slate-600 hover:underline"
								>
									Clear
								</button>
							{/if}
						</div>
						<div class="flex flex-wrap gap-1">
							{#each pressureSystemOptions as sys (sys)}
								{@const active = workbench.selectedPressureSystems.includes(sys)}
								<button
									type="button"
									onclick={() => togglePressureSystemFilter(sys)}
									class="rounded-xs border px-1.5 py-0.5 text-[10px] font-medium transition-colors {active
										? 'border-teal-500 bg-teal-600 text-white'
										: sys === 'Unassigned'
											? 'border-dashed border-[var(--border-hairline)] bg-[var(--bg-app)] text-[var(--text-muted)] hover:bg-[var(--bg-subtle)]'
											: 'border-[var(--border-hairline)] bg-[var(--bg-app)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
								>
									{sys}
								</button>
							{/each}
						</div>
					</div>
				{/if}

				{#if orderedZones.length > 0}
					<ZoneFilterPicker
						zones={orderedZones}
						selected={activeZonePickerSelection}
						onchange={handleZonePickerChange}
						variant="list"
						depthUnit={depthDisplay.unit}
						title="Formation Zones"
					/>
				{/if}

				<div class="flex justify-end gap-1.5">
					<button
						type="button"
						onclick={() => (showFilterPopover = false)}
						class="h-6 rounded-sm border border-[var(--border-hairline)] px-2 text-[11px]"
					>
						Close
					</button>
					<button
						type="button"
						onclick={applyFilterInput}
						class="h-6 rounded-sm bg-[var(--accent-primary)] px-2.5 text-[11px] font-medium text-white"
					>
						Apply
					</button>
				</div>
			</div>
		{/if}
	</div>

	<!-- Right Group: Data menu, Guide & AI icon toggles, Account menu -->
	<div class="flex shrink-0 items-center gap-1">
		{#if authState.isDemoMode}
			<button
				type="button"
				disabled={isResettingDemo}
				onclick={resetDemoSession}
				title="Reset ephemeral session edits back to pre-seeded Volve & Costa state"
				class="h-7 rounded-sm border border-amber-400/50 bg-amber-500/20 px-2 text-[11px] font-semibold text-amber-200 hover:bg-amber-500/30 disabled:opacity-50"
			>
				{isResettingDemo ? 'Resetting…' : 'Reset Demo'}
			</button>
		{/if}
		<!-- Data menu: Import (well data, project package) + Export -->
		<div class="relative">
			<button
				type="button"
				title="Import & export data"
				aria-label="Data: import and export"
				aria-haspopup="menu"
				aria-expanded={showDataMenu}
				onclick={() => {
					const next = !showDataMenu;
					closeAllMenus();
					showDataMenu = next;
				}}
				class="flex h-7 items-center gap-1.5 rounded-sm border px-2 text-xs font-medium transition-colors {showDataMenu
					? 'border-blue-400 bg-blue-500/25 text-blue-100'
					: 'border-[var(--border-chrome)] bg-[var(--bg-chrome-elevated)] text-[var(--text-chrome)] hover:bg-[var(--bg-chrome-hover)]'}"
			>
				<svg viewBox="0 0 16 16" class="h-3.5 w-3.5" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
					<path d="M5 6.5 8 3.5l3 3M8 3.5V10M3 10.5v2h10v-2" />
				</svg>
				<span class="hidden lg:inline">Data</span>
				<span class="text-[10px] text-[var(--text-chrome-muted)]">▾</span>
			</button>
			{#if showDataMenu}
				<button
					type="button"
					aria-label="Close data menu"
					tabindex="-1"
					class="fixed inset-0 z-40 cursor-default"
					onclick={() => (showDataMenu = false)}
				></button>
				<div
					role="menu"
					class="absolute top-8 right-0 z-50 max-h-[calc(100vh-4rem)] w-72 overflow-y-auto rounded-sm border border-[var(--border-strong)] bg-[var(--bg-surface)] py-1 text-[var(--text-primary)] shadow-xl"
				>
					<div
						class="px-3 py-1 text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
					>
						Import
					</div>
					<button
						type="button"
						role="menuitem"
						onclick={() => {
							showDataMenu = false;
							// Keep the last-used well-data tab, but never land on the package tab
							if (workbench.importerTab === 'handover') workbench.openImporter('las');
							else workbench.importerOpen = true;
						}}
						class="block w-full px-3 py-1.5 text-left text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
					>
						Well data…
						<span class="block text-[10px] font-normal text-[var(--text-muted)]">Logs, tops, cores, surveys and ancillary files</span>
					</button>
					{#if !authState.isDemoMode}
						<button
							type="button"
							role="menuitem"
							onclick={() => {
								showDataMenu = false;
								workbench.openImporter('handover');
							}}
							class="block w-full px-3 py-1.5 text-left text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
						>
							Project package (.zip)…
							<span class="block text-[10px] font-normal text-[var(--text-muted)]">Petrophysical handover package or project archive</span>
						</button>
					{/if}
					<div class="my-1 border-t border-[var(--border-hairline)]"></div>
					<div
						class="px-3 py-1 text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
					>
						Export · Reports
					</div>
					<button
						type="button"
						disabled={!workbench.projectId}
						onclick={() => {
							showDataMenu = false;
							if (workbench.scope === 'multi-well') {
								workbench.multiWellStep = 'report';
							} else {
								workbench.singleWellStep = 'report';
							}
						}}
						class="block w-full px-3 py-1.5 text-left text-xs font-semibold text-indigo-700 hover:bg-indigo-50/70 disabled:opacity-40"
					>
						📄 {workbench.scope === 'multi-well'
							? 'Generate FDP Field Report (MD / PDF)'
							: 'Generate Well CPI Dossier (MD / PDF)'}
					</button>
					<div class="my-1 border-t border-[var(--border-hairline)]"></div>
					<div
						class="px-3 py-1 text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
					>
						Data Packages (re-importable)
					</div>
					<button
						type="button"
						disabled={!workbench.projectId || projectData.wells.length === 0}
						onclick={() => {
							showDataMenu = false;
							workbench.openDeliverablesExport('project_archive');
						}}
						title="Raw + interpreted logs, all ancillary data and parameters. No deliverables."
						class="block w-full px-3 py-1.5 text-left text-xs font-semibold text-blue-700 hover:bg-blue-50/80 disabled:opacity-40"
					>
						🗄 Project Archive...
					</button>
					<button
						type="button"
						disabled={!workbench.projectId || projectData.wells.length === 0}
						onclick={() => {
							showDataMenu = false;
							workbench.openDeliverablesExport('interpretation');
						}}
						title="Interpreted curves, parameters, tops & contacts. Re-imports on top of an existing project."
						class="block w-full px-3 py-1.5 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-40"
					>
						Interpretation Package...
					</button>
					<button
						type="button"
						disabled={!workbench.projectId || !workbench.wellId}
						onclick={exportActiveWellArchiveZip}
						title="One-click Project Archive of the active well only"
						class="block w-full px-3 py-1.5 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-40"
					>
						Active Well Archive ({workbench.wellId || 'Well'} .zip)
					</button>
					<div class="my-1 border-t border-[var(--border-hairline)]"></div>
					<div
						class="px-3 py-1 text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
					>
						Deliverables
					</div>
					<div class="grid grid-cols-2 gap-1 px-2.5 pb-1">
						{#each [{ id: 'static_model', label: 'Static Model...' }, { id: 'dynamic_model', label: 'Dynamic Model...' }, { id: 'resource_assessment', label: 'PRMS Resources...' }, { id: 'full_handover', label: 'Complete...' }] as d}
							<button
								type="button"
								disabled={!workbench.projectId || projectData.wells.length === 0}
								onclick={() => {
									showDataMenu = false;
									workbench.openDeliverablesExport(d.id as ExportProfileId);
								}}
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-left text-[10.5px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-40"
							>
								{d.label}
							</button>
						{/each}
					</div>
					<div class="my-1 border-t border-[var(--border-hairline)]"></div>
					<button
						type="button"
						disabled={!workbench.projectId || !workbench.wellId}
						onclick={exportActiveWellLasFile}
						class="block w-full px-3 py-1.5 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-40"
					>
						Active Well Logs + Params (.las)
					</button>
					<div class="my-1 border-t border-[var(--border-hairline)]"></div>
					<div
						class="px-3 py-1 text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
					>
						Quick Flat Tables
					</div>
					<button
						type="button"
						onclick={exportWellCurvesCsv}
						class="block w-full px-3 py-1.5 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
					>
						Evaluated Logs (.csv)
					</button>
					<button
						type="button"
						onclick={exportZonalSummaryCsv}
						disabled={wellData.zonalSummary.length === 0}
						class="block w-full px-3 py-1.5 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-40"
					>
						Zonal Summary (.csv)
					</button>
				</div>
			{/if}
		</div>

		<div class="mx-0.5 h-4 w-[1px] shrink-0 bg-[var(--border-chrome)]"></div>

		<!-- Icon toggles: borderless when off, tinted when on -->
		<button
			type="button"
			title={workbench.workflowGuideOpen ? 'Close workflow guide' : 'Open workflow guide & technical reference'}
			aria-label="Workflow guide"
			aria-pressed={workbench.workflowGuideOpen}
			onclick={() =>
				workbench.workflowGuideOpen
					? workbench.closeWorkflowGuide()
					: workbench.openWorkflowGuide()}
			class="flex h-7 w-7 shrink-0 items-center justify-center rounded-sm transition-colors {workbench.workflowGuideOpen
				? 'bg-blue-500/25 text-blue-200 ring-1 ring-blue-400/50'
				: 'text-[var(--text-chrome-secondary)] hover:bg-[var(--bg-chrome-hover)] hover:text-white'}"
		>
			<svg viewBox="0 0 16 16" class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round" aria-hidden="true">
				<path d="M8 4.2C6.6 3.2 4.6 3 2.5 3.3v9c2.1-.3 4.1-.1 5.5.9 1.4-1 3.4-1.2 5.5-.9v-9C11.4 3 9.4 3.2 8 4.2Zm0 0v9" />
			</svg>
		</button>

		<button
			type="button"
			title={workbench.aiDrawerOpen ? 'Close AI assistant' : 'Open AI assistant'}
			aria-label="AI assistant"
			aria-pressed={workbench.aiDrawerOpen}
			onclick={() => (workbench.aiDrawerOpen = !workbench.aiDrawerOpen)}
			class="flex h-7 w-7 shrink-0 items-center justify-center rounded-sm transition-colors {workbench.aiDrawerOpen
				? 'bg-blue-500/25 text-blue-200 ring-1 ring-blue-400/50'
				: 'text-[var(--text-chrome-secondary)] hover:bg-[var(--bg-chrome-hover)] hover:text-white'}"
		>
			<svg viewBox="0 0 16 16" class="h-4 w-4" fill="currentColor" aria-hidden="true">
				<path d="M6.5 1.5 7.6 5a2 2 0 0 0 1.3 1.3l3.6 1.2-3.6 1.1A2 2 0 0 0 7.6 10l-1.1 3.5L5.4 10a2 2 0 0 0-1.3-1.3L.5 7.5l3.6-1.2A2 2 0 0 0 5.4 5l1.1-3.5ZM12.5 9.5l.5 1.5 1.5.5-1.5.5-.5 1.5-.5-1.5-1.5-.5 1.5-.5.5-1.5Z" />
			</svg>
		</button>

		{#if authState.user && !authState.isDemoMode}
			<div class="relative">
				<button
					type="button"
					title="Account{authState.isAdmin ? ' & user access management' : ''}"
					aria-haspopup="menu"
					aria-expanded={showUserMenu}
					onclick={() => {
						const next = !showUserMenu;
						closeAllMenus();
						showUserMenu = next;
					}}
					class="flex h-7 items-center gap-1.5 rounded-sm px-1.5 text-xs font-medium transition-colors {showUserMenu
						? 'bg-blue-500/25 text-blue-100'
						: 'text-[var(--text-chrome)] hover:bg-[var(--bg-chrome-hover)]'}"
				>
					<span
						class="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-[var(--scope-accent)] text-[9px] font-bold text-white"
					>
						{authState.userInitials}
					</span>
					<span class="hidden max-w-[96px] truncate font-semibold lg:inline"
						>{authState.user.username}</span
					>
					<span class="text-[10px] text-[var(--text-chrome-muted)]">▾</span>
				</button>

				{#if showUserMenu}
					<button
						type="button"
						aria-label="Close account menu"
						tabindex="-1"
						class="fixed inset-0 z-40 cursor-default"
						onclick={() => (showUserMenu = false)}
					></button>
					<div
						class="absolute top-8 right-0 z-50 w-56 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-surface)] py-1 text-[var(--text-primary)] shadow-xl"
					>
						<div class="border-b border-[var(--border-hairline)] px-3 py-2">
							<div class="flex items-center justify-between">
								<span class="text-xs font-bold text-[var(--text-primary)]">
									{authState.user.full_name || authState.user.username}
								</span>
								<span
									class="rounded-xs bg-blue-100 px-1.5 py-0.5 text-[9px] font-bold text-blue-800 uppercase"
								>
									{authState.user.role}
								</span>
							</div>
							<div class="truncate text-[11px] text-[var(--text-muted)]">
								{authState.user.email}
							</div>
						</div>

						{#if authState.canManageAdminConsole}
							<button
								type="button"
								onclick={() => {
									showUserMenu = false;
									authState.uamModalOpen = true;
								}}
								class="block w-full px-3 py-1.5 text-left text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
							>
								{authState.isAdmin ? 'Admin & Lab Console' : 'Lab Cohort Console'}
								<span class="block text-[10px] font-normal text-[var(--text-muted)]">
									{authState.isAdmin
										? 'Users, projects, cohorts & policies'
										: 'Manage cohort students & workspaces'}
								</span>
							</button>
						{/if}

						<button
							type="button"
							onclick={() => {
								showUserMenu = false;
								authState.accountModalOpen = true;
							}}
							class="block w-full px-3 py-1.5 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
						>
							Account Profile & Security
						</button>

						<div class="my-1 border-t border-[var(--border-hairline)]"></div>

						<button
							type="button"
							onclick={() => {
								showUserMenu = false;
								authState.logout();
							}}
							class="block w-full px-3 py-1.5 text-left text-xs font-semibold text-red-600 hover:bg-red-50"
						>
							Sign Out
						</button>
					</div>
				{/if}
			</div>
		{/if}
	</div>
</header>
