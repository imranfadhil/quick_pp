<script lang="ts">
	import { untrack } from 'svelte';
	import {
		calculateSurveyTvd,
		convertWaterChemistry,
		getCoreElectricalSummary,
		getElectricalZones,
		getFluidSystems,
		postJson,
		saveAncillaryItems,
		saveElectricalZones,
		saveFluidSystems,
		type CoreElectricalZoneSummary,
		type ElectricalZone,
		type FluidSystem,
		type WaterChemistryResponse
	} from '$lib/api/client';
	import { arpsShiftRw, rwFromSalinityGen9 } from '$lib/utils/saturation';
	import CompactDataGrid, {
		type GridCellMeta,
		type GridColumn
	} from '$lib/components/workbench/CompactDataGrid.svelte';
	import type { GridCellChange } from '$lib/utils/dataGrid';
	import type { RowDepthTarget } from '$lib/utils/depthNavigation';
	import {
		analyzePerfGroups,
		deletePerfRowsPreservingGroupDst,
		isPerfDstField,
		normalizePerfGroupDstFields,
		syncPerfGroupCellEdit
	} from '$lib/utils/dstGroups';
	import { projectData } from '$lib/state/projectData.svelte';
	import {
		krTestKey,
		normalizePerfTestFields,
		PERF_TEST_NUM_KEYS,
		PERF_TEST_TEXT_KEYS,
		pressureQcNote,
		wellData
	} from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import {
		convertDepthOrNull,
		depthFromMeters,
		depthToMeters,
		isDepthScaledUnit,
		khUnitLabel,
		normalizeDepthUnit
	} from '$lib/utils/depthUnits';
	import { salinityFromRmf } from '$lib/utils/fluidUnits';
	import { fmtNum } from '$lib/utils/formatters';
	import {
		resolveHeaderRigDatum,
		resolveHeaderSurfaceAndWaterDepth
	} from '$lib/utils/envCorrQc';
	import { computeMinimumCurvature, interpolateTrajectoryOnGrid } from '$lib/utils/trajectory';
	import { evaluateMudGasPeaks, resolveMudGasCurves } from '$lib/utils/mudGas';
	import {
		extractDiscreteRcaFromCurves,
		mergeExtractedLasRcaSamples
	} from '$lib/utils/corePlugMerge';
	import {
		applyBulkTopAssignment,
		collectExistingBlockSystemPairs,
		type BlockSystemPairPreset
	} from '$lib/utils/zoneFilter';

	type AncillaryTab =
		| 'hole_sections'
		| 'tops'
		| 'fluids'
		| 'contacts'
		| 'perfs'
		| 'mud_gas'
		| 'core'
		| 'scal'
		| 'scal_kr'
		| 'pressure'
		| 'survey';
	let { initialTab }: { initialTab?: AncillaryTab } = $props();
	// svelte-ignore state_referenced_locally
	if (initialTab) workbench.ancillarySubTab = initialTab;
	let activeTab = $derived(workbench.ancillarySubTab);
	function setActiveTab(tab: AncillaryTab) {
		workbench.ancillarySubTab = tab;
	}
	let isSaving = $state(false);
	let statusMsg = $state<string | null>(null);

	// Well Header & Metadata Editor state
	let showWellHeader = $state(true);
	let editingWellHeader = $state(false);
	let savingWellHeader = $state(false);
	let headerDraft = $state<Record<string, any>>({});
	let showExtendedHoleCols = $state(false);
	let showExtendedPerfCols = $state(false);

	function optBool(val: any): boolean | null {
		if (val === null || val === undefined || val === '') return null;
		if (typeof val === 'boolean') return val;
		const s = String(val).trim().toLowerCase();
		if (['1', 'true', 'yes', 'y', 't', 'barite'].includes(s)) return true;
		if (['0', 'false', 'no', 'n', 'f'].includes(s)) return false;
		return null;
	}

	const holeSectionQcIssue = $derived.by(() => {
		for (let idx = 0; idx < wellData.holeSections.length; idx++) {
			const sec = wellData.holeSections[idx];
			const mt = String(sec.mud_type || 'WBM').toUpperCase();
			if (mt !== 'WBM') continue;
			const r = sec.rmf != null ? Number(sec.rmf) : NaN;
			const t = sec.rmf_temp != null ? Number(sec.rmf_temp) : NaN;
			const s = sec.mud_salinity != null ? Number(sec.mud_salinity) : NaN;
			const derived =
				Number.isFinite(r) && r > 0 ? salinityFromRmf(r, Number.isFinite(t) ? t : 25) : null;

			if (Number.isFinite(r) && r <= 0) {
				return { idx, name: sec.name, message: `${sec.name}: Rmf must be greater than 0.`, derived: null };
			}
			if (Number.isFinite(r) && r > 15) {
				return {
					idx,
					name: sec.name,
					message: `${sec.name}: Rmf (${r} Ωm) is unusually high for mud filtrate (typically 0.02 – 5 Ωm).`,
					derived
				};
			}
			if (Number.isFinite(t) && (t < 0 || t > 70)) {
				return {
					idx,
					name: sec.name,
					message: `${sec.name}: Rmf meas temp (${t}°C) is outside typical surface range (10 – 40°C).`,
					derived
				};
			}
			if (Number.isFinite(s) && s > 350000) {
				return {
					idx,
					name: sec.name,
					message: `${sec.name}: Salinity (${s.toLocaleString()} ppm) exceeds NaCl saturation (~350,000 ppm).`,
					derived
				};
			}
			if (
				Number.isFinite(r) &&
				r > 0 &&
				Number.isFinite(s) &&
				s > 0 &&
				derived != null
			) {
				const ratio = s / derived;
				if (ratio > 1.4 || ratio < 0.6) {
					const tempStr = Number.isFinite(t) ? `${t}°C` : '25°C';
					return {
						idx,
						name: sec.name,
						message: `${sec.name}: Salinity (${s.toLocaleString()} ppm) differs from Rmf-derived NaCl equiv (~${derived.toLocaleString()} ppm @ ${tempStr}).`,
						derived
					};
				}
			}
		}
		return null;
	});

	async function applyDerivedSalinityToSection(idx: number, derivedSalinity: number) {
		if (idx < 0 || idx >= wellData.holeSections.length) return;
		wellData.holeSections = wellData.holeSections.map((sec, i) =>
			i === idx ? { ...sec, mud_salinity: derivedSalinity } : sec
		);
		await saveCurrentTab();
	}

	function handleNewHoleRmfInput() {
		const r = Number(newHoleRmf);
		if (!Number.isFinite(r) || r <= 0) return;
		const t = Number(newHoleRmfTemp);
		const derived = salinityFromRmf(r, Number.isFinite(t) ? t : 25);
		if (derived != null && (newHoleSalinity == null || newHoleSalinity === 0)) {
			newHoleSalinity = derived;
		}
	}

	async function seedHoleSectionFromHeader() {
		const h = wellData.header || {};
		const depths = (wellData.curves['DEPTH'] ?? wellData.curves['DEPT'] ?? []).filter(
			(v): v is number => typeof v === 'number' && Number.isFinite(v)
		);
		let topM = depths.length > 0 ? Math.min(...depths) : Number(h.start_depth);
		let botM = depths.length > 0 ? Math.max(...depths) : Number(h.stop_depth);
		if (!Number.isFinite(topM) || !Number.isFinite(botM) || botM <= topM) {
			statusMsg = 'Cannot seed hole section: no valid log depth range found.';
			return;
		}
		topM = Number(topM.toFixed(2));
		botM = Number(botM.toFixed(2));

		let bsVal = optNum(h.bit_size ?? h.bs);
		if (bsVal == null && Array.isArray(wellData.curves['BS'])) {
			const bsVals = (wellData.curves['BS'] as Array<number | null>)
				.filter((v): v is number => typeof v === 'number' && Number.isFinite(v) && v > 1 && v < 40)
				.sort((a, b) => a - b);
			if (bsVals.length > 0) bsVal = Number(bsVals[Math.floor(bsVals.length / 2)].toFixed(3));
		}
		let mwVal = optNum(h.mud_weight ?? h.mud_density);
		if (mwVal != null && mwVal > 0 && mwVal <= 3.0) {
			mwVal = Number((mwVal * 8.3454).toFixed(2));
		}
		let bhtVal = optNum(h.bht);
		if (bhtVal != null) {
			const bu = String(h.bht_unit || 'degC').toLowerCase();
			if (bu === 'degf' || bu === 'f' || bu === '°f') {
				bhtVal = Number((((bhtVal - 32) * 5) / 9).toFixed(2));
			}
		}
		const rmfVal = optNum(h.rmf);
		const rmfTempVal = optNum(h.rmf_temp);
		let salVal = optNum(h.mud_filtrate_salinity);
		const mtRaw = String(h.mud_type || 'WBM').trim().toUpperCase();
		const mt = mtRaw === 'OBM' || mtRaw === 'SBM' ? mtRaw : 'WBM';
		if (salVal == null && rmfVal != null && rmfVal > 0 && mt === 'WBM') {
			salVal = salinityFromRmf(rmfVal, rmfTempVal ?? 25);
		}
		const filtDenVal = optNum(h.obm_base_density ?? h.mud_filtrate_density);

		wellData.holeSections = [
			...wellData.holeSections,
			{
				id: `hs-${Date.now()}`,
				name: bsVal != null ? `${bsVal}" Section` : 'Default Section',
				top: topM,
				bottom: botM,
				bit_size: bsVal,
				mud_type: mt,
				mud_weight: mwVal,
				mud_salinity: salVal,
				rmf: rmfVal,
				rmf_temp: rmfTempVal,
				bht: bhtVal,
				bht_depth: optNum(h.bht_depth) ?? (bhtVal != null ? botM : null),
				rm: optNum(h.rm),
				rm_temp: optNum(h.rm_temp),
				rmc: optNum(h.rmc),
				rmc_temp: optNum(h.rmc_temp),
				filtrate_density: filtDenVal,
				kcl_pct: optNum(h.kcl_pct),
				barite: optBool(h.barite)
			}
		].sort((a, b) => a.top - b.top);
		await saveCurrentTab();
		statusMsg = 'Seeded default hole section from LAS header ✓';
	}

	let lastSyncedWellGen = -1;
	$effect(() => {
		const gen = wellData.wellLoadGeneration;
		const hdr = wellData.header || {};
		if (gen !== lastSyncedWellGen && Object.keys(hdr).length > 0) {
			lastSyncedWellGen = gen;
			editingWellHeader = false;
		}
	});

	let headerOffshoreMode = $state(false);
	let headerRigDatumVal = $state<number | null>(null);

	function openHeaderEditor() {
		const h = wellData.header || {};
		const rig = resolveHeaderRigDatum(h);
		const surf = resolveHeaderSurfaceAndWaterDepth(h);
		const storedDatumUnit = normalizeDepthUnit(h.datum_unit);
		const storedWdUnit = normalizeDepthUnit(h.water_depth_unit ?? h.datum_unit);
		const targetUnit = depthDisplay.unit;
		const toEditUnit = (val: number | null, srcUnit: 'm' | 'ft') => {
			const conv = convertDepthOrNull(val, srcUnit, targetUnit);
			return conv !== null ? Number(conv.toFixed(2)) : null;
		};
		headerOffshoreMode = surf.offshore;
		headerRigDatumVal = toEditUnit(rig.value, storedDatumUnit);
		headerDraft = {
			uwi: h.uwi ?? workbench.wellId ?? '',
			company: h.company ?? '',
			field: h.field ?? '',
			country: h.country ?? '',
			location: h.location ?? '',
			province: h.province ?? '',
			service_company: h.service_company ?? '',
			log_date: h.log_date ?? '',
			spud_date: h.spud_date ?? '',
			latitude: h.latitude ?? null,
			longitude: h.longitude ?? null,
			x_coord: h.x_coord ?? null,
			y_coord: h.y_coord ?? null,
			crs: h.crs ?? '',
			datum_unit: 'm',
			water_depth_unit: 'm',
			kb_elev: headerRigDatumVal,
			df_elev: headerRigDatumVal,
			gl_elev: surf.offshore ? null : toEditUnit(surf.glElev, storedDatumUnit),
			water_depth: surf.offshore ? toEditUnit(surf.waterDepth, storedWdUnit) : null,
			surface_temp: h.surface_temp ?? null,
			seabed_temp_c: h.seabed_temp_c ?? null
		};
		showWellHeader = true;
		editingWellHeader = true;
	}

	async function saveHeaderDraft() {
		savingWellHeader = true;
		try {
			const unit = depthDisplay.unit;
			const toStoredMeters = (val: unknown): number | null => {
				if (val === null || val === undefined || val === '') return null;
				const n = Number(val);
				if (!Number.isFinite(n)) return null;
				return Number(depthToMeters(n, unit).toFixed(3));
			};
			const rigM = toStoredMeters(headerRigDatumVal);
			const wdM = headerOffshoreMode ? toStoredMeters(headerDraft.water_depth) : null;
			const glM = headerOffshoreMode ? null : toStoredMeters(headerDraft.gl_elev);
			const payload = {
				...headerDraft,
				datum_unit: 'm',
				water_depth_unit: 'm',
				kb_elev: rigM,
				df_elev: rigM,
				water_depth: wdM,
				gl_elev: glM,
				seabed_temp_c: headerOffshoreMode ? headerDraft.seabed_temp_c : null,
				surface_temp: headerOffshoreMode ? null : headerDraft.surface_temp
			};
			await wellData.saveWellHeader(payload, true);
			editingWellHeader = false;
		} catch (e: any) {
			wellData.lastError = e?.message || 'Failed to save well header';
		} finally {
			savingWellHeader = false;
		}
	}

	// New item quick-entry drafts (expressed directly in depthDisplay.unit)
	let newName = $state('');
	let newDepth = $state<number | null>(null);
	let newTopBlock = $state('');
	let newTopSystem = $state('');

	// Project-level Fluids (one row per pressure system; joined to tops by name)
	type FluidRow = FluidSystem & { id: string; rw_25c?: number | null; oil_sg?: number | null };
	const FLUID_REF_TEMP_C = 25;
	let fluidSystems = $state<FluidRow[]>([]);
	let fluidsLoadedFor = $state<string | number | null>(null);
	let newFluidName = $state('');
	let newFluidSalinity = $state<number | null>(null);
	let newFluidApi = $state<number | null>(null);
	let newFluidGor = $state<number | null>(null);
	let newFluidGasSg = $state<number | null>(null);

	// Water Chemistry -> NaCl-eq (Schlumberger Gen-6 / Dunlap) calculator state
	let waterChemOpen = $state(false);
	let waterChemUnit = $state<'mg_l' | 'ppm_wt'>('mg_l');
	let waterChemTarget = $state('');
	let waterChemIons = $state<Record<string, number | null>>({
		Na: null,
		K: null,
		Ca: null,
		Mg: null,
		Cl: null,
		SO4: null,
		HCO3: null,
		CO3: null
	});
	let waterChemBusy = $state(false);
	let waterChemError = $state<string | null>(null);
	let waterChemResult = $state<WaterChemistryResponse | null>(null);

	async function runWaterChemCalc() {
		waterChemBusy = true;
		waterChemError = null;
		try {
			const ions: Record<string, number> = {};
			for (const [k, v] of Object.entries(waterChemIons)) {
				if (v != null && Number.isFinite(Number(v)) && Number(v) > 0) {
					ions[k] = Number(v);
				}
			}
			waterChemResult = await convertWaterChemistry(ions, waterChemUnit, FLUID_REF_TEMP_C);
		} catch (e: any) {
			waterChemResult = null;
			waterChemError = e?.message || 'Water chemistry conversion failed';
		} finally {
			waterChemBusy = false;
		}
	}

	async function applyWaterChemToSystem() {
		if (!waterChemResult || !workbench.projectId) return;
		const target = (waterChemTarget || fluidSystems[0]?.name || '').trim();
		if (!target) {
			waterChemError = 'Select or enter a pressure system name first.';
			return;
		}
		const idx = fluidSystems.findIndex((f) => f.name.toLowerCase() === target.toLowerCase());
		if (idx >= 0) {
			const cur = fluidSystems[idx];
			fluidSystems[idx] = withFluidDerived(
				{
					...cur,
					formation_water_salinity_ppm: Math.round(waterChemResult.nacl_eq_ppm_wt),
					rw_ref: waterChemResult.rw_25c,
					rw_ref_temp_c: FLUID_REF_TEMP_C,
					salinity_source: 'water_chemistry'
				},
				cur.id
			);
		} else {
			fluidSystems = [
				...fluidSystems,
				withFluidDerived(
					{
						name: target,
						formation_water_salinity_ppm: Math.round(waterChemResult.nacl_eq_ppm_wt),
						rw_ref: waterChemResult.rw_25c,
						rw_ref_temp_c: FLUID_REF_TEMP_C,
						salinity_source: 'water_chemistry',
						oil_api: null,
						gor_scf_stb: null,
						gas_sg: null
					},
					`fs-${Date.now()}`
				)
			];
		}
		await saveFluidSystemsTab();
		statusMsg = `Applied ${Math.round(waterChemResult.nacl_eq_ppm_wt).toLocaleString()} ppm NaCl-eq to "${target}".`;
	}

	function withFluidDerived(r: FluidSystem, id?: string): FluidRow {
		const sal = optNum(r.formation_water_salinity_ppm);
		const rwRef = optNum(r.rw_ref);
		const rwRefT = optNum(r.rw_ref_temp_c);
		const srcRaw = String(r.salinity_source ?? '').trim();
		const api = optNum(r.oil_api);
		let rw25: number | null = null;
		if (rwRef != null && rwRef > 0) {
			rw25 = Number(arpsShiftRw(rwRef, rwRefT ?? FLUID_REF_TEMP_C, FLUID_REF_TEMP_C).toFixed(4));
		} else if (sal != null && sal > 0) {
			rw25 = Number(rwFromSalinityGen9(FLUID_REF_TEMP_C, sal).toFixed(4));
		}
		return {
			id: id ?? `fs-${r.name}`,
			name: String(r.name ?? '').trim(),
			formation_water_salinity_ppm: sal,
			rw_ref: rwRef,
			rw_ref_temp_c: rwRef != null ? (rwRefT ?? FLUID_REF_TEMP_C) : rwRefT,
			salinity_source: srcRaw || null,
			oil_api: api,
			gor_scf_stb: optNum(r.gor_scf_stb),
			gas_sg: optNum(r.gas_sg),
			// Derived (read-only). Uses direct Rw_ref (Arps-shifted) or Bateman-Konen Gen-9 + Arps
			// at 25 degC; reservoir-temperature Rw is resolved per depth by the calculations.
			rw_25c: rw25,
			oil_sg: api != null && api > -131 ? Number((141.5 / (131.5 + api)).toFixed(4)) : null
		};
	}

	async function loadFluidSystems(force = false) {
		const pid = workbench.projectId;
		if (!pid || (!force && fluidsLoadedFor === pid)) return;
		try {
			const rows = await getFluidSystems(pid);
			fluidSystems = rows.map((r) => withFluidDerived(r));
			projectData.setFluidSystems(rows, pid);
			fluidsLoadedFor = pid;
		} catch (e: any) {
			statusMsg = e?.message || 'Failed to load fluid systems';
		}
	}

	// Load once per project; refresh when the Fluids tab is opened (tops may have added systems)
	$effect(() => {
		const pid = workbench.projectId;
		const tab = activeTab;
		untrack(() => {
			if (!pid) {
				fluidSystems = [];
				fluidsLoadedFor = null;
				electricalZones = [];
				electricalLoadedFor = null;
				return;
			}
			void loadFluidSystems(tab === 'fluids');
			void loadElectricalZones(tab === 'electrical');
		});
	});

	type ElectricalRow = ElectricalZone & { id: string };
	let electricalZones = $state<ElectricalRow[]>([]);
	let electricalLoadedFor = $state<string | null>(null);
	let newElecZone = $state('');
	let newElecA = $state<number | null>(null);
	let newElecMMode = $state('');
	let newElecM = $state<number | null>(null);
	let newElecN = $state<number | null>(null);
	let coreElecSummary = $state<CoreElectricalZoneSummary[]>([]);
	let coreElecBusy = $state(false);
	let coreElecOpen = $state(false);

	function normalizeElecRow(r: Partial<ElectricalZone>, id?: string): ElectricalRow {
		const optS = (v: unknown) => {
			const s = String(v ?? '').trim();
			return s && !['nan', 'none', 'null'].includes(s.toLowerCase()) ? s : null;
		};
		const zname = String(r.zone_name ?? '').trim();
		return {
			id: id ?? `ez-${zname.toLowerCase()}`,
			zone_name: zname,
			a: optNum(r.a),
			m_mode: optS(r.m_mode),
			m: optNum(r.m),
			m_slope: optNum(r.m_slope),
			m_intercept: optNum(r.m_intercept),
			n: optNum(r.n),
			m_source: optS(r.m_source),
			n_source: optS(r.n_source),
			exponent_basis: optS(r.exponent_basis),
			wettability: optS(r.wettability),
			net_stress_psi: optNum(r.net_stress_psi),
			remarks: optS(r.remarks)
		};
	}

	async function loadElectricalZones(force = false) {
		const pid = workbench.projectId;
		if (!pid || (!force && electricalLoadedFor === pid)) return;
		try {
			const rows = await getElectricalZones(pid);
			electricalZones = rows.map((r) => normalizeElecRow(r));
			projectData.setElectricalZones(rows, pid);
			electricalLoadedFor = pid;
		} catch (e: any) {
			statusMsg = e?.message || 'Failed to load electrical zones';
		}
	}

	async function saveElectricalZonesTab() {
		if (!workbench.projectId) return;
		const dedup = new Map<string, ElectricalRow>();
		for (const r of electricalZones) {
			const row = normalizeElecRow(r, r.id);
			if (row.zone_name) dedup.set(row.zone_name.toLowerCase(), row);
		}
		electricalZones = [...dedup.values()].sort((a, b) => a.zone_name.localeCompare(b.zone_name));
		const payload: ElectricalZone[] = electricalZones.map(({ id: _id, ...rest }) => rest);
		await saveElectricalZones(workbench.projectId, payload);
		projectData.setElectricalZones(payload, workbench.projectId);
	}

	async function loadCoreElectricalSummary() {
		if (!workbench.projectId) return;
		coreElecBusy = true;
		try {
			coreElecSummary = await getCoreElectricalSummary(workbench.projectId);
			coreElecOpen = true;
			if (coreElecSummary.length === 0) {
				statusMsg = 'No core M_CORE / N_CORE measurements matched to formation zones.';
			}
		} catch (e: any) {
			statusMsg = e?.message || 'Failed to summarize core M/N';
		} finally {
			coreElecBusy = false;
		}
	}

	async function applyCoreSummaryToElectrical(targetZone?: string) {
		const items = targetZone
			? coreElecSummary.filter((s) => s.zone_name.toLowerCase() === targetZone.toLowerCase())
			: coreElecSummary;
		if (!items.length) return;
		const byName = new Map(electricalZones.map((e) => [e.zone_name.toLowerCase(), e] as const));
		for (const item of items) {
			const key = item.zone_name.toLowerCase();
			const cur = byName.get(key);
			byName.set(
				key,
				normalizeElecRow(
					{
						...(cur ?? { zone_name: item.zone_name }),
						zone_name: cur?.zone_name ?? item.zone_name,
						a: cur?.a ?? 1.0,
						m_mode: item.m_median != null ? cur?.m_mode || 'constant' : cur?.m_mode ?? null,
						m: item.m_median ?? cur?.m ?? null,
						n: item.n_median ?? cur?.n ?? null,
						m_source: item.m_median != null ? cur?.m_source || 'scal_nobp' : cur?.m_source ?? null,
						n_source:
							item.n_median != null ? cur?.n_source || 'scal_restored' : cur?.n_source ?? null
					},
					cur?.id
				)
			);
		}
		electricalZones = [...byName.values()].sort((a, b) => a.zone_name.localeCompare(b.zone_name));
		await saveCurrentTab();
		statusMsg = `Populated ${items.length} zone(s) from SCAL core M/N ✓`;
	}

	const electricalZoneOptions = $derived.by(() => {
		const seen = new Map<string, string>();
		for (const z of [
			...wellData.tops.map((t) => t.name),
			...electricalZones.map((e) => e.zone_name)
		]) {
			const t = String(z ?? '').trim();
			if (t && !seen.has(t.toLowerCase())) seen.set(t.toLowerCase(), t);
		}
		return [...seen.values()].sort((a, b) => a.localeCompare(b));
	});

	/** Pressure-system name suggestions: names used on tops plus names defined in Fluids. */
	const pressureSystemOptions = $derived.by(() => {
		const seen = new Map<string, string>();
		for (const s of [...projectData.allPressureSystems, ...fluidSystems.map((f) => f.name)]) {
			const t = String(s ?? '').trim();
			if (t && !seen.has(t.toLowerCase())) seen.set(t.toLowerCase(), t);
		}
		return [...seen.values()].sort((a, b) => a.localeCompare(b));
	});

	async function saveFluidSystemsTab() {
		if (!workbench.projectId) return;
		const dedup = new Map<string, FluidRow>();
		for (const r of fluidSystems) {
			const row = withFluidDerived(r, r.id);
			if (row.name) dedup.set(row.name.toLowerCase(), row);
		}
		fluidSystems = [...dedup.values()].sort((a, b) => a.name.localeCompare(b.name));
		const payload: FluidSystem[] = fluidSystems.map((f) => ({
			name: f.name,
			formation_water_salinity_ppm: f.formation_water_salinity_ppm,
			rw_ref: f.rw_ref ?? null,
			rw_ref_temp_c: f.rw_ref_temp_c ?? null,
			salinity_source: f.salinity_source ?? null,
			oil_api: f.oil_api,
			gor_scf_stb: f.gor_scf_stb,
			gas_sg: f.gas_sg
		}));
		await saveFluidSystems(workbench.projectId, payload);
		projectData.setFluidSystems(payload, workbench.projectId);
	}

	// Bulk assign state for Formation Tops (Block / Compartment & Pressure System)
	let selectedTopIndices = $state<Set<number>>(new Set());
	let bulkTopBlock = $state('');
	let bulkTopSystem = $state('');
	let bulkSyncSystemAcrossWells = $state(false);
	let isApplyingBulkTops = $state(false);

	let existingTopPairs = $derived(
		collectExistingBlockSystemPairs({
			wellTops: wellData.tops,
			projectWells: projectData.wells
		})
	);

	let targetTopRowsHaveTags = $derived.by(() => {
		const targetAll = selectedTopIndices.size === 0;
		let hasBlock = false;
		let hasSystem = false;
		for (let i = 0; i < wellData.tops.length; i++) {
			if (!targetAll && !selectedTopIndices.has(i)) continue;
			const t = wellData.tops[i];
			if (t?.fault_block && t.fault_block.trim()) hasBlock = true;
			if (t?.pressure_system && t.pressure_system.trim()) hasSystem = true;
		}
		return { hasBlock, hasSystem };
	});

	$effect(() => {
		void workbench.wellId;
		selectedTopIndices = new Set();
	});

	async function applyBulkTopTags(opts: {
		faultBlock?: string | null;
		pressureSystem?: string | null;
		updateBlock: boolean;
		updateSystem: boolean;
		syncSystemAcrossWells?: boolean;
	}) {
		if (!workbench.projectId || !workbench.wellId || wellData.tops.length === 0) return;
		if (!opts.updateBlock && !opts.updateSystem) return;
		isApplyingBulkTops = true;
		statusMsg = null;
		try {
			const hadSelection = selectedTopIndices.size > 0;
			const targetCount = hadSelection ? selectedTopIndices.size : wellData.tops.length;
			const { tops: nextTops, touchedZones } = applyBulkTopAssignment(
				wellData.tops,
				selectedTopIndices,
				opts
			);
			wellData.tops = nextTops;
			await saveCurrentTab();

			let extraWellsUpdated = 0;
			const cleanPs =
				opts.pressureSystem && opts.pressureSystem.trim()
					? opts.pressureSystem.trim()
					: null;
			if (
				opts.syncSystemAcrossWells &&
				opts.updateSystem &&
				cleanPs &&
				touchedZones.length > 0 &&
				projectData.wells.length > 1
			) {
				const touchedUpper = new Set(touchedZones.map((z) => z.trim().toUpperCase()));
				for (const w of projectData.wells) {
					if (w.name === workbench.wellId) continue;
					const wTops = (w.formation_tops ?? []).filter(
						(t) => t.name && typeof t.depth === 'number' && Number.isFinite(t.depth)
					);
					if (wTops.length === 0) continue;
					let wellChanged = false;
					const updatedWTops = wTops.map((t) => {
						const matchesZone = touchedUpper.has(t.name.trim().toUpperCase());
						const curPs =
							typeof t.pressure_system === 'string' && t.pressure_system.trim()
								? t.pressure_system.trim()
								: null;
						const nextPs = matchesZone ? cleanPs : curPs;
						if (nextPs !== curPs) wellChanged = true;
						return {
							name: t.name,
							depth: Number(t.depth),
							fault_block:
								typeof t.fault_block === 'string' && t.fault_block.trim()
									? t.fault_block.trim()
									: null,
							pressure_system: nextPs
						};
					});
					if (wellChanged) {
						await saveAncillaryItems(
							workbench.projectId,
							w.name,
							'formation_tops',
							'tops',
							updatedWTops
						);
						projectData.syncWellTopsInSummary(w.name, updatedWTops);
						extraWellsUpdated++;
					}
				}
			}

			if (projectData.stickPlotResult) {
				void projectData.loadStickPlot(true);
			}

			const scopeLabel = hadSelection
				? `${targetCount} selected top${targetCount === 1 ? '' : 's'}`
				: `all ${targetCount} top${targetCount === 1 ? '' : 's'}`;
			const syncNote =
				extraWellsUpdated > 0
					? ` + synced Pressure System to ${extraWellsUpdated} other well${extraWellsUpdated === 1 ? '' : 's'}`
					: '';
			const isClearing =
				(!opts.updateBlock || !opts.faultBlock) &&
				(!opts.updateSystem || !opts.pressureSystem);
			statusMsg = isClearing
				? `Cleared tags on ${scopeLabel} ✓`
				: `Assigned tags to ${scopeLabel}${syncNote} ✓`;
		} catch (e: any) {
			statusMsg = e?.message || 'Bulk assignment failed';
		} finally {
			isApplyingBulkTops = false;
		}
	}

	async function handleApplyBulkTopInputs() {
		const fb = bulkTopBlock.trim();
		const ps = bulkTopSystem.trim();
		if (!fb && !ps) return;
		await applyBulkTopTags({
			faultBlock: fb || undefined,
			pressureSystem: ps || undefined,
			updateBlock: fb.length > 0,
			updateSystem: ps.length > 0,
			syncSystemAcrossWells: bulkSyncSystemAcrossWells
		});
	}

	async function handleApplyTopPairChip(pair: BlockSystemPairPreset) {
		if (pair.fault_block) bulkTopBlock = pair.fault_block;
		if (pair.pressure_system) bulkTopSystem = pair.pressure_system;
		await applyBulkTopTags({
			faultBlock: pair.fault_block,
			pressureSystem: pair.pressure_system,
			updateBlock: pair.fault_block !== null,
			updateSystem: pair.pressure_system !== null,
			syncSystemAcrossWells: bulkSyncSystemAcrossWells && pair.pressure_system !== null
		});
	}

	async function handleClearBulkTopTags(mode: 'block' | 'system' | 'both') {
		await applyBulkTopTags({
			faultBlock: null,
			pressureSystem: null,
			updateBlock: mode === 'block' || mode === 'both',
			updateSystem: mode === 'system' || mode === 'both',
			syncSystemAcrossWells: false
		});
	}
	let newPerfTop = $state<number | null>(null);
	let newPerfBottom = $state<number | null>(null);
	let newPerfDesc = $state('');
	let newHoleTop = $state<number | null>(null);
	let newHoleBottom = $state<number | null>(null);
	let newHoleBitSize = $state<number | null>(8.5);
	let newHoleMudType = $state<'WBM' | 'OBM' | 'SBM'>('WBM');
	let newHoleMudWeight = $state<number | null>(9.5);
	let newHoleBht = $state<number | null>(null);
	let newHoleSalinity = $state<number | null>(30000);
	let newHoleRmf = $state<number | null>(null);
	let newHoleRmfTemp = $state<number | null>(null);
	let newHoleFiltDen = $state<number | null>(null);
	let newHoleKclPct = $state<number | null>(null);
	let newHoleBarite = $state<boolean>(false);
	let newVal1 = $state<number | null>(0.2);
	let newVal2 = $state<number | null>(100);
	let newCoreFacies = $state('');
	// Auto-fill facies from RCA lithological descriptions (preview first, then apply to blanks only)
	let faciesPreview = $state<any | null>(null);
	let faciesLoading = $state(false);
	let newScalPc = $state<number | null>(15);
	let newScalSw = $state<number | null>(0.35);
	let newScalCpore = $state<number | null>(null);
	let newScalCperm = $state<number | null>(null);
	let newScalExpType = $state<string>('porous_plate');
	// SCAL relative permeability (Kr) quick-entry drafts
	let newKrSw = $state<number | null>(0.5);
	let newKrKrw = $state<number | null>(null);
	let newKrKro = $state<number | null>(null);
	let newKrProcess = $state<string>('drainage');
	let newKrMethod = $state<string>('');
	// Formation pressure test quick-entry drafts (optional fields may be left blank)
	let newPressMob = $state<number | null>(null);
	let newPressPerm = $state<number | null>(null);
	let newPressTemp = $state<number | null>(null);
	let newPressRemarks = $state('');
	// Discrete mud-gas peak / show quick-entry drafts (for PDF mud-log transcription)
	let newGasBottom = $state<number | null>(null);
	let newGasTg = $state<number | null>(null);
	let newGasC1 = $state<number | null>(null);
	let newGasC2 = $state<number | null>(null);
	let newGasC3 = $state<number | null>(null);
	let newGasIc4 = $state<number | null>(null);
	let newGasNc4 = $state<number | null>(null);
	let newGasC4 = $state<number | null>(null);
	let newGasIc5 = $state<number | null>(null);
	let newGasNc5 = $state<number | null>(null);
	let newGasC5 = $state<number | null>(null);
	let newGasRemarks = $state('');
	let showSplitGasIsomers = $state(true);

	let evaluatedMudGasPeaks = $derived.by(() =>
		evaluateMudGasPeaks(wellData.mudGasPeaks || [], workbench.saturationParams.mudGasMinTotal ?? 0)
	);

	let lasCoreSummary = $derived.by(() =>
		extractDiscreteRcaFromCurves(wellData.curves || {}, wellData.coreSamples || [])
	);

	let lasMudGasInfo = $derived.by(() => resolveMudGasCurves(wellData.curves || {}));

	let lasMudGasCurveNames = $derived.by(() => {
		const m = lasMudGasInfo.matched;
		return [m.tgas, m.c1, m.c2, m.c3, m.ic4, m.nc4, m.c4, m.ic5, m.nc5, m.c5].filter(
			(v): v is string => Boolean(v)
		);
	});

	let lasTrajectoryCurves = $derived.by(() => {
		const curves = wellData.curves || {};
		const found: string[] = [];
		for (const cand of ['TVD', 'TVDSS', 'INCL', 'DEVI', 'AZIM', 'HAZI']) {
			const arr = curves[cand];
			if (
				Array.isArray(arr) &&
				arr.some((v) => typeof v === 'number' && Number.isFinite(v))
			) {
				found.push(cand);
			}
		}
		return found;
	});

	async function seedRcaFromLasCurves() {
		const summary = lasCoreSummary;
		if (summary.totalLasPlugs === 0) {
			statusMsg = 'No discrete LAS core curves found to extract.';
			return;
		}
		const { merged, added, enriched } = mergeExtractedLasRcaSamples(
			wellData.coreSamples || [],
			summary.samples
		);
		if (added === 0 && enriched === 0) {
			statusMsg = 'All discrete LAS core plugs are already tabulated in RCA ✓';
			return;
		}
		for (const r of merged) {
			r.rock_type = projectData.classifyRockType(r.porosity, r.permeability);
		}
		wellData.coreSamples = merged;
		wellData.syncCoreCurvesFromSamples();
		await saveCurrentTab();
		const parts: string[] = [];
		if (added > 0) parts.push(`added ${added}`);
		if (enriched > 0) parts.push(`enriched ${enriched}`);
		statusMsg = `Extracted LAS core curves into RCA (${parts.join(', ')}) ✓`;
	}

	// Keep quick-entry drafts aligned if user switches display unit (e.g. m <-> ft)
	let previousDepthUnit = depthDisplay.unit;
	$effect(() => {
		const unit = depthDisplay.unit;
		untrack(() => {
			const oldUnit = previousDepthUnit;
			previousDepthUnit = unit;
			if (oldUnit === unit) return;
			if (newDepth !== null && Number.isFinite(newDepth)) {
				newDepth = Number(
					depthFromMeters(depthToMeters(newDepth, oldUnit), unit).toFixed(2)
				);
			}
			if (newPerfTop !== null && Number.isFinite(newPerfTop)) {
				newPerfTop = Number(
					depthFromMeters(depthToMeters(newPerfTop, oldUnit), unit).toFixed(2)
				);
			}
			if (newPerfBottom !== null && Number.isFinite(newPerfBottom)) {
				newPerfBottom = Number(
					depthFromMeters(depthToMeters(newPerfBottom, oldUnit), unit).toFixed(2)
				);
			}
			if (newGasBottom !== null && Number.isFinite(newGasBottom)) {
				newGasBottom = Number(
					depthFromMeters(depthToMeters(newGasBottom, oldUnit), unit).toFixed(2)
				);
			}
			if (newHoleTop !== null && Number.isFinite(newHoleTop)) {
				newHoleTop = Number(
					depthFromMeters(depthToMeters(newHoleTop, oldUnit), unit).toFixed(2)
				);
			}
			if (newHoleBottom !== null && Number.isFinite(newHoleBottom)) {
				newHoleBottom = Number(
					depthFromMeters(depthToMeters(newHoleBottom, oldUnit), unit).toFixed(2)
				);
			}
			if (editingWellHeader) {
				if (headerRigDatumVal !== null && Number.isFinite(Number(headerRigDatumVal))) {
					headerRigDatumVal = Number(
						depthFromMeters(depthToMeters(Number(headerRigDatumVal), oldUnit), unit).toFixed(2)
					);
				}
				if (
					headerDraft.water_depth !== null &&
					headerDraft.water_depth !== undefined &&
					Number.isFinite(Number(headerDraft.water_depth))
				) {
					headerDraft.water_depth = Number(
						depthFromMeters(
							depthToMeters(Number(headerDraft.water_depth), oldUnit),
							unit
						).toFixed(2)
					);
				}
				if (
					headerDraft.gl_elev !== null &&
					headerDraft.gl_elev !== undefined &&
					Number.isFinite(Number(headerDraft.gl_elev))
				) {
					headerDraft.gl_elev = Number(
						depthFromMeters(
							depthToMeters(Number(headerDraft.gl_elev), oldUnit),
							unit
						).toFixed(2)
					);
				}
			}
		});
	});

	const HOLE_SECTION_PRIMARY_COLS: GridColumn[] = [
		{ key: 'name', label: 'Section', editable: true },
		{ key: 'top', label: 'Top', unit: 'm', numeric: true, decimals: 1, editable: true },
		{ key: 'bottom', label: 'Bottom', unit: 'm', numeric: true, decimals: 1, editable: true },
		{ key: 'bit_size', label: 'Bit', unit: 'in', numeric: true, decimals: 3, editable: true },
		{ key: 'mud_type', label: 'Mud', editable: true, options: ['WBM', 'OBM', 'SBM'] },
		{ key: 'mud_weight', label: 'MW', unit: 'ppg', numeric: true, decimals: 2, editable: true },
		{ key: 'bht', label: 'BHT', unit: '°C', numeric: true, decimals: 1, editable: true },
		{
			key: 'mud_salinity',
			label: 'Salinity',
			unit: 'ppm',
			numeric: true,
			decimals: 0,
			editable: true
		},
		{ key: 'rmf', label: 'Rmf', unit: 'Ωm', numeric: true, decimals: 3, editable: true },
		{ key: 'rmf_temp', label: 'Rmf T', unit: '°C', numeric: true, decimals: 1, editable: true },
		{
			key: 'filtrate_density',
			label: 'Filt ρ',
			unit: 'g/cc',
			numeric: true,
			decimals: 3,
			editable: true
		}
	];

	const HOLE_SECTION_EXTENDED_COLS: GridColumn[] = [
		{ key: 'bht_depth', label: 'BHT Depth', unit: 'm', numeric: true, decimals: 1, editable: true },
		{ key: 'rm', label: 'Rm', unit: 'Ωm', numeric: true, decimals: 3, editable: true },
		{ key: 'rm_temp', label: 'Rm T', unit: '°C', numeric: true, decimals: 1, editable: true },
		{ key: 'rmc', label: 'Rmc', unit: 'Ωm', numeric: true, decimals: 3, editable: true },
		{ key: 'rmc_temp', label: 'Rmc T', unit: '°C', numeric: true, decimals: 1, editable: true },
		{ key: 'kcl_pct', label: 'KCl', unit: '%', numeric: true, decimals: 1, editable: true },
		{ key: 'barite', label: 'Barite', boolean: true, editable: true }
	];

	let holeSectionCols = $derived(
		showExtendedHoleCols
			? [...HOLE_SECTION_PRIMARY_COLS, ...HOLE_SECTION_EXTENDED_COLS]
			: HOLE_SECTION_PRIMARY_COLS
	);

	const TOP_COLS: GridColumn[] = [
		{ key: 'name', label: 'Formation / Zone', editable: true },
		{ key: 'depth', label: 'Depth', unit: 'm', numeric: true, decimals: 1, editable: true },
		{ key: 'fault_block', label: 'Block', editable: true },
		{ key: 'pressure_system', label: 'Pressure System', editable: true }
	];

	const FLUID_COLS: GridColumn[] = [
		{ key: 'name', label: 'Pressure System', editable: true },
		{
			key: 'formation_water_salinity_ppm',
			label: 'Water Sal.',
			unit: 'ppm',
			numeric: true,
			decimals: 0,
			editable: true
		},
		{ key: 'rw_ref', label: 'Rw Ref', unit: 'Ωm', numeric: true, decimals: 4, editable: true },
		{ key: 'rw_ref_temp_c', label: 'Ref T', unit: '°C', numeric: true, decimals: 1, editable: true },
		{
			key: 'salinity_source',
			label: 'Source',
			editable: true,
			options: ['water_sample', 'water_chemistry', 'pickett', 'sp', 'regional', 'assumed']
		},
		{ key: 'oil_api', label: 'Oil API', unit: '°API', numeric: true, decimals: 1, editable: true },
		{ key: 'gor_scf_stb', label: 'GOR', unit: 'scf/stb', numeric: true, decimals: 0, editable: true },
		{ key: 'gas_sg', label: 'Gas SG', unit: 'air=1', numeric: true, decimals: 3, editable: true },
		{ key: 'rw_25c', label: 'Rw @25°C', unit: 'Ωm', numeric: true, decimals: 4, editable: false },
		{ key: 'oil_sg', label: 'Oil SG', unit: 'w=1', numeric: true, decimals: 3, editable: false }
	];

	const ELECTRICAL_COLS: GridColumn[] = [
		{ key: 'zone_name', label: 'Zone (Top)', editable: true },
		{ key: 'a', label: 'a', numeric: true, decimals: 2, editable: true },
		{
			key: 'm_mode',
			label: 'm Mode',
			editable: true,
			options: [
				'constant',
				'calibrated',
				'sethi',
				'humble',
				'tixier',
				'unconsolidated',
				'byrnes_cluff',
				'borai',
				'shell_lucia',
				'nugent',
				'lucia_vug',
				'rasmus',
				'curve'
			]
		},
		{ key: 'm', label: 'm', numeric: true, decimals: 2, editable: true },
		{ key: 'n', label: 'n', numeric: true, decimals: 2, editable: true },
		{
			key: 'm_source',
			label: 'm Source',
			editable: true,
			options: [
				'scal_nobp',
				'scal_ambient',
				'water_leg_calib',
				'pickett',
				'correlation',
				'log_curve',
				'regional_analog'
			]
		},
		{
			key: 'n_source',
			label: 'n Source',
			editable: true,
			options: [
				'scal_restored',
				'scal_cleaned',
				'scal_ambient',
				'shf_reconciled',
				'regional_analog',
				'default'
			]
		},
		{
			key: 'exponent_basis',
			label: 'Basis',
			editable: true,
			options: ['apparent', 'intrinsic']
		},
		{
			key: 'wettability',
			label: 'Wettability',
			editable: true,
			options: ['water_wet', 'mixed_wet', 'oil_wet', 'neutral']
		},
		{ key: 'm_slope', label: 'm Slope', numeric: true, decimals: 2, editable: true },
		{ key: 'm_intercept', label: 'm Int.', numeric: true, decimals: 2, editable: true },
		{ key: 'net_stress_psi', label: 'NOBP', unit: 'psi', numeric: true, decimals: 0, editable: true },
		{ key: 'remarks', label: 'Remarks', editable: true }
	];

	const CONTACT_COLS: GridColumn[] = [
		{
			key: 'type',
			label: 'Contact Type',
			editable: true,
			options: ['OWC', 'GOC', 'GWC', 'FWL', 'ODT', 'WUT', 'GDT']
		},
		{ key: 'depth', label: 'Depth (TVDss)', unit: 'm', numeric: true, decimals: 1, editable: true },
		{ key: 'depth_md', label: 'Depth (MDDF)', unit: 'm', numeric: true, decimals: 1, editable: false }
	];

	const PERF_PRIMARY_COLS: GridColumn[] = [
		{ key: 'name', label: 'Name', editable: true },
		{ key: 'top', label: 'Top', unit: 'm', numeric: true, decimals: 1, editable: true },
		{ key: 'bottom', label: 'Bottom', unit: 'm', numeric: true, decimals: 1, editable: true },
		{ key: 'description', label: 'Description', editable: true },
		{ key: 'test_type', label: 'Test', editable: true, options: ['DST', 'MDT', 'RFT', 'PLT', 'Perf'] },
		{
			key: 'fluid_type',
			label: 'Fluid',
			editable: true,
			options: ['Oil', 'Gas', 'Condensate', 'Water', 'Oil+Water', 'Gas+Water', 'Dry']
		},
		{ key: 'kh_reported', label: 'kh', unit: 'mD·m', numeric: true, decimals: 1, editable: true }
	];

	// DST / well-test inputs. Fixed units; used to derive a screening kh when kh is not reported.
	const PERF_EXTENDED_COLS: GridColumn[] = [
		{ key: 'test_date', label: 'Date', editable: true },
		{ key: 'test_quality', label: 'Quality', editable: true },
		{ key: 'k_reported', label: 'k', unit: 'mD', numeric: true, decimals: 2, editable: true },
		{ key: 'h_reported', label: 'h', unit: 'm', numeric: true, decimals: 1, editable: true },
		{ key: 'q_oil', label: 'q oil', unit: 'stb/d', numeric: true, decimals: 0, editable: true },
		{ key: 'q_gas', label: 'q gas', unit: 'Mscf/d', numeric: true, decimals: 0, editable: true },
		{ key: 'q_water', label: 'q water', unit: 'stb/d', numeric: true, decimals: 0, editable: true },
		{ key: 'pwf', label: 'Pwf', unit: 'psi', numeric: true, decimals: 0, editable: true },
		{ key: 'p_avg', label: 'P avg', unit: 'psi', numeric: true, decimals: 0, editable: true },
		{ key: 'viscosity', label: 'μ', unit: 'cP', numeric: true, decimals: 3, editable: true },
		{ key: 'fvf', label: 'B', unit: 'rb/stb', numeric: true, decimals: 3, editable: true },
		{ key: 'rw', label: 'rw', unit: 'm', numeric: true, decimals: 3, editable: true },
		{ key: 're', label: 're', unit: 'm', numeric: true, decimals: 0, editable: true },
		{ key: 'skin', label: 'Skin', numeric: true, decimals: 1, editable: true }
	];

	let perfCols = $derived(
		showExtendedPerfCols ? [...PERF_PRIMARY_COLS, ...PERF_EXTENDED_COLS] : PERF_PRIMARY_COLS
	);

	let perfGroups = $derived(analyzePerfGroups(wellData.perforations));

	function perfCellMeta(
		row: Record<string, any>,
		col: GridColumn,
		rowIndex: number
	): GridCellMeta | null {
		const grp = perfGroups.byRowIndex.get(rowIndex);
		if (!grp || grp.intervalCount <= 1) return null;

		const perfThickDisplay = fmtNum(
			depthFromMeters(grp.perforatedThicknessM, depthDisplay.unit),
			1
		);
		if (col.key === 'name') {
			if (rowIndex === grp.firstIndex) {
				return {
					badge: `×${grp.intervalCount}`,
					badgeTitle: `Commingled DST: ${grp.intervalCount} selective perf intervals (${perfThickDisplay} ${depthDisplay.unit} total perforated)`,
					title: `Commingled DST group ${grp.name} (${grp.intervalCount} intervals, ${perfThickDisplay} ${depthDisplay.unit} perforated)`
				};
			}
			return {
				muted: true,
				title: `Part of commingled group ${grp.name} — tested together with the other ${grp.intervalCount - 1} interval(s)`
			};
		}

		if (!isPerfDstField(col.key)) return null;

		const ownVal = row[col.key];
		const isEmpty = ownVal === null || ownVal === undefined || String(ownVal).trim() === '';
		if (grp.conflictFields.has(col.key) && !isEmpty) {
			return {
				warning: true,
				title: `Conflicting ${col.label} across intervals in ${grp.name}. Edit any cell or click Normalize to resolve.`
			};
		}

		const resolved = grp.resolvedFields[col.key];
		if (isEmpty && resolved !== null && resolved !== undefined && String(resolved).trim() !== '') {
			const formatted = col.numeric
				? fmtNum(
						isDepthScaledUnit(col.unit) && Number.isFinite(Number(resolved))
							? depthFromMeters(Number(resolved), depthDisplay.unit)
							: Number(resolved),
						col.decimals ?? 3
					)
				: String(resolved);
			return {
				text: `↳ ${formatted}`,
				muted: true,
				editValue: resolved,
				title: `Inherited from commingled group ${grp.name} — double-click to edit group value`
			};
		}
		return null;
	}

	function handlePerfCellsChange(changes: GridCellChange[]) {
		for (const ch of changes) {
			if (isPerfDstField(ch.key)) {
				wellData.perforations = syncPerfGroupCellEdit(
					wellData.perforations,
					ch.rowIndex,
					ch.key,
					ch.newValue
				);
			}
		}
		void saveCurrentTab();
	}

	function normalizeCommingledPerfGroups() {
		wellData.perforations = normalizePerfGroupDstFields(wellData.perforations);
		void saveCurrentTab();
	}

	/** Plain-object DST fields for saving a perforation row (hidden columns are preserved). */
	function perfTestPayload(p: Record<string, any>): Record<string, string | number | null> {
		const n = normalizePerfTestFields(p);
		const out: Record<string, string | number | null> = {};
		for (const k of [...PERF_TEST_TEXT_KEYS, ...PERF_TEST_NUM_KEYS]) out[k] = n[k];
		return out;
	}

	const CORE_COLS: GridColumn[] = [
		{ key: 'sample_name', label: 'Sample', editable: true },
		{ key: 'depth', label: 'Depth', unit: 'm', numeric: true, decimals: 2, editable: true },
		{
			key: 'porosity',
			label: 'CPORE',
			unit: 'v/v',
			numeric: true,
			decimals: 3,
			editable: true
		},
		{
			key: 'permeability',
			label: 'CPERM',
			unit: 'mD',
			numeric: true,
			decimals: 2,
			editable: true
		},
		{
			key: 'grain_density',
			label: 'CGD',
			unit: 'g/cc',
			numeric: true,
			decimals: 3,
			editable: true
		},
		{ key: 'qv', label: 'QV', unit: 'meq/mL', numeric: true, decimals: 3, editable: true },
		{ key: 'm', label: 'm', unit: '-', numeric: true, decimals: 2, editable: true },
		{ key: 'n', label: 'n', unit: '-', numeric: true, decimals: 2, editable: true },
		{ key: 'sw', label: 'CSW', unit: 'v/v', numeric: true, decimals: 3, editable: true },
		{ key: 'drying_method', label: 'Drying', editable: true },
		{ key: 'description', label: 'Description', editable: true, width: '260px' },
		{ key: 'facies', label: 'Facies', editable: true },
		{ key: 'rock_type', label: 'Rock Type', editable: false }
	];

	const SCAL_PC_COLS: GridColumn[] = [
		{ key: 'sample_name', label: 'Sample', editable: true },
		{ key: 'depth', label: 'Depth', unit: 'm', numeric: true, decimals: 2, editable: true },
		{ key: 'experiment_type', label: 'Method', editable: true, width: '100px' },
		{
			key: 'porosity',
			label: 'CPORE',
			unit: 'v/v',
			numeric: true,
			decimals: 3,
			editable: true
		},
		{
			key: 'permeability',
			label: 'CPERM',
			unit: 'mD',
			numeric: true,
			decimals: 2,
			editable: true
		},
		{ key: 'rock_type', label: 'Rock Type', editable: false },
		{ key: 'pc', label: 'Pc', unit: 'psi', numeric: true, decimals: 2, editable: true },
		{ key: 'sw', label: 'Sw', unit: 'v/v', numeric: true, decimals: 3, editable: true }
	];

	const SCAL_KR_COLS: GridColumn[] = [
		{ key: 'sample_name', label: 'Sample', editable: true },
		{ key: 'depth', label: 'Depth', unit: 'm', numeric: true, decimals: 2, editable: true },
		{
			key: 'process',
			label: 'Process',
			editable: true,
			width: '84px',
			options: ['imbibition', 'drainage']
		},
		{
			key: 'method',
			label: 'Method',
			editable: true,
			width: '96px',
			options: ['steady_state', 'unsteady_state', 'centrifuge']
		},
		{
			key: 'porosity',
			label: 'CPORE',
			unit: 'v/v',
			numeric: true,
			decimals: 3,
			editable: true
		},
		{
			key: 'permeability',
			label: 'CPERM',
			unit: 'mD',
			numeric: true,
			decimals: 2,
			editable: true
		},
		{ key: 'rock_type', label: 'Rock Type', editable: false },
		{ key: 'sw', label: 'Sw', unit: 'v/v', numeric: true, decimals: 3, editable: true },
		{ key: 'krw', label: 'krw', unit: 'frac', numeric: true, decimals: 4, editable: true },
		{ key: 'kro', label: 'kro', unit: 'frac', numeric: true, decimals: 4, editable: true },
		{ key: 'qc', label: 'QC (per test)', editable: false, width: '150px' }
	];

	const KR_QC_SHORT: Record<string, string> = {
		few_points: '<3 pts',
		sw_range: 'Sw out of range',
		krw_range: 'krw out of range',
		kro_range: 'kro out of range',
		duplicate_sw: 'repeated Sw',
		krw_non_monotonic: 'krw falls',
		kro_non_monotonic: 'kro rises',
		kr_sum_gt_1: 'krw+kro>1',
		sor_not_reached: 'Sor not reached',
		swc_not_reached: 'Swc not reached'
	};

	/** QC text per test key (`|sample|depth|process`), from the last load/save response. */
	const krQcText = $derived.by(() => {
		const m = new Map<string, string>();
		for (const q of wellData.scalKrQc) {
			const issues = q.flags.filter((f) => f.severity !== 'info');
			const notes = q.flags.filter((f) => f.severity === 'info');
			const parts = [...issues, ...notes].map((f) => KR_QC_SHORT[f.code] ?? f.code);
			m.set(krTestKey('', q.sample_name, q.depth, q.process), parts.length ? parts.join(', ') : 'OK');
		}
		return m;
	});

	const SCAL_KR_COND_COLS: GridColumn[] = [
		{ key: 'sample_name', label: 'Sample', editable: false },
		{ key: 'depth', label: 'Depth', unit: 'm', numeric: true, decimals: 2, editable: false },
		{ key: 'base_perm_md', label: 'Base k', unit: 'mD', numeric: true, decimals: 2, editable: true },
		{
			key: 'base_perm_type',
			label: 'Base k type',
			editable: true,
			width: '90px',
			options: ['ko_swc', 'kw_sor', 'kair', 'klinkenberg']
		},
		{ key: 'mu_w_cp', label: 'μw', unit: 'cP', numeric: true, decimals: 3, editable: true },
		{ key: 'mu_o_cp', label: 'μo', unit: 'cP', numeric: true, decimals: 3, editable: true },
		{ key: 'temperature_c', label: 'Temp', unit: 'degC', numeric: true, decimals: 1, editable: true },
		{ key: 'net_stress_psi', label: 'Net stress', unit: 'psi', numeric: true, decimals: 0, editable: true },
		{ key: 'amott_index', label: 'Amott-Harvey', numeric: true, decimals: 2, editable: true },
		{ key: 'usbm_index', label: 'USBM', numeric: true, decimals: 2, editable: true },
		{
			key: 'wettability',
			label: 'Wettability',
			editable: true,
			width: '90px',
			options: ['water_wet', 'mixed_wet', 'oil_wet', 'neutral']
		},
		{ key: 'remarks', label: 'Remarks', editable: true }
	];
	const KR_COND_FIELDS = SCAL_KR_COND_COLS.map((c) => c.key).filter(
		(k) => k !== 'sample_name' && k !== 'depth'
	);

	/** One editable conditions row per Kr plug, merged with conditions already saved. */
	let krCondRows = $state<Record<string, any>[]>([]);
	let showKrConditions = $state(true);
	$effect(() => {
		const plugs = new Map<string, Record<string, any>>();
		for (const r of wellData.scalKr) {
			const sn = String(r.sample_name || '').trim();
			const d = Number(r.depth);
			if (!sn || !Number.isFinite(d)) continue;
			const key = `${sn}|${d.toFixed(2)}`;
			if (!plugs.has(key)) plugs.set(key, { sample_name: sn, depth: d });
		}
		for (const c of wellData.scalKrConditions) {
			const d = Number(c.depth);
			const key = `${String(c.sample_name).trim()}|${d.toFixed(2)}`;
			plugs.set(key, { ...(plugs.get(key) ?? {}), ...c });
		}
		krCondRows = [...plugs.values()]
			.map((r) => {
				const out: Record<string, any> = { sample_name: r.sample_name, depth: Number(r.depth) };
				for (const f of KR_COND_FIELDS) out[f] = r[f] ?? null;
				return out;
			})
			.sort((a, b) => a.depth - b.depth);
	});

	async function saveKrConditions() {
		if (!workbench.projectId || !workbench.wellId) return;
		isSaving = true;
		statusMsg = null;
		try {
			const res = await postJson<{ conditions?: Record<string, any>[] }>(
				`/quick_pp/database/projects/${encodeURIComponent(String(workbench.projectId))}/wells/${encodeURIComponent(workbench.wellId)}/scal_kr_conditions`,
				{
					conditions: krCondRows.map((r) => {
						const out: Record<string, any> = {
							sample_name: r.sample_name,
							depth: Number(r.depth)
						};
						for (const f of KR_COND_FIELDS) {
							const v = r[f];
							out[f] = v === '' || v === undefined ? null : v;
						}
						if (typeof out.wettability === 'string') {
							out.wettability = out.wettability.trim().toLowerCase().replace(/[\s-]+/g, '_');
						}
						return out;
					})
				}
			);
			wellData.scalKrConditions = res.conditions ?? [];
			statusMsg = 'Saved ✓';
		} catch (e: any) {
			statusMsg = `Error: ${e?.message || 'Save failed'}`;
		} finally {
			isSaving = false;
		}
	}

	/** Coerce a possibly blank/percent value into a finite number or null. */
	function krNum(v: any): number | null {
		if (v === null || v === undefined || String(v).trim() === '') return null;
		const n = Number(v);
		return Number.isFinite(n) ? n : null;
	}

	/** Normalise Kr grid rows (percent -> fraction, shared sample metadata, drop rows without Sw or any Kr). */
	function normalizeKrRows(rows: Record<string, any>[]): Record<string, any>[] {
		const depthBySample = new Map<string, number>();
		const poroBySample = new Map<string, number>();
		const permBySample = new Map<string, number>();
		for (const r of rows) {
			const sn = String(r.sample_name || '').trim();
			if (!sn) continue;
			const d = krNum(r.depth);
			if (d !== null && !depthBySample.has(sn)) depthBySample.set(sn, d);
			const p = krNum(r.porosity);
			if (p !== null && !poroBySample.has(sn)) poroBySample.set(sn, p > 1 ? p / 100 : p);
			const k = krNum(r.permeability);
			if (k !== null && !permBySample.has(sn)) permBySample.set(sn, k);
		}
		const out: Record<string, any>[] = [];
		rows.forEach((r, i) => {
			const sn = String(r.sample_name || `KR-${i + 1}`).trim();
			let sw = krNum(r.sw);
			let krw = krNum(r.krw);
			let kro = krNum(r.kro);
			if (sw === null || (krw === null && kro === null)) return;
			if (sw > 1) sw /= 100;
			if (krw !== null && krw > 1) krw /= 100;
			if (kro !== null && kro > 1) kro /= 100;
			let por = krNum(r.porosity) ?? poroBySample.get(sn) ?? null;
			if (por !== null && por > 1) por /= 100;
			const perm = krNum(r.permeability) ?? permBySample.get(sn) ?? null;
			out.push({
				sample_name: sn,
				depth: krNum(r.depth) ?? depthBySample.get(sn) ?? 0,
				process: String(r.process || 'drainage').trim().toLowerCase(),
				method: r.method ? String(r.method).trim().toLowerCase() : null,
				porosity: por,
				permeability: perm,
				rock_type: projectData.classifyRockType(por, perm),
				sw,
				krw,
				kro
			});
		});
		return out;
	}

	// Reactively annotate rock_type whenever DRT cutoffs, method, or core/scal data change
	$effect(() => {
		const _m = projectData.drtMethod;
		const _c = projectData.activeDrtCutoffs;
		if (wellData.coreSamples && wellData.coreSamples.length > 0) {
			for (const r of wellData.coreSamples) {
				const rt = projectData.classifyRockType(r.porosity, r.permeability);
				if (r.rock_type !== rt) r.rock_type = rt;
			}
		}
		if (wellData.scalPc && wellData.scalPc.length > 0) {
			for (const r of wellData.scalPc) {
				const rt = projectData.classifyRockType(r.porosity, r.permeability);
				if (r.rock_type !== rt) r.rock_type = rt;
			}
		}
		if (wellData.scalKr && wellData.scalKr.length > 0) {
			const qcText = krQcText;
			for (const r of wellData.scalKr) {
				const rt = projectData.classifyRockType(r.porosity, r.permeability);
				if (r.rock_type !== rt) r.rock_type = rt;
				const qc = qcText.get(krTestKey('', r.sample_name, r.depth, r.process)) ?? '';
				if (r.qc !== qc) r.qc = qc;
			}
		}
	});

	const PRESSURE_COLS: GridColumn[] = [
		{ key: 'depth', label: 'Depth', unit: 'm', numeric: true, decimals: 1, editable: true },
		{
			key: 'pressure',
			label: 'Form. Press.',
			unit: 'psi',
			numeric: true,
			decimals: 1,
			editable: true
		},
		{
			key: 'mobility',
			label: 'Mobility',
			unit: 'mD/cP',
			numeric: true,
			decimals: 2,
			editable: true
		},
		{
			key: 'permeability',
			label: 'Perm',
			unit: 'mD',
			numeric: true,
			decimals: 2,
			editable: true
		},
		{
			key: 'temperature',
			label: 'Temp',
			unit: 'degC',
			numeric: true,
			decimals: 1,
			editable: true
		},
		{ key: 'remarks', label: 'Remarks', editable: true },
		{ key: 'fluid_type', label: 'Fluid', editable: true },
		{ key: 'test_quality', label: 'QC', editable: true },
		{ key: 'qc_note', label: 'QC Note', editable: false }
	];

	let mudGasCols = $derived<GridColumn[]>(
		showSplitGasIsomers
			? [
					{ key: 'name', label: 'Show', editable: true },
					{ key: 'depth', label: 'Depth', unit: 'm', numeric: true, decimals: 1, editable: true },
					{ key: 'depth_bottom', label: 'Bot', unit: 'm', numeric: true, decimals: 1, editable: true },
					{ key: 'tgas', label: 'TG', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'c1', label: 'C1', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'c2', label: 'C2', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'c3', label: 'C3', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'ic4', label: 'iC4', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'nc4', label: 'nC4', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'ic5', label: 'iC5', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'nc5', label: 'nC5', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'remarks', label: 'Notes', editable: true }
				]
			: [
					{ key: 'name', label: 'Show', editable: true },
					{ key: 'depth', label: 'Depth', unit: 'm', numeric: true, decimals: 1, editable: true },
					{ key: 'depth_bottom', label: 'Bot', unit: 'm', numeric: true, decimals: 1, editable: true },
					{ key: 'tgas', label: 'TG', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'c1', label: 'C1', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'c2', label: 'C2', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'c3', label: 'C3', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'c4', label: 'C4', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'c5', label: 'C5', unit: 'ppm', numeric: true, decimals: 0, editable: true },
					{ key: 'remarks', label: 'Notes', editable: true }
				]
	);

	/** Parse an optional numeric input (blank / invalid -> null). */
	function optNum(v: unknown): number | null {
		if (v === null || v === undefined || (typeof v === 'string' && v.trim() === ''))
			return null;
		const n = Number(v);
		return Number.isFinite(n) ? n : null;
	}

	function intervalTargetFromRow(
		row: Record<string, any>,
		topKey: string,
		botKey: string,
		labelKey?: string
	): RowDepthTarget | null {
		const top = optNum(row[topKey]);
		const bottom = optNum(row[botKey]);
		const label =
			labelKey && typeof row[labelKey] === 'string' && row[labelKey].trim()
				? row[labelKey].trim()
				: undefined;
		if (top !== null && bottom !== null && bottom > top) {
			return { kind: 'interval', top, bottom, index: 'MD', label };
		}
		if (top !== null) {
			return { kind: 'point', depth: top, index: 'MD', label };
		}
		return null;
	}

	function pointMdTargetFromRow(
		row: Record<string, any>,
		depthKey: string,
		labelKey?: string
	): RowDepthTarget | null {
		const depth = optNum(row[depthKey]);
		if (depth === null) return null;
		const label =
			labelKey && typeof row[labelKey] === 'string' && row[labelKey].trim()
				? row[labelKey].trim()
				: undefined;
		return { kind: 'point', depth, index: 'MD', label };
	}

	function contactDepthTarget(row: Record<string, any>): RowDepthTarget | null {
		const label =
			typeof row.type === 'string' && row.type.trim() ? row.type.trim() : 'Contact';
		const md = optNum(row.depth_md);
		if (md !== null) {
			return { kind: 'point', depth: md, index: 'MD', label };
		}
		const tvdss = optNum(row.depth);
		if (tvdss !== null) {
			return { kind: 'point', depth: tvdss, index: 'TVDSS', label };
		}
		return null;
	}

	/** Normalize a formation pressure test row to the backend payload shape. */
	function normalizePressureRow(r: Record<string, any>): Record<string, any> {
		return {
			depth: Number(r.depth),
			pressure: Number(r.pressure),
			pressure_uom: r.pressure_uom || 'psi',
			mobility: optNum(r.mobility),
			permeability: optNum(r.permeability),
			temperature: optNum(r.temperature),
			temperature_uom: r.temperature_uom || 'degC',
			remarks: String(r.remarks ?? r.remark ?? '').trim(),
			// Preserve FPT interpretation (set in the multi-well Pressure & Contacts module)
			tvdss: optNum(r.tvdss),
			fluid_type: String(r.fluid_type || 'UNASSIGNED')
				.trim()
				.toUpperCase(),
			test_quality: String(r.test_quality || 'VALID')
				.trim()
				.toUpperCase()
				.replace(/[\s-]+/g, '_'),
			zone: r.zone ?? '',
			// QC provenance round-trips; the server re-resolves it (a changed QC becomes 'manual')
			qc_source: r.qc_source ?? '',
			qc_reason: r.qc_reason ?? '',
			qc_note: pressureQcNote(r)
		};
	}

	let surveyColumns = $derived<GridColumn[]>([
		{ key: 'md', label: 'MD', unit: 'm', numeric: true, decimals: 1, editable: true },
		{ key: 'inc', label: 'Inc', unit: 'deg', numeric: true, decimals: 2, editable: true },
		{ key: 'azim', label: 'Azim', unit: 'deg', numeric: true, decimals: 2, editable: true },
		{
			key: 'tvdss',
			label: wellData.datumElevationInfo.hasElevation ? 'TVDSS' : 'TVDDF',
			unit: 'm',
			numeric: true,
			decimals: 1,
			editable: false
		}
	]);

	let isRecalculating = $state(false);
	let surveyCalcError = $state<string | null>(null);

	function recomputeSurveyTrajectoryLocally() {
		if (!wellData.survey || wellData.survey.length === 0) return;
		const elevMeters = wellData.datumElevationInfo.hasElevation
			? wellData.datumElevationInfo.elevationMeters
			: 0;
		wellData.survey = computeMinimumCurvature(wellData.survey, elevMeters);
	}

	/** Apply backend-authoritative minimum-curvature TVD/TVDSS results to well state. */
	function applyAuthoritativeBackendTvd(res: any) {
		if (Array.isArray(res?.surveys) && res.surveys.length > 0) {
			wellData.survey = res.surveys;
		}
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'];
		const tvdCurve = res?.tvd_curve;
		const tvdssCurve = res?.tvdss_curve;
		if (
			dept &&
			dept.length > 0 &&
			tvdCurve &&
			tvdssCurve &&
			typeof tvdCurve === 'object' &&
			typeof tvdssCurve === 'object'
		) {
			const tvdArr: number[] = new Array(dept.length);
			const tvdssArr: number[] = new Array(dept.length);
			let matched = 0;
			for (let i = 0; i < dept.length; i++) {
				const d = dept[i];
				const key = d != null && Number.isFinite(d) ? String(d) : '';
				const tv = key ? tvdCurve[key] : undefined;
				const tss = key ? tvdssCurve[key] : undefined;
				if (typeof tv === 'number' && Number.isFinite(tv)) {
					tvdArr[i] = tv;
					tvdssArr[i] = typeof tss === 'number' && Number.isFinite(tss) ? tss : Number.NaN;
					matched++;
				} else {
					tvdArr[i] = Number.NaN;
					tvdssArr[i] = Number.NaN;
				}
			}
			if (matched > 0) {
				wellData.curves = {
					...wellData.curves,
					TVD: tvdArr,
					TVDSS: tvdssArr
				};
				return;
			}
		}
		// If backend stored TVD/TVDSS at station MDs without a log depth grid, keep unsaved preview grid
		if (dept && dept.length > 0 && wellData.survey.length > 0) {
			const elevMeters =
				typeof res?.df_elev === 'number' && Number.isFinite(res.df_elev)
					? res.df_elev
					: wellData.datumElevationInfo.hasElevation
						? wellData.datumElevationInfo.elevationMeters
						: 0;
			const trajCurves = interpolateTrajectoryOnGrid(dept, wellData.survey, elevMeters);
			if (trajCurves) {
				wellData.curves = {
					...wellData.curves,
					TVD: trajCurves.tvd,
					TVDSS: trajCurves.tvdss
				};
			}
		}
	}

	async function recalculateSurvey() {
		if (!workbench.projectId || !workbench.wellId) return;
		isRecalculating = true;
		statusMsg = null;
		surveyCalcError = null;
		try {
			// Preview locally before persisting; backend calculate_tvd is authoritative on save
			recomputeSurveyTrajectoryLocally();

			// Persist surveys to backend
			await saveAncillaryItems(
				workbench.projectId,
				workbench.wellId,
				'well_surveys',
				'surveys',
				wellData.survey
			);

			// Authoritative backend minimum-curvature TVD / TVDSS computation
			const tvdRes = await calculateSurveyTvd(workbench.projectId, workbench.wellId);
			applyAuthoritativeBackendTvd(tvdRes);

			statusMsg = wellData.datumElevationInfo.hasElevation
				? `Survey & TVDSS recalculated on server (${wellData.datumElevationInfo.label}) ✓`
				: 'Survey & TVDDF recalculated on server (No DF/KB Datum) ✓';
		} catch (e: any) {
			const msg = e?.message || 'Backend TVD calculation failed';
			surveyCalcError = `Authoritative TVD calculation failed: ${msg}`;
			statusMsg = `Recalculation error: ${msg}`;
		} finally {
			isRecalculating = false;
		}
	}

	// Auto-compute TVDSS/TVDDF locally if rows are loaded or missing computed values
	$effect(() => {
		const s = wellData.survey;
		const _hasElev = wellData.datumElevationInfo.hasElevation;
		if (s && s.length > 0) {
			const needsCalc = s.some((r) => r.tvdss === undefined || r.tvdss === null);
			if (needsCalc) {
				recomputeSurveyTrajectoryLocally();
			}
		}
	});

	async function handleSurveyCellsChange(_changes: GridCellChange[]) {
		recomputeSurveyTrajectoryLocally();
		await saveCurrentTab();
	}

	async function addQuickRow() {
		if (activeTab === 'fluids') {
			if (!workbench.projectId) return;
			const name = newFluidName.trim();
			if (!name) {
				statusMsg = 'Enter a pressure system name before adding a fluid row.';
				return;
			}
			const vals: FluidSystem = {
				name,
				formation_water_salinity_ppm: optNum(newFluidSalinity),
				oil_api: optNum(newFluidApi),
				gor_scf_stb: optNum(newFluidGor),
				gas_sg: optNum(newFluidGasSg)
			};
			const idx = fluidSystems.findIndex((f) => f.name.toLowerCase() === name.toLowerCase());
			if (idx >= 0) {
				// Fill only the values entered; keep existing ones otherwise
				const cur = fluidSystems[idx];
				fluidSystems[idx] = withFluidDerived(
					{
						name: cur.name,
						formation_water_salinity_ppm:
							vals.formation_water_salinity_ppm ?? cur.formation_water_salinity_ppm,
						rw_ref: cur.rw_ref ?? null,
						rw_ref_temp_c: cur.rw_ref_temp_c ?? null,
						salinity_source: cur.salinity_source ?? null,
						oil_api: vals.oil_api ?? cur.oil_api,
						gor_scf_stb: vals.gor_scf_stb ?? cur.gor_scf_stb,
						gas_sg: vals.gas_sg ?? cur.gas_sg
					},
					cur.id
				);
			} else {
				fluidSystems = [...fluidSystems, withFluidDerived(vals, `fs-${Date.now()}`)];
			}
			newFluidName = '';
			newFluidSalinity = null;
			newFluidApi = null;
			newFluidGor = null;
			newFluidGasSg = null;
			await saveCurrentTab();
			return;
		}
		if (activeTab === 'electrical') {
			if (!workbench.projectId) return;
			const zname = newElecZone.trim();
			if (!zname) {
				statusMsg = 'Enter a zone name before adding an electrical row.';
				return;
			}
			const idx = electricalZones.findIndex(
				(e) => e.zone_name.toLowerCase() === zname.toLowerCase()
			);
			const mVal = optNum(newElecM);
			const mModeVal = newElecMMode.trim() || (mVal != null ? 'constant' : null);
			if (idx >= 0) {
				const cur = electricalZones[idx];
				electricalZones[idx] = normalizeElecRow(
					{
						...cur,
						a: optNum(newElecA) ?? cur.a,
						m_mode: mModeVal ?? cur.m_mode,
						m: mVal ?? cur.m,
						n: optNum(newElecN) ?? cur.n
					},
					cur.id
				);
			} else {
				electricalZones = [
					...electricalZones,
					normalizeElecRow(
						{
							zone_name: zname,
							a: optNum(newElecA),
							m_mode: mModeVal,
							m: mVal,
							n: optNum(newElecN)
						},
						`ez-${Date.now()}`
					)
				];
			}
			newElecZone = '';
			newElecA = null;
			newElecMMode = '';
			newElecM = null;
			newElecN = null;
			await saveCurrentTab();
			return;
		}
		if (!workbench.projectId || !workbench.wellId) return;
		if (activeTab === 'hole_sections') {
			if (
				newHoleTop === null ||
				!Number.isFinite(newHoleTop) ||
				newHoleBottom === null ||
				!Number.isFinite(newHoleBottom)
			) {
				statusMsg = 'Enter valid top and bottom depths before adding a hole section.';
				return;
			}
			const t = depthToMeters(Number(newHoleTop), depthDisplay.unit);
			const b = depthToMeters(Number(newHoleBottom), depthDisplay.unit);
			if (Math.abs(b - t) < 1e-6) {
				statusMsg = 'Hole section bottom depth must differ from top depth.';
				return;
			}
			const bsVal = optNum(newHoleBitSize);
			const bhtVal = optNum(newHoleBht);
			const topM = Math.min(t, b);
			const botM = Math.max(t, b);
			wellData.holeSections = [
				...wellData.holeSections,
				{
					id: `hs-${Date.now()}`,
					name:
						newName.trim() ||
						(bsVal != null ? `${bsVal}" Section` : `Section-${wellData.holeSections.length + 1}`),
					top: topM,
					bottom: botM,
					bit_size: bsVal,
					mud_type: (newHoleMudType || 'WBM').toUpperCase(),
					mud_weight: optNum(newHoleMudWeight),
					mud_salinity: newHoleMudType === 'WBM' ? optNum(newHoleSalinity) : null,
					rmf: newHoleMudType === 'WBM' ? optNum(newHoleRmf) : null,
					rmf_temp: newHoleMudType === 'WBM' ? optNum(newHoleRmfTemp) : null,
					bht: bhtVal,
					bht_depth: bhtVal != null ? botM : null,
					rm: null,
					rm_temp: null,
					rmc: null,
					rmc_temp: null,
					filtrate_density: optNum(newHoleFiltDen),
					kcl_pct: newHoleMudType === 'WBM' ? optNum(newHoleKclPct) : null,
					barite: newHoleBarite ? true : null
				}
			].sort((a, b2) => a.top - b2.top);
			newName = '';
			newHoleTop = newHoleBottom;
			newHoleBottom = null;
			newHoleBht = null;
			newHoleKclPct = null;
			newHoleBarite = false;
			await saveCurrentTab();
			return;
		}
		if (activeTab === 'perfs') {
			if (
				newPerfTop === null ||
				!Number.isFinite(newPerfTop) ||
				newPerfBottom === null ||
				!Number.isFinite(newPerfBottom)
			) {
				statusMsg = 'Enter valid top and bottom depths before adding a perforation.';
				return;
			}
		} else if (newDepth === null || !Number.isFinite(newDepth)) {
			statusMsg = 'Enter a valid depth before adding a row.';
			return;
		}

		const depthM = newDepth !== null ? depthToMeters(Number(newDepth), depthDisplay.unit) : 0;

		if (activeTab === 'tops') {
			const name = newName.trim() || `Zone-${wellData.tops.length + 1}`;
			const fb = newTopBlock.trim() || null;
			const ps = newTopSystem.trim() || null;
			wellData.tops = [
				...wellData.tops,
				{
					id: `top-${Date.now()}`,
					name,
					depth: depthM,
					fault_block: fb,
					pressure_system: ps
				}
			].sort((a, b) => a.depth - b.depth);
			newName = '';
			newDepth = null;
			newTopBlock = '';
			newTopSystem = '';
		} else if (activeTab === 'contacts') {
			const type = (newName.trim() || 'OWC').toUpperCase();
			wellData.contacts = [
				...wellData.contacts,
				{ id: `contact-${Date.now()}`, type, name: type, depth: depthM }
			];
			newName = '';
			newDepth = null;
		} else if (activeTab === 'perfs') {
			const t = depthToMeters(Number(newPerfTop), depthDisplay.unit);
			const b = depthToMeters(Number(newPerfBottom), depthDisplay.unit);
			wellData.perforations = [
				...wellData.perforations,
				{
					id: `perf-${Date.now()}`,
					name: newName.trim() || `PERF-${wellData.perforations.length + 1}`,
					top: Math.min(t, b),
					bottom: Math.max(t, b),
					description: newPerfDesc.trim()
				}
			].sort((a, b2) => a.top - b2.top);
			newName = '';
			newPerfTop = null;
			newPerfBottom = null;
			newPerfDesc = '';
		} else if (activeTab === 'mud_gas') {
			const botM =
				newGasBottom !== null && Number.isFinite(newGasBottom)
					? depthToMeters(Number(newGasBottom), depthDisplay.unit)
					: null;
			const dTop = botM !== null ? Math.min(depthM, botM) : depthM;
			const dBot = botM !== null ? Math.max(depthM, botM) : null;
			wellData.mudGasPeaks = [
				...wellData.mudGasPeaks,
				{
					id: `mgp-${Date.now()}`,
					name: newName.trim() || `Show-${wellData.mudGasPeaks.length + 1}`,
					depth: dTop,
					depth_bottom: dBot,
					tgas: optNum(newGasTg),
					c1: optNum(newGasC1),
					c2: optNum(newGasC2),
					c3: optNum(newGasC3),
					ic4: showSplitGasIsomers ? optNum(newGasIc4) : null,
					nc4: showSplitGasIsomers ? optNum(newGasNc4) : null,
					c4: !showSplitGasIsomers ? optNum(newGasC4) : null,
					ic5: showSplitGasIsomers ? optNum(newGasIc5) : null,
					nc5: showSplitGasIsomers ? optNum(newGasNc5) : null,
					c5: !showSplitGasIsomers ? optNum(newGasC5) : null,
					remarks: newGasRemarks.trim()
				}
			].sort((a, b2) => a.depth - b2.depth);
			newName = '';
			newDepth = null;
			newGasBottom = null;
			newGasTg = null;
			newGasC1 = null;
			newGasC2 = null;
			newGasC3 = null;
			newGasIc4 = null;
			newGasNc4 = null;
			newGasC4 = null;
			newGasIc5 = null;
			newGasNc5 = null;
			newGasC5 = null;
			newGasRemarks = '';
		} else if (activeTab === 'core') {
			let por = newVal1 !== null ? Number(newVal1) : null;
			if (por !== null && Number.isFinite(por) && por > 1.0) por /= 100.0;
			const perm =
				newVal2 !== null && Number.isFinite(Number(newVal2)) ? Number(newVal2) : null;
			wellData.coreSamples = [
				...wellData.coreSamples,
				{
					sample_name: newName.trim() || `S-${wellData.coreSamples.length + 1}`,
					depth: depthM,
					porosity: Number.isFinite(por) ? por : null,
					permeability: Number.isFinite(perm) ? perm : null,
					facies: newCoreFacies.trim() || null,
					rock_type: projectData.classifyRockType(por, perm)
				}
			];
			newName = '';
			newDepth = null;
			newCoreFacies = '';
		} else if (activeTab === 'scal') {
			// Keep sample_name, depth, cpore, cperm sticky so user can enter multiple (Pc, Sw) pairs for the same plug
			const lastScal =
				wellData.scalPc.length > 0 ? wellData.scalPc[wellData.scalPc.length - 1] : null;
			const sampleName = newName.trim() || (lastScal ? String(lastScal.sample_name) : 'S-1');
			newName = sampleName;
			let effPor: number | null = null;
			if (newScalCpore !== null && Number.isFinite(Number(newScalCpore))) {
				effPor = Number(newScalCpore);
			} else if (lastScal?.porosity !== null && lastScal?.porosity !== undefined) {
				effPor = Number(lastScal.porosity);
			}
			if (effPor !== null && Number.isFinite(effPor) && effPor > 1.0) {
				effPor /= 100.0;
			}
			let effPerm: number | null = null;
			if (newScalCperm !== null && Number.isFinite(Number(newScalCperm))) {
				effPerm = Number(newScalCperm);
			} else if (lastScal?.permeability !== null && lastScal?.permeability !== undefined) {
				effPerm = Number(lastScal.permeability);
			}
			const rt = projectData.classifyRockType(effPor, effPerm);
			wellData.scalPc = [
				...wellData.scalPc,
				{
					sample_name: sampleName,
					depth: depthM,
					pc: Number(newScalPc ?? 0),
					sw: Number(newScalSw ?? 0),
					porosity: effPor,
					permeability: effPerm,
					rock_type: rt,
					experiment_type: (newScalExpType || lastScal?.experiment_type || 'porous_plate')
						.trim()
						.toLowerCase(),
					cycle: 'drainage'
				}
			];
		} else if (activeTab === 'scal_kr') {
			if (krNum(newKrKrw) === null && krNum(newKrKro) === null) {
				statusMsg = 'Enter krw and/or kro for the saturation point.';
				return;
			}
			// Keep sample metadata sticky so several (Sw, krw, kro) points can be added for the same plug
			const lastKr =
				wellData.scalKr.length > 0 ? wellData.scalKr[wellData.scalKr.length - 1] : null;
			const sampleName = newName.trim() || (lastKr ? String(lastKr.sample_name) : 'KR-1');
			newName = sampleName;
			let effPor: number | null = krNum(newScalCpore) ?? krNum(lastKr?.porosity);
			if (effPor !== null && effPor > 1.0) effPor /= 100.0;
			const effPerm: number | null = krNum(newScalCperm) ?? krNum(lastKr?.permeability);
			wellData.scalKr = [
				...wellData.scalKr,
				{
					sample_name: sampleName,
					depth: depthM,
					process: newKrProcess || 'drainage',
					method: newKrMethod || null,
					porosity: effPor,
					permeability: effPerm,
					rock_type: projectData.classifyRockType(effPor, effPerm),
					sw: Number(newKrSw ?? 0),
					krw: krNum(newKrKrw),
					kro: krNum(newKrKro)
				}
			];
			newKrKrw = null;
			newKrKro = null;
		} else if (activeTab === 'pressure') {
			wellData.pressureTests = [
				...wellData.pressureTests,
				normalizePressureRow({
					depth: depthM,
					pressure: Number(newVal2 ?? 0),
					mobility: newPressMob,
					permeability: newPressPerm,
					temperature: newPressTemp,
					remarks: newPressRemarks
				})
			].sort((a, b) => a.depth - b.depth);
			newDepth = null;
			newPressRemarks = '';
		} else if (activeTab === 'survey') {
			wellData.survey = [
				...wellData.survey,
				{ md: depthM, inc: Number(newVal1 ?? 0), azim: Number(newVal2 ?? 0) }
			].sort((a, b) => a.md - b.md);
			newDepth = null;
			recomputeSurveyTrajectoryLocally();
		}
		await saveCurrentTab();
	}

	async function handleDeleteRows(indices: number[], _deletedRows?: Record<string, any>[]) {
		if (activeTab === 'fluids') {
			if (!workbench.projectId || !indices.length) return;
			const removeSet = new Set(indices);
			const removedNames = fluidSystems
				.filter((_, i) => removeSet.has(i))
				.map((f) => f.name.toLowerCase());
			fluidSystems = fluidSystems.filter((_, i) => !removeSet.has(i));
			try {
				await saveCurrentTab();
				// Names still used on tops reappear (empty) so every system stays visible
				await loadFluidSystems(true);
				const reappeared = fluidSystems.filter((f) =>
					removedNames.includes(f.name.toLowerCase())
				).length;
				statusMsg =
					reappeared > 0
						? `Cleared ${removeSet.size} row(s); ${reappeared} still referenced by tops ✓`
						: `Deleted ${removeSet.size} ${removeSet.size === 1 ? 'row' : 'rows'} ✓`;
			} catch (e: any) {
				statusMsg = e?.message || 'Delete failed';
			}
			return;
		}
		if (activeTab === 'electrical') {
			if (!workbench.projectId || !indices.length) return;
			const removeSet = new Set(indices);
			const removedNames = electricalZones
				.filter((_, i) => removeSet.has(i))
				.map((e) => e.zone_name.toLowerCase());
			electricalZones = electricalZones.filter((_, i) => !removeSet.has(i));
			try {
				await saveCurrentTab();
				await loadElectricalZones(true);
				const reappeared = electricalZones.filter((e) =>
					removedNames.includes(e.zone_name.toLowerCase())
				).length;
				statusMsg =
					reappeared > 0
						? `Cleared ${removeSet.size} zone(s); ${reappeared} still referenced by tops ✓`
						: `Deleted ${removeSet.size} ${removeSet.size === 1 ? 'row' : 'rows'} ✓`;
			} catch (e: any) {
				statusMsg = e?.message || 'Delete failed';
			}
			return;
		}
		if (!workbench.projectId || !workbench.wellId || !indices.length) return;
		const removeSet = new Set(indices);
		const removedCount = removeSet.size;
		try {
			if (activeTab === 'hole_sections') {
				wellData.holeSections = wellData.holeSections.filter((_, i) => !removeSet.has(i));
				wellData.syncBitSizeCurveFromHoleSections();
			} else if (activeTab === 'tops') {
				wellData.tops = wellData.tops.filter((_, i) => !removeSet.has(i));
				if (workbench.selectedZones.length > 0) {
					const remainingNames = new Set(wellData.tops.map((t) => t.name));
					workbench.setZoneNames(
						workbench.selectedZones.filter((z) => remainingNames.has(z))
					);
				}
			} else if (activeTab === 'contacts') {
				wellData.contacts = wellData.contacts.filter((_, i) => !removeSet.has(i));
			} else if (activeTab === 'perfs') {
				wellData.perforations = deletePerfRowsPreservingGroupDst(
					wellData.perforations,
					indices
				);
			} else if (activeTab === 'mud_gas') {
				wellData.mudGasPeaks = wellData.mudGasPeaks.filter((_, i) => !removeSet.has(i));
			} else if (activeTab === 'core') {
				wellData.coreSamples = wellData.coreSamples.filter((_, i) => !removeSet.has(i));
				wellData.syncCoreCurvesFromSamples();
			} else if (activeTab === 'scal') {
				wellData.scalPc = wellData.scalPc.filter((_, i) => !removeSet.has(i));
				wellData.syncCoreCurvesFromSamples();
			} else if (activeTab === 'scal_kr') {
				wellData.scalKr = wellData.scalKr.filter((_, i) => !removeSet.has(i));
			} else if (activeTab === 'pressure') {
				wellData.pressureTests = wellData.pressureTests.filter((_, i) => !removeSet.has(i));
			} else if (activeTab === 'survey') {
				wellData.survey = wellData.survey.filter((_, i) => !removeSet.has(i));
			}
			await saveCurrentTab();
			statusMsg = `Deleted ${removedCount} ${removedCount === 1 ? 'row' : 'rows'} ✓`;
		} catch (e: any) {
			statusMsg = e?.message || 'Delete failed';
		}
	}

	async function handleDeleteRow(idx: number, row: Record<string, any>) {
		await handleDeleteRows([idx], [row]);
	}

	async function handlePasteRows(pastedRows: Record<string, any>[]) {
		if (!pastedRows.length) return;
		const now = Date.now();
		if (activeTab === 'hole_sections') {
			const mapped = pastedRows
				.map((r, i) => {
					const t = Number(r.top ?? r.top_md ?? r.depth);
					const b = Number(r.bottom ?? r.bottom_md ?? r.base);
					const bs = optNum(r.bit_size ?? r.bs ?? r.bit);
					const mtRaw = String(r.mud_type ?? r.mud ?? '').trim().toUpperCase();
					const mt = mtRaw.startsWith('OB')
						? 'OBM'
						: mtRaw.startsWith('SB')
							? 'SBM'
							: mtRaw.startsWith('WB')
								? 'WBM'
								: mtRaw;
					return {
						id: `hs-${now}-${i}`,
						name: String(
							r.name ||
								r.section_name ||
								(bs != null ? `${bs}" Section` : `Section-${wellData.holeSections.length + i + 1}`)
						).trim(),
						top: Math.min(t, b),
						bottom: Math.max(t, b),
						bit_size: bs,
						mud_type: mt,
						mud_weight: optNum(r.mud_weight ?? r.mw ?? r.mud_density),
						mud_salinity: optNum(r.mud_salinity ?? r.salinity),
						rmf: optNum(r.rmf),
						rmf_temp: optNum(r.rmf_temp ?? r.rmf_temp_c),
						bht: optNum(r.bht ?? r.bht_c),
						bht_depth: optNum(r.bht_depth),
						rm: optNum(r.rm),
						rm_temp: optNum(r.rm_temp ?? r.rm_temp_c),
						rmc: optNum(r.rmc),
						rmc_temp: optNum(r.rmc_temp ?? r.rmc_temp_c),
						filtrate_density: optNum(
							r.filtrate_density ?? r.obm_base_density ?? r.mud_filtrate_density
						),
						kcl_pct: optNum(r.kcl_pct ?? r.kcl),
						barite: optBool(r.barite)
					};
				})
				.filter((s) => Number.isFinite(s.top) && Number.isFinite(s.bottom) && s.bottom > s.top);
			wellData.holeSections = [...wellData.holeSections, ...mapped].sort(
				(a, b) => a.top - b.top
			);
		} else if (activeTab === 'tops') {
			const optTopTag = (v: any): string | null => {
				if (v === null || v === undefined) return null;
				const s = String(v).trim();
				return s && !['nan', 'none', 'null'].includes(s.toLowerCase()) ? s : null;
			};
			const mapped = pastedRows
				.map((r, i) => ({
					id: `top-${now}-${i}`,
					name: String(r.name || `Zone-${wellData.tops.length + i + 1}`).trim(),
					depth: Number(r.depth ?? 0),
					fault_block: optTopTag(r.fault_block ?? r.block ?? r.compartment),
					pressure_system: optTopTag(r.pressure_system ?? r.system)
				}))
				.filter((t) => Number.isFinite(t.depth));
			wellData.tops = [...wellData.tops, ...mapped].sort((a, b) => a.depth - b.depth);
		} else if (activeTab === 'fluids') {
			const byName = new Map(fluidSystems.map((f) => [f.name.toLowerCase(), f] as const));
			pastedRows.forEach((r, i) => {
				const name = String(r.name ?? r.pressure_system ?? r.system ?? '').trim();
				if (!name) return;
				byName.set(
					name.toLowerCase(),
					withFluidDerived(
						{
							name,
							formation_water_salinity_ppm: optNum(
								r.formation_water_salinity_ppm ?? r.salinity ?? r.water_salinity
							),
							rw_ref: optNum(r.rw_ref ?? r.rw),
							rw_ref_temp_c: optNum(r.rw_ref_temp_c ?? r.rw_temp_c ?? r.ref_temp_c),
							salinity_source: String(r.salinity_source ?? r.source ?? '').trim() || null,
							oil_api: optNum(r.oil_api ?? r.api),
							gor_scf_stb: optNum(r.gor_scf_stb ?? r.gor),
							gas_sg: optNum(r.gas_sg ?? r.gas_gravity)
						},
						`fs-${now}-${i}`
					)
				);
			});
			fluidSystems = [...byName.values()];
		} else if (activeTab === 'electrical') {
			const byName = new Map(electricalZones.map((e) => [e.zone_name.toLowerCase(), e] as const));
			pastedRows.forEach((r, i) => {
				const zname = String(r.zone_name ?? r.zone ?? r.name ?? '').trim();
				if (!zname) return;
				byName.set(
					zname.toLowerCase(),
					normalizeElecRow(
						{
							zone_name: zname,
							a: optNum(r.a),
							m_mode: String(r.m_mode ?? r.mode ?? '').trim() || null,
							m: optNum(r.m),
							m_slope: optNum(r.m_slope),
							m_intercept: optNum(r.m_intercept),
							n: optNum(r.n),
							m_source: String(r.m_source ?? '').trim() || null,
							n_source: String(r.n_source ?? '').trim() || null,
							exponent_basis: String(r.exponent_basis ?? r.basis ?? '').trim() || null,
							wettability: String(r.wettability ?? '').trim() || null,
							net_stress_psi: optNum(r.net_stress_psi ?? r.nobp),
							remarks: String(r.remarks ?? '').trim() || null
						},
						`ez-${now}-${i}`
					)
				);
			});
			electricalZones = [...byName.values()];
		} else if (activeTab === 'contacts') {
			const mapped = pastedRows
				.map((r, i) => {
					const t = String(r.type || r.name || 'OWC')
						.trim()
						.toUpperCase();
					return {
						id: `contact-${now}-${i}`,
						type: t,
						name: t,
						depth: Number(r.depth ?? 0)
					};
				})
				.filter((c) => Number.isFinite(c.depth));
			wellData.contacts = [...wellData.contacts, ...mapped];
		} else if (activeTab === 'perfs') {
			const mapped = pastedRows
				.map((r, i) => {
					const t = Number(r.top ?? r.depth);
					const b = Number(r.bottom ?? r.top ?? r.depth);
					return {
						id: `perf-${now}-${i}`,
						name: String(
							r.name || `PERF-${wellData.perforations.length + i + 1}`
						).trim(),
						top: Math.min(t, b),
						bottom: Math.max(t, b),
						description: String(r.description ?? '').trim(),
						...perfTestPayload(r)
					};
				})
				.filter((p) => Number.isFinite(p.top) && Number.isFinite(p.bottom));
			wellData.perforations = [...wellData.perforations, ...mapped].sort(
				(a, b) => a.top - b.top
			);
		} else if (activeTab === 'mud_gas') {
			const mapped = pastedRows
				.map((r, i) => {
					const d = optNum(r.depth ?? r.top ?? r.md);
					const b = optNum(r.depth_bottom ?? r.bottom ?? r.base);
					return {
						id: `mgp-${now}-${i}`,
						name: String(
							r.name ?? r.show_name ?? `Show-${wellData.mudGasPeaks.length + i + 1}`
						).trim(),
						depth: d ?? Number.NaN,
						depth_bottom: b,
						tgas: optNum(r.tgas ?? r.tg),
						c1: optNum(r.c1),
						c2: optNum(r.c2),
						c3: optNum(r.c3),
						ic4: optNum(r.ic4),
						nc4: optNum(r.nc4),
						c4: optNum(r.c4),
						ic5: optNum(r.ic5),
						nc5: optNum(r.nc5),
						c5: optNum(r.c5),
						remarks: String(r.remarks ?? r.remark ?? '').trim()
					};
				})
				.filter((p) => Number.isFinite(p.depth));
			wellData.mudGasPeaks = [...wellData.mudGasPeaks, ...mapped].sort(
				(a, b) => a.depth - b.depth
			);
		} else if (activeTab === 'core') {
			const mapped = pastedRows
				.map((r, i) => {
					let por =
						r.porosity !== null && r.porosity !== undefined ? Number(r.porosity) : null;
					if (por !== null && Number.isFinite(por) && por > 1.0) por /= 100.0;
					const perm =
						r.permeability !== null && r.permeability !== undefined
							? Number(r.permeability)
							: null;
					const gdRaw =
						r.grain_density ?? r.cgd ?? r.CGD ?? r.rhog ?? r.rhoma ?? r.RHOMA ?? null;
					const gd =
						gdRaw !== null && gdRaw !== undefined && Number.isFinite(Number(gdRaw))
							? Number(gdRaw)
							: null;
					const qvRaw = r.qv ?? r.QV ?? r.qv_core ?? r.QV_CORE ?? null;
					const qv =
						qvRaw !== null && qvRaw !== undefined && Number.isFinite(Number(qvRaw))
							? Number(qvRaw)
							: null;
					const optCoreNum = (v: unknown): number | null =>
						v !== null && v !== undefined && String(v).trim() !== '' && Number.isFinite(Number(v))
							? Number(v)
							: null;
					const mCore = optCoreNum(r.m ?? r.M ?? r.m_core ?? r.M_CORE);
					const nCore = optCoreNum(r.n ?? r.N ?? r.n_core ?? r.N_CORE);
					let swCore = optCoreNum(r.sw ?? r.SW ?? r.csw ?? r.CSW ?? r.sw_core ?? r.SW_CORE);
					if (swCore !== null && swCore > 1.0) swCore /= 100.0;
					const dryingRaw = r.drying_method ?? r.DRYING_METHOD ?? r.drying ?? null;
					const drying_method =
						dryingRaw !== null && dryingRaw !== undefined && String(dryingRaw).trim() !== ''
							? String(dryingRaw).trim()
							: null;
					const faciesRaw =
						r.facies ?? r.FACIES ?? r.lithofacies ?? r.geological_facies ?? null;
					const facies =
						faciesRaw !== null && faciesRaw !== undefined && String(faciesRaw).trim() !== ''
							? String(faciesRaw).trim()
							: null;
					return {
						sample_name: String(
							r.sample_name || `S-${wellData.coreSamples.length + i + 1}`
						).trim(),
						depth: Number(r.depth ?? 0),
						porosity: por,
						permeability: perm,
						grain_density: gd,
						qv,
						m: mCore,
						n: nCore,
						sw: swCore,
						drying_method,
						facies,
						rock_type: projectData.classifyRockType(por, perm)
					};
				})
				.filter((s) => Number.isFinite(s.depth));
			wellData.coreSamples = [...wellData.coreSamples, ...mapped];
		} else if (activeTab === 'scal') {
			const mapped = pastedRows
				.map((r, i) => {
					let por = r.porosity ?? r.cpore ?? r.CPORE ?? r.POR ?? r.por ?? null;
					if (por !== null && por !== undefined && Number.isFinite(Number(por))) {
						por = Number(por);
						if (por > 1.0) por /= 100.0;
					} else {
						por = null;
					}
					let perm = r.permeability ?? r.cperm ?? r.CPERM ?? r.PERM ?? r.perm ?? null;
					if (perm !== null && perm !== undefined && Number.isFinite(Number(perm))) {
						perm = Number(perm);
					} else {
						perm = null;
					}
					return {
						sample_name: String(
							r.sample_name || `S-${wellData.scalPc.length + i + 1}`
						).trim(),
						depth: Number(r.depth ?? 0),
						pc: Number(r.pc ?? 0),
						sw: Number(r.sw ?? 0),
						porosity: por,
						permeability: perm,
						rock_type: projectData.classifyRockType(por, perm),
						experiment_type: String(
							r.experiment_type || r.type || r.method || 'porous_plate'
						)
							.trim()
							.toLowerCase(),
						cycle: r.cycle || 'drainage'
					};
				})
				.filter((s) => Number.isFinite(s.pc) && Number.isFinite(s.sw));
			wellData.scalPc = [...wellData.scalPc, ...mapped];
		} else if (activeTab === 'scal_kr') {
			const mapped = pastedRows.map((r, i) => ({
				sample_name: String(r.sample_name || `KR-${wellData.scalKr.length + i + 1}`).trim(),
				depth: krNum(r.depth) ?? 0,
				process: String(r.process || r.cycle || 'drainage').trim().toLowerCase(),
				method: r.method ? String(r.method).trim().toLowerCase() : null,
				porosity: krNum(r.porosity ?? r.cpore ?? r.CPORE),
				permeability: krNum(r.permeability ?? r.cperm ?? r.CPERM),
				rock_type: null,
				sw: krNum(r.sw ?? r.Sw ?? r.SW),
				krw: krNum(r.krw ?? r.Krw ?? r.KRW),
				kro: krNum(r.kro ?? r.Kro ?? r.KRO)
			}));
			wellData.scalKr = [...wellData.scalKr, ...mapped];
		} else if (activeTab === 'pressure') {
			const mapped = pastedRows
				.map((r) => normalizePressureRow(r))
				.filter((p) => Number.isFinite(p.depth) && Number.isFinite(p.pressure));
			wellData.pressureTests = [...wellData.pressureTests, ...mapped].sort(
				(a, b) => a.depth - b.depth
			);
		} else if (activeTab === 'survey') {
			const mapped = pastedRows
				.map((r) => ({
					md: Number(r.md ?? r.depth ?? 0),
					inc: Number(r.inc ?? 0),
					azim: Number(r.azim ?? 0)
				}))
				.filter((s) => Number.isFinite(s.md));
			wellData.survey = [...wellData.survey, ...mapped].sort((a, b) => a.md - b.md);
			recomputeSurveyTrajectoryLocally();
		}
		await saveCurrentTab();
	}

	async function saveCurrentTab() {
		if (activeTab === 'fluids') {
			if (!workbench.projectId) return;
			isSaving = true;
			statusMsg = null;
			try {
				await saveFluidSystemsTab();
				statusMsg = 'Saved ✓';
			} catch (e: any) {
				statusMsg = e?.message || 'Save failed';
			} finally {
				isSaving = false;
			}
			return;
		}
		if (activeTab === 'electrical') {
			if (!workbench.projectId) return;
			isSaving = true;
			statusMsg = null;
			try {
				await saveElectricalZonesTab();
				statusMsg = 'Saved ✓';
			} catch (e: any) {
				statusMsg = e?.message || 'Save failed';
			} finally {
				isSaving = false;
			}
			return;
		}
		if (!workbench.projectId || !workbench.wellId) return;
		isSaving = true;
		statusMsg = null;
		try {
			if (activeTab === 'hole_sections') {
				wellData.holeSections = wellData.holeSections
					.filter(
						(s) => Number.isFinite(Number(s.top)) && Number.isFinite(Number(s.bottom))
					)
					.map((s, i) => {
						const t = Number(s.top);
						const b = Number(s.bottom);
						const bs = optNum(s.bit_size);
						const mtRaw = String(s.mud_type ?? '').trim().toUpperCase();
						const mt = mtRaw.startsWith('OB')
							? 'OBM'
							: mtRaw.startsWith('SB')
								? 'SBM'
								: mtRaw.startsWith('WB')
									? 'WBM'
									: mtRaw;
						return {
							id: s.id || `hs-${i}`,
							name:
								String(s.name || '').trim() ||
								(bs != null ? `${bs}" Section` : `Section-${i + 1}`),
							top: Math.min(t, b),
							bottom: Math.max(t, b),
							bit_size: bs,
							mud_type: mt,
							mud_weight: optNum(s.mud_weight),
							mud_salinity: optNum(s.mud_salinity),
							rmf: optNum(s.rmf),
							rmf_temp: optNum(s.rmf_temp),
							bht: optNum(s.bht),
							bht_depth: optNum(s.bht_depth),
							rm: optNum(s.rm),
							rm_temp: optNum(s.rm_temp),
							rmc: optNum(s.rmc),
							rmc_temp: optNum(s.rmc_temp),
							filtrate_density: optNum(s.filtrate_density),
							kcl_pct: optNum(s.kcl_pct),
							barite: optBool(s.barite)
						};
					})
					.filter((s) => s.bottom > s.top)
					.sort((a, b) => a.top - b.top);
				wellData.syncBitSizeCurveFromHoleSections();
				await saveAncillaryItems(
					workbench.projectId,
					workbench.wellId,
					'hole_sections',
					'hole_sections',
					wellData.holeSections.map((s) => ({
						name: s.name,
						top: s.top,
						bottom: s.bottom,
						bit_size: s.bit_size ?? null,
						mud_type: s.mud_type || '',
						mud_weight: s.mud_weight ?? null,
						mud_salinity: s.mud_salinity ?? null,
						rmf: s.rmf ?? null,
						rmf_temp: s.rmf_temp ?? null,
						bht: s.bht ?? null,
						bht_depth: s.bht_depth ?? null,
						rm: s.rm ?? null,
						rm_temp: s.rm_temp ?? null,
						rmc: s.rmc ?? null,
						rmc_temp: s.rmc_temp ?? null,
						filtrate_density: s.filtrate_density ?? null,
						kcl_pct: s.kcl_pct ?? null,
						barite: s.barite ?? null
					}))
				);
			} else if (activeTab === 'tops') {
				const normTag = (v: any): string | null => {
					if (v === null || v === undefined) return null;
					const s = String(v).trim();
					return s && !['nan', 'none', 'null'].includes(s.toLowerCase()) ? s : null;
				};
				wellData.tops = wellData.tops
					.map((t) => ({
						...t,
						name: String(t.name || '').trim(),
						depth: Number(t.depth),
						fault_block: normTag(t.fault_block),
						pressure_system: normTag(t.pressure_system)
					}))
					.filter((t) => t.name && Number.isFinite(t.depth))
					.sort((a, b) => a.depth - b.depth);
				await saveAncillaryItems(
					workbench.projectId,
					workbench.wellId,
					'formation_tops',
					'tops',
					wellData.tops.map((t) => ({
						name: t.name,
						depth: Number(t.depth),
						fault_block: t.fault_block ?? null,
						pressure_system: t.pressure_system ?? null
					}))
				);
				projectData.syncWellTopsInSummary(workbench.wellId, wellData.tops);
			} else if (activeTab === 'contacts') {
				await saveAncillaryItems(
					workbench.projectId,
					workbench.wellId,
					'fluid_contacts',
					'contacts',
					wellData.contacts.map((c) => ({
						name: c.type || c.name,
						contact_type: c.type || c.name,
						// depth from the UI is always TVDss; send as tvdss so the backend
						// stores it correctly, and also as depth (required field, same value).
						depth: Number(c.depth),
						tvdss: Number(c.depth)
					}))
				);
			} else if (activeTab === 'perfs') {
				// Re-assign a normalized copy so plots (reference-tracked deps) refresh after inline cell edits
				wellData.perforations = wellData.perforations
					.filter(
						(p) => Number.isFinite(Number(p.top)) && Number.isFinite(Number(p.bottom))
					)
					.map((p) => ({
						id: p.id,
						name: String(p.name || '').trim() || 'PERF',
						top: Math.min(Number(p.top), Number(p.bottom)),
						bottom: Math.max(Number(p.top), Number(p.bottom)),
						description: p.description ?? '',
						...perfTestPayload(p)
					}))
					.sort((a, b) => a.top - b.top);
				await saveAncillaryItems(
					workbench.projectId,
					workbench.wellId,
					'perforations',
					'perforations',
					wellData.perforations.map((p) => ({
						name: p.name,
						top: p.top,
						bottom: p.bottom,
						description: p.description ?? '',
						...perfTestPayload(p)
					}))
				);
				if (projectData.stickPlotResult) {
					void projectData.loadStickPlot(true);
				}
			} else if (activeTab === 'mud_gas') {
				wellData.mudGasPeaks = wellData.mudGasPeaks
					.filter((p) => Number.isFinite(Number(p.depth)))
					.map((p, idx) => {
						const d = Number(p.depth);
						const b = optNum(p.depth_bottom);
						return {
							id: p.id || `mgp-${idx}`,
							peak_id: p.peak_id ?? null,
							name: String(p.name || '').trim() || `Show-${idx + 1}`,
							depth: b !== null ? Math.min(d, b) : d,
							depth_bottom: b !== null ? Math.max(d, b) : null,
							tgas: optNum(p.tgas),
							c1: optNum(p.c1),
							c2: optNum(p.c2),
							c3: optNum(p.c3),
							ic4: optNum(p.ic4),
							nc4: optNum(p.nc4),
							c4: optNum(p.c4),
							ic5: optNum(p.ic5),
							nc5: optNum(p.nc5),
							c5: optNum(p.c5),
							remarks: String(p.remarks ?? '').trim()
						};
					})
					.sort((a, b) => a.depth - b.depth);
				await saveAncillaryItems(
					workbench.projectId,
					workbench.wellId,
					'mud_gas_peaks',
					'mud_gas_peaks',
					wellData.mudGasPeaks.map((p) => ({
						name: p.name,
						depth: p.depth,
						depth_bottom: p.depth_bottom ?? null,
						tgas: p.tgas ?? null,
						c1: p.c1 ?? null,
						c2: p.c2 ?? null,
						c3: p.c3 ?? null,
						ic4: p.ic4 ?? null,
						nc4: p.nc4 ?? null,
						c4: p.c4 ?? null,
						ic5: p.ic5 ?? null,
						nc5: p.nc5 ?? null,
						c5: p.c5 ?? null,
						remarks: p.remarks ?? ''
					}))
				);
			} else if (activeTab === 'core') {
				for (const r of wellData.coreSamples) {
					if (
						r.porosity !== null &&
						r.porosity !== undefined &&
						Number(r.porosity) > 1.0
					) {
						r.porosity = Number(r.porosity) / 100.0;
					}
					if (r.facies !== null && r.facies !== undefined) {
						const fTrim = String(r.facies).trim();
						r.facies = fTrim || null;
					}
					r.rock_type = projectData.classifyRockType(r.porosity, r.permeability);
				}
				wellData.syncCoreCurvesFromSamples();
				await saveAncillaryItems(
					workbench.projectId,
					workbench.wellId,
					'core_samples',
					'samples',
					wellData.coreSamples
				);
			} else if (activeTab === 'scal') {
				// Propagate shared depth, porosity, permeability, and experiment_type for same sample_name if user edited one row
				const depthBySample = new Map<string, number>();
				const cporeBySample = new Map<string, number | null>();
				const cpermBySample = new Map<string, number | null>();
				const expBySample = new Map<string, string>();
				for (const r of wellData.scalPc) {
					const sname = String(r.sample_name || '').trim();
					if (sname) {
						if (Number.isFinite(Number(r.depth)))
							depthBySample.set(sname, Number(r.depth));
						if (
							r.porosity !== null &&
							r.porosity !== undefined &&
							Number.isFinite(Number(r.porosity))
						) {
							let p = Number(r.porosity);
							if (p > 1.0) p /= 100.0;
							cporeBySample.set(sname, p);
						}
						if (
							r.permeability !== null &&
							r.permeability !== undefined &&
							Number.isFinite(Number(r.permeability))
						) {
							cpermBySample.set(sname, Number(r.permeability));
						}
						if (r.experiment_type) {
							expBySample.set(sname, String(r.experiment_type).trim().toLowerCase());
						}
					}
				}
				const normalizedScal = wellData.scalPc.map((r, i) => {
					const sname = String(r.sample_name || `S-${i + 1}`).trim();
					let por =
						r.porosity !== null &&
						r.porosity !== undefined &&
						Number.isFinite(Number(r.porosity))
							? Number(r.porosity)
							: (cporeBySample.get(sname) ?? null);
					if (por !== null && por > 1.0) por /= 100.0;
					const perm =
						r.permeability !== null &&
						r.permeability !== undefined &&
						Number.isFinite(Number(r.permeability))
							? Number(r.permeability)
							: (cpermBySample.get(sname) ?? null);
					return {
						sample_name: sname,
						depth: Number(r.depth ?? depthBySample.get(sname) ?? 0),
						pc: Number(r.pc ?? 0),
						sw: Number(r.sw ?? 0),
						porosity: por,
						permeability: perm,
						rock_type: projectData.classifyRockType(por, perm),
						experiment_type: String(
							expBySample.get(sname) || r.experiment_type || 'porous_plate'
						)
							.trim()
							.toLowerCase(),
						cycle: r.cycle || 'drainage'
					};
				});
				wellData.scalPc = normalizedScal;
				wellData.syncCoreCurvesFromSamples();
				await saveAncillaryItems(
					workbench.projectId,
					workbench.wellId,
					'scal_pc',
					'pc_data',
					normalizedScal
				);
				void projectData.ensureSwirrDataLoaded(true);
			} else if (activeTab === 'scal_kr') {
				const normalizedKr = normalizeKrRows(wellData.scalKr);
				wellData.scalKr = normalizedKr;
				const krRes = await saveAncillaryItems(
					workbench.projectId,
					workbench.wellId,
					'scal_kr',
					'kr_data',
					normalizedKr
				);
				wellData.applyScalKrResponse(krRes ?? {});
				void wellData.loadProjectScalKr(workbench.projectId);
			} else if (activeTab === 'pressure') {
				// Normalize (blank optional cells -> null) & drop rows missing depth/pressure
				wellData.pressureTests = wellData.pressureTests
					.map((r) => normalizePressureRow(r))
					.filter((p) => Number.isFinite(p.depth) && Number.isFinite(p.pressure))
					.sort((a, b) => a.depth - b.depth);
				await saveAncillaryItems(
					workbench.projectId,
					workbench.wellId,
					'pressure_tests',
					'tests',
					wellData.pressureTests
				);
			} else if (activeTab === 'survey') {
				surveyCalcError = null;
				recomputeSurveyTrajectoryLocally();
				await saveAncillaryItems(
					workbench.projectId,
					workbench.wellId,
					'well_surveys',
					'surveys',
					wellData.survey
				);
				if (wellData.survey.length > 0) {
					try {
						const tvdRes = await calculateSurveyTvd(workbench.projectId, workbench.wellId);
						applyAuthoritativeBackendTvd(tvdRes);
					} catch (tvdErr: any) {
						const msg = tvdErr?.message || 'Backend TVD calculation failed';
						surveyCalcError = `Survey rows saved, but authoritative TVD/TVDSS calculation failed: ${msg}`;
						throw new Error(surveyCalcError);
					}
				}
			}
			if (wellData.getPendingCascadingCurves('qaqc-env').length > 0) {
				await wellData.saveModuleComputed('qaqc-env', 'QAQC Curves Saved ✓');
			}
			statusMsg = 'Saved ✓';
			if (activeTab === 'scal' || activeTab === 'core') {
				projectData.shfResult = null;
				projectData.scalFitResult = null;
				projectData.swirrResultProjectId = null;
			}
			void projectData.refreshSummary(workbench.projectId);
			wellData.lastSavedMessage =
				activeTab === 'scal'
					? 'SCAL Pc Saved'
					: activeTab === 'scal_kr'
						? 'SCAL Kr Saved'
						: 'Ancillary Saved';
		} catch (e: any) {
			statusMsg = `Error: ${e?.message || 'Save failed'}`;
		} finally {
			isSaving = false;
		}
	}

	async function handleScalCellsChange(changes: GridCellChange[]) {
		for (const ch of changes) {
			const row = wellData.scalPc[ch.rowIndex];
			if (
				row &&
				['porosity', 'permeability', 'depth', 'sample_name', 'experiment_type'].includes(ch.key)
			) {
				const sname = String(row.sample_name || '').trim();
				if (sname) {
					const por =
						row.porosity !== null &&
						row.porosity !== undefined &&
						Number.isFinite(Number(row.porosity))
							? Number(row.porosity)
							: null;
					const normPor = por !== null ? (por > 1.0 ? por / 100.0 : por) : null;
					const perm =
						row.permeability !== null &&
						row.permeability !== undefined &&
						Number.isFinite(Number(row.permeability))
							? Number(row.permeability)
							: null;
					const depth = Number.isFinite(Number(row.depth)) ? Number(row.depth) : null;
					const expType = row.experiment_type
						? String(row.experiment_type).trim().toLowerCase()
						: null;

					for (const r of wellData.scalPc) {
						if (String(r.sample_name || '').trim() === sname) {
							if (ch.key === 'porosity') r.porosity = normPor;
							if (ch.key === 'permeability') r.permeability = perm;
							if (ch.key === 'depth' && depth !== null) r.depth = depth;
							if (ch.key === 'experiment_type' && expType) r.experiment_type = expType;
							r.rock_type = projectData.classifyRockType(r.porosity, r.permeability);
						}
					}
				}
			}
		}
		await saveCurrentTab();
	}

	let coreHasDescriptions = $derived(
		wellData.coreSamples.some((r: any) => String(r.description ?? '').trim() !== '')
	);
	let faciesApplyCount = $derived(
		(faciesPreview?.suggestions ?? []).filter((s: any) => s.apply).length
	);

	/** Ask the backend to parse descriptions; nothing is changed until the user applies. */
	async function previewAutoFacies() {
		if (!workbench.projectId || !workbench.wellId) return;
		faciesLoading = true;
		statusMsg = null;
		try {
			faciesPreview = await postJson(
				`/quick_pp/database/projects/${encodeURIComponent(String(workbench.projectId))}/core_samples/suggest_facies`,
				{
					samples: wellData.coreSamples.map((r: any) => ({
						well_name: workbench.wellId,
						sample_name: r.sample_name,
						depth: r.depth,
						description: r.description ?? null,
						facies: r.facies ?? null,
						porosity: r.porosity ?? null,
						permeability: r.permeability ?? null
					}))
				}
			);
		} catch (e: any) {
			faciesPreview = null;
			statusMsg = `Auto-facies error: ${e?.message || 'request failed'}`;
		} finally {
			faciesLoading = false;
		}
	}

	/** Write suggested facies into blank cells only, then save like any other cell edit. */
	async function applyAutoFacies() {
		const preview = faciesPreview;
		if (!preview) return;
		const bySuggestion = new Map<number, any>(preview.suggestions.map((s: any) => [s.index, s]));
		let applied = 0;
		wellData.coreSamples = wellData.coreSamples.map((r: any, i: number) => {
			const s = bySuggestion.get(i);
			const blank = r.facies === null || r.facies === undefined || String(r.facies).trim() === '';
			// Re-check the row is unchanged since the preview (same sample, still blank)
			if (!s || !s.apply || !s.facies || !blank || s.sample_name !== r.sample_name) return r;
			applied += 1;
			return { ...r, facies: s.facies };
		});
		if (preview.rank_map && Object.keys(preview.rank_map).length > 0) {
			projectData.faciesRankMap = { ...preview.rank_map, ...projectData.faciesRankMap };
		}
		faciesPreview = null;
		await saveCurrentTab();
		statusMsg = `Filled facies for ${applied} ${applied === 1 ? 'plug' : 'plugs'} ✓`;
	}

	async function handleCoreCellsChange(changes: GridCellChange[]) {
		const touched = new Set(changes.map((c) => c.rowIndex));
		for (const rowIndex of touched) {
			const row = wellData.coreSamples[rowIndex];
			if (row) {
				if (row.porosity !== null && row.porosity !== undefined && Number(row.porosity) > 1.0) {
					row.porosity = Number(row.porosity) / 100.0;
				}
				row.rock_type = projectData.classifyRockType(row.porosity, row.permeability);
			}
		}
		await saveCurrentTab();
	}

	let hdr = $derived(wellData.header || {});
	let storedDatumUnit = $derived(normalizeDepthUnit(hdr.datum_unit));
	let storedWaterDepthUnit = $derived(normalizeDepthUnit(hdr.water_depth_unit ?? hdr.datum_unit));
	let dUnit = $derived(depthDisplay.unit);
	let hdrRig = $derived(resolveHeaderRigDatum(hdr));
	let hdrSurf = $derived(resolveHeaderSurfaceAndWaterDepth(hdr));
	let hdrRigDisplay = $derived(
		convertDepthOrNull(hdrRig.value, storedDatumUnit, depthDisplay.unit)
	);
	let hdrWaterDepthDisplay = $derived(
		convertDepthOrNull(hdrSurf.waterDepth, storedWaterDepthUnit, depthDisplay.unit)
	);
	let hdrGlElevDisplay = $derived(
		convertDepthOrNull(hdrSurf.glElev, storedDatumUnit, depthDisplay.unit)
	);
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<!-- Collapsible Well Header & Metadata Panel -->
	<div class="shrink-0 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)]">
		<div
			class="flex h-7 items-center justify-between bg-[var(--bg-subtle)] px-2.5 text-[11px] select-none"
		>
			<button
				type="button"
				onclick={() => (showWellHeader = !showWellHeader)}
				class="flex min-w-0 flex-1 items-center gap-1.5 text-left font-bold text-[var(--text-primary)] hover:text-[var(--accent-primary)]"
			>
				<span class="text-[9px] text-[var(--text-muted)]">{showWellHeader ? '▼' : '▶'}</span>
				<span class="truncate">Well Header &amp; Metadata</span>
				<span
					class="mono-num truncate rounded-xs bg-[var(--bg-surface)] px-1.5 py-0.2 text-[9.5px] font-medium text-[var(--text-secondary)]"
				>
					{hdr.uwi ? `UWI: ${hdr.uwi}` : (workbench.wellId ?? '—')}
				</span>
			</button>
			<div class="flex shrink-0 items-center gap-1">
				<button
					type="button"
					onclick={() =>
						editingWellHeader ? (editingWellHeader = false) : openHeaderEditor()}
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-slate-200 hover:text-[var(--text-primary)]"
				>
					{editingWellHeader ? 'Cancel' : 'Edit Header'}
				</button>
			</div>
		</div>

		{#if showWellHeader}
			<div class="max-h-[42vh] overflow-y-auto px-2.5 py-2">
				{#if hdr.company || hdr.field || hdr.country || hdr.crs}
					<div class="mb-1.5 flex flex-wrap items-center gap-1 text-[10px]">
						{#if hdr.company}
							<span
								class="rounded-xs bg-blue-50 px-1.5 py-0.5 font-semibold text-blue-800"
							>
								{hdr.company}
							</span>
						{/if}
						{#if hdr.field}
							<span
								class="rounded-xs bg-indigo-50 px-1.5 py-0.5 font-semibold text-indigo-800"
							>
								{hdr.field}
							</span>
						{/if}
						{#if hdr.country}
							<span
								class="rounded-xs bg-emerald-50 px-1.5 py-0.5 font-semibold text-emerald-800"
							>
								{hdr.country}
							</span>
						{/if}
						{#if hdr.crs}
							<span
								class="rounded-xs bg-slate-100 px-1.5 py-0.5 font-mono text-[9.5px] text-[var(--text-secondary)]"
							>
								CRS: {hdr.crs}
							</span>
						{/if}
					</div>
				{/if}

				{#if !editingWellHeader}
					<div class="grid grid-cols-2 gap-1.5 text-[10.5px]">
						<div
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
						>
							<div class="text-[9.5px] text-[var(--text-muted)]">Well Name / UWI</div>
							<div
								class="truncate font-semibold text-[var(--text-primary)]"
								title={`${hdr.well_name || workbench.wellId || '—'} (${hdr.uwi || '—'})`}
							>
								{hdr.well_name || workbench.wellId || '—'}
								<span
									class="font-mono text-[10px] font-normal text-[var(--text-secondary)]"
								>
									({hdr.uwi || hdr.api || '—'})
								</span>
							</div>
						</div>
						<div
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
						>
							<div class="text-[9.5px] text-[var(--text-muted)]">Company / Operator</div>
							<div
								class="truncate font-semibold text-[var(--text-primary)]"
								title={hdr.company || '—'}
							>
								{hdr.company || '—'}
							</div>
						</div>
						<div
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
						>
							<div class="text-[9.5px] text-[var(--text-muted)]">Field / Block</div>
							<div
								class="truncate font-semibold text-[var(--text-primary)]"
								title={`${hdr.field || '—'}${hdr.location ? ` • ${hdr.location}` : ''}`}
							>
								{hdr.field || '—'}{hdr.location ? ` • ${hdr.location}` : ''}
							</div>
						</div>
						<div
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
						>
							<div class="text-[9.5px] text-[var(--text-muted)]">Country / Province</div>
							<div
								class="truncate font-semibold text-[var(--text-primary)]"
								title={`${hdr.country || '—'}${hdr.province ? ` (${hdr.province})` : ''}`}
							>
								{hdr.country || '—'}{hdr.province ? ` (${hdr.province})` : ''}
							</div>
						</div>
						<div
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
						>
							<div class="text-[9.5px] text-[var(--text-muted)]">Latitude</div>
							<div
								class="mono-num truncate font-semibold text-[var(--text-primary)]"
								title={hdr.latitude_raw || String(hdr.latitude ?? '—')}
							>
								{hdr.latitude != null ? `${Number(hdr.latitude).toFixed(6)}°` : '—'}
								{#if hdr.latitude_raw && hdr.latitude_raw !== String(hdr.latitude)}
									<span class="text-[9.5px] font-normal text-[var(--text-muted)]"
										>({hdr.latitude_raw})</span
									>
								{/if}
							</div>
						</div>
						<div
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
						>
							<div class="text-[9.5px] text-[var(--text-muted)]">Longitude</div>
							<div
								class="mono-num truncate font-semibold text-[var(--text-primary)]"
								title={hdr.longitude_raw || String(hdr.longitude ?? '—')}
							>
								{hdr.longitude != null ? `${Number(hdr.longitude).toFixed(6)}°` : '—'}
								{#if hdr.longitude_raw && hdr.longitude_raw !== String(hdr.longitude)}
									<span class="text-[9.5px] font-normal text-[var(--text-muted)]"
										>({hdr.longitude_raw})</span
									>
								{/if}
							</div>
						</div>
						{#if hdr.x_coord != null || hdr.y_coord != null}
							<div
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
							>
								<div class="text-[9.5px] text-[var(--text-muted)]">X / Easting</div>
								<div class="mono-num truncate font-semibold text-[var(--text-primary)]">
									{hdr.x_coord != null ? fmtNum(hdr.x_coord, 2) : '—'}
								</div>
							</div>
							<div
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
							>
								<div class="text-[9.5px] text-[var(--text-muted)]">Y / Northing</div>
								<div class="mono-num truncate font-semibold text-[var(--text-primary)]">
									{hdr.y_coord != null ? fmtNum(hdr.y_coord, 2) : '—'}
								</div>
							</div>
						{/if}
						<div
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
							title="Rig depth reference above Mean Sea Level (KB and DFE are equivalent for TVDSS = TVD − Datum and offshore air gap)"
						>
							<div class="text-[9.5px] text-[var(--text-muted)]">
								Rig Datum (KB / DFE above MSL)
							</div>
							<div class="mono-num truncate font-semibold text-[var(--text-primary)]">
								{#if hdrRigDisplay != null}
									{fmtNum(hdrRigDisplay, 2)} {dUnit}
									<span class="font-sans text-[9px] font-normal text-[var(--text-muted)]"
										>({hdrRig.source})</span
									>
								{:else}
									—
								{/if}
							</div>
						</div>
						<div
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
							title={hdrSurf.offshore
								? 'Offshore water depth from Mean Sea Level to seabed'
								: 'Onshore Ground Level elevation above Mean Sea Level'}
						>
							<div class="flex items-center justify-between text-[9.5px] text-[var(--text-muted)]">
								<span>
									{hdrSurf.offshore ? 'Water Depth (MSL → Seabed)' : 'Ground Level (above MSL)'}
								</span>
								<span
									class="rounded-2xs px-1 text-[8.5px] font-semibold {hdrSurf.offshore
										? 'bg-sky-50 text-sky-700'
										: 'bg-slate-100 text-slate-600'}"
								>
									{hdrSurf.offshore ? 'Offshore' : 'Onshore'}
								</span>
							</div>
							<div class="mono-num truncate font-semibold text-[var(--text-primary)]">
								{#if hdrSurf.offshore}
									WD: {hdrWaterDepthDisplay != null ? `${fmtNum(hdrWaterDepthDisplay, 2)} ${dUnit}` : '—'}
								{:else}
									GL: {hdrGlElevDisplay != null ? `${fmtNum(hdrGlElevDisplay, 2)} ${dUnit}` : '—'}
								{/if}
							</div>
						</div>
						<div
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
						>
							<div class="text-[9.5px] text-[var(--text-muted)]">Service Co. / Date</div>
							<div
								class="truncate font-semibold text-[var(--text-primary)]"
								title={`${hdr.service_company || '—'} • ${hdr.log_date || hdr.spud_date || '—'}`}
							>
								{hdr.service_company || '—'}
								{#if hdr.log_date || hdr.spud_date}
									<span class="font-normal text-[var(--text-secondary)]"
										>• {hdr.log_date || hdr.spud_date}</span
									>
								{/if}
							</div>
						</div>
						<div
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
							title={hdrSurf.offshore
								? 'Offshore seabed / mudline temperature boundary condition'
								: 'Onshore mean annual surface temperature boundary condition'}
						>
							<div class="text-[9.5px] text-[var(--text-muted)]">
								{hdrSurf.offshore ? 'Seabed Temp' : 'Surface Temp'}
							</div>
							<div class="mono-num truncate font-semibold text-[var(--text-primary)]">
								{#if hdrSurf.offshore}
									{hdr.seabed_temp_c != null ? `${hdr.seabed_temp_c} °C` : '4 °C (default)'}
								{:else}
									{hdr.surface_temp != null ? `${hdr.surface_temp} °C` : '—'}
								{/if}
							</div>
						</div>
					</div>

					{#if Array.isArray(hdr.curve_lineage) && hdr.curve_lineage.length > 0}
						<details class="mt-1.5 text-[10px] text-[var(--text-secondary)]">
							<summary
								class="cursor-pointer font-semibold hover:text-[var(--text-primary)]"
							>
								Imported LAS curve lineage ({hdr.curve_lineage.length})
							</summary>
							<div
								class="mt-1 max-h-32 space-y-0.5 overflow-y-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
							>
								{#each hdr.curve_lineage as entry}
									<div>
										{entry.filename}: {entry.source_mnemonic}{entry.source_unit
											? ` (${entry.source_unit})`
											: ''}
										→ {entry.stored_curve}{entry.raw_curve
											? ` (raw: ${entry.raw_curve})`
											: ''}
									</div>
								{/each}
							</div>
						</details>
					{/if}
					{#if (hdr.raw_well_header && Object.keys(hdr.raw_well_header).length > 0) || (hdr.raw_parameters && Object.keys(hdr.raw_parameters).length > 0)}
						<details class="mt-1.5 text-[10px] text-[var(--text-secondary)]">
							<summary
								class="cursor-pointer font-semibold hover:text-[var(--text-primary)]"
							>
								Raw LAS/DLIS Header Tags ({Object.keys(hdr.raw_well_header || {})
									.length} ~Well, {Object.keys(hdr.raw_parameters || {}).length} ~Parameter)
							</summary>
							<div
								class="mt-1 grid max-h-32 grid-cols-2 gap-x-2 gap-y-0.5 overflow-y-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 font-mono text-[9.5px]"
							>
								{#each Object.entries( { ...(hdr.raw_well_header || {}), ...(hdr.raw_parameters || {}) } ) as [rk, rv]}
									<div class="truncate" title={`${rk}: ${rv}`}>
										<span class="font-semibold text-[var(--text-secondary)]"
											>{rk}:</span
										>
										<span class="text-[var(--text-primary)]">{rv ?? '—'}</span>
									</div>
								{/each}
							</div>
						</details>
					{/if}
				{:else}
					<div
						class="space-y-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2 text-[10.5px]"
					>
						<div class="grid grid-cols-2 gap-1.5">
							<label class="flex flex-col gap-0.5">
								<span class="text-[9.5px] font-medium text-[var(--text-muted)]"
									>UWI / API</span
								>
								<input
									type="text"
									bind:value={headerDraft.uwi}
									class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
								/>
							</label>
							<label class="flex flex-col gap-0.5">
								<span class="text-[9.5px] font-medium text-[var(--text-muted)]"
									>Company / Operator</span
								>
								<input
									type="text"
									bind:value={headerDraft.company}
									class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
								/>
							</label>
							<label class="flex flex-col gap-0.5">
								<span class="text-[9.5px] font-medium text-[var(--text-muted)]"
									>Field</span
								>
								<input
									type="text"
									bind:value={headerDraft.field}
									class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
								/>
							</label>
							<label class="flex flex-col gap-0.5">
								<span class="text-[9.5px] font-medium text-[var(--text-muted)]"
									>Country</span
								>
								<input
									type="text"
									bind:value={headerDraft.country}
									class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
								/>
							</label>
							<label class="flex flex-col gap-0.5">
								<span class="text-[9.5px] font-medium text-[var(--text-muted)]"
									>Location / Block</span
								>
								<input
									type="text"
									bind:value={headerDraft.location}
									class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
								/>
							</label>
							<label class="flex flex-col gap-0.5">
								<span class="text-[9.5px] font-medium text-[var(--text-muted)]"
									>Province / State</span
								>
								<input
									type="text"
									bind:value={headerDraft.province}
									class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
								/>
							</label>
							<label class="flex flex-col gap-0.5">
								<span class="text-[9.5px] font-medium text-[var(--text-muted)]"
									>Latitude (°)</span
								>
								<input
									type="number"
									step="0.000001"
									bind:value={headerDraft.latitude}
									class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
								/>
							</label>
							<label class="flex flex-col gap-0.5">
								<span class="text-[9.5px] font-medium text-[var(--text-muted)]"
									>Longitude (°)</span
								>
								<input
									type="number"
									step="0.000001"
									bind:value={headerDraft.longitude}
									class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
								/>
							</label>
							<div class="col-span-2 flex items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1">
								<span class="text-[9.5px] font-semibold text-[var(--text-primary)]"
									>Well Setting &amp; Datum ({depthDisplay.unit})</span
								>
								<div class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
									<button
										type="button"
										onclick={() => {
											if (headerOffshoreMode) {
												headerOffshoreMode = false;
											}
										}}
										class="h-5 border-r border-[var(--border-hairline)] px-2 text-[9.5px] font-medium {!headerOffshoreMode
											? 'bg-blue-600 font-semibold text-white'
											: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
									>
										Onshore (GL)
									</button>
									<button
										type="button"
										onclick={() => {
											if (!headerOffshoreMode) {
												if (
													(headerDraft.water_depth == null || headerDraft.water_depth <= 0) &&
													headerDraft.gl_elev != null &&
													headerDraft.gl_elev !== 0
												) {
													headerDraft.water_depth = Math.abs(Number(headerDraft.gl_elev));
												}
												headerOffshoreMode = true;
											}
										}}
										class="h-5 px-2 text-[9.5px] font-medium {headerOffshoreMode
											? 'bg-blue-600 font-semibold text-white'
											: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
									>
										Offshore (Water Depth)
									</button>
								</div>
							</div>
							<label class="flex flex-col gap-0.5">
								<span
									class="text-[9.5px] font-medium text-[var(--text-muted)]"
									title="Rig reference above Mean Sea Level (KB / RKB / DFE; offshore air gap)"
								>
									KB / DFE above MSL ({depthDisplay.unit})
								</span>
								<input
									type="number"
									step="0.1"
									bind:value={headerRigDatumVal}
									placeholder="e.g. 25"
									class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
								/>
							</label>
							{#if headerOffshoreMode}
								<label class="flex flex-col gap-0.5">
									<span
										class="text-[9.5px] font-medium text-[var(--text-muted)]"
										title="Water column depth from Mean Sea Level down to seabed"
									>
										Water Depth ({depthDisplay.unit})
									</span>
									<input
										type="number"
										min="0"
										step="0.1"
										bind:value={headerDraft.water_depth}
										placeholder="MSL to Seabed"
										class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
									/>
								</label>
							{:else}
								<label class="flex flex-col gap-0.5">
									<span
										class="text-[9.5px] font-medium text-[var(--text-muted)]"
										title="Ground Level elevation above Mean Sea Level"
									>
										Ground Level — GL ({depthDisplay.unit})
									</span>
									<input
										type="number"
										step="0.1"
										bind:value={headerDraft.gl_elev}
										placeholder="Above MSL"
										class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
									/>
								</label>
							{/if}
							<label class="flex flex-col gap-0.5">
								<span class="text-[9.5px] font-medium text-[var(--text-muted)]"
									>Service Company</span
								>
								<input
									type="text"
									bind:value={headerDraft.service_company}
									class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
								/>
							</label>
							<label class="flex flex-col gap-0.5">
								<span class="text-[9.5px] font-medium text-[var(--text-muted)]"
									>Log Date</span
								>
								<input
									type="text"
									bind:value={headerDraft.log_date}
									class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
								/>
							</label>
							{#if headerOffshoreMode}
								<label class="col-span-2 flex flex-col gap-0.5">
									<span
										class="text-[9.5px] font-medium text-[var(--text-muted)]"
										title="Offshore seabed / mudline temperature (°C) anchoring the geothermal profile"
									>
										Seabed Temperature (°C)
									</span>
									<input
										type="number"
										step="0.5"
										bind:value={headerDraft.seabed_temp_c}
										placeholder="e.g. 4.0"
										class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
									/>
								</label>
							{:else}
								<label class="col-span-2 flex flex-col gap-0.5">
									<span
										class="text-[9.5px] font-medium text-[var(--text-muted)]"
										title="Onshore mean surface temperature (°C) anchoring the geothermal profile"
									>
										Surface Temperature (°C)
									</span>
									<input
										type="number"
										step="0.5"
										bind:value={headerDraft.surface_temp}
										placeholder="e.g. 20.0"
										class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
									/>
								</label>
							{/if}
						</div>
						<div class="flex justify-end gap-1.5 pt-1">
							<button
								type="button"
								onclick={() => (editingWellHeader = false)}
								class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[10.5px] font-medium text-[var(--text-secondary)]"
							>
								Cancel
							</button>
							<button
								type="button"
								disabled={savingWellHeader}
								onclick={saveHeaderDraft}
								class="h-6 rounded-xs bg-[var(--accent-primary)] px-2.5 text-[10.5px] font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
							>
								{savingWellHeader ? 'Saving...' : 'Save Header'}
							</button>
						</div>
					</div>
				{/if}
			</div>
		{/if}
	</div>

	<!-- Sub-navigation Tabs (3-row 3-col grid across all 9 ancillary tables) -->
	<div
		class="grid shrink-0 grid-cols-3 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[10px] font-semibold"
	>
		{#each [['hole_sections', `Hole (${wellData.holeSections.length})`], ['tops', `Tops (${wellData.tops.length})`], ['fluids', `Fluids (${fluidSystems.length})`], ['electrical', `Elec (${electricalZones.filter((e) => e.m != null || e.n != null || e.m_mode != null || e.a != null).length}/${electricalZones.length})`], ['contacts', `Contacts (${wellData.contacts.length})`], ['perfs', `Perfs (${wellData.perforations.length})`], ['mud_gas', `Mud Gas (${wellData.mudGasPeaks.length})`], ['core', `RCA (${wellData.coreSamples.length})`], ['scal', `SCAL (${wellData.scalPc.length})`], ['scal_kr', `Kr (${wellData.scalKr.length})`], ['pressure', `Press (${wellData.pressureTests.length})`], ['survey', `Survey (${wellData.survey.length})`]] as [key, lbl]}
			<button
				type="button"
				onclick={() => setActiveTab(key as AncillaryTab)}
				class="h-6.5 truncate border-r border-b border-[var(--border-hairline)] px-1 transition-colors [&:nth-child(3n)]:border-r-0 [&:nth-child(n+10)]:border-b-0 {activeTab ===
				key
					? 'bg-[var(--bg-surface)] font-bold text-[var(--accent-primary)] shadow-[inset_0_-2px_0_var(--accent-primary)]'
					: 'text-[var(--text-secondary)] hover:bg-slate-200/60'}"
				title={key === 'hole_sections'
					? 'Hole Sections & Mud Program (Bit Size, Mud Type, Mud Weight, Salinity, Rmf)'
					: key === 'fluids'
						? 'Project-level fluid properties per Pressure System (Water Salinity, Oil API, GOR, Gas SG). Shared by all wells; tops link via their Pressure System.'
					: key === 'mud_gas'
						? 'Discrete Mud-Gas Peaks / Shows transcribed from PDF mud logs (Depth, TG, C1–C5)'
						: key === 'core'
							? 'Routine Core Analysis (CPORE, CPERM, CGD, Facies)'
							: key === 'scal'
								? 'SCAL Capillary Pressure (Multiple Pc & Sw pairs per sample/depth)'
								: key === 'scal_kr'
									? 'SCAL measured relative permeability (Sw, krw, kro per sample; drainage/imbibition, test method)'
									: key === 'perfs'
									? 'Perforation intervals (Name, Top, Bottom, Description)'
									: key === 'pressure'
										? 'Formation pressure tests (Depth, Pressure, Mobility, Permeability, Temperature, Remarks)'
										: lbl}
			>
				{lbl}
			</button>
		{/each}
	</div>

	<!-- Quick Add Bar -->
	<div
		class="flex items-center gap-1 overflow-x-auto border-b border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
	>
		{#if activeTab === 'hole_sections'}
			<input
				type="text"
				placeholder='Section (e.g. 8.5" Res)'
				bind:value={newName}
				class="h-6 w-24 min-w-0 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Top"
				title="Section Top MD ({depthDisplay.unit})"
				bind:value={newHoleTop}
				class="mono-num h-6 w-20 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Bottom"
				title="Section Bottom MD ({depthDisplay.unit})"
				bind:value={newHoleBottom}
				class="mono-num h-6 w-20 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-right text-xs"
			/>
			<input
				type="number"
				step="0.125"
				placeholder="Bit (in)"
				title="Bit Size (inches)"
				bind:value={newHoleBitSize}
				class="mono-num h-6 w-16 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<select
				bind:value={newHoleMudType}
				title="Mud System (WBM / OBM / SBM)"
				class="h-6 w-16 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-xs"
			>
				<option value="WBM">WBM</option>
				<option value="OBM">OBM</option>
				<option value="SBM">SBM</option>
			</select>
			<input
				type="number"
				step="0.1"
				placeholder="MW (ppg)"
				title="Mud Weight (ppg)"
				bind:value={newHoleMudWeight}
				class="mono-num h-6 w-16 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="0.5"
				placeholder="BHT °C"
				title="Bottom-Hole Temperature (°C)"
				bind:value={newHoleBht}
				class="mono-num h-6 w-16 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			{#if newHoleMudType === 'WBM'}
				<input
					type="number"
					step="1000"
					placeholder="Sal (ppm)"
					title="Mud Filtrate Salinity (ppm)"
					bind:value={newHoleSalinity}
					class="mono-num h-6 w-20 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
				/>
				<input
					type="number"
					step="0.01"
					placeholder="Rmf"
					title="Mud Filtrate Resistivity Rmf (ohm.m)"
					bind:value={newHoleRmf}
					oninput={handleNewHoleRmfInput}
					class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
				/>
				<input
					type="number"
					step="1"
					placeholder="T°C"
					title="Rmf Measurement Temp (°C)"
					bind:value={newHoleRmfTemp}
					oninput={handleNewHoleRmfInput}
					class="mono-num h-6 w-12 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
				/>
				<input
					type="number"
					step="0.5"
					min="0"
					max="30"
					placeholder="KCl%"
					title="Mud KCl concentration (% by weight)"
					bind:value={newHoleKclPct}
					class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
				/>
			{:else}
				<input
					type="number"
					step="0.01"
					min="0.6"
					max="1.5"
					placeholder="Filt ρ"
					title="OBM / SBM Base Oil Filtrate Density (g/cc)"
					bind:value={newHoleFiltDen}
					class="mono-num h-6 w-16 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
				/>
			{/if}
			<label
				class="flex h-6 shrink-0 cursor-pointer items-center gap-1 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-[10px] font-medium text-[var(--text-secondary)]"
				title="Check if barite-weighted mud (invalidates PEF log)"
			>
				<input
					type="checkbox"
					bind:checked={newHoleBarite}
					class="h-3 w-3 accent-amber-600"
				/>
				<span>Barite</span>
			</label>
		{:else if activeTab === 'tops'}
			<input
				type="text"
				placeholder="Top Name (e.g. Hugin)"
				bind:value={newName}
				class="h-6 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Depth"
				aria-label="Depth ({depthDisplay.unit})"
				title="Depth ({depthDisplay.unit})"
				bind:value={newDepth}
				class="mono-num h-6 w-20 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-right text-xs"
			/>
			<input
				type="text"
				list="qpp-top-blocks-datalist"
				placeholder="Block (opt)"
				title="Optional Fault Block / Compartment"
				bind:value={newTopBlock}
				class="h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
			<input
				type="text"
				list="qpp-top-systems-datalist"
				placeholder="System (opt)"
				title="Optional Pressure System"
				bind:value={newTopSystem}
				class="h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
			<datalist id="qpp-top-blocks-datalist">
				{#each projectData.allBlocks as blk (blk)}
					<option value={blk}></option>
				{/each}
			</datalist>
			<datalist id="qpp-top-systems-datalist">
				{#each pressureSystemOptions as sys (sys)}
					<option value={sys}></option>
				{/each}
			</datalist>
		{:else if activeTab === 'fluids'}
			<input
				type="text"
				list="qpp-fluid-systems-datalist"
				placeholder="Pressure System"
				title="Pressure System name (matches the System column on Tops)"
				bind:value={newFluidName}
				class="h-6 w-24 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
			<input
				type="number"
				step="any"
				min="0"
				placeholder="Sal. ppm"
				title="Formation water salinity (ppm NaCl eq.). Drives Rw, brine density and the water gradient."
				bind:value={newFluidSalinity}
				class="mono-num h-6 w-20 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="API"
				title="Oil API gravity (oil leg only)"
				bind:value={newFluidApi}
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				min="0"
				placeholder="GOR"
				title="Solution GOR (scf/stb, oil leg only). Blank = dead oil."
				bind:value={newFluidGor}
				class="mono-num h-6 w-16 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				min="0"
				placeholder="Gas SG"
				title="Gas specific gravity (air = 1, gas leg only)"
				bind:value={newFluidGasSg}
				class="mono-num h-6 w-16 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<datalist id="qpp-fluid-systems-datalist">
				{#each pressureSystemOptions as sys (sys)}
					<option value={sys}></option>
				{/each}
			</datalist>
		{:else if activeTab === 'electrical'}
			<input
				type="text"
				list="qpp-electrical-zones-datalist"
				placeholder="Zone (Top)"
				title="Stratigraphic zone name matching Formation Tops"
				bind:value={newElecZone}
				class="h-6 w-24 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
			<input
				type="number"
				step="0.05"
				min="0.4"
				max="2.5"
				placeholder="a"
				title="Tortuosity factor a (default 1.0)"
				bind:value={newElecA}
				class="mono-num h-6 w-12 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<select
				bind:value={newElecMMode}
				title="Cementation exponent m mode"
				class="h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-[11px]"
			>
				<option value="">m Mode...</option>
				<option value="constant">constant</option>
				<option value="sethi">sethi</option>
				<option value="unconsolidated">unconsolidated</option>
				<option value="byrnes_cluff">byrnes_cluff</option>
				<option value="borai">borai</option>
				<option value="shell_lucia">shell_lucia</option>
				<option value="nugent">nugent (PHIS)</option>
				<option value="lucia_vug">lucia_vug</option>
				<option value="rasmus">rasmus (PHIS)</option>
				<option value="calibrated">calibrated</option>
				<option value="curve">curve (M_LOG)</option>
			</select>
			<input
				type="number"
				step="0.02"
				min="1.0"
				max="3.5"
				placeholder="m"
				title="Cementation exponent m"
				bind:value={newElecM}
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="0.02"
				min="1.0"
				max="4.5"
				placeholder="n"
				title="Saturation exponent n"
				bind:value={newElecN}
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<datalist id="qpp-electrical-zones-datalist">
				{#each electricalZoneOptions as z (z)}
					<option value={z}></option>
				{/each}
			</datalist>
		{:else if activeTab === 'contacts'}
			<input
				type="text"
				placeholder="OWC / GOC / FWL"
				bind:value={newName}
				class="h-6 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Depth"
				aria-label="Depth ({depthDisplay.unit})"
				title="Depth ({depthDisplay.unit})"
				bind:value={newDepth}
				class="mono-num h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-right text-xs"
			/>
		{:else if activeTab === 'perfs'}
			<input
				type="text"
				placeholder="Name"
				bind:value={newName}
				class="h-6 w-20 min-w-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Top"
				title="Perforation Top MD ({depthDisplay.unit})"
				bind:value={newPerfTop}
				class="mono-num h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Bottom"
				title="Perforation Bottom MD ({depthDisplay.unit})"
				bind:value={newPerfBottom}
				class="mono-num h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-right text-xs"
			/>
			<input
				type="text"
				placeholder="Description"
				bind:value={newPerfDesc}
				class="h-6 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
		{:else if activeTab === 'mud_gas'}
			<input
				type="text"
				placeholder="Show"
				bind:value={newName}
				class="h-6 w-16 min-w-0 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Depth"
				title="Peak or Top MD ({depthDisplay.unit})"
				bind:value={newDepth}
				class="mono-num h-6 w-18 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Bot"
				title="Optional Interval Bottom MD ({depthDisplay.unit})"
				bind:value={newGasBottom}
				class="mono-num h-6 w-16 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="TG"
				title="Total Gas (ppm, optional)"
				bind:value={newGasTg}
				class="mono-num h-6 w-16 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="C1"
				title="Methane C1 (ppm)"
				bind:value={newGasC1}
				class="mono-num h-6 w-16 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="C2"
				title="Ethane C2 (ppm)"
				bind:value={newGasC2}
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="C3"
				title="Propane C3 (ppm)"
				bind:value={newGasC3}
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			{#if showSplitGasIsomers}
				<input
					type="number"
					step="any"
					placeholder="iC4"
					bind:value={newGasIc4}
					class="mono-num h-6 w-13 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
				/>
				<input
					type="number"
					step="any"
					placeholder="nC4"
					bind:value={newGasNc4}
					class="mono-num h-6 w-13 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
				/>
				<input
					type="number"
					step="any"
					placeholder="iC5"
					bind:value={newGasIc5}
					class="mono-num h-6 w-13 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
				/>
				<input
					type="number"
					step="any"
					placeholder="nC5"
					bind:value={newGasNc5}
					class="mono-num h-6 w-13 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
				/>
			{:else}
				<input
					type="number"
					step="any"
					placeholder="C4"
					title="Total Butanes C4 (ppm)"
					bind:value={newGasC4}
					class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
				/>
				<input
					type="number"
					step="any"
					placeholder="C5"
					title="Total Pentanes C5 (ppm)"
					bind:value={newGasC5}
					class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
				/>
			{/if}
		{:else if activeTab === 'core'}
			<input
				type="text"
				placeholder="Sample"
				bind:value={newName}
				class="h-6 w-16 min-w-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Depth"
				title="Sample Depth ({depthDisplay.unit})"
				bind:value={newDepth}
				class="mono-num h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="CPORE"
				bind:value={newVal1}
				class="mono-num h-6 w-16 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="CPERM"
				bind:value={newVal2}
				class="mono-num h-6 w-16 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="text"
				placeholder="Facies"
				title="Geological Facies (optional)"
				bind:value={newCoreFacies}
				class="h-6 min-w-[72px] flex-1 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
		{:else if activeTab === 'scal'}
			<input
				type="text"
				placeholder="Sample"
				bind:value={newName}
				title="Sample Name (enter manually; stays sticky for multiple Pc-Sw pairs)"
				class="h-6 w-16 min-w-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Depth"
				bind:value={newDepth}
				title="Sample Depth ({depthDisplay.unit})"
				class="mono-num h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-right text-xs"
			/>
			<select
				bind:value={newScalExpType}
				title="Experiment Type (Method)"
				class="h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-xs text-[var(--text-primary)]"
			>
				<option value="porous_plate">Porous Plate</option>
				<option value="micp">MICP</option>
				<option value="centrifuge">Centrifuge</option>
				<option value="oil_brine">Water-Oil</option>
			</select>
			<input
				type="number"
				step="any"
				min="0"
				max="1"
				placeholder="CPORE"
				bind:value={newScalCpore}
				title="Core Porosity CPORE (v/v or %)"
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				min="0"
				placeholder="CPERM"
				bind:value={newScalCperm}
				title="Core Permeability CPERM (mD)"
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Pc"
				bind:value={newScalPc}
				title="Capillary Pressure Pc (psi)"
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				min="0"
				max="1"
				placeholder="Sw"
				bind:value={newScalSw}
				title="Water Saturation Sw (v/v)"
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
		{:else if activeTab === 'scal_kr'}
			<input
				type="text"
				placeholder="Sample"
				bind:value={newName}
				title="Sample Name (stays sticky for multiple Sw points)"
				class="h-6 w-16 min-w-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Depth"
				bind:value={newDepth}
				title="Sample Depth ({depthDisplay.unit})"
				class="mono-num h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-right text-xs"
			/>
			<select
				bind:value={newKrProcess}
				title="Displacement process"
				class="h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-xs text-[var(--text-primary)]"
			>
				<option value="drainage">Drainage</option>
				<option value="imbibition">Imbibition</option>
			</select>
			<select
				bind:value={newKrMethod}
				title="Test method"
				class="h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-xs text-[var(--text-primary)]"
			>
				<option value="">Method…</option>
				<option value="steady_state">Steady-state</option>
				<option value="unsteady_state">Unsteady-state</option>
				<option value="centrifuge">Centrifuge</option>
			</select>
			<input
				type="number"
				step="any"
				min="0"
				max="1"
				placeholder="CPORE"
				bind:value={newScalCpore}
				title="Core Porosity CPORE (v/v or %)"
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				min="0"
				placeholder="CPERM"
				bind:value={newScalCperm}
				title="Core Permeability CPERM (mD)"
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				min="0"
				max="1"
				placeholder="Sw"
				bind:value={newKrSw}
				title="Water Saturation Sw (v/v)"
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				min="0"
				max="1"
				placeholder="krw"
				bind:value={newKrKrw}
				title="Water relative permeability krw (fraction)"
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				min="0"
				max="1"
				placeholder="kro"
				bind:value={newKrKro}
				title="Oil relative permeability kro (fraction)"
				class="mono-num h-6 w-14 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
		{:else if activeTab === 'pressure'}
			<input
				type="number"
				step="any"
				placeholder="Depth"
				title="Test Depth MD ({depthDisplay.unit})"
				bind:value={newDepth}
				class="mono-num h-6 w-24 min-w-0 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Press"
				title="Formation Pressure (psi)"
				bind:value={newVal2}
				class="mono-num h-6 w-18 min-w-0 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Mob"
				title="Drawdown Mobility (mD/cP) — optional"
				bind:value={newPressMob}
				class="mono-num h-6 w-12 min-w-0 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Perm"
				title="Permeability (mD) — optional"
				bind:value={newPressPerm}
				class="mono-num h-6 w-12 min-w-0 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Temp"
				title="Temperature (degC) — optional"
				bind:value={newPressTemp}
				class="mono-num h-6 w-12 min-w-0 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="text"
				placeholder="Remarks"
				title="Remarks (e.g. Valid, Tight, Supercharged, Lost seal)"
				bind:value={newPressRemarks}
				class="h-6 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-xs"
			/>
		{:else if activeTab === 'survey'}
			<input
				type="number"
				step="any"
				placeholder="Depth / MD"
				title="Depth / MD ({depthDisplay.unit})"
				bind:value={newDepth}
				class="mono-num h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Inc"
				title="Inclination (deg)"
				bind:value={newVal1}
				class="mono-num h-6 w-16 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Azim"
				title="Azimuth (deg)"
				bind:value={newVal2}
				class="mono-num h-6 flex-1 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
		{:else}
			<input
				type="number"
				step="any"
				placeholder="Depth / MD"
				title="Depth / MD ({depthDisplay.unit})"
				bind:value={newDepth}
				class="mono-num h-6 w-24 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-white px-1.5 text-right text-xs"
			/>
			<input
				type="number"
				step="any"
				placeholder="Azim"
				title="Azimuth (deg)"
				bind:value={newVal2}
				class="mono-num h-6 flex-1 rounded-sm border border-[var(--border-hairline)] bg-white px-1 text-right text-xs"
			/>
		{/if}
		{#if activeTab !== 'fluids'}
			<span class="text-[10px] text-[var(--text-muted)]">{depthDisplay.unit}</span>
		{/if}
		<button
			type="button"
			onclick={addQuickRow}
			class="h-6 shrink-0 rounded-sm bg-[var(--accent-primary)] px-2 text-[11px] font-semibold text-white hover:bg-blue-700"
		>
			+ Add
		</button>
	</div>

	{#if activeTab === 'core'}
		<div
			class="flex shrink-0 flex-wrap items-center gap-1.5 border-b border-[var(--border-hairline)] bg-[var(--bg-app,#f8fafc)] px-2 py-1 text-[10px]"
		>
			<span class="font-medium text-[var(--text-secondary)]">Facies from description</span>
			<button
				type="button"
				onclick={previewAutoFacies}
				disabled={faciesLoading || !coreHasDescriptions}
				title={coreHasDescriptions
					? 'Group plugs into quality-ordered facies from the Description column (blank Facies cells only)'
					: 'No descriptions found. Import or paste lithological descriptions first.'}
				class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-semibold text-[var(--accent-primary)] hover:bg-blue-50 disabled:cursor-not-allowed disabled:opacity-50"
			>
				{faciesLoading ? 'Parsing…' : 'Auto-fill facies…'}
			</button>
			{#if faciesPreview}
				<span class="text-[var(--text-muted)]">
					{faciesPreview.n_with_description} described · {faciesPreview.n_unclassified} unrecognised ·
					{faciesApplyCount} to fill
				</span>
				<button
					type="button"
					onclick={applyAutoFacies}
					disabled={faciesApplyCount === 0}
					class="h-5 rounded-xs bg-[var(--accent-primary)] px-1.5 text-[10px] font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
				>
					Apply to {faciesApplyCount} blank {faciesApplyCount === 1 ? 'plug' : 'plugs'}
				</button>
				<button
					type="button"
					onclick={() => (faciesPreview = null)}
					class="h-5 rounded-xs border border-[var(--border-hairline)] px-1.5 text-[10px] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
				>
					Cancel
				</button>
			{:else}
				<span class="text-[var(--text-muted)]">
					Groups plugs into up to 10 quality-ordered facies; fills blank Facies cells only, edit freely afterwards.
				</span>
			{/if}
		</div>
		{#if faciesPreview}
			<div
				class="max-h-52 shrink-0 overflow-auto border-b border-[var(--border-hairline)] bg-white text-[10px]"
			>
				<table class="w-full border-collapse">
					<thead class="sticky top-0 bg-[var(--bg-subtle)] text-left text-[var(--text-muted)]">
						<tr>
							<th class="px-1.5 py-0.5 font-semibold" title="Quality rank from rule order (1 = best)">Rank</th>
							<th class="px-1.5 py-0.5 font-semibold">Facies group</th>
							<th class="px-1.5 py-0.5 text-right font-semibold">Plugs</th>
							<th class="px-1.5 py-0.5 text-right font-semibold">To fill</th>
							<th class="px-1.5 py-0.5 text-right font-semibold">Median φ</th>
							<th class="px-1.5 py-0.5 text-right font-semibold">Median k (mD)</th>
							<th class="px-1.5 py-0.5 font-semibold">Descriptions in this group</th>
						</tr>
					</thead>
					<tbody>
						{#each faciesPreview.summary as g (g.facies)}
							<tr class="border-t border-[var(--border-hairline)] align-top">
								<td class="mono-num px-1.5 py-0.5 text-[var(--text-muted)]">{g.rank ?? '–'}</td>
								<td class="px-1.5 py-0.5 font-medium text-[var(--text-primary)]">{g.facies}</td>
								<td class="mono-num px-1.5 py-0.5 text-right">{g.count}</td>
								<td class="mono-num px-1.5 py-0.5 text-right">{g.n_fill}</td>
								<td class="mono-num px-1.5 py-0.5 text-right">
									{g.median_porosity !== null ? g.median_porosity.toFixed(3) : '–'}
								</td>
								<td class="mono-num px-1.5 py-0.5 text-right">
									{g.median_permeability !== null ? Number(g.median_permeability).toPrecision(3) : '–'}
								</td>
								<td class="px-1.5 py-0.5 text-[var(--text-secondary)]">
									{g.details.map((d: any) => `${d.detail} ×${d.count}`).join(' · ')}{g.n_details >
									g.details.length
										? ` · +${g.n_details - g.details.length} more`
										: ''}
								</td>
							</tr>
						{/each}
					</tbody>
				</table>
				{#each faciesPreview.warnings ?? [] as w (w)}
					<div class="border-t border-amber-200 bg-amber-50 px-1.5 py-0.5 text-amber-800">⚠ {w}</div>
				{/each}
			</div>
		{/if}
	{/if}

	{#if activeTab === 'perfs'}
		<div
			class="flex shrink-0 flex-wrap items-center justify-between gap-1.5 border-b border-[var(--border-hairline)] bg-[var(--bg-app,#f8fafc)] px-2 py-1 text-[10px]"
		>
			<label class="inline-flex cursor-pointer items-center gap-1.5 font-medium text-[var(--text-secondary)]">
				<input
					type="checkbox"
					bind:checked={showExtendedPerfCols}
					class="h-3 w-3 rounded-xs border-[var(--border-hairline)] accent-[var(--accent-primary)]"
				/>
				<span>DST inputs (date, quality, k, h, rates, pressures, PVT, rw, re, skin)</span>
			</label>
			<span class="text-[var(--text-muted)]">
				Units: stb/d, Mscf/d, psi, cP, rb/stb, {depthDisplay.unit}, mD, {khUnitLabel(depthDisplay.unit)}. Without kh, oil rate + Pwf + P avg + μ + B + rw + re gives a screening kh.
			</span>
		</div>
		{#if perfGroups.commingledGroups.length > 0}
			<div
				class="flex shrink-0 flex-wrap items-center justify-between gap-1.5 border-b border-blue-200/80 bg-blue-50/60 px-2 py-1 text-[10px] text-blue-950"
			>
				<div class="flex flex-wrap items-center gap-1">
					<span class="font-semibold text-blue-900">Commingled DSTs:</span>
					{#each perfGroups.commingledGroups as grp (grp.name)}
						<span
							class="mono-num inline-flex items-center gap-1 rounded-2xs border border-blue-200 bg-white/80 px-1.5 py-0 text-[9.5px] font-medium text-blue-900"
							title={`Evaluated as one commingled DST over the union of ${grp.intervalCount} selective perf intervals`}
						>
							<span class="font-semibold">{grp.name}</span>
							<span class="text-blue-700">
								({grp.intervalCount} perfs · {fmtNum(depthFromMeters(grp.perforatedThicknessM, depthDisplay.unit), 1)} {depthDisplay.unit})
							</span>
						</span>
					{/each}
				</div>
				<span class="text-[9.5px] text-blue-800/90">
					Same Name = tested together (enter Test/Fluid/kh once per group).
				</span>
			</div>
		{/if}
		{#if perfGroups.conflictingGroups.length > 0}
			<div
				class="flex shrink-0 items-center justify-between gap-1.5 border-b border-amber-300 bg-amber-50 px-2 py-1 text-[10px] text-amber-900"
			>
				<div class="flex items-start gap-1">
					<span class="font-bold">⚠️ QC:</span>
					<span>
						Conflicting DST inputs within
						{perfGroups.conflictingGroups
							.map((g) => `${g.name} (${Array.from(g.conflictFields).join(', ')})`)
							.join('; ')}. Keep one value per commingled group or rename intervals if tested separately.
					</span>
				</div>
				<button
					type="button"
					onclick={normalizeCommingledPerfGroups}
					class="shrink-0 cursor-pointer font-semibold text-blue-700 underline hover:text-blue-900"
				>
					Normalize to first row
				</button>
			</div>
		{/if}
	{/if}

	{#if activeTab === 'hole_sections'}
		<div
			class="flex shrink-0 flex-wrap items-center justify-between gap-1.5 border-b border-[var(--border-hairline)] bg-[var(--bg-app,#f8fafc)] px-2 py-1 text-[10px]"
		>
			<label class="inline-flex cursor-pointer items-center gap-1.5 font-medium text-[var(--text-secondary)]">
				<input
					type="checkbox"
					bind:checked={showExtendedHoleCols}
					class="h-3 w-3 rounded-xs border-[var(--border-hairline)] accent-[var(--accent-primary)]"
				/>
				<span>Extended cols (BHT Depth, Rm, Rmc, KCl %, Barite)</span>
			</label>
			<button
				type="button"
				onclick={seedHoleSectionFromHeader}
				title="Add a default hole section populated from LAS/DLIS header tags and curve depth span"
				class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-semibold text-[var(--accent-primary)] hover:bg-blue-50"
			>
				+ Seed from LAS Header
			</button>
		</div>
		{#if holeSectionQcIssue}
			<div
				class="flex shrink-0 items-center justify-between gap-1.5 border-b border-amber-300 bg-amber-50 px-2 py-1 text-[10px] text-amber-900"
			>
				<div class="flex items-start gap-1">
					<span class="font-bold">⚠️ QC:</span>
					<span>{holeSectionQcIssue.message}</span>
				</div>
				{#if holeSectionQcIssue.derived != null}
					<button
						type="button"
						onclick={() =>
							applyDerivedSalinityToSection(
								holeSectionQcIssue.idx,
								holeSectionQcIssue.derived!
							)}
						class="shrink-0 cursor-pointer font-semibold text-blue-700 underline hover:text-blue-900"
					>
						Use {holeSectionQcIssue.derived.toLocaleString()} ppm
					</button>
				{/if}
			</div>
		{/if}
	{:else if activeTab === 'survey'}
		<div
			class="flex shrink-0 items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-app,#f8fafc)] px-2.5 py-1.5 text-xs"
		>
			<div class="flex items-center gap-2">
				{#if wellData.datumElevationInfo.hasElevation}
					<span
						class="inline-flex items-center gap-1 rounded bg-emerald-50 px-1.5 py-0.5 text-[11px] font-medium text-emerald-700 ring-1 ring-emerald-600/20 ring-inset"
						data-testid="survey-tvdss-status"
					>
						<span class="inline-block h-1.5 w-1.5 rounded-full bg-emerald-600"></span>
						TVDSS Active &bull; Datum: {wellData.datumElevationInfo.label}
					</span>
				{:else}
					<span
						class="inline-flex items-center gap-1 rounded bg-amber-50 px-1.5 py-0.5 text-[11px] font-medium text-amber-800 ring-1 ring-amber-600/20 ring-inset"
						data-testid="survey-tvdss-status"
						title="No Derrick Floor (DF) or Kelly Bushing (KB) elevation found in well header. TVD is referenced to drill floor (TVDDF)."
					>
						<span class="inline-block h-1.5 w-1.5 rounded-full bg-amber-500"></span>
						TVDDF Mode (No DF/KB Datum)
					</span>
				{/if}
				<span class="text-[11px] text-[var(--text-muted)]">Min. Curvature</span>
			</div>
			<button
				type="button"
				disabled={isRecalculating || wellData.survey.length === 0}
				onclick={recalculateSurvey}
				class="flex items-center gap-1.5 rounded bg-[var(--accent-primary)] px-2.5 py-1 text-[11px] font-semibold text-white shadow-xs hover:bg-blue-700 disabled:opacity-40"
				title="Recalculate True Vertical Depth from surveys using Minimum Curvature and update TVD/TVDSS curves"
			>
				{#if isRecalculating}
					<span
						class="inline-block h-3 w-3 animate-spin rounded-full border-2 border-white border-t-transparent"
					></span>
					Recalculating...
				{:else}
					<svg class="h-3 w-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
						<path
							stroke-linecap="round"
							stroke-linejoin="round"
							stroke-width="2"
							d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"
						/>
					</svg>
					Recalculate TVD
				{/if}
			</button>
		</div>
	{/if}

	<!-- Editable High-Density Grid (Supports Double-Click Edit, Multi-Row Selection & Excel Paste) -->
	<div class="min-h-0 flex-1">
		{#if activeTab === 'hole_sections'}
			<CompactDataGrid
				columns={holeSectionCols}
				bind:rows={wellData.holeSections}
				editable={true}
				getRowDepthTarget={(row) => intervalTargetFromRow(row, 'top', 'bottom', 'name')}
				emptyMessage='No hole sections defined. Add intervals above (Bit Size, Mud Type, MW, BHT, Salinity, Rmf, Filt ρ), click "Seed from LAS Header", or paste from Excel.'
				oncellschange={() => saveCurrentTab()}
				onpasteRows={handlePasteRows}
				ondeleteRow={handleDeleteRow}
				ondeleteRows={handleDeleteRows}
			/>
		{:else if activeTab === 'tops'}
			<div class="flex h-full flex-col">
				{#if wellData.tops.length > 0}
					<div
						class="shrink-0 space-y-1 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1.5 text-[10px]"
					>
						<!-- Row 1: Partial-Update Bulk Assign Controls -->
						<div class="flex flex-wrap items-center gap-1">
							<span
								class="shrink-0 text-[9.5px] font-semibold tracking-wide text-[var(--text-muted)] uppercase"
								title="Check or Shift+click rows in the table below, then assign Block and/or Pressure System. Blank inputs leave that column unchanged."
							>
								Bulk Assign:
							</span>
							<input
								type="text"
								list="qpp-top-blocks-datalist"
								placeholder="Block (keep)"
								title="Fault Block / Compartment (leave blank to keep existing)"
								bind:value={bulkTopBlock}
								onkeydown={(e) => {
									if (e.key === 'Enter') handleApplyBulkTopInputs();
								}}
								class="h-5.5 min-w-0 flex-1 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[10.5px]"
							/>
							<input
								type="text"
								list="qpp-top-systems-datalist"
								placeholder="Pressure System (keep)"
								title="Pressure System (leave blank to keep existing)"
								bind:value={bulkTopSystem}
								onkeydown={(e) => {
									if (e.key === 'Enter') handleApplyBulkTopInputs();
								}}
								class="h-5.5 min-w-0 flex-1 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[10.5px]"
							/>
							<button
								type="button"
								disabled={isApplyingBulkTops ||
									(!bulkTopBlock.trim() && !bulkTopSystem.trim())}
								onclick={handleApplyBulkTopInputs}
								class="h-5.5 shrink-0 rounded-xs bg-[var(--accent-primary)] px-2 text-[10px] font-semibold text-white hover:bg-blue-700 disabled:opacity-40"
								title={selectedTopIndices.size > 0
									? `Apply entered Block/System values to the ${selectedTopIndices.size} selected top(s)`
									: `Apply entered Block/System values to all ${wellData.tops.length} top(s) in this well`}
							>
								{selectedTopIndices.size > 0
									? `Assign Selected (${selectedTopIndices.size})`
									: `Assign All (${wellData.tops.length})`}
							</button>
							{#if targetTopRowsHaveTags.hasBlock || targetTopRowsHaveTags.hasSystem}
								<div class="flex shrink-0 items-center gap-0.5">
									{#if targetTopRowsHaveTags.hasBlock && targetTopRowsHaveTags.hasSystem}
										<button
											type="button"
											disabled={isApplyingBulkTops}
											onclick={() => handleClearBulkTopTags('block')}
											title="Clear Fault Block on target rows"
											class="h-5.5 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[9.5px] text-slate-600 hover:bg-slate-100 disabled:opacity-40"
										>
											Clr Blk
										</button>
										<button
											type="button"
											disabled={isApplyingBulkTops}
											onclick={() => handleClearBulkTopTags('system')}
											title="Clear Pressure System on target rows"
											class="h-5.5 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[9.5px] text-slate-600 hover:bg-slate-100 disabled:opacity-40"
										>
											Clr Sys
										</button>
										<button
											type="button"
											disabled={isApplyingBulkTops}
											onclick={() => handleClearBulkTopTags('both')}
											title="Clear both Block and Pressure System on target rows"
											class="h-5.5 rounded-xs border border-red-200 bg-red-50/70 px-1.5 text-[9.5px] font-medium text-red-700 hover:bg-red-100 disabled:opacity-40"
										>
											Clear Both
										</button>
									{:else if targetTopRowsHaveTags.hasBlock}
										<button
											type="button"
											disabled={isApplyingBulkTops}
											onclick={() => handleClearBulkTopTags('block')}
											title="Clear Fault Block on target rows"
											class="h-5.5 rounded-xs border border-red-200 bg-red-50/70 px-1.5 text-[9.5px] font-medium text-red-700 hover:bg-red-100 disabled:opacity-40"
										>
											Clear Block
										</button>
									{:else}
										<button
											type="button"
											disabled={isApplyingBulkTops}
											onclick={() => handleClearBulkTopTags('system')}
											title="Clear Pressure System on target rows"
											class="h-5.5 rounded-xs border border-red-200 bg-red-50/70 px-1.5 text-[9.5px] font-medium text-red-700 hover:bg-red-100 disabled:opacity-40"
										>
											Clear System
										</button>
									{/if}
								</div>
							{/if}
						</div>

						<!-- Row 2: One-Click Existing (Block · System) Pair Chips -->
						{#if existingTopPairs.length > 0}
							<div class="flex flex-wrap items-center gap-1">
								<span class="shrink-0 text-[9px] font-medium text-[var(--text-muted)]">
									Quick pairs:
								</span>
								{#each existingTopPairs as pair (pair.label)}
									<button
										type="button"
										disabled={isApplyingBulkTops}
										onclick={() => handleApplyTopPairChip(pair)}
										title={selectedTopIndices.size > 0
											? `1-click assign "${pair.label}" to ${selectedTopIndices.size} selected top(s)`
											: `1-click assign "${pair.label}" to all ${wellData.tops.length} top(s)`}
										class="rounded-xs border px-1.5 py-0.5 text-[9.5px] font-medium transition-colors disabled:opacity-40 {pair.fault_block &&
										pair.pressure_system
											? 'border-indigo-300 bg-indigo-50 text-indigo-800 hover:bg-indigo-100'
											: pair.fault_block
												? 'border-indigo-200 bg-white text-indigo-700 hover:bg-indigo-50'
												: 'border-teal-200 bg-teal-50/70 text-teal-800 hover:bg-teal-100'}"
									>
										{pair.label}
									</button>
								{/each}
							</div>
						{/if}

						<!-- Row 3: Opt-in Cross-Well Pressure System Propagation -->
						{#if projectData.wells.length > 1 && bulkTopSystem.trim().length > 0}
							<label
								class="flex cursor-pointer items-center gap-1.5 text-[9.5px] text-[var(--text-secondary)]"
								title="Updates pressure_system on matching zone names in other project wells without changing their fault_block"
							>
								<input
									type="checkbox"
									bind:checked={bulkSyncSystemAcrossWells}
									class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-teal-600 focus:ring-0"
								/>
								<span>
									Also apply Pressure System <strong class="text-teal-800"
										>"{bulkTopSystem.trim()}"</strong
									> to matching zone names across all {projectData.wells.length} project wells
									(keeps each well's Block intact)
								</span>
							</label>
						{/if}
					</div>
				{/if}
				<div class="min-h-0 flex-1">
					<CompactDataGrid
						columns={TOP_COLS}
						bind:rows={wellData.tops}
						bind:selectedIndices={selectedTopIndices}
						editable={true}
						getRowDepthTarget={(row) => pointMdTargetFromRow(row, 'depth', 'name')}
						emptyMessage="No formation tops. Add above, drag markers on log, or paste from Excel."
						oncellschange={() => saveCurrentTab()}
						onpasteRows={handlePasteRows}
						ondeleteRow={handleDeleteRow}
						ondeleteRows={handleDeleteRows}
					/>
				</div>
			</div>
		{:else if activeTab === 'fluids'}
			<div class="flex h-full flex-col">
				<div
					class="shrink-0 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[9.5px] text-[var(--text-muted)]"
				>
					<div class="flex items-center justify-between gap-2">
						<span>
							Project-level, shared by all wells. Provide NaCl-eq salinity (ppm wt) or measured
							<span class="mono-num">Rw Ref @ T</span> (takes precedence via Arps). Source tags:
							<span class="mono-num">water_sample</span>, <span class="mono-num">water_chemistry</span>,
							<span class="mono-num">pickett</span>, <span class="mono-num">sp</span>,
							<span class="mono-num">regional_analog</span>.
						</span>
						<button
							type="button"
							onclick={() => {
								waterChemOpen = !waterChemOpen;
								if (waterChemOpen && !waterChemTarget && fluidSystems.length > 0) {
									waterChemTarget = fluidSystems[0].name;
								}
							}}
							class="shrink-0 rounded-2xs border border-sky-300 bg-sky-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-sky-800 hover:bg-sky-100"
						>
							{waterChemOpen ? 'Hide Water Chem ▲' : 'Water Chem → NaCl-eq ▼'}
						</button>
					</div>
					{#if waterChemOpen}
						<div class="mt-1.5 space-y-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-[10px]">
							<div class="flex flex-wrap items-center justify-between gap-1.5">
								<span class="font-semibold text-[var(--text-primary)]">
									Dunlap / Schlumberger Gen-6 Ion → NaCl Equivalent
								</span>
								<div class="flex items-center gap-1.5">
									<select
										bind:value={waterChemUnit}
										class="h-5 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[10px] text-[var(--text-primary)]"
									>
										<option value="mg_l">mg/L (lab)</option>
										<option value="ppm_wt">ppm wt (mg/kg)</option>
									</select>
									<input
										type="text"
										list="fluid-system-names"
										bind:value={waterChemTarget}
										placeholder="Target system..."
										class="h-5 w-28 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[10px] text-[var(--text-primary)]"
									/>
									<datalist id="fluid-system-names">
										{#each pressureSystemOptions as opt}
											<option value={opt}></option>
										{/each}
									</datalist>
								</div>
							</div>
							<div class="grid grid-cols-4 gap-1">
								{#each ['Na', 'K', 'Ca', 'Mg', 'Cl', 'SO4', 'HCO3', 'CO3'] as ion}
									<label class="flex flex-col gap-0.5 text-[9px] text-[var(--text-secondary)]">
										<span class="font-mono font-semibold">{ion}</span>
										<input
											type="number"
											min="0"
											step="10"
											bind:value={waterChemIons[ion]}
											placeholder="0"
											class="mono-num h-5 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[10px] text-[var(--text-primary)]"
										/>
									</label>
								{/each}
							</div>
							<div class="flex items-center justify-between gap-1.5">
								<button
									type="button"
									disabled={waterChemBusy}
									onclick={runWaterChemCalc}
									class="rounded-2xs bg-sky-600 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-sky-700 disabled:opacity-50"
								>
									{waterChemBusy ? 'Converting…' : 'Convert to NaCl-eq'}
								</button>
								{#if waterChemResult}
									<button
										type="button"
										onclick={applyWaterChemToSystem}
										class="rounded-2xs bg-emerald-600 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-emerald-700"
									>
										Apply to "{waterChemTarget || fluidSystems[0]?.name || 'System'}"
									</button>
								{/if}
							</div>
							{#if waterChemError}
								<p class="text-[9.5px] text-red-600">{waterChemError}</p>
							{/if}
							{#if waterChemResult}
								<div class="rounded-2xs border border-sky-200 bg-sky-50/70 px-1.5 py-1 text-[9.5px] text-sky-950">
									<div>
										NaCl-eq: <strong class="mono-num">{Math.round(waterChemResult.nacl_eq_ppm_wt).toLocaleString()} ppm wt</strong>
										· Rw@25°C: <strong class="mono-num">{waterChemResult.rw_25c.toFixed(4)} Ω·m</strong>
										· ρw: <strong class="mono-num">{waterChemResult.brine_density_gcc.toFixed(4)} g/cc</strong>
										{#if waterChemResult.charge_balance_error_pct != null}
											· CBE: <strong class="mono-num">{waterChemResult.charge_balance_error_pct > 0 ? '+' : ''}{waterChemResult.charge_balance_error_pct}%</strong>
										{/if}
									</div>
									{#each waterChemResult.warnings as w}
										<div class="mt-0.5 text-amber-800">⚠ {w}</div>
									{/each}
								</div>
							{/if}
						</div>
					{/if}
				</div>
				<div class="min-h-0 flex-1">
					<CompactDataGrid
						columns={FLUID_COLS}
						bind:rows={fluidSystems}
						editable={true}
						navigationMode="none"
						emptyMessage="No pressure systems. Tag tops with a Pressure System, or add one above."
						oncellschange={() => saveCurrentTab()}
						onpasteRows={handlePasteRows}
						ondeleteRow={handleDeleteRow}
						ondeleteRows={handleDeleteRows}
					/>
				</div>
			</div>
		{:else if activeTab === 'electrical'}
			<div class="flex h-full flex-col">
				<div
					class="shrink-0 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[9.5px] text-[var(--text-muted)]"
				>
					<div class="flex items-center justify-between gap-2">
						<span>
							Project-level electrical parameters per stratigraphic zone (from Tops). Leave blank to inherit well fallback (constant or continuous <span class="mono-num">m(Φ)</span>).
						</span>
						<button
							type="button"
							disabled={coreElecBusy}
							onclick={loadCoreElectricalSummary}
							class="shrink-0 rounded-2xs border border-indigo-300 bg-indigo-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-indigo-800 hover:bg-indigo-100 disabled:opacity-50"
							title="Aggregate SCAL M_CORE and N_CORE measurements by stratigraphic zone across all project wells"
						>
							{coreElecBusy ? 'Scanning Core…' : 'Core SCAL M/N Summary'}
						</button>
					</div>
					{#if coreElecOpen && coreElecSummary.length > 0}
						<div class="mt-1.5 space-y-1 rounded-xs border border-indigo-200 bg-indigo-50/60 p-1.5 text-[9.5px] text-indigo-950">
							<div class="flex items-center justify-between">
								<span class="font-semibold">Project SCAL Core M_CORE / N_CORE by Zone</span>
								<div class="flex items-center gap-1.5">
									<button
										type="button"
										onclick={() => applyCoreSummaryToElectrical()}
										class="rounded-2xs bg-indigo-600 px-1.5 py-0.5 text-[9px] font-semibold text-white hover:bg-indigo-700"
									>
										Apply All Medians
									</button>
									<button
										type="button"
										onclick={() => (coreElecOpen = false)}
										class="text-[9px] text-indigo-700 hover:underline"
									>
										Hide
									</button>
								</div>
							</div>
							{#each coreElecSummary as cs (cs.zone_name)}
								<div class="flex items-center justify-between gap-2 border-t border-indigo-200/70 pt-0.5">
									<div class="min-w-0">
										<span class="font-semibold">{cs.zone_name}</span>
										<span class="mono-num ml-1.5">
											{#if cs.m_median != null}m={cs.m_median} (n={cs.m_count}){/if}
											{#if cs.n_median != null} · n={cs.n_median} (n={cs.n_count}){/if}
										</span>
										{#if cs.warnings.length > 0}
											<div class="text-[8.5px] text-amber-800">⚠ {cs.warnings.join(' · ')}</div>
										{/if}
									</div>
									<button
										type="button"
										onclick={() => applyCoreSummaryToElectrical(cs.zone_name)}
										class="shrink-0 rounded-2xs border border-indigo-300 bg-white px-1.5 py-0.5 text-[9px] font-semibold text-indigo-800 hover:bg-indigo-100"
									>
										Apply
									</button>
								</div>
							{/each}
						</div>
					{/if}
				</div>
				<div class="min-h-0 flex-1">
					<CompactDataGrid
						columns={ELECTRICAL_COLS}
						bind:rows={electricalZones}
						editable={true}
						navigationMode="none"
						emptyMessage="No zones found. Add Formation Tops or add a zone row above."
						oncellschange={() => saveCurrentTab()}
						onpasteRows={handlePasteRows}
						ondeleteRow={handleDeleteRow}
						ondeleteRows={handleDeleteRows}
					/>
				</div>
			</div>
		{:else if activeTab === 'contacts'}
			<CompactDataGrid
				columns={CONTACT_COLS}
				bind:rows={wellData.contacts}
				editable={true}
				getRowDepthTarget={contactDepthTarget}
				emptyMessage="No fluid contacts (OWC/GOC/FWL)."
				oncellschange={() => saveCurrentTab()}
				onpasteRows={handlePasteRows}
				ondeleteRow={handleDeleteRow}
				ondeleteRows={handleDeleteRows}
			/>
		{:else if activeTab === 'perfs'}
			<CompactDataGrid
				columns={perfCols}
				bind:rows={wellData.perforations}
				editable={true}
				getRowDepthTarget={(row) => intervalTargetFromRow(row, 'top', 'bottom', 'name')}
				cellMeta={perfCellMeta}
				emptyMessage="No perforation intervals. Add above or paste (Name, Top, Bottom, Description) from Excel."
				oncellschange={handlePerfCellsChange}
				onpasteRows={handlePasteRows}
				ondeleteRow={handleDeleteRow}
				ondeleteRows={handleDeleteRows}
			/>
		{:else if activeTab === 'mud_gas'}
			<div class="flex h-full flex-col">
				<div
					class="flex flex-wrap items-center justify-between gap-1 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[10px]"
				>
					<label class="inline-flex items-center gap-1 text-[var(--text-secondary)]">
						<input type="checkbox" bind:checked={showSplitGasIsomers} class="h-3 w-3" />
						<span>Split i/nC4 &amp; i/nC5</span>
					</label>
					<div class="flex items-center gap-1">
						<button
							type="button"
							onclick={() => workbench.openImporter('mud_gas_peaks')}
							class="rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[9.5px] font-semibold text-[var(--text-secondary)] hover:bg-slate-100"
						>
							Import CSV/Excel
						</button>
						<button
							type="button"
							onclick={() => {
								workbench.singleWellStep = 'saturation';
								workbench.crossplotTemplateOverride = 'mud-gas';
							}}
							disabled={wellData.mudGasPeaks.length === 0 && !lasMudGasInfo.available}
							class="rounded-2xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-blue-700 hover:bg-blue-100 disabled:opacity-40"
						>
							Haworth Plot
						</button>
					</div>
				</div>
				{#if lasMudGasInfo.available}
					<div
						class="flex shrink-0 items-center justify-between gap-1.5 border-b border-emerald-200 bg-emerald-50/70 px-2 py-1 text-[9.5px] text-emerald-900"
					>
						<span>
							<strong>LAS mud-gas curves active</strong> ({lasMudGasCurveNames.join(', ')}) — plotted on log track &amp; Haworth analysis; table below is for discrete shows.
						</span>
					</div>
				{/if}
				{#if evaluatedMudGasPeaks.length > 0}
					<div
						class="max-h-28 overflow-y-auto border-b border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[9.5px]"
					>
						<div class="mb-0.5 font-semibold text-[var(--text-primary)]">
							Live Haworth (1985) Preview (ppm)
						</div>
						<div class="space-y-0.5">
							{#each evaluatedMudGasPeaks as ep}
								<div
									class="flex items-center justify-between gap-1.5 rounded-2xs bg-[var(--bg-surface)] px-1.5 py-0.5 border border-[var(--border-hairline)]"
								>
									<span class="truncate font-medium text-[var(--text-primary)]">
										{ep.peak.name} ({depthFromMeters(ep.peak.depth, depthDisplay.unit).toFixed(1)}{ep.peak.depth_bottom != null ? `–${depthFromMeters(ep.peak.depth_bottom, depthDisplay.unit).toFixed(1)}` : ''} {depthDisplay.unit})
									</span>
									<span class="mono-num shrink-0 text-[9px] text-[var(--text-muted)]">
										Wh:{ep.wh != null ? `${ep.wh.toFixed(1)}%` : '—'} · Bh:{ep.bh != null ? ep.bh.toFixed(1) : '—'} · Ch:{ep.ch != null ? ep.ch.toFixed(2) : '—'}
									</span>
									<span
										class="inline-flex shrink-0 items-center gap-1 rounded-2xs px-1 py-0.25 text-[9px] font-semibold text-white"
										style="background:{ep.hcMeta.color}"
									>
										{ep.hcMeta.shortLabel}
									</span>
								</div>
							{/each}
						</div>
					</div>
				{/if}
				<div class="min-h-0 flex-1">
					<CompactDataGrid
						columns={mudGasCols}
						bind:rows={wellData.mudGasPeaks}
						editable={true}
						getRowDepthTarget={(row) => intervalTargetFromRow(row, 'depth', 'depth_bottom', 'name')}
						emptyMessage="No discrete mud-gas peaks. Transcribe gas peaks from PDF mud logs above, paste from Excel, or import CSV/Excel."
						oncellschange={() => saveCurrentTab()}
						onpasteRows={handlePasteRows}
						ondeleteRow={handleDeleteRow}
						ondeleteRows={handleDeleteRows}
					/>
				</div>
			</div>
		{:else if activeTab === 'core'}
			<div class="flex h-full min-h-0 flex-col">
				{#if lasCoreSummary.totalLasPlugs > 0}
					<div
						class="flex shrink-0 flex-wrap items-center justify-between gap-1.5 border-b border-[var(--border-hairline)] bg-[var(--bg-app,#f8fafc)] px-2 py-1 text-[10px]"
					>
						<span class="text-[var(--text-secondary)]">
							<strong>LAS core curves:</strong>
							{lasCoreSummary.detectedCurves.map((c) => `${c.count} ${c.name}`).join(' · ')}
						</span>
						{#if lasCoreSummary.uncoveredCount > 0 || lasCoreSummary.enrichableCount > 0}
							<button
								type="button"
								disabled={isSaving}
								onclick={seedRcaFromLasCurves}
								title="Populate discrete LAS core curves into the editable RCA table (preserves existing SCAL/RCA plugs)"
								class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-semibold text-[var(--accent-primary)] hover:bg-blue-50 disabled:opacity-50"
							>
								+ Extract from LAS Curves{lasCoreSummary.uncoveredCount > 0
									? ` (+${lasCoreSummary.uncoveredCount})`
									: ''}
							</button>
						{:else}
							<span class="font-semibold text-emerald-700">All LAS plugs tabulated ✓</span>
						{/if}
					</div>
				{/if}
				<div class="min-h-0 flex-1">
					<CompactDataGrid
						columns={CORE_COLS}
						bind:rows={wellData.coreSamples}
						editable={true}
						getRowDepthTarget={(row) => pointMdTargetFromRow(row, 'depth', 'sample_name')}
						emptyMessage="No RCA core plugs (CPORE, CPERM, CGD, Facies). Add above, extract from LAS curves, or paste from Excel."
						oncellschange={handleCoreCellsChange}
						onpasteRows={handlePasteRows}
						ondeleteRow={handleDeleteRow}
						ondeleteRows={handleDeleteRows}
					/>
				</div>
			</div>
		{:else if activeTab === 'scal'}
			<CompactDataGrid
				columns={SCAL_PC_COLS}
				bind:rows={wellData.scalPc}
				editable={true}
				getRowDepthTarget={(row) => pointMdTargetFromRow(row, 'depth', 'sample_name')}
				emptyMessage="No SCAL capillary pressure (Pc, Sw) pairs. Add multiple pairs per sample/depth above or paste from Excel."
				oncellschange={handleScalCellsChange}
				onpasteRows={handlePasteRows}
				ondeleteRow={handleDeleteRow}
				ondeleteRows={handleDeleteRows}
			/>
		{:else if activeTab === 'scal_kr'}
			<div class="flex h-full min-h-0 flex-col">
				<div class="min-h-0 flex-1">
					<CompactDataGrid
						columns={SCAL_KR_COLS}
						bind:rows={wellData.scalKr}
						editable={true}
						getRowDepthTarget={(row) => pointMdTargetFromRow(row, 'depth', 'sample_name')}
						emptyMessage="No measured relative permeability (Sw, krw, kro). Add points above or paste from Excel (sample_name, depth, sw, krw, kro, process, method)."
						oncellschange={() => saveCurrentTab()}
						onpasteRows={handlePasteRows}
						ondeleteRow={handleDeleteRow}
						ondeleteRows={handleDeleteRows}
					/>
				</div>
				{#if krCondRows.length > 0}
					<div
						class="flex max-h-[40%] shrink-0 flex-col border-t border-[var(--border-hairline)]"
					>
						<button
							type="button"
							onclick={() => (showKrConditions = !showKrConditions)}
							class="flex h-6 shrink-0 items-center justify-between bg-[var(--bg-subtle)] px-2 text-[10px] font-semibold text-[var(--text-secondary)] hover:bg-slate-200/60"
							title="Per-plug test conditions and wettability (one row per plug). Edit a cell to save."
						>
							<span>Plug test conditions & wettability ({krCondRows.length})</span>
							<span>{showKrConditions ? '▾' : '▸'}</span>
						</button>
						{#if showKrConditions}
							<p class="shrink-0 px-2 py-0.5 text-[9.5px] text-[var(--text-muted)]">
								Base k type: ko_swc, kw_sor, kair or klinkenberg. Wettability: water_wet,
								mixed_wet, oil_wet or neutral. Clear every field of a row to delete it.
							</p>
							<div class="min-h-0 flex-1">
								<CompactDataGrid
									columns={SCAL_KR_COND_COLS}
									bind:rows={krCondRows}
									editable={true}
									navigationMode="none"
									emptyMessage="No Kr plugs."
									oncellschange={() => saveKrConditions()}
								/>
							</div>
						{/if}
					</div>
				{/if}
			</div>
		{:else if activeTab === 'pressure'}
			<CompactDataGrid
				columns={PRESSURE_COLS}
				bind:rows={wellData.pressureTests}
				editable={true}
				getRowDepthTarget={(row) => pointMdTargetFromRow(row, 'depth', 'remarks')}
				emptyMessage="No formation pressure tests. Add above or paste (Depth, Pressure, Mobility, Perm, Temp, Remarks) from Excel."
				oncellschange={() => saveCurrentTab()}
				onpasteRows={handlePasteRows}
				ondeleteRow={handleDeleteRow}
				ondeleteRows={handleDeleteRows}
			/>
		{:else}
			<div class="flex h-full min-h-0 flex-col">
				{#if lasTrajectoryCurves.length > 0}
					<div
						class="flex shrink-0 items-center justify-between gap-1.5 border-b border-emerald-200 bg-emerald-50/70 px-2 py-1 text-[9.5px] text-emerald-900"
					>
						<span>
							<strong>LAS trajectory curves active</strong> ({lasTrajectoryCurves.join(', ')}) — driving TVDSS depth display &amp; FPT directly.
						</span>
					</div>
				{/if}
				{#if surveyCalcError}
					<div
						role="alert"
						class="mb-2 flex items-center justify-between gap-2 rounded-xs border border-red-300 bg-red-50 px-2.5 py-1.5 text-[11px] font-medium text-red-800"
					>
						<span>{surveyCalcError}</span>
						<button
							type="button"
							onclick={() => (surveyCalcError = null)}
							class="shrink-0 text-[10px] font-semibold text-red-700 underline hover:text-red-900"
						>
							Dismiss
						</button>
					</div>
				{/if}
				<div class="min-h-0 flex-1">
					<CompactDataGrid
						columns={surveyColumns}
						bind:rows={wellData.survey}
						editable={true}
						getRowDepthTarget={(row) => pointMdTargetFromRow(row, 'md')}
						emptyMessage="No directional survey rows."
						oncellschange={handleSurveyCellsChange}
						onpasteRows={handlePasteRows}
						ondeleteRow={handleDeleteRow}
						ondeleteRows={handleDeleteRows}
					/>
				</div>
			</div>
		{/if}
	</div>

	<!-- Action Footer -->
	<div
		class="flex h-9 shrink-0 items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5"
	>
		<span class="truncate text-[11px] text-[var(--text-muted)]">
			{statusMsg ?? 'Click & type to edit · Drag fill handle / Ctrl+D · Ctrl+C/V · Ctrl+Z undo'}
		</span>
		<button
			type="button"
			disabled={isSaving}
			onclick={saveCurrentTab}
			class="h-7 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
		>
			{isSaving ? 'Saving...' : 'Save All'}
		</button>
	</div>
</div>
