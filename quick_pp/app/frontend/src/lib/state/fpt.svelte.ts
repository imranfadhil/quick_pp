/**
 * Multi-well Formation Pressure Test (FPT) fluid gradient & contact analysis state.
 *
 * Standalone module (not part of the sequential workflow). Point fluid-phase / QC assignments are
 * edited locally (`pointEdits`) and re-analysed live, then persisted to `pressure_tests` via PATCH.
 * Module settings (units, regression method, manual gradient overrides) are stored in
 * `projects.config_data.module_params.fpt[zoneKey]`.
 */
import { getJson, patchJson, postJson, saveAncillaryItems } from '$lib/api/client';
import { METERS_PER_FOOT, type DepthUnit } from '$lib/utils/depthUnits';
import { deriveCompartmentGroupsFromTops } from '$lib/utils/zoneFilter';
import { appStatus } from './status.svelte';
import { projectData } from './projectData.svelte';
import { wellData } from './wellData.svelte';
import {
	zoneSelectionLabel
} from './projectParams.svelte';
import { workbench } from './workbench.svelte';

export type FptFluid = 'GAS' | 'OIL' | 'WATER' | 'UNASSIGNED';
export type FptPhase = 'GAS' | 'OIL' | 'WATER';
export type FptQuality = 'VALID' | 'TIGHT' | 'SUPERCHARGED' | 'LOST_SEAL' | 'EXCLUDED';
export type FptPressureUnit = 'psi' | 'bar' | 'kPa';
export type FptDepthUnit = DepthUnit;
export type FptMethod = 'ols' | 'huber' | 'ransac';
export type FptFluidSystem = 'OIL_WATER' | 'GAS_WATER' | 'GAS_OIL_WATER' | 'CUSTOM';
export type FptExcessRefMode = 'shared' | 'per_group';
export type FptAxisScaleMode = 'valid' | 'all';
export type FptGroupMode =
	| 'tops'
	| 'block_system'
	| 'pressure_system'
	| 'fault_block'
	| 'zone'
	| 'custom'
	| 'none';

export interface FptZoneGroup {
	id: string;
	name: string;
	zones: string[];
	/** Optional well restriction when comparing multiple wells side-by-side. */
	well_name?: string;
	/** Optional fault block scope so same-named zones in different fault blocks stay separate. */
	fault_block?: string | null;
	/** Optional pressure system label associated with this custom group. */
	pressure_system?: string | null;
}

export interface FptZoneOffset {
	phase: FptPhase;
	zone_a: string;
	zone_b: string;
	mean_a: number;
	mean_b: number;
	delta_p: number;
	unit: string;
}

export const FPT_PHASES: FptPhase[] = ['GAS', 'OIL', 'WATER'];
export const FPT_QUALITIES: FptQuality[] = [
	'VALID',
	'TIGHT',
	'SUPERCHARGED',
	'LOST_SEAL',
	'EXCLUDED'
];
/** Petrophysical fluid colours (parity with quick_pp.plotter.plotter.FPT_FLUID_COLORS). */
export const FPT_FLUID_COLORS: Record<FptFluid, string> = {
	GAS: '#EF4444',
	OIL: '#10B981',
	WATER: '#3B82F6',
	UNASSIGNED: '#64748B'
};
export const FPT_EXCLUDED_COLOR = '#9CA3AF';
/** Typical in-situ density bounds (g/cc) for sanity hints in the UI. */
export const FPT_DENSITY_BOUNDS: Record<FptPhase, [number, number]> = {
	GAS: [0.05, 0.45],
	OIL: [0.5, 0.98],
	WATER: [0.98, 1.25]
};

const PRESSURE_TO_PA: Record<FptPressureUnit, number> = { psi: 6894.757293168, bar: 1e5, kPa: 1e3 };
const PSI_TO_UNIT: Record<FptPressureUnit, number> = {
	psi: 1.0,
	bar: 0.0689475729,
	kPa: 6.89475729
};
const DEPTH_TO_M: Record<FptDepthUnit, number> = { m: 1, ft: METERS_PER_FOOT };

export function densityToGradient(rho: number, pu: FptPressureUnit, du: FptDepthUnit): number {
	return (rho * 1000 * 9.80665 * DEPTH_TO_M[du]) / PRESSURE_TO_PA[pu];
}
export function gradientToDensity(m: number, pu: FptPressureUnit, du: FptDepthUnit): number {
	return (m * PRESSURE_TO_PA[pu]) / DEPTH_TO_M[du] / (1000 * 9.80665);
}

export interface FptPoint {
	id: number;
	well_name: string;
	md: number;
	tvdss: number | null;
	tvdss_source: 'override' | 'computed' | 'missing';
	pressure: number;
	mobility: number | null;
	permeability: number | null;
	temperature: number | null;
	fluid_type: FptFluid;
	test_quality: FptQuality;
	fluid_type_stored: FptFluid;
	test_quality_stored: FptQuality;
	zone: string;
	zone_group?: string;
	zone_source: 'stored' | 'well_logs' | 'tops' | 'missing';
	fault_block?: string | null;
	pressure_system?: string | null;
	remarks: string;
	/** QC provenance: 'remark' / 'rule' = auto-applied, 'manual' = user decision, '' = default. */
	qc_source?: '' | 'remark' | 'rule' | 'manual';
	qc_reason?: string;
	/** Auto-applied QC that the user has not yet reviewed. */
	qc_review?: boolean;
	tvdss_display: number | null;
	pressure_display: number;
	excess_pressure: number | null;
	fit_residual?: number | null;
	used_in_fit: boolean;
}

export interface FptGradient {
	fluid_type: FptPhase;
	gradient: number;
	intercept: number;
	density_gcc: number;
	r_squared: number | null;
	std_err_gradient: number;
	std_err_intercept: number;
	n_points: number;
	tvdss_range: [number, number];
	method: string;
	gradient_unit: string;
	warnings: string[];
}

export type FptContactKey = 'GOC' | 'FWL' | 'OWC' | 'GWC';

export interface FptContact {
	contact_type: FptContactKey;
	fluid_pair?: 'GAS_OIL' | 'OIL_WATER' | 'GAS_WATER' | string;
	label: string;
	tvdss_p10: number;
	tvdss_p50: number;
	tvdss_p90: number;
	tvdss_p50_m: number;
	tvdss_p10_m: number;
	tvdss_p90_m: number;
	tvdss_deterministic: number;
	std_tvdss: number;
	pressure_at_contact: number;
	upper_fluid: FptPhase;
	lower_fluid: FptPhase;
	upper_density_gcc: number;
	lower_density_gcc: number;
	is_bracketed?: boolean;
	is_extrapolated?: boolean;
	extrapolation_distance?: number | null;
	station_gap?: number | null;
	water_above_fwl?: number | null;
	buoyancy_pressure_at_shallowest_water?: number | null;
	hc_below_fwl?: number | null;
	warnings: string[];
}

export interface FptLogReconciliation {
	status: 'CONSISTENT' | 'WATER_ABOVE_FWL' | 'HC_BELOW_FWL' | string;
	fwl_tvdss: number;
	fwl_tvdss_m: number;
	gdt_tvdss: number | null;
	gdt_tvdss_m: number | null;
	odt_tvdss: number | null;
	odt_tvdss_m: number | null;
	wut_tvdss: number | null;
	wut_tvdss_m: number | null;
	wut_well?: string | null;
	wut_zone?: string | null;
	water_above_fwl: number | null;
	implied_buoyancy_pressure: number | null;
	hc_below_fwl: number | null;
	depth_unit: FptDepthUnit;
	pressure_unit: FptPressureUnit;
	warnings: string[];
}

export interface ZoneAnalysisResult {
	gradients: Partial<Record<FptPhase, FptGradient>>;
	contacts: Partial<Record<FptContactKey, FptContact>>;
	plot_lines: Partial<Record<FptPhase, Array<[number, number]>>>;
	reference: { gradient: number; density_gcc: number; datum_tvdss: number; datum_pressure: number };
	warnings: string[];
	n_points: number;
	member_zones?: string[];
	well_name?: string | null;
	wells?: string[];
	fault_block?: string | null;
	pressure_system?: string | null;
	fault_blocks?: string[];
	pressure_systems?: string[];
	source?: 'tops' | 'custom' | 'zone';
	allowed_fluids?: FptPhase[];
	zone_offsets?: FptZoneOffset[];
	log_reconciliation?: FptLogReconciliation | null;
}

export interface FptRegionalWater extends FptGradient {
	plot_line?: Array<[number, number]>;
	offsets?: FptZoneOffset[];
}

export interface FptResult {
	points: FptPoint[];
	gradients: Partial<Record<FptPhase, FptGradient>>;
	contacts: Partial<Record<FptContactKey, FptContact>>;
	plot_lines: Partial<Record<FptPhase, Array<[number, number]>>>;
	reference: { gradient: number; density_gcc: number; datum_tvdss: number; datum_pressure: number };
	shared_reference?: {
		gradient: number;
		density_gcc: number;
		datum_tvdss: number;
		datum_pressure: number;
		source_group?: string;
	} | null;
	excess_reference_mode?: FptExcessRefMode;
	shared_regional_water?: boolean;
	regional_water?: FptRegionalWater | null;
	units: { pressure: FptPressureUnit; depth: FptDepthUnit; gradient: string };
	warnings: string[];
	n_points: number;
	n_missing_tvdss: number;
	by_zone?: Record<string, ZoneAnalysisResult>;
	active_zone?: string | null;
	log_reconciliation?: FptLogReconciliation | null;
	group_mode?: FptGroupMode;
	available_zones?: string[];
	available_groups?: string[];
	available_blocks?: string[];
	available_pressure_systems?: string[];
}

export interface FptOverride {
	enabled: boolean;
	/** 'fixed' = fixed slope, intercept fitted to the phase points; 'anchor' = regional line through a point. */
	mode: 'fixed' | 'anchor';
	/** Specify the fixed slope as density (g/cc) — unit agnostic. */
	density: number | null;
	anchorTvdss: number | null;
	anchorPressure: number | null;
}

interface PointEdit {
	well_name?: string;
	fluid_type?: FptFluid;
	test_quality?: FptQuality;
}

const DEFAULT_OVERRIDES = (): Record<FptPhase, FptOverride> => ({
	GAS: { enabled: false, mode: 'fixed', density: 0.2, anchorTvdss: null, anchorPressure: null },
	OIL: { enabled: false, mode: 'fixed', density: 0.75, anchorTvdss: null, anchorPressure: null },
	WATER: { enabled: false, mode: 'fixed', density: 1.03, anchorTvdss: null, anchorPressure: null }
});

class FptState {
	// Settings
	pressureUnit = $state<FptPressureUnit>('psi');
	depthUnit = $state<FptDepthUnit>('m');
	method = $state<FptMethod>('ols');
	nSimulations = $state<number>(2000);
	/** Gauge repeatability uncertainty floor (psi) propagated into fit covariance for realistic P10–P90 bands. */
	gaugeUncertaintyPsi = $state<number>(1.0);
	/** Survey / TVDSS depth uncertainty floor (m) propagated into fit covariance. */
	depthUncertaintyM = $state<number>(0.0);
	useZoneFilter = $state<boolean>(true);
	/** Live compartment grouping mode: Tops-driven by default, falling back to raw zone when untagged. */
	groupMode = $state<FptGroupMode>('tops');
	/** Keep each well's pressure systems separate when viewing 2+ wells (Compare) vs pooling across wells (Field-wide). */
	groupByWell = $state<boolean>(true);
	zoneGroups = $state<FptZoneGroup[]>([]);
	activeZone = $state<string>('ALL');
	filterPlotToActiveZone = $state<boolean>(false);
	overrides = $state<Record<FptPhase, FptOverride>>(DEFAULT_OVERRIDES());
	overridesByZone = $state<Record<string, Record<FptPhase, FptOverride>>>({});
	/** Excess-pressure reference density (g/cc); null = fitted water line (or 1.0 g/cc). */
	refDensity = $state<number | null>(null);
	/** Use one shared excess-pressure baseline across compartments ('shared') or per-compartment water lines ('per_group'). */
	excessRefMode = $state<FptExcessRefMode>('shared');
	/** Pool valid WATER points across all compartments into one shared regional aquifer line while keeping HC fits per compartment. */
	sharedRegionalWater = $state<boolean>(false);
	/** Per-well shared regional water flags inherited when comparing multiple wells. */
	sharedRegionalWaterByWell = $state<Record<string, boolean>>({});
	/** Normal hydrostatic baseline reference from surface (P = 0 @ TVDSS = 0). */
	showHydrostaticLine = $state<boolean>(true);
	hydrostaticDensity = $state<number>(1.03);
	/** X-axis scaling scope for FPT depth plots: 'valid' fits VALID stations (clamping off-scale QC outliers); 'all' fits all positive-pressure stations. */
	axisScaleMode = $state<FptAxisScaleMode>('valid');
	/** Show QC-flagged / excluded stations (and left-edge tight-station gutter) on FPT depth plots. */
	showQcPoints = $state<boolean>(true);
	/** Active fluids present in the reservoir (constrains classification, fitting, contacts). */
	allowedFluids = $state<FptPhase[]>(['OIL', 'WATER']);
	/** Optional per-zone / per-group allowed fluid overrides (falls back to `allowedFluids`). */
	allowedFluidsByZone = $state<Record<string, FptPhase[]>>({});
	fluidSystem = $state<FptFluidSystem>('OIL_WATER');
	autoMinMobility = $state<number | null>(0.5);
	autoSupercharge = $state<boolean>(true);
	autoAssignFluids = $state<boolean>(true);

	// Data
	result = $state<FptResult | null>(null);
	pointEdits = $state<Record<string, PointEdit>>({});
	selectedIds = $state<number[]>([]);
	colorBy = $state<'fluid' | 'well' | 'zone' | 'group' | 'block' | 'system'>('fluid');

	// Status
	isLoading = $state<boolean>(false);
	isSaving = $state<boolean>(false);
	error = $state<string | null>(null);
	statusMsg = $state<string | null>(null);
	lastApplied = $state<string | null>(null);
	settingsLoadedKey = $state<string>('');
	/** Bumped whenever FPT point assignments or saved settings change so well-log overlays refresh. */
	overlayRevision = $state<number>(0);

	private analyzeSeq = 0;
	private sessionDrafts = new Map<string, Record<string, any>>();
	private overlayCache = new Map<string, FptResult | null>();

	pendingCount = $derived(Object.keys(this.pointEdits).length);
	selectedSet = $derived(new Set(this.selectedIds));
	gradientUnit = $derived(`${this.pressureUnit}/${this.depthUnit}`);

	availableZones = $derived(this.result?.available_zones ?? []);
	availableGroups = $derived(
		this.result?.available_groups && this.result.available_groups.length > 0
			? this.result.available_groups
			: (this.result?.available_zones ?? [])
	);
	availableBlocks = $derived(this.result?.available_blocks ?? []);
	availablePressureSystems = $derived(this.result?.available_pressure_systems ?? []);
	groupZones = $derived(this.groupMode !== 'none');
	isTopsDrivenMode = $derived(
		this.groupMode === 'tops' ||
			this.groupMode === 'block_system' ||
			this.groupMode === 'pressure_system' ||
			this.groupMode === 'fault_block'
	);
	hasCustomGroups = $derived(
		this.groupMode === 'custom' && this.zoneGroups.some((g) => g.zones.length > 0)
	);

	setGroupMode(mode: FptGroupMode): void {
		if (this.groupMode === mode) return;
		this.groupMode = mode;
		this.activeZone = 'ALL';
		if (mode === 'none' && this.colorBy === 'group') {
			this.colorBy = 'fluid';
		}
	}

	private findKeyCI<T>(rec: Record<string, T>, key: string): string | undefined {
		const target = key.trim().toUpperCase();
		return Object.keys(rec).find((k) => k.trim().toUpperCase() === target);
	}

	private inferFluidSystem(fluids: FptPhase[]): FptFluidSystem {
		const set = new Set(fluids);
		const hasGas = set.has('GAS');
		const hasOil = set.has('OIL');
		const hasWater = set.has('WATER');
		if (hasOil && hasWater && !hasGas) return 'OIL_WATER';
		if (hasGas && hasWater && !hasOil) return 'GAS_WATER';
		if (hasGas && hasOil && hasWater) return 'GAS_OIL_WATER';
		return 'CUSTOM';
	}

	getAllowedFluids(zone?: string): FptPhase[] {
		const z = zone ?? this.activeZone;
		if (!z || z === 'ALL') return this.allowedFluids;
		const k = this.findKeyCI(this.allowedFluidsByZone, z);
		if (k && this.allowedFluidsByZone[k]?.length) return this.allowedFluidsByZone[k];
		return this.allowedFluids;
	}

	getFluidSystem(zone?: string): FptFluidSystem {
		return this.inferFluidSystem(this.getAllowedFluids(zone));
	}

	hasCustomFluidSystem(zone?: string): boolean {
		const z = zone ?? this.activeZone;
		if (!z || z === 'ALL') return false;
		const k = this.findKeyCI(this.allowedFluidsByZone, z);
		return Boolean(k && this.allowedFluidsByZone[k]?.length);
	}

	setFluidSystem(sys: FptFluidSystem, zone?: string) {
		const fluids: FptPhase[] =
			sys === 'OIL_WATER'
				? ['OIL', 'WATER']
				: sys === 'GAS_WATER'
					? ['GAS', 'WATER']
					: sys === 'GAS_OIL_WATER'
						? ['GAS', 'OIL', 'WATER']
						: this.getAllowedFluids(zone);
		const z = zone ?? this.activeZone;
		if (!z || z === 'ALL') {
			this.fluidSystem = sys;
			this.allowedFluids = fluids;
		} else {
			const existing = this.findKeyCI(this.allowedFluidsByZone, z) ?? z;
			this.allowedFluidsByZone = { ...this.allowedFluidsByZone, [existing]: fluids };
		}
	}

	toggleAllowedFluid(fl: FptPhase, zone?: string) {
		const z = zone ?? this.activeZone;
		const set = new Set(this.getAllowedFluids(z));
		if (set.has(fl)) {
			if (set.size > 1) set.delete(fl);
		} else {
			set.add(fl);
		}
		const nextFluids = FPT_PHASES.filter((p) => set.has(p));
		if (!z || z === 'ALL') {
			this.allowedFluids = nextFluids;
			this.fluidSystem = this.inferFluidSystem(nextFluids);
		} else {
			const existing = this.findKeyCI(this.allowedFluidsByZone, z) ?? z;
			this.allowedFluidsByZone = { ...this.allowedFluidsByZone, [existing]: nextFluids };
		}
	}

	resetFluidSystem(zone?: string) {
		const z = zone ?? this.activeZone;
		if (!z || z === 'ALL') return;
		const next = { ...this.allowedFluidsByZone };
		const k = this.findKeyCI(next, z);
		if (k) delete next[k];
		delete next[z];
		this.allowedFluidsByZone = next;
	}

	isFluidAllowed(fl: FptPhase, zone?: string): boolean {
		return this.getAllowedFluids(zone).includes(fl);
	}

	// ---- Zone / Pressure System Grouping ----
	private groupScopeKey(g: Pick<FptZoneGroup, 'fault_block' | 'well_name'>): string {
		const fb = (g.fault_block ?? '').trim().toUpperCase();
		const wn = (g.well_name ?? '').trim().toUpperCase();
		return `${wn}|${fb}`;
	}

	groupForZone(
		rawZone: string,
		faultBlock?: string | null,
		wellName?: string | null
	): FptZoneGroup | null {
		const target = rawZone.trim().toUpperCase();
		if (faultBlock !== undefined || wellName !== undefined) {
			const scope = this.groupScopeKey({
				fault_block: faultBlock ?? null,
				well_name: wellName ?? undefined
			});
			return (
				this.zoneGroups.find(
					(g) =>
						this.groupScopeKey(g) === scope &&
						g.zones.some((z) => z.trim().toUpperCase() === target)
				) ?? null
			);
		}
		return (
			this.zoneGroups.find((g) => g.zones.some((z) => z.trim().toUpperCase() === target)) ??
			null
		);
	}

	memberZonesOf(groupOrZone: string): string[] {
		const target = (groupOrZone || '').trim();
		if (!target || target === 'ALL' || target.toLowerCase() === 'unzoned') return [];
		const targetUp = target.toUpperCase();
		// Prefer explicit custom group definition when in custom mode
		if (this.groupMode === 'custom') {
			const grp = this.zoneGroups.find((g) => g.name.trim().toUpperCase() === targetUp);
			if (grp && grp.zones.length > 0) {
				return [...new Set(grp.zones.filter((z) => z && z.toLowerCase() !== 'unzoned'))];
			}
		}
		// Use backend-resolved member_zones (live Tops or custom)
		if (this.result?.by_zone) {
			const k = this.findKeyCI(this.result.by_zone, target);
			const members = k ? this.result.by_zone[k]?.member_zones : undefined;
			if (members && members.length > 0) {
				return [...new Set(members.filter((z) => z && z.toLowerCase() !== 'unzoned'))];
			}
		}
		return [target];
	}

	createZoneGroup(
		zones: string[] = [],
		name?: string,
		meta: { fault_block?: string | null; pressure_system?: string | null } = {}
	): FptZoneGroup {
		const cleanZones = [...new Set(zones.map((z) => z.trim()).filter(Boolean))];
		const cleanUpper = new Set(cleanZones.map((z) => z.toUpperCase()));
		const fb = (meta.fault_block ?? '').trim() || null;
		const ps = (meta.pressure_system ?? '').trim() || null;
		const newScope = this.groupScopeKey({ fault_block: fb, well_name: undefined });
		// Ensure disjointness within the same (well, fault_block) scope
		const updated = this.zoneGroups.map((g) =>
			this.groupScopeKey(g) === newScope
				? { ...g, zones: g.zones.filter((z) => !cleanUpper.has(z.trim().toUpperCase())) }
				: g
		);
		const usedNames = new Set(updated.map((g) => g.name.trim().toUpperCase()));
		let groupName = (name ?? '').trim();
		if (!groupName) {
			if (fb && ps) {
				groupName = `${fb} · ${ps}`;
			} else if (cleanZones.length > 0 && cleanZones.length <= 2) {
				groupName = cleanZones.join(' + ');
			} else {
				let idx = updated.length + 1;
				while (usedNames.has(`System ${idx}`.toUpperCase())) idx++;
				groupName = `System ${idx}`;
			}
		}
		const id = `grp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
		const newGroup: FptZoneGroup = {
			id,
			name: groupName,
			zones: cleanZones,
			...(fb ? { fault_block: fb } : {}),
			...(ps ? { pressure_system: ps } : {})
		};
		this.zoneGroups = [...updated, newGroup];
		this.groupMode = 'custom';
		return newGroup;
	}

	setZoneGroupMeta(
		id: string,
		patch: { fault_block?: string | null; pressure_system?: string | null }
	): void {
		this.zoneGroups = this.zoneGroups.map((g) => {
			if (g.id !== id) return g;
			const nextFb =
				patch.fault_block !== undefined
					? (patch.fault_block ?? '').trim() || null
					: (g.fault_block ?? null);
			const nextPs =
				patch.pressure_system !== undefined
					? (patch.pressure_system ?? '').trim() || null
					: (g.pressure_system ?? null);
			return {
				...g,
				fault_block: nextFb,
				pressure_system: nextPs
			};
		});
	}

	renameZoneGroup(id: string, nextName: string): void {
		const trimmed = nextName.trim();
		if (!trimmed) return;
		const existing = this.zoneGroups.find((g) => g.id === id);
		if (!existing) return;
		const oldName = existing.name;
		if (oldName === trimmed) return;

		this.zoneGroups = this.zoneGroups.map((g) => (g.id === id ? { ...g, name: trimmed } : g));

		// Migrate per-compartment overrides & fluid systems
		const ovKey = this.findKeyCI(this.overridesByZone, oldName);
		if (ovKey) {
			const nextOv = { ...this.overridesByZone };
			nextOv[trimmed] = nextOv[ovKey];
			if (ovKey !== trimmed) delete nextOv[ovKey];
			this.overridesByZone = nextOv;
		}
		const flKey = this.findKeyCI(this.allowedFluidsByZone, oldName);
		if (flKey) {
			const nextFl = { ...this.allowedFluidsByZone };
			nextFl[trimmed] = nextFl[flKey];
			if (flKey !== trimmed) delete nextFl[flKey];
			this.allowedFluidsByZone = nextFl;
		}
		if (this.activeZone.trim().toUpperCase() === oldName.trim().toUpperCase()) {
			this.activeZone = trimmed;
		}
	}

	toggleZoneInGroup(groupId: string, rawZone: string): void {
		const zClean = rawZone.trim();
		if (!zClean) return;
		const zUp = zClean.toUpperCase();
		const target = this.zoneGroups.find((g) => g.id === groupId);
		if (!target) return;
		const alreadyInTarget = target.zones.some((z) => z.trim().toUpperCase() === zUp);
		const targetScope = this.groupScopeKey(target);

		this.zoneGroups = this.zoneGroups.map((g) => {
			if (g.id === groupId) {
				return {
					...g,
					zones: alreadyInTarget
						? g.zones.filter((z) => z.trim().toUpperCase() !== zUp)
						: [...g.zones, zClean]
				};
			}
			// Remove from another group only when it shares the same (well, fault_block) scope
			if (!alreadyInTarget && this.groupScopeKey(g) === targetScope) {
				return { ...g, zones: g.zones.filter((z) => z.trim().toUpperCase() !== zUp) };
			}
			return g;
		});

		if (!alreadyInTarget && this.activeZone.trim().toUpperCase() === zUp) {
			this.activeZone = target.name;
		}
	}

	deleteZoneGroup(id: string): void {
		const target = this.zoneGroups.find((g) => g.id === id);
		if (!target) return;
		this.zoneGroups = this.zoneGroups.filter((g) => g.id !== id);
		if (this.activeZone.trim().toUpperCase() === target.name.trim().toUpperCase()) {
			this.activeZone = 'ALL';
		}
		if (this.colorBy === 'group' && this.groupMode === 'custom' && !this.zoneGroups.some((g) => g.zones.length > 0)) {
			this.colorBy = 'fluid';
		}
	}

	resetZoneGroups(): void {
		this.zoneGroups = [];
		this.activeZone = 'ALL';
		if (this.colorBy === 'group' && this.groupMode === 'custom') this.colorBy = 'fluid';
	}

	importZoneGroupsFromTops(mode: 'block_system' | 'system' | 'block' = 'block_system'): number {
		const scopeWells = this.scopeWells();
		const targetWells = scopeWells
			? projectData.wells.filter((w) => scopeWells.includes(w.name))
			: projectData.wells;
		const derived = deriveCompartmentGroupsFromTops(targetWells, {
			mode,
			selectedBlocks: this.useZoneFilter ? workbench.selectedBlocks : [],
			selectedPressureSystems: this.useZoneFilter ? workbench.selectedPressureSystems : []
		});
		if (derived.length === 0) {
			appStatus.warn('No formation tops with Fault Block or Pressure System tags found.');
			return 0;
		}
		const now = Date.now().toString(36);
		this.zoneGroups = derived.map((g, idx) => ({
			id: `fpt_tops_${now}_${idx}`,
			name: g.name,
			zones: g.zones,
			fault_block: g.fault_block ?? null,
			pressure_system: g.pressure_system ?? null,
			...(g.wells.length === 1 && this.groupByWell ? { well_name: g.wells[0] } : {})
		}));
		this.groupMode = 'custom';
		this.activeZone = 'ALL';
		appStatus.success(`Seeded ${derived.length} custom group(s) from Formation Tops.`);
		return derived.length;
	}

	/** Promote current custom FPT groups back onto Formation Tops (`fault_block` & `pressure_system`) and optionally switch back to live Tops mode. */
	async syncZoneGroupsToTops(switchToTopsMode = true): Promise<number> {
		const pid = workbench.projectId;
		if (!pid) return 0;
		const activeGroups = this.zoneGroups.filter((g) => g.name.trim() && g.zones.length > 0);
		if (activeGroups.length === 0) {
			appStatus.warn('Define at least one custom FPT group before promoting to Tops.');
			return 0;
		}
		this.isSaving = true;
		let updatedWells = 0;
		try {
			const scopeWells = this.scopeWells();
			const targetWells = scopeWells
				? projectData.wells.filter((w) => scopeWells.includes(w.name))
				: projectData.wells;

			for (const w of targetWells) {
				const tops = w.formation_tops ?? [];
				if (tops.length === 0) continue;
				let changed = false;
				const nextTops = tops
					.filter((t) => t.name && typeof t.depth === 'number' && Number.isFinite(t.depth))
					.map((t) => {
						const tUp = t.name.trim().toUpperCase();
						const tFbUp = (t.fault_block ?? '').trim().toUpperCase();
						// Match block-scoped groups strictly when top already has a fault block, else fall back to unscoped
						const match =
							activeGroups.find(
								(g) =>
									(!g.well_name || g.well_name === w.name) &&
									Boolean((g.fault_block ?? '').trim()) &&
									(g.fault_block ?? '').trim().toUpperCase() === tFbUp &&
									g.zones.some((z) => z.trim().toUpperCase() === tUp)
							) ??
							activeGroups.find(
								(g) =>
									(!g.well_name || g.well_name === w.name) &&
									(!tFbUp || !(g.fault_block ?? '').trim()) &&
									g.zones.some((z) => z.trim().toUpperCase() === tUp)
							);
						if (!match) {
							return {
								name: t.name,
								depth: Number(t.depth),
								fault_block: t.fault_block ?? null,
								pressure_system: t.pressure_system ?? null
							};
						}
						let nextFb = (match.fault_block ?? '').trim() || (t.fault_block ?? null);
						let nextPs = (match.pressure_system ?? '').trim() || match.name.trim();
						if (!match.pressure_system && nextPs.includes(' · ')) {
							const [fbPart, psPart] = nextPs.split(' · ', 2).map((s) => s.trim());
							if (fbPart && psPart) {
								if (!nextFb) nextFb = fbPart;
								nextPs = psPart;
							}
						}
						if (nextFb !== (t.fault_block ?? null) || nextPs !== (t.pressure_system ?? null)) {
							changed = true;
						}
						return {
							name: t.name,
							depth: Number(t.depth),
							fault_block: nextFb,
							pressure_system: nextPs
						};
					});

				if (changed && nextTops.length > 0) {
					await saveAncillaryItems(pid, w.name, 'formation_tops', 'tops', nextTops);
					projectData.syncWellTopsInSummary(w.name, nextTops);
					if (workbench.wellId === w.name) {
						wellData.tops = nextTops.map((t, i) => ({
							id: `top-${i}-${t.name}`,
							...t
						}));
					}
					updatedWells++;
				}
			}

			if (updatedWells > 0) {
				if (switchToTopsMode) {
					this.groupMode = 'tops';
					this.activeZone = 'ALL';
				}
				this.statusMsg = `Promoted groups to Formation Tops for ${updatedWells} well(s) ✓`;
				appStatus.success(this.statusMsg);
				if (projectData.stickPlotResult) void projectData.loadStickPlot(true);
				await this.analyze();
			} else {
				if (switchToTopsMode) {
					this.groupMode = 'tops';
					this.activeZone = 'ALL';
				}
				appStatus.info('Formation Tops already match the current FPT groups.');
			}
			return updatedWells;
		} catch (e: any) {
			this.error = e?.message || 'Failed to sync FPT groups to Formation Tops';
			return 0;
		} finally {
			this.isSaving = false;
		}
	}

	buildZoneGroupsPayload(): Array<{
		name: string;
		zones: string[];
		well_name?: string;
		fault_block?: string;
		pressure_system?: string;
		allowed_fluids?: FptPhase[];
	}> {
		return this.zoneGroups
			.filter((g) => g.name.trim() && g.zones.length > 0)
			.map((g) => {
				const name = g.name.trim();
				const flKey = this.findKeyCI(this.allowedFluidsByZone, name);
				const explicitFluids = flKey ? this.allowedFluidsByZone[flKey] : undefined;
				const fb = (g.fault_block ?? '').trim();
				const ps = (g.pressure_system ?? '').trim();
				return {
					name,
					zones: [...g.zones],
					...(this.groupByWell && g.well_name ? { well_name: g.well_name } : {}),
					...(fb ? { fault_block: fb } : {}),
					...(ps ? { pressure_system: ps } : {}),
					...(explicitFluids?.length ? { allowed_fluids: [...explicitFluids] } : {})
				};
			});
	}

	buildAllowedFluidsByZone(): Record<string, FptPhase[]> {
		const out: Record<string, FptPhase[]> = {};
		for (const [z, fls] of Object.entries(this.allowedFluidsByZone)) {
			if (z && Array.isArray(fls) && fls.length > 0) {
				out[z] = [...fls];
			}
		}
		return out;
	}

	/** Selected well subset (null = all wells). */
	scopeWells(): string[] | null {
		const sel = projectData.selectedWellNames;
		return sel.length > 0 && sel.length < projectData.wells.length ? [...sel] : null;
	}

	scopeZones(): string[] | null {
		return this.useZoneFilter && workbench.selectedZones.length > 0
			? [...workbench.selectedZones]
			: null;
	}

	/** Well-scope segment ('all', 'well:NAME', or 'wells:A+B') for isolating settings per well or field-wide. */
	wellScopeKey(wells: string[] | null = this.scopeWells()): string {
		if (!wells || wells.length === 0) return 'all';
		const norm = [...new Set(wells.map((w) => w.trim()).filter(Boolean))].sort();
		if (norm.length === 0) return 'all';
		return norm.length === 1 ? `well:${norm[0]}` : `wells:${norm.join('+')}`;
	}

	/** Storage key for `module_params.fpt`: keyed strictly by well scope so zone-filter changes never break saved settings. */
	settingsKey(wells: string[] | null = this.scopeWells()): string {
		return this.wellScopeKey(wells);
	}

	/** Human-readable label for the active well scope. */
	settingsLabel(wells: string[] | null = this.scopeWells()): string {
		if (!wells || wells.length === 0) return 'All wells';
		const norm = [...new Set(wells.map((w) => w.trim()).filter(Boolean))].sort();
		return norm.length === 1
			? norm[0]
			: `${norm.length} wells (${norm.slice(0, 2).join(', ')}${norm.length > 2 ? '…' : ''})`;
	}

	/** Number of wells currently targeted by the active scope. */
	activeWellCount(): number {
		const w = this.scopeWells();
		return w ? w.length : projectData.wells.length;
	}

	/** Reset only per-scope interpretation settings (preserving display preferences like units/method). */
	private resetInterpretationState(): void {
		this.overrides = DEFAULT_OVERRIDES();
		this.overridesByZone = {};
		this.zoneGroups = [];
		this.groupMode = 'tops';
		this.allowedFluidsByZone = {};
		this.allowedFluids = ['OIL', 'WATER'];
		this.fluidSystem = 'OIL_WATER';
		this.activeZone = 'ALL';
		this.filterPlotToActiveZone = false;
		this.sharedRegionalWater = false;
		this.sharedRegionalWaterByWell = {};
		this.refDensity = null;
		this.selectedIds = [];
		this.lastApplied = null;
		this.error = null;
		if (this.colorBy === 'group') this.colorBy = 'fluid';
	}

	private hasNonDefaultInterpretation(): boolean {
		if (this.groupMode !== 'tops') return true;
		if (this.zoneGroups.length > 0) return true;
		if (Object.keys(this.overridesByZone).length > 0) return true;
		if (Object.keys(this.allowedFluidsByZone).length > 0) return true;
		if (FPT_PHASES.some((ph) => this.overrides[ph]?.enabled)) return true;
		if (this.sharedRegionalWater) return true;
		if (Object.keys(this.sharedRegionalWaterByWell).length > 0) return true;
		if (this.refDensity !== null) return true;
		if (this.fluidSystem !== 'OIL_WATER') return true;
		return false;
	}

	private resolveGroupModeFromSnapshot(p: Record<string, any>, groups: FptZoneGroup[]): FptGroupMode {
		const validModes: FptGroupMode[] = [
			'tops',
			'block_system',
			'pressure_system',
			'fault_block',
			'zone',
			'custom',
			'none'
		];
		if (typeof p.groupMode === 'string' && validModes.includes(p.groupMode as FptGroupMode)) {
			return p.groupMode as FptGroupMode;
		}
		if (p.groupZones === false) return 'none';
		if (groups.some((g) => g.zones.length > 0)) return 'custom';
		return 'tops';
	}

	private applySnapshot(p: Record<string, any>): void {
		if (p.pressureUnit) this.pressureUnit = p.pressureUnit;
		if (p.depthUnit) this.depthUnit = p.depthUnit;
		if (p.method) this.method = p.method;
		if (Number.isFinite(p.nSimulations)) this.nSimulations = p.nSimulations;
		if (Number.isFinite(p.gaugeUncertaintyPsi)) this.gaugeUncertaintyPsi = Math.max(0, Number(p.gaugeUncertaintyPsi));
		if (Number.isFinite(p.depthUncertaintyM)) this.depthUncertaintyM = Math.max(0, Number(p.depthUncertaintyM));
		if (typeof p.useZoneFilter === 'boolean') this.useZoneFilter = p.useZoneFilter;
		if (typeof p.groupByWell === 'boolean') this.groupByWell = p.groupByWell;
		if (Array.isArray(p.zoneGroups)) {
			this.zoneGroups = p.zoneGroups
				.filter((g: any) => g && typeof g.name === 'string' && Array.isArray(g.zones))
				.map((g: any, idx: number) => ({
					id: typeof g.id === 'string' && g.id ? g.id : `grp_restored_${idx}`,
					name: g.name,
					zones: g.zones.map((z: any) => String(z).trim()).filter(Boolean),
					...(typeof g.well_name === 'string' && g.well_name.trim()
						? { well_name: g.well_name.trim() }
						: {}),
					...(typeof g.fault_block === 'string' && g.fault_block.trim()
						? { fault_block: g.fault_block.trim() }
						: {}),
					...(typeof g.pressure_system === 'string' && g.pressure_system.trim()
						? { pressure_system: g.pressure_system.trim() }
						: {})
				}));
		} else {
			this.zoneGroups = [];
		}
		this.groupMode = this.resolveGroupModeFromSnapshot(p, this.zoneGroups);
		this.activeZone = p.activeZone || 'ALL';
		const def = DEFAULT_OVERRIDES();
		if (p.overrides) {
			this.overrides = {
				GAS: { ...def.GAS, ...(p.overrides.GAS ?? {}) },
				OIL: { ...def.OIL, ...(p.overrides.OIL ?? {}) },
				WATER: { ...def.WATER, ...(p.overrides.WATER ?? {}) }
			};
		} else {
			this.overrides = def;
		}
		if (p.overridesByZone && typeof p.overridesByZone === 'object') {
			const merged: Record<string, Record<FptPhase, FptOverride>> = {};
			for (const [z, ovMap] of Object.entries(p.overridesByZone)) {
				const zDef = DEFAULT_OVERRIDES();
				merged[z] = {
					GAS: { ...zDef.GAS, ...((ovMap as any)?.GAS ?? {}) },
					OIL: { ...zDef.OIL, ...((ovMap as any)?.OIL ?? {}) },
					WATER: { ...zDef.WATER, ...((ovMap as any)?.WATER ?? {}) }
				};
			}
			this.overridesByZone = merged;
		} else {
			this.overridesByZone = {};
		}
		this.refDensity = p.refDensity ?? null;
		if (p.excessRefMode === 'shared' || p.excessRefMode === 'per_group') {
			this.excessRefMode = p.excessRefMode;
		}
		this.sharedRegionalWater = Boolean(p.sharedRegionalWater);
		if (p.sharedRegionalWaterByWell && typeof p.sharedRegionalWaterByWell === 'object') {
			const cleanSrw: Record<string, boolean> = {};
			for (const [wn, flag] of Object.entries(p.sharedRegionalWaterByWell)) {
				if (wn && flag) cleanSrw[wn] = true;
			}
			this.sharedRegionalWaterByWell = cleanSrw;
		} else {
			this.sharedRegionalWaterByWell = {};
		}
		if (typeof p.showHydrostaticLine === 'boolean') this.showHydrostaticLine = p.showHydrostaticLine;
		if (Number.isFinite(p.hydrostaticDensity)) this.hydrostaticDensity = p.hydrostaticDensity;
		if (Array.isArray(p.allowedFluids) && p.allowedFluids.length > 0) {
			this.allowedFluids = p.allowedFluids;
		} else {
			this.allowedFluids = ['OIL', 'WATER'];
		}
		if (p.allowedFluidsByZone && typeof p.allowedFluidsByZone === 'object') {
			const cleaned: Record<string, FptPhase[]> = {};
			for (const [z, fls] of Object.entries(p.allowedFluidsByZone)) {
				if (Array.isArray(fls) && fls.length > 0) cleaned[z] = fls as FptPhase[];
			}
			this.allowedFluidsByZone = cleaned;
		} else {
			this.allowedFluidsByZone = {};
		}
		this.fluidSystem = p.fluidSystem || this.inferFluidSystem(this.allowedFluids);
		if ('autoMinMobility' in p) this.autoMinMobility = p.autoMinMobility;
		if (typeof p.autoSupercharge === 'boolean') this.autoSupercharge = p.autoSupercharge;
		if (typeof p.autoAssignFluids === 'boolean') this.autoAssignFluids = p.autoAssignFluids;
	}

	/**
	 * Resolve the latest saved `module_params.fpt` entry matching the active well scope,
	 * regardless of zone-filter selection (supports new well-only keys and legacy zone-suffixed keys).
	 */
	private resolveScopedSavedEntry(
		modMap: Record<string, any> | undefined,
		wells: string[] | null = this.scopeWells()
	): { entry: any; key: string } | null {
		if (!modMap || typeof modMap !== 'object' || Object.keys(modMap).length === 0) return null;
		const targetWellKey = this.wellScopeKey(wells);
		let best: { entry: any; key: string; ts: number; exactKey: boolean } | null = null;

		for (const [rawKey, entry] of Object.entries(modMap)) {
			if (!entry || typeof entry !== 'object') continue;
			let entryWellKey: string;
			if (rawKey.startsWith('well:') || rawKey.startsWith('wells:')) {
				const sep = rawKey.indexOf('|');
				entryWellKey = sep >= 0 ? rawKey.slice(0, sep) : rawKey;
			} else if (rawKey === 'all') {
				const savedWells = Array.isArray(entry.selection?.well_names)
					? entry.selection.well_names
					: null;
				entryWellKey = this.wellScopeKey(savedWells);
			} else {
				// Legacy zones-only key: infer well scope from recorded selection.well_names
				const savedWells = Array.isArray(entry.selection?.well_names)
					? entry.selection.well_names
					: null;
				entryWellKey = this.wellScopeKey(savedWells);
			}
			if (entryWellKey !== targetWellKey) continue;
			const ts = new Date(entry.saved_at || 0).getTime() || 0;
			const exactKey = rawKey === targetWellKey;
			if (
				!best ||
				ts > best.ts ||
				(ts === best.ts && exactKey && !best.exactKey)
			) {
				best = { entry, key: rawKey, ts, exactKey };
			}
		}

		return best ? { entry: best.entry, key: best.key } : null;
	}

	/**
	 * Compose a multi-well view by merging each selected well's saved (or in-session draft)
	 * individual interpretation (zone groups, manual overrides, fluid systems, regional water).
	 */
	composeFromPerWellSettings(
		targetWells: string[] | null = this.scopeWells(),
		separateByWell: boolean = this.groupByWell
	): boolean {
		const pid = workbench.projectId;
		if (!pid) return false;
		const candidates =
			targetWells && targetWells.length > 0
				? [...new Set(targetWells.map((w) => w.trim()).filter(Boolean))]
				: projectData.wells.map((w) => w.name);
		if (candidates.length <= 1) return false;

		const modMap = (projectData.projectModuleParams as any)?.fpt;
		const perWellParams: Array<{ wn: string; params: Record<string, any> }> = [];
		for (const wn of candidates) {
			const draft = this.sessionDrafts.get(`${pid}|well:${wn}`);
			const saved = this.resolveScopedSavedEntry(modMap, [wn])?.entry?.params;
			const params = draft ?? saved;
			if (params && typeof params === 'object') {
				perWellParams.push({ wn, params });
			}
		}
		if (perWellParams.length === 0) return false;

		const composedGroups: FptZoneGroup[] = [];
		const composedOverridesByZone: Record<string, Record<FptPhase, FptOverride>> = {};
		const composedFluidsByZone: Record<string, FptPhase[]> = {};
		const composedSrwByWell: Record<string, boolean> = {};
		const allAllowedFluids = new Set<FptPhase>();

		// Detect group name collisions across wells for pooled mode
		const groupNameCounts = new Map<string, number>();
		for (const { params } of perWellParams) {
			if (!Array.isArray(params.zoneGroups)) continue;
			for (const g of params.zoneGroups) {
				const k = String(g?.name || '').trim().toUpperCase();
				if (k) groupNameCounts.set(k, (groupNameCounts.get(k) ?? 0) + 1);
			}
		}

		const mergeWellGlobalOv = (
			baseOv: Record<FptPhase, FptOverride>,
			wellGlobalOv: any
		): Record<FptPhase, FptOverride> => {
			if (!wellGlobalOv || typeof wellGlobalOv !== 'object') return baseOv;
			const out = { ...baseOv };
			for (const ph of FPT_PHASES) {
				if (!out[ph]?.enabled && wellGlobalOv[ph]?.enabled) {
					out[ph] = { ...DEFAULT_OVERRIDES()[ph], ...wellGlobalOv[ph] };
				}
			}
			return out;
		};

		let idxCounter = 0;
		for (const { wn, params } of perWellParams) {
			const wellFluids: FptPhase[] =
				Array.isArray(params.allowedFluids) && params.allowedFluids.length > 0
					? params.allowedFluids
					: ['OIL', 'WATER'];
			for (const fl of wellFluids) allAllowedFluids.add(fl);
			if (params.sharedRegionalWater) {
				composedSrwByWell[wn] = true;
			}

			const mapName = (rawName: string): string => {
				const clean = rawName.trim();
				if (separateByWell) return `${wn} · ${clean}`;
				return (groupNameCounts.get(clean.toUpperCase()) ?? 0) > 1 ? `${wn} · ${clean}` : clean;
			};

			const wellOvByZone =
				params.overridesByZone && typeof params.overridesByZone === 'object'
					? (params.overridesByZone as Record<string, any>)
					: {};
			const wellFlByZone =
				params.allowedFluidsByZone && typeof params.allowedFluidsByZone === 'object'
					? (params.allowedFluidsByZone as Record<string, any>)
					: {};

			const mappedGroupNames = new Set<string>();
			const wellMode = this.resolveGroupModeFromSnapshot(
				params,
				Array.isArray(params.zoneGroups) ? params.zoneGroups : []
			);
			if (wellMode === 'custom' && Array.isArray(params.zoneGroups)) {
				for (const g of params.zoneGroups) {
					const rawGName = String(g?.name || '').trim();
					const zones = Array.isArray(g?.zones)
						? g.zones.map((z: any) => String(z).trim()).filter(Boolean)
						: [];
					if (!rawGName || zones.length === 0) continue;
					const outName = mapName(rawGName);
					mappedGroupNames.add(rawGName.toUpperCase());
					composedGroups.push({
						id: `grp_composed_${idxCounter++}_${wn}`,
						name: outName,
						zones,
						...(separateByWell ? { well_name: wn } : {}),
						...(typeof g?.fault_block === 'string' && g.fault_block.trim()
							? { fault_block: g.fault_block.trim() }
							: {}),
						...(typeof g?.pressure_system === 'string' && g.pressure_system.trim()
							? { pressure_system: g.pressure_system.trim() }
							: {})
					});

					// Carry over overrides for this group (falling back to well's global overrides)
					const ovKey = this.findKeyCI(wellOvByZone, rawGName);
					const def = DEFAULT_OVERRIDES();
					let gOv: Record<FptPhase, FptOverride> = ovKey
						? {
								GAS: { ...def.GAS, ...(wellOvByZone[ovKey]?.GAS ?? {}) },
								OIL: { ...def.OIL, ...(wellOvByZone[ovKey]?.OIL ?? {}) },
								WATER: { ...def.WATER, ...(wellOvByZone[ovKey]?.WATER ?? {}) }
							}
						: def;
					gOv = mergeWellGlobalOv(gOv, params.overrides);
					if (FPT_PHASES.some((ph) => gOv[ph]?.enabled)) {
						composedOverridesByZone[outName] = gOv;
					}

					// Carry over fluid system for this group (falling back to well's allowedFluids)
					const flKey = this.findKeyCI(wellFlByZone, rawGName);
					const gFl = flKey && Array.isArray(wellFlByZone[flKey]) ? wellFlByZone[flKey] : wellFluids;
					if (gFl.length > 0) {
						composedFluidsByZone[outName] = [...gFl] as FptPhase[];
						for (const fl of gFl as FptPhase[]) allAllowedFluids.add(fl);
					}
				}
			}

			// Carry over per-zone overrides & fluid systems for ungrouped zones on this well
			for (const [rawZ, ovVal] of Object.entries(wellOvByZone)) {
				if (!rawZ || mappedGroupNames.has(rawZ.trim().toUpperCase())) continue;
				const def = DEFAULT_OVERRIDES();
				const mergedOv: Record<FptPhase, FptOverride> = {
					GAS: { ...def.GAS, ...((ovVal as any)?.GAS ?? {}) },
					OIL: { ...def.OIL, ...((ovVal as any)?.OIL ?? {}) },
					WATER: { ...def.WATER, ...((ovVal as any)?.WATER ?? {}) }
				};
				if (FPT_PHASES.some((ph) => mergedOv[ph]?.enabled)) {
					composedOverridesByZone[separateByWell ? `${wn} · ${rawZ}` : rawZ] = mergedOv;
				}
			}
			for (const [rawZ, flVal] of Object.entries(wellFlByZone)) {
				if (!rawZ || mappedGroupNames.has(rawZ.trim().toUpperCase())) continue;
				if (Array.isArray(flVal) && flVal.length > 0) {
					composedFluidsByZone[separateByWell ? `${wn} · ${rawZ}` : rawZ] = [
						...(flVal as FptPhase[])
					];
					for (const fl of flVal as FptPhase[]) allAllowedFluids.add(fl);
				}
			}
		}

		const firstP = perWellParams[0].params;
		if (firstP.pressureUnit) this.pressureUnit = firstP.pressureUnit;
		if (firstP.method) this.method = firstP.method;
		this.zoneGroups = composedGroups;
		this.overridesByZone = composedOverridesByZone;
		this.allowedFluidsByZone = composedFluidsByZone;
		this.sharedRegionalWaterByWell = composedSrwByWell;
		this.sharedRegionalWater = !separateByWell && Object.keys(composedSrwByWell).length > 0;
		const mergedAllowed = FPT_PHASES.filter((p) => allAllowedFluids.has(p));
		if (mergedAllowed.length > 0) {
			this.allowedFluids = mergedAllowed;
			this.fluidSystem = this.inferFluidSystem(mergedAllowed);
		}
		this.groupMode =
			composedGroups.length > 0
				? 'custom'
				: this.resolveGroupModeFromSnapshot(firstP, []);
		const names = perWellParams.map((x) => x.wn);
		this.statusMsg = `Loaded saved interpretations from ${names.length} well(s): ${names.join(', ')}`;
		return true;
	}

	/** Re-sync the current multi-well view from individual wells' saved interpretations. */
	syncFromIndividualWells(): void {
		const pid = workbench.projectId;
		if (!pid || this.activeWellCount() <= 1) return;
		this.analyzeSeq++;
		this.resetInterpretationState();
		const ok = this.composeFromPerWellSettings(this.scopeWells(), this.groupByWell);
		if (!ok) {
			this.statusMsg = `No saved individual-well FPT settings found for ${this.settingsLabel()}`;
		}
		this.settingsLoadedKey = `${pid}|${this.settingsKey()}`;
	}

	/** Toggle between comparing wells separately vs pooling across wells in multi-well view. */
	setGroupByWell(separate: boolean): void {
		if (this.groupByWell === separate) return;
		this.groupByWell = separate;
		if (this.activeWellCount() > 1) {
			// Re-compose if we haven't saved an explicit override for this multi-well combination
			const modMap = (projectData.projectModuleParams as any)?.fpt;
			const hasExplicitMulti = Boolean(this.resolveScopedSavedEntry(modMap));
			if (!hasExplicitMulti) {
				this.resetInterpretationState();
				this.composeFromPerWellSettings(this.scopeWells(), separate);
			}
		}
	}

	/**
	 * Transition cleanly between well scopes (e.g. well-by-well QC -> another well -> multi-well compare).
	 * Stashes any unsaved in-session interpretation for the outgoing well scope, cancels stale
	 * in-flight requests, resets interpretation state, and restores saved/draft settings (or auto-composes
	 * per-well saved interpretations when viewing 2+ wells together).
	 */
	switchScope(prevWellScopeId: string | null): void {
		const pid = workbench.projectId;
		if (!pid) return;
		if (prevWellScopeId && this.hasNonDefaultInterpretation()) {
			this.sessionDrafts.set(prevWellScopeId, this.snapshot());
		}
		// Invalidate any in-flight /analyze request from the previous well scope
		this.analyzeSeq++;
		const curWellScopeId = `${pid}|${this.wellScopeKey()}`;
		const draft = this.sessionDrafts.get(curWellScopeId);
		this.resetInterpretationState();
		if (draft) {
			this.applySnapshot(draft);
			this.settingsLoadedKey = `${pid}|${this.settingsKey()}`;
			this.statusMsg = `Switched to ${this.settingsLabel()}`;
			return;
		}
		const restored = this.restoreSettings(true, false);
		if (restored) return;

		// When viewing 2+ wells with no explicit multi-well save yet, automatically carry forward
		// each selected well's individual saved interpretation so lines & contacts persist together!
		if (this.activeWellCount() > 1) {
			const composed = this.composeFromPerWellSettings(this.scopeWells(), this.groupByWell);
			if (composed) {
				const modMap = (projectData.projectModuleParams as any)?.fpt;
				this.settingsLoadedKey = modMap ? `${pid}|${this.settingsKey()}` : '';
				return;
			}
		}

		const modMap = (projectData.projectModuleParams as any)?.fpt;
		// Only mark loaded if module_params is already populated; otherwise allow late async load to restore
		this.settingsLoadedKey = modMap ? `${pid}|${this.settingsKey()}` : '';
		this.statusMsg = `Clean interpretation scope: ${this.settingsLabel()}`;
	}

	private base(): string | null {
		const pid = workbench.projectId;
		return pid ? `/quick_pp/workspace/projects/${encodeURIComponent(pid)}/fpt` : null;
	}

	buildOverrides(ovRecord: Record<FptPhase, FptOverride> = this.overrides): Record<string, any> {
		const out: Record<string, any> = {};
		for (const ph of FPT_PHASES) {
			const ov = ovRecord[ph];
			if (!ov?.enabled || ov.density === null || !Number.isFinite(Number(ov.density))) continue;
			const entry: Record<string, any> = { density_gcc: Number(ov.density) };
			if (
				ov.mode === 'anchor' &&
				Number.isFinite(Number(ov.anchorTvdss)) &&
				Number.isFinite(Number(ov.anchorPressure)) &&
				ov.anchorTvdss !== null &&
				ov.anchorPressure !== null
			) {
				entry.anchor_tvdss = Number(ov.anchorTvdss);
				entry.anchor_pressure = Number(ov.anchorPressure);
			}
			out[ph] = entry;
		}
		return out;
	}

	buildOverridesByZone(): Record<string, Record<string, any>> {
		const out: Record<string, Record<string, any>> = {};
		for (const [z, ovMap] of Object.entries(this.overridesByZone)) {
			const built = this.buildOverrides(ovMap);
			if (Object.keys(built).length > 0) {
				out[z] = built;
			}
		}
		return out;
	}

	getOverridesForZone(zone?: string): Record<FptPhase, FptOverride> {
		const z = zone ?? this.activeZone;
		if (!z || z === 'ALL') return this.overrides;
		const existingKey = Object.keys(this.overridesByZone).find(
			(k) => k.trim().toUpperCase() === z.trim().toUpperCase()
		);
		const def = DEFAULT_OVERRIDES();
		if (!existingKey || !this.overridesByZone[existingKey]) {
			return def;
		}
		const existing = this.overridesByZone[existingKey];
		return {
			GAS: existing.GAS ?? def.GAS,
			OIL: existing.OIL ?? def.OIL,
			WATER: existing.WATER ?? def.WATER
		};
	}

	setOverride(ph: FptPhase, patch: Partial<FptOverride>, zone?: string): void {
		const z = zone ?? this.activeZone;
		if (!z || z === 'ALL') {
			this.overrides = { ...this.overrides, [ph]: { ...this.overrides[ph], ...patch } };
		} else {
			const existingKey = Object.keys(this.overridesByZone).find(
				(k) => k.trim().toUpperCase() === z.trim().toUpperCase()
			);
			const targetKey = existingKey ?? z;
			const current = this.getOverridesForZone(targetKey);
			this.overridesByZone = {
				...this.overridesByZone,
				[targetKey]: { ...current, [ph]: { ...current[ph], ...patch } }
			};
		}
	}

	resetOverrides(zone?: string): void {
		const z = zone ?? this.activeZone;
		if (!z || z === 'ALL') {
			this.overrides = DEFAULT_OVERRIDES();
		} else {
			const next = { ...this.overridesByZone };
			const existingKey = Object.keys(next).find(
				(k) => k.trim().toUpperCase() === z.trim().toUpperCase()
			);
			if (existingKey) delete next[existingKey];
			delete next[z];
			this.overridesByZone = next;
		}
	}

	async analyze(opts: { autoClassify?: boolean } = {}): Promise<void> {
		const base = this.base();
		if (!base) return;
		const seq = ++this.analyzeSeq;
		this.isLoading = true;
		this.error = null;
		try {
			const zoneGroupsPayload = this.buildZoneGroupsPayload();
			const allowedByZonePayload = this.buildAllowedFluidsByZone();
			const pointOverridesPayload: Record<string, { fluid_type?: FptFluid; test_quality?: FptQuality }> =
				{};
			for (const [id, e] of Object.entries(this.pointEdits)) {
				const clean: { fluid_type?: FptFluid; test_quality?: FptQuality } = {};
				if (e.fluid_type !== undefined) clean.fluid_type = e.fluid_type;
				if (e.test_quality !== undefined) clean.test_quality = e.test_quality;
				if (Object.keys(clean).length) pointOverridesPayload[id] = clean;
			}
			const body: Record<string, any> = {
				well_names: this.scopeWells(),
				zones: this.scopeZones(),
				fault_blocks:
					this.useZoneFilter && workbench.selectedBlocks.length > 0
						? [...workbench.selectedBlocks]
						: null,
				pressure_systems:
					this.useZoneFilter && workbench.selectedPressureSystems.length > 0
						? [...workbench.selectedPressureSystems]
						: null,
				active_zone: this.activeZone !== 'ALL' ? this.activeZone : null,
				group_by_zone: this.groupMode !== 'none',
				group_mode: this.groupMode,
				group_by_well: this.groupByWell,
				zone_groups:
					this.groupMode === 'custom' && zoneGroupsPayload.length > 0
						? zoneGroupsPayload
						: null,
				pressure_unit: this.pressureUnit,
				depth_unit: this.depthUnit,
				regression_method: this.method,
				// Keep global overrides separate from per-compartment overrides to avoid cross-zone leakage
				manual_overrides: this.buildOverrides(this.overrides),
				overrides_by_zone: this.buildOverridesByZone(),
				point_overrides: pointOverridesPayload,
				n_simulations: Math.max(0, Math.round(this.nSimulations || 0)),
				gauge_uncertainty: Math.max(0, Number(this.gaugeUncertaintyPsi || 0)) * PSI_TO_UNIT[this.pressureUnit],
				depth_uncertainty:
					Math.max(0, Number(this.depthUncertaintyM || 0)) / DEPTH_TO_M[this.depthUnit],
				include_log_reconciliation: true,
				allowed_fluids: this.allowedFluids,
				allowed_fluids_by_zone:
					Object.keys(allowedByZonePayload).length > 0 ? allowedByZonePayload : null,
				excess_reference_mode: this.excessRefMode,
				shared_regional_water: this.sharedRegionalWater,
				shared_regional_water_by_well:
					Object.keys(this.sharedRegionalWaterByWell).length > 0
						? this.sharedRegionalWaterByWell
						: null,
				ref_water_gradient:
					this.refDensity !== null && Number.isFinite(Number(this.refDensity))
						? densityToGradient(Number(this.refDensity), this.pressureUnit, this.depthUnit)
						: null
			};
			if (opts.autoClassify) {
				body.auto_classify = {
					min_mobility:
						this.autoMinMobility !== null && Number.isFinite(Number(this.autoMinMobility))
							? Number(this.autoMinMobility)
							: null,
					ransac_residual_threshold: this.autoSupercharge ? 0 : null,
					assign_unassigned: this.autoAssignFluids,
					allowed_fluids: this.getAllowedFluids()
				};
			}
			const res = await postJson<FptResult>(`${base}/analyze`, body);
			// Discard stale out-of-order response if another analyze() or scope switch happened
			if (seq !== this.analyzeSeq) return;
			if (opts.autoClassify) {
				// Turn server-side suggestions into reviewable (unsaved) local edits
				const next: Record<string, PointEdit> = { ...this.pointEdits };
				let n = 0;
				for (const p of res.points) {
					const e: PointEdit = { ...(next[String(p.id)] ?? {}), well_name: p.well_name };
					if (p.fluid_type !== p.fluid_type_stored) e.fluid_type = p.fluid_type;
					if (p.test_quality !== p.test_quality_stored) e.test_quality = p.test_quality;
					if (e.fluid_type !== undefined || e.test_quality !== undefined) {
						next[String(p.id)] = e;
						n++;
					}
				}
				this.pointEdits = next;
				this.statusMsg = `Auto-classify suggested changes for ${n} point(s) — review, then Save Assignments`;
			}
			this.result = res;
			if ((res as any)?.provenance) {
				projectData.setModuleProvenance('fpt', (res as any).provenance);
			}
			if (
				this.activeZone !== 'ALL' &&
				res.by_zone &&
				Object.keys(res.by_zone).length > 0 &&
				!this.findKeyCI(res.by_zone, this.activeZone)
			) {
				this.activeZone = res.active_zone ?? 'ALL';
			}
			const valid = new Set(res.points.map((p) => p.id));
			this.selectedIds = this.selectedIds.filter((id) => valid.has(id));
		} catch (e: any) {
			if (seq !== this.analyzeSeq) return;
			this.error = e?.message || 'FPT analysis failed';
			this.result = null;
		} finally {
			if (seq === this.analyzeSeq) {
				this.isLoading = false;
			}
		}
	}

	/** Locally assign fluid / quality to points (unsaved), then re-analyse. */
	async assign(ids: number[], patch: PointEdit): Promise<void> {
		if (!ids.length || !this.result) return;
		const byId = new Map(this.result.points.map((p) => [p.id, p]));
		const next: Record<string, PointEdit> = { ...this.pointEdits };
		for (const id of ids) {
			const p = byId.get(id);
			if (!p) continue;
			const e: PointEdit = { ...(next[String(id)] ?? {}), ...patch, well_name: p.well_name };
			// Drop fields that match the persisted value
			if (e.fluid_type !== undefined && e.fluid_type === p.fluid_type_stored) delete e.fluid_type;
			if (e.test_quality !== undefined && e.test_quality === p.test_quality_stored)
				delete e.test_quality;
			if (e.fluid_type !== undefined || e.test_quality !== undefined) next[String(id)] = e;
			else delete next[String(id)];
		}
		this.pointEdits = next;
		await this.analyze();
	}

	/** Ids of points whose QC was auto-applied from remarks / pressure rule and is not yet reviewed. */
	reviewIds = $derived((this.result?.points ?? []).filter((p) => p.qc_review).map((p) => p.id));

	/** Select every point that needs QC review. */
	selectReview(): void {
		this.selectedIds = [...this.reviewIds];
	}

	/**
	 * Accept the auto-applied QC of the given points as-is: persists the stored quality as a
	 * manual decision so the review flag clears. Points with unsaved edits are skipped
	 * (saving those edits already marks them reviewed).
	 */
	async acceptReview(ids: number[]): Promise<void> {
		const base = this.base();
		if (!base || !this.result) return;
		const want = new Set(ids);
		const updates = this.result.points
			.filter((p) => want.has(p.id) && p.qc_review && !this.pointEdits[String(p.id)])
			.map((p) => ({
				test_id: p.id,
				well_name: p.well_name,
				test_quality: p.test_quality_stored,
				fields: ['test_quality']
			}));
		if (!updates.length) return;
		this.isSaving = true;
		try {
			const res = await patchJson<{ updated: number }>(`${base}/points`, { updates });
			this.statusMsg = `Accepted auto QC for ${res.updated} point(s) ✓`;
			await this.analyze();
		} catch (e: any) {
			this.error = e?.message || 'Failed to accept QC review';
		} finally {
			this.isSaving = false;
		}
	}

	async discardEdits(): Promise<void> {
		this.pointEdits = {};
		this.statusMsg = 'Unsaved assignments discarded';
		await this.analyze();
	}

	async saveAssignments(): Promise<void> {
		const base = this.base();
		if (!base || this.pendingCount === 0) return;
		const byId = new Map((this.result?.points ?? []).map((p) => [p.id, p]));
		const updates = Object.entries(this.pointEdits)
			.map(([id, e]) => {
				const p = byId.get(Number(id));
				const wellName = e.well_name ?? p?.well_name;
				if (!wellName) return null;
				const fields: string[] = [];
				const payload: Record<string, any> = { test_id: Number(id), well_name: wellName };
				if (e.fluid_type !== undefined) {
					payload.fluid_type = e.fluid_type;
					fields.push('fluid_type');
				}
				if (e.test_quality !== undefined) {
					payload.test_quality = e.test_quality;
					fields.push('test_quality');
				}
				if (!fields.length) return null;
				return { ...payload, fields };
			})
			.filter(Boolean);
		if (!updates.length) return;
		this.isSaving = true;
		try {
			const res = await patchJson<{ updated: number }>(`${base}/points`, { updates });
			this.pointEdits = {};
			this.overlayCache.clear();
			this.overlayRevision++;
			this.statusMsg = `Saved ${res.updated} point assignment(s) ✓`;
			await this.analyze();
			void projectData.refreshSummary(workbench.projectId);
		} catch (e: any) {
			this.error = e?.message || 'Failed to save assignments';
		} finally {
			this.isSaving = false;
		}
	}

	/** Contact depth in metres TVDSS (storage/SHF reference). Optional zone target. */
	contactTvdssM(key: FptContactKey, zone?: string): number | null {
		const pickFrom = (contactsObj: Partial<Record<FptContactKey, FptContact>> | undefined): number | null => {
			if (!contactsObj) return null;
			const c =
				key === 'FWL'
					? (contactsObj.FWL ?? contactsObj.OWC ?? contactsObj.GWC)
					: contactsObj[key];
			return c && Number.isFinite(c.tvdss_p50_m) ? c.tvdss_p50_m : null;
		};
		const targetZone = zone ?? (this.activeZone !== 'ALL' ? this.activeZone : undefined);
		if (targetZone && this.result?.by_zone) {
			const matchedKey = Object.keys(this.result.by_zone).find(
				(k) => k.trim().toUpperCase() === targetZone.trim().toUpperCase()
			);
			if (matchedKey && this.result.by_zone[matchedKey]) {
				return pickFrom(this.result.by_zone[matchedKey].contacts);
			}
		}
		return pickFrom(this.result?.contacts);
	}

	/** Push the FWL into the multi-well SHF parameters (block-scoped when compartment has a single fault_block). */
	applyFwlToShf(key: 'FWL' | 'OWC' | 'GWC' = 'FWL', zone?: string): void {
		const targetZone = zone ?? (this.activeZone !== 'ALL' ? this.activeZone : this.scopeZones()?.[0]);
		const z = this.contactTvdssM(key, targetZone);
		if (z === null) return;
		const fwl = Number(z.toFixed(2));
		if (targetZone && targetZone !== 'ALL') {
			const members = this.memberZonesOf(targetZone);
			const bzKey = this.result?.by_zone
				? this.findKeyCI(this.result.by_zone, targetZone)
				: undefined;
			const zRes = bzKey ? this.result?.by_zone?.[bzKey] : undefined;
			const fbTag = (zRes?.fault_block ?? '').trim() || null;
			if (members.length > 0) {
				const nextMap = { ...projectData.shfParams.fwlByZone };
				for (const mz of members) {
					const mapKey = fbTag ? `${fbTag}::${mz}` : mz;
					nextMap[mapKey] = fwl;
				}
				projectData.shfParams.fwlByZone = nextMap;
				const blockNote = fbTag ? ` [${fbTag}]` : '';
				const fwlLabel = fwl.toFixed(1);
				this.lastApplied =
					members.length > 1
						? `FWL ${fwlLabel} m TVDSS → SHF${blockNote} zones: ${members.join(', ')} (${targetZone})`
						: `FWL ${fwlLabel} m TVDSS → SHF${blockNote} zone '${members[0]}'`;
			} else {
				projectData.shfParams.fwl = fwl;
				this.lastApplied = `FWL ${fwl.toFixed(1)} m TVDSS → SHF (field-wide)`;
			}
		} else {
			projectData.shfParams.fwl = fwl;
			this.lastApplied = `FWL ${fwl.toFixed(1)} m TVDSS → SHF (field-wide)`;
		}
		projectData.shfResult = null;
		appStatus.success(this.lastApplied);
	}

	async writeContactsToWells(owcName: 'FWL' | 'OWC' | 'GWC' = 'FWL', zone?: string): Promise<void> {
		const base = this.base();
		if (!base || !this.result) return;
		const targetZone = zone ?? this.activeZone;
		this.isSaving = true;
		try {
			// When viewing ALL with multiple compartments, write each compartment tagged with its member zones & fault_block
			if (
				(!targetZone || targetZone === 'ALL') &&
				this.groupMode !== 'none' &&
				this.result.by_zone &&
				Object.keys(this.result.by_zone).length > 1
			) {
				const writtenWells = new Set<string>();
				let nCompartments = 0;
				for (const [gName, zRes] of Object.entries(this.result.by_zone)) {
					const contacts: Record<string, number> = {};
					const gocC = zRes.contacts?.GOC;
					if (gocC && Number.isFinite(gocC.tvdss_p50_m)) contacts.GOC = gocC.tvdss_p50_m;
					const fwlC = zRes.contacts?.FWL ?? zRes.contacts?.OWC ?? zRes.contacts?.GWC;
					if (fwlC && Number.isFinite(fwlC.tvdss_p50_m)) contacts.FWL = fwlC.tvdss_p50_m;
					if (!Object.keys(contacts).length) continue;
					const members = this.memberZonesOf(gName);
					const gBlockTag = (zRes.fault_block ?? '').trim() || null;
					const gWells =
						Array.isArray(zRes.wells) && zRes.wells.length > 0
							? zRes.wells
							: [
									...new Set(
										(this.result?.points ?? [])
											.filter(
												(p) =>
													(p.zone_group || p.zone || '').trim().toUpperCase() ===
													gName.trim().toUpperCase()
											)
											.map((p) => p.well_name)
											.filter(Boolean)
									)
								];
					const res = await postJson<any>(`${base}/apply-contacts`, {
						contacts,
						well_names: gBlockTag && gWells.length > 0 ? gWells : this.scopeWells(),
						owc_name: owcName,
						zones: members.length > 0 ? members : null,
						group_name: gName,
						fault_block: gBlockTag
					});
					nCompartments++;
					for (const w of res.wells ?? []) {
						if (Object.keys(w.written ?? {}).length) writtenWells.add(w.well_name);
					}
				}
				if (nCompartments > 0) {
					this.lastApplied = `Contacts written for ${nCompartments} compartment(s) across ${writtenWells.size} well(s)`;
					void projectData.refreshSummary(workbench.projectId);
					if (projectData.stickPlotResult) void projectData.loadStickPlot(true);
				}
				return;
			}

			const contacts: Record<string, number> = {};
			const zGoc = this.contactTvdssM('GOC', targetZone !== 'ALL' ? targetZone : undefined);
			if (zGoc !== null) contacts.GOC = zGoc;
			const zFwl = this.contactTvdssM('FWL', targetZone !== 'ALL' ? targetZone : undefined);
			if (zFwl !== null) contacts.FWL = zFwl;
			if (!Object.keys(contacts).length) return;
			const members = targetZone && targetZone !== 'ALL' ? this.memberZonesOf(targetZone) : [];
			const bzKey =
				targetZone && targetZone !== 'ALL' && this.result?.by_zone
					? this.findKeyCI(this.result.by_zone, targetZone)
					: undefined;
			const targetRes = bzKey ? this.result?.by_zone?.[bzKey] : undefined;
			let scopedBlockTag = (targetRes?.fault_block ?? '').trim() || null;
			let scopedWells: string[] =
				Array.isArray(targetRes?.wells) && targetRes.wells.length > 0 ? targetRes.wells : [];
			if (!scopedBlockTag || scopedWells.length === 0) {
				const scopedPts = (this.result?.points ?? []).filter((p) => {
					if (!targetZone || targetZone === 'ALL') return true;
					return (p.zone_group || p.zone || '').trim().toUpperCase() === targetZone.trim().toUpperCase();
				});
				if (!scopedBlockTag) {
					const scopedBlocks = [
						...new Set(scopedPts.map((p) => (p.fault_block ?? '').trim()).filter(Boolean))
					];
					scopedBlockTag = scopedBlocks.length === 1 ? scopedBlocks[0] : null;
				}
				if (scopedWells.length === 0) {
					scopedWells = [...new Set(scopedPts.map((p) => p.well_name).filter(Boolean))];
				}
			}
			const res = await postJson<any>(`${base}/apply-contacts`, {
				contacts,
				well_names: scopedBlockTag && scopedWells.length > 0 ? scopedWells : this.scopeWells(),
				owc_name: owcName,
				zones: members.length > 0 ? members : null,
				group_name: targetZone && targetZone !== 'ALL' ? targetZone : null,
				fault_block: scopedBlockTag
			});
			const skipped = (res.wells ?? []).filter((w: any) => !Object.keys(w.written ?? {}).length);
			const scopeNote = members.length > 0 ? ` (${members.join(', ')})` : '';
			this.lastApplied = `Contacts${scopeNote} written to ${res.n_wells_written} well(s)${skipped.length ? ` · ${skipped.length} skipped (outside TVDSS range / no TVD)` : ''}`;
			void projectData.refreshSummary(workbench.projectId);
			if (projectData.stickPlotResult) void projectData.loadStickPlot(true);
		} catch (e: any) {
			this.error = e?.message || 'Failed to write contacts';
		} finally {
			this.isSaving = false;
		}
	}

	private snapshot(): Record<string, any> {
		return {
			pressureUnit: this.pressureUnit,
			depthUnit: this.depthUnit,
			method: this.method,
			nSimulations: this.nSimulations,
			gaugeUncertaintyPsi: this.gaugeUncertaintyPsi,
			depthUncertaintyM: this.depthUncertaintyM,
			useZoneFilter: this.useZoneFilter,
			groupMode: this.groupMode,
			groupZones: this.groupMode !== 'none',
			groupByWell: this.groupByWell,
			zoneGroups: $state.snapshot(this.zoneGroups),
			activeZone: this.activeZone,
			overrides: $state.snapshot(this.overrides),
			overridesByZone: $state.snapshot(this.overridesByZone),
			refDensity: this.refDensity,
			excessRefMode: this.excessRefMode,
			sharedRegionalWater: this.sharedRegionalWater,
			sharedRegionalWaterByWell: $state.snapshot(this.sharedRegionalWaterByWell),
			showHydrostaticLine: this.showHydrostaticLine,
			hydrostaticDensity: this.hydrostaticDensity,
			allowedFluids: $state.snapshot(this.allowedFluids),
			allowedFluidsByZone: $state.snapshot(this.allowedFluidsByZone),
			fluidSystem: this.fluidSystem,
			autoMinMobility: this.autoMinMobility,
			autoSupercharge: this.autoSupercharge,
			autoAssignFluids: this.autoAssignFluids,
			contacts: this.result
				? Object.fromEntries(
						Object.entries(this.result.contacts).map(([k, c]) => [
							k,
							{ p10_m: c?.tvdss_p10_m, p50_m: c?.tvdss_p50_m, p90_m: c?.tvdss_p90_m }
						])
					)
				: null
		};
	}

	/** Restore saved settings matching the current well scope (or compose from per-well saves when viewing 2+ wells). */
	restoreSettings(force = false, triggerAnalyze = true): boolean {
		const modMap = (projectData.projectModuleParams as any)?.fpt;
		const key = `${workbench.projectId}|${this.settingsKey()}`;
		if (!force && this.settingsLoadedKey === key) return false;
		const resolved = this.resolveScopedSavedEntry(modMap);
		const p = resolved?.entry?.params;
		if (p) {
			this.settingsLoadedKey = key;
			this.applySnapshot(p);
			this.statusMsg = `Restored saved FPT settings (${resolved?.entry?.label ?? this.settingsLabel()})`;
			if (triggerAnalyze) void this.analyze();
			return true;
		}
		if (this.activeWellCount() > 1 && modMap) {
			const composed = this.composeFromPerWellSettings(this.scopeWells(), this.groupByWell);
			this.settingsLoadedKey = key;
			if (composed) {
				if (triggerAnalyze) void this.analyze();
				return true;
			}
		}
		return false;
	}

	async saveSettings(): Promise<void> {
		const pid = workbench.projectId;
		if (!pid) return;
		try {
			if (this.pendingCount > 0) {
				await this.saveAssignments();
			}
			const key = this.settingsKey();
			const label = this.settingsLabel();
			const snap = this.snapshot();
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/module_params`,
				{
					entries: [
						{
							module: 'fpt',
							key,
							label,
							selection: { zones: this.scopeZones(), well_names: this.scopeWells() },
							params: snap
						}
					]
				}
			);
			const loadedId = `${pid}|${key}`;
			this.settingsLoadedKey = loadedId;
			this.sessionDrafts.set(`${pid}|${this.wellScopeKey()}`, snap);
			this.overlayCache.clear();
			this.overlayRevision++;
			if (res?.module_params) projectData.projectModuleParams = res.module_params;
			this.statusMsg = `FPT settings saved for ${label} ✓`;
		} catch (e: any) {
			this.error = e?.message || 'Failed to save FPT settings';
		}
	}

	reset(): void {
		this.analyzeSeq++;
		this.sessionDrafts.clear();
		this.overlayCache.clear();
		this.result = null;
		this.pointEdits = {};
		this.resetInterpretationState();
		this.statusMsg = null;
		this.settingsLoadedKey = '';
	}

	/**
	 * Fetch a cached FPT analysis for the single-well LogTrackCanvas overlay without mutating
	 * the Multi-Well FPT workbench state. Uses saved `module_params.fpt` (or in-session draft)
	 * matching either the single well (`scope === 'well'`) or field-wide (`scope === 'field'`).
	 */
	async fetchOverlayAnalysis(
		wellName: string | null,
		scope: 'well' | 'field',
		depthUnit: FptDepthUnit
	): Promise<FptResult | null> {
		const base = this.base();
		const pid = workbench.projectId;
		if (!base || !pid) return null;
		if (scope === 'well' && !wellName) return null;

		const targetWells = scope === 'well' && wellName ? [wellName] : null;
		const wKey = this.wellScopeKey(targetWells);
		const modMap = (projectData.projectModuleParams as any)?.fpt;
		const modSig = modMap ? Object.keys(modMap).sort().join(',') : '';
		const cacheKey = `${pid}|${wKey}|${depthUnit}|${this.overlayRevision}|${modSig}`;
		if (this.overlayCache.has(cacheKey)) {
			return this.overlayCache.get(cacheKey) ?? null;
		}

		// Resolve saved settings or active session draft for this exact well / field scope
		const draft = this.sessionDrafts.get(`${pid}|${wKey}`);
		const saved = this.resolveScopedSavedEntry(modMap, targetWells)?.entry?.params;
		const params: Record<string, any> = draft ?? saved ?? {};

		const pu: FptPressureUnit = params.pressureUnit || this.pressureUnit || 'psi';
		const method: FptMethod = params.method || 'ols';
		const rawZoneGroups = Array.isArray(params.zoneGroups)
			? params.zoneGroups.filter(
					(g: any) =>
						g &&
						typeof g.name === 'string' &&
						g.name.trim() &&
						Array.isArray(g.zones) &&
						g.zones.length > 0
				)
			: [];
		const overlayGroupMode = this.resolveGroupModeFromSnapshot(params, rawZoneGroups);
		const groupZones = overlayGroupMode !== 'none';
		const excessRefMode: FptExcessRefMode =
			params.excessRefMode === 'per_group' ? 'per_group' : 'shared';
		const sharedRegionalWater = Boolean(params.sharedRegionalWater);
		const allowedFluids: FptPhase[] =
			Array.isArray(params.allowedFluids) && params.allowedFluids.length > 0
				? params.allowedFluids
				: ['GAS', 'OIL', 'WATER'];

		const allowedFluidsByZone: Record<string, FptPhase[]> = {};
		if (params.allowedFluidsByZone && typeof params.allowedFluidsByZone === 'object') {
			for (const [z, fls] of Object.entries(params.allowedFluidsByZone)) {
				if (z && Array.isArray(fls) && fls.length > 0) {
					allowedFluidsByZone[z] = fls as FptPhase[];
				}
			}
		}

		const zoneGroupsPayload =
			overlayGroupMode === 'custom'
				? rawZoneGroups.map((g: any) => {
						const name = String(g.name).trim();
						const flKey = this.findKeyCI(allowedFluidsByZone, name);
						const explicitFluids = flKey ? allowedFluidsByZone[flKey] : undefined;
						const fb = typeof g.fault_block === 'string' ? g.fault_block.trim() : '';
						const ps = typeof g.pressure_system === 'string' ? g.pressure_system.trim() : '';
						return {
							name,
							zones: g.zones.map((z: any) => String(z).trim()).filter(Boolean),
							...(fb ? { fault_block: fb } : {}),
							...(ps ? { pressure_system: ps } : {}),
							...(explicitFluids?.length ? { allowed_fluids: [...explicitFluids] } : {})
						};
					})
				: [];

		const buildOv = (ovRec: Record<string, any> | undefined): Record<string, any> => {
			const out: Record<string, any> = {};
			if (!ovRec || typeof ovRec !== 'object') return out;
			for (const ph of FPT_PHASES) {
				const ov = ovRec[ph];
				if (!ov?.enabled || ov.density === null || !Number.isFinite(Number(ov.density))) {
					continue;
				}
				const entry: Record<string, any> = { density_gcc: Number(ov.density) };
				if (
					ov.mode === 'anchor' &&
					ov.anchorTvdss !== null &&
					ov.anchorPressure !== null &&
					Number.isFinite(Number(ov.anchorTvdss)) &&
					Number.isFinite(Number(ov.anchorPressure))
				) {
					entry.anchor_tvdss = Number(ov.anchorTvdss);
					entry.anchor_pressure = Number(ov.anchorPressure);
				}
				out[ph] = entry;
			}
			return out;
		};

		const overridesByZone: Record<string, Record<string, any>> = {};
		if (params.overridesByZone && typeof params.overridesByZone === 'object') {
			for (const [z, ovMap] of Object.entries(params.overridesByZone)) {
				const built = buildOv(ovMap as Record<string, any>);
				if (Object.keys(built).length > 0) overridesByZone[z] = built;
			}
		}

		const body: Record<string, any> = {
			well_names: targetWells,
			zones: null,
			active_zone: null,
			group_by_zone: groupZones,
			group_mode: overlayGroupMode,
			zone_groups: zoneGroupsPayload.length > 0 ? zoneGroupsPayload : null,
			pressure_unit: pu,
			depth_unit: depthUnit,
			regression_method: method,
			manual_overrides: buildOv(params.overrides),
			overrides_by_zone: overridesByZone,
			n_simulations: 500,
			gauge_uncertainty:
				Math.max(0, Number(params.gaugeUncertaintyPsi ?? this.gaugeUncertaintyPsi ?? 1.0)) *
				PSI_TO_UNIT[pu],
			depth_uncertainty:
				Math.max(0, Number(params.depthUncertaintyM ?? this.depthUncertaintyM ?? 0.0)) /
				DEPTH_TO_M[depthUnit],
			include_log_reconciliation: true,
			allowed_fluids: allowedFluids,
			allowed_fluids_by_zone:
				Object.keys(allowedFluidsByZone).length > 0 ? allowedFluidsByZone : null,
			excess_reference_mode: excessRefMode,
			shared_regional_water: sharedRegionalWater,
			ref_water_gradient:
				params.refDensity !== null &&
				params.refDensity !== undefined &&
				Number.isFinite(Number(params.refDensity))
					? densityToGradient(Number(params.refDensity), pu, depthUnit)
					: null
		};

		try {
			const res = await postJson<FptResult>(`${base}/analyze`, body);
			this.overlayCache.set(cacheKey, res);
			return res;
		} catch {
			// Well has no FPT points or analysis unavailable — cache null quietly
			this.overlayCache.set(cacheKey, null);
			return null;
		}
	}

	/** Lightweight points listing (no analysis) — used for counts. */
	async listPoints(): Promise<any> {
		const base = this.base();
		if (!base) return null;
		return getJson<any>(`${base}/points`);
	}
}

export const fpt = new FptState();
