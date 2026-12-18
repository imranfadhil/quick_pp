/**
 * Helpers for the Multi-Well Field Inventory per-zone data availability matrix:
 * stratigraphic ordering, fault-block filtering, QC flags, tooltip formatting,
 * and CSV export.
 */

import type {
	FieldZoneInventorySummary,
	WellSummaryItem,
	ZoneAncillarySummary
} from '$lib/api/schema';
import { depthFromMeters, type DepthUnit } from './depthUnits.ts';
import { buildOrderedZones } from './zoneFilter.ts';

export const UNASSIGNED_ZONE_KEY = '__unassigned__';

export type LogInspectMode =
	| 'all_computed'
	| 'core_petro'
	| 'VCLAY'
	| 'PHIT'
	| 'PERM'
	| 'SWT'
	| 'ROCK_FLAG'
	| 'PERM_TRANS'
	| 'SHF';

export type AncillaryInspectMode =
	| 'rca_core'
	| 'scal_pc'
	| 'relperm'
	| 'pressure'
	| 'contacts'
	| 'perfs_dst'
	| 'readiness';

export type ZoneMatrixInspectMode = LogInspectMode | AncillaryInspectMode;
export type ZoneSortOrder = 'stratigraphic' | 'alphabetical';

export const ANCILLARY_INSPECT_MODES: ReadonlySet<string> = new Set<AncillaryInspectMode>([
	'rca_core',
	'scal_pc',
	'relperm',
	'pressure',
	'contacts',
	'perfs_dst',
	'readiness'
]);

export function isAncillaryInspectMode(
	mode: ZoneMatrixInspectMode
): mode is AncillaryInspectMode {
	return ANCILLARY_INSPECT_MODES.has(mode);
}

/** Lookup a well's per-zone ancillary summary (case-insensitive for named zones). */
export function lookupWellZoneAncillary(
	well: Pick<WellSummaryItem, 'zone_ancillary'>,
	zoneName: string
): ZoneAncillarySummary | null {
	const map = well.zone_ancillary;
	if (!map) return null;
	if (zoneName in map) return map[zoneName] ?? null;
	const target = zoneName.trim().toLowerCase();
	for (const [k, v] of Object.entries(map)) {
		if (k.trim().toLowerCase() === target) return v ?? null;
	}
	return null;
}

/** Order zone names stratigraphically (shallow-to-deep by median top MD) or A-Z. */
export function orderInventoryZones(
	allZones: ReadonlyArray<string>,
	wells: ReadonlyArray<WellSummaryItem>,
	sortOrder: ZoneSortOrder
): string[] {
	if (sortOrder === 'alphabetical') {
		return [...allZones].sort((a, b) => a.localeCompare(b));
	}
	const ordered = buildOrderedZones({
		scope: 'multi-well',
		projectWells: wells,
		allZones
	});
	return ordered.map((z) => z.name);
}

/** Collect distinct non-empty fault_block tags from formation tops across project wells. */
export function collectAvailableFaultBlocks(wells: ReadonlyArray<WellSummaryItem>): string[] {
	const blocks = new Set<string>();
	for (const w of wells) {
		for (const t of w.formation_tops ?? []) {
			const fb = (t.fault_block ?? '').trim();
			if (fb) blocks.add(fb);
		}
	}
	return Array.from(blocks).sort((a, b) => a.localeCompare(b));
}

/** Return true if a well penetrates `zoneName` inside `faultBlock` (or any block when empty). */
export function wellZoneMatchesFaultBlock(
	well: WellSummaryItem,
	zoneName: string,
	faultBlock: string
): boolean {
	if (!faultBlock) return true;
	const zNorm = zoneName.trim().toLowerCase();
	const fbNorm = faultBlock.trim().toLowerCase();
	return (well.formation_tops ?? []).some(
		(t) =>
			t.name.trim().toLowerCase() === zNorm &&
			(t.fault_block ?? '').trim().toLowerCase() === fbNorm
	);
}

/**
 * Compute field-level per-zone ancillary totals across a given well list
 * (supporting fault-block scoping while matching backend FieldZoneInventorySummary).
 */
export function summarizeZoneAncillaryAcrossWells(
	zoneName: string,
	wells: ReadonlyArray<WellSummaryItem>,
	faultBlock = ''
): FieldZoneInventorySummary {
	const isUnassigned = zoneName === UNASSIGNED_ZONE_KEY;

	let penetrated_wells = 0;
	let cored_wells = 0;
	let scal_pc_wells = 0;
	let relperm_wells = 0;
	let pressure_wells = 0;
	let pressure_valid_wells = 0;
	let contact_wells = 0;
	let perf_wells = 0;
	let dst_wells = 0;
	let mud_gas_wells = 0;

	let rca_plugs = 0;
	let rca_phi_k_pairs = 0;
	let rca_poro = 0;
	let rca_perm = 0;
	let rca_perm_v = 0;
	let rca_grain_density = 0;
	let rca_sw_core = 0;
	let rca_electrical = 0;
	let rca_shifted = 0;
	let unshifted_core_wells = 0;

	let scal_pc_points = 0;
	let scal_pc_plugs = 0;
	let relperm_points = 0;
	let relperm_plugs = 0;
	let pressure_total = 0;
	let pressure_valid = 0;
	let pressure_zone_conflicts = 0;
	let contact_count = 0;
	let perforation_count = 0;
	let dst_count = 0;
	let mud_gas_peaks = 0;

	const stressStates = new Set<string>();
	const permBases = new Set<string>();
	const rcaByWell: Array<{ name: string; count: number }> = [];
	const coverages: number[] = [];

	for (const w of wells) {
		if (!isUnassigned && faultBlock && !wellZoneMatchesFaultBlock(w, zoneName, faultBlock)) {
			continue;
		}
		const cell = lookupWellZoneAncillary(w, zoneName);
		if (!cell) continue;

		if (!isUnassigned) penetrated_wells++;

		const wRca = cell.rca_plugs ?? 0;
		if (wRca > 0) {
			cored_wells++;
			rcaByWell.push({ name: w.name, count: wRca });
			if ((cell.rca_shifted ?? 0) === 0 && (cell.rca_table_plugs ?? 0) > 0) {
				unshifted_core_wells++;
			}
			if (cell.core_stress_state) stressStates.add(cell.core_stress_state);
			if (cell.core_perm_basis) permBases.add(cell.core_perm_basis);
			if (typeof cell.core_coverage_pct === 'number' && Number.isFinite(cell.core_coverage_pct)) {
				coverages.push(cell.core_coverage_pct);
			}
		}

		rca_plugs += wRca;
		rca_phi_k_pairs += cell.rca_phi_k_pairs ?? 0;
		rca_poro += cell.rca_poro ?? 0;
		rca_perm += cell.rca_perm ?? 0;
		rca_perm_v += cell.rca_perm_v ?? 0;
		rca_grain_density += cell.rca_grain_density ?? 0;
		rca_sw_core += cell.rca_sw_core ?? 0;
		rca_electrical += cell.rca_electrical ?? 0;
		rca_shifted += cell.rca_shifted ?? 0;

		if ((cell.scal_pc_points ?? 0) > 0) {
			scal_pc_wells++;
			scal_pc_points += cell.scal_pc_points;
			scal_pc_plugs += cell.scal_pc_plugs ?? 0;
		}
		if ((cell.relperm_points ?? 0) > 0) {
			relperm_wells++;
			relperm_points += cell.relperm_points;
			relperm_plugs += cell.relperm_plugs ?? 0;
		}
		if ((cell.pressure_total ?? 0) > 0) {
			pressure_wells++;
			pressure_total += cell.pressure_total;
		}
		if ((cell.pressure_valid ?? 0) > 0) {
			pressure_valid_wells++;
			pressure_valid += cell.pressure_valid;
		}
		pressure_zone_conflicts += cell.pressure_zone_conflicts ?? 0;

		if ((cell.contact_count ?? 0) > 0) {
			contact_wells++;
			contact_count += cell.contact_count;
		}
		if ((cell.perforation_count ?? 0) > 0) {
			perf_wells++;
			perforation_count += cell.perforation_count;
		}
		if ((cell.dst_count ?? 0) > 0) {
			dst_wells++;
			dst_count += cell.dst_count;
		}
		if ((cell.mud_gas_peaks ?? 0) > 0) {
			mud_gas_wells++;
			mud_gas_peaks += cell.mud_gas_peaks;
		}
	}

	let dominant_core_well: string | null = null;
	let dominant_core_share_pct: number | null = null;
	if (rca_plugs > 0 && rcaByWell.length > 0) {
		const top = rcaByWell.reduce((best, cur) => (cur.count > best.count ? cur : best));
		dominant_core_well = top.name;
		dominant_core_share_pct = Math.round((top.count / rca_plugs) * 1000) / 10;
	}

	const spatial_bias_warning =
		cored_wells >= 1 &&
		rca_plugs >= 5 &&
		dominant_core_share_pct !== null &&
		dominant_core_share_pct >= 70.0 &&
		penetrated_wells >= 2;

	const mean_core_coverage_pct =
		coverages.length > 0
			? Math.round((coverages.reduce((a, b) => a + b, 0) / coverages.length) * 10) / 10
			: null;

	return {
		penetrated_wells,
		cored_wells,
		scal_pc_wells,
		relperm_wells,
		pressure_wells,
		pressure_valid_wells,
		contact_wells,
		perf_wells,
		dst_wells,
		mud_gas_wells,
		rca_plugs,
		rca_phi_k_pairs,
		rca_poro,
		rca_perm,
		rca_perm_v,
		rca_grain_density,
		rca_sw_core,
		rca_electrical,
		rca_shifted,
		unshifted_core_wells,
		mean_core_coverage_pct,
		dominant_core_well,
		dominant_core_share_pct,
		spatial_bias_warning,
		blind_well_ml_ready: cored_wells >= 3,
		mixed_core_basis: stressStates.size > 1 || permBases.size > 1,
		core_stress_states: Array.from(stressStates).sort(),
		core_perm_bases: Array.from(permBases).sort(),
		scal_pc_points,
		scal_pc_plugs,
		relperm_points,
		relperm_plugs,
		pressure_total,
		pressure_valid,
		pressure_zone_conflicts,
		contact_count,
		perforation_count,
		dst_count,
		mud_gas_peaks
	};
}

/** Build a rich multi-line tooltip for a (Zone, Well) ancillary cell. */
export function buildZoneAncillaryTooltip(
	wellName: string,
	zoneName: string,
	cell: ZoneAncillarySummary | null,
	topDepthM: number | null,
	baseDepthM: number | null,
	unit: DepthUnit
): string {
	const zoneLabel = zoneName === UNASSIGNED_ZONE_KEY ? 'Out-of-Zone / Unassigned' : zoneName;
	if (!cell) {
		return `${wellName} — ${zoneLabel}: Not penetrated`;
	}

	const lines: string[] = [];
	if (zoneName === UNASSIGNED_ZONE_KEY) {
		lines.push(`${wellName} — ${zoneLabel} (records outside picked formation tops)`);
	} else {
		const topStr = topDepthM != null ? depthFromMeters(topDepthM, unit).toFixed(1) : '?';
		const baseStr = baseDepthM != null ? depthFromMeters(baseDepthM, unit).toFixed(1) : 'TD';
		const thickStr =
			cell.gross_thickness_m != null
				? `, ${depthFromMeters(cell.gross_thickness_m, unit).toFixed(1)} ${unit}${cell.is_td_truncated ? ' (TD)' : ''}`
				: '';
		const repStr = cell.occurrences > 1 ? ` [×${cell.occurrences} fault-repeated]` : '';
		lines.push(`${wellName} — ${zoneLabel} (${topStr}–${baseStr} ${unit}${thickStr})${repStr}`);
	}

	if (cell.rca_plugs > 0) {
		const covStr =
			cell.core_coverage_pct != null
				? ` · Cov: ${depthFromMeters(cell.cored_thickness_m, unit).toFixed(1)} ${unit} (${cell.core_coverage_pct.toFixed(0)}%)`
				: '';
		const spStr =
			cell.core_median_spacing_m != null
				? ` · Med Δz: ${depthFromMeters(cell.core_median_spacing_m, unit).toFixed(2)} ${unit}`
				: '';
		lines.push(`RCA: ${cell.rca_plugs} plugs${covStr}${spStr}`);
		const propParts: string[] = [];
		if (cell.rca_phi_k_pairs > 0) propParts.push(`φ-k pairs: ${cell.rca_phi_k_pairs}`);
		if (cell.rca_grain_density > 0) propParts.push(`ρg: ${cell.rca_grain_density}`);
		if (cell.rca_perm_v > 0) propParts.push(`Kv: ${cell.rca_perm_v}`);
		if (cell.rca_sw_core > 0) propParts.push(`Sw: ${cell.rca_sw_core}`);
		if (cell.rca_electrical > 0) propParts.push(`m/n/Qv: ${cell.rca_electrical}`);
		if (propParts.length > 0) lines.push(`Core Props: ${propParts.join(', ')}`);
		if (cell.rca_table_plugs > 0) {
			const shiftStatus =
				cell.rca_shifted > 0
					? `${cell.rca_shifted}/${cell.rca_table_plugs} depth-shifted`
					: 'Unshifted driller depth';
			const basisParts = [cell.core_stress_state, cell.core_perm_basis].filter(Boolean);
			const basisStr = basisParts.length > 0 ? ` · Basis: ${basisParts.join(' / ')}` : '';
			lines.push(`QC: ${shiftStatus}${basisStr}`);
		}
	} else {
		lines.push('RCA: 0 plugs');
	}

	if (cell.scal_pc_points > 0) {
		const methods =
			cell.scal_pc_methods.length > 0 ? ` [${cell.scal_pc_methods.join(', ')}]` : '';
		lines.push(`SCAL Pc: ${cell.scal_pc_points} pts (${cell.scal_pc_plugs}p)${methods}`);
	}
	if (cell.relperm_points > 0) {
		const sys =
			cell.relperm_systems.length > 0 ? ` [${cell.relperm_systems.join(', ')}]` : '';
		lines.push(`RelPerm: ${cell.relperm_points} pts (${cell.relperm_plugs}p)${sys}`);
	}
	if (cell.pressure_total > 0) {
		const conflictStr =
			cell.pressure_zone_conflicts > 0
				? ` · ⚠ ${cell.pressure_zone_conflicts} zone-tag conflict(s)`
				: '';
		lines.push(
			`MDT/RFT: ${cell.pressure_valid}/${cell.pressure_total} valid${conflictStr}`
		);
	}
	if (cell.contact_count > 0) {
		lines.push(
			`Contacts: ${cell.contact_types.length > 0 ? cell.contact_types.join(', ') : cell.contact_count}`
		);
	}
	if (cell.perforation_count > 0) {
		lines.push(
			`Perfs: ${cell.perforation_count}${cell.dst_count > 0 ? ` (${cell.dst_count} DST/test)` : ''}`
		);
	}
	if (cell.mud_gas_peaks > 0) {
		lines.push(`Mud-Gas Peaks: ${cell.mud_gas_peaks}`);
	}
	return lines.join('\n');
}

function escapeCsvCell(val: string | number | null | undefined): string {
	const str = val == null ? '' : String(val);
	if (/[",\r\n]/.test(str)) {
		return `"${str.replace(/"/g, '""')}"`;
	}
	return str;
}

/** Build an RFC 4180 CSV export for the currently displayed Zone × Well matrix. */
export function buildZoneMatrixCsv(
	headers: ReadonlyArray<string>,
	rows: ReadonlyArray<ReadonlyArray<string | number | null | undefined>>
): string {
	const out: string[] = [headers.map(escapeCsvCell).join(',')];
	for (const r of rows) {
		out.push(r.map(escapeCsvCell).join(','));
	}
	return out.join('\n');
}
