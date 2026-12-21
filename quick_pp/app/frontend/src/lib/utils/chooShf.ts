import { toFiniteOrNull } from './numericGuards.ts';

export type ChooShfFluidPresetKey = 'oil' | 'gas' | 'custom';

export interface ChooShfFluidPreset {
	label: string;
	gw: number;
	ghc: number;
	ift: number;
	theta: number;
}

export const CHOO_SHF_FLUID_PRESETS: Record<'oil' | 'gas', ChooShfFluidPreset> = {
	oil: { label: 'Oil–Water', gw: 1.02, ghc: 0.75, ift: 30.0, theta: 0.0 },
	gas: { label: 'Gas–Water', gw: 1.02, ghc: 0.22, ift: 50.0, theta: 0.0 }
};

export interface ChooShfTopInput {
	name?: string | null;
	depth?: number | null;
	pressure_system?: string | null;
}

export interface ChooShfContactInput {
	type?: string | null;
	name?: string | null;
	depth?: number | null;
	tvdss?: number | null;
}

export interface ChooShfCompartmentGroup {
	name: string;
	zones: string[];
}

export interface ChooShfGroupResolution {
	mode: 'single' | 'pressure_system' | 'zone';
	groups: ChooShfCompartmentGroup[];
}

/**
 * Derive compartment groups for the Single Well > Perm Choo SHF cross-check.
 *
 * Groups by `pressure_system` when formation tops carry pressure-system tags
 * (hydrodynamically accurate: stacked sands in one pressure system share one FWL),
 * otherwise falls back to individual zone names.
 */
export function deriveChooShfGroups(
	tops: ChooShfTopInput[],
	selectedZones: string[] = []
): ChooShfGroupResolution {
	const selectedSet = new Set(
		selectedZones.map((z) => String(z ?? '').trim()).filter((z) => z && z.toUpperCase() !== 'ALL')
	);
	const sortedTops = [...(tops ?? [])]
		.filter((t) => String(t?.name ?? '').trim().length > 0)
		.sort((a, b) => {
			const da = toFiniteOrNull(a.depth) ?? Number.POSITIVE_INFINITY;
			const db = toFiniteOrNull(b.depth) ?? Number.POSITIVE_INFINITY;
			return da - db;
		});

	const activeTops =
		selectedSet.size > 0
			? sortedTops.filter((t) => selectedSet.has(String(t.name ?? '').trim()))
			: sortedTops;

	const uniqueZones: string[] = [];
	const zoneToSystem = new Map<string, string>();
	for (const t of activeTops) {
		const z = String(t.name ?? '').trim();
		if (!z) continue;
		if (!uniqueZones.includes(z)) uniqueZones.push(z);
		const ps = String(t.pressure_system ?? '').trim();
		if (ps) zoneToSystem.set(z, ps);
	}

	if (uniqueZones.length === 0) {
		return { mode: 'single', groups: [{ name: 'ALL', zones: [] }] };
	}
	if (uniqueZones.length === 1) {
		const z = uniqueZones[0];
		return { mode: 'single', groups: [{ name: zoneToSystem.get(z) ?? z, zones: [z] }] };
	}

	if (zoneToSystem.size > 0) {
		const bySys = new Map<string, string[]>();
		for (const z of uniqueZones) {
			const sys = zoneToSystem.get(z) ?? z;
			const list = bySys.get(sys) ?? [];
			if (!list.includes(z)) list.push(z);
			bySys.set(sys, list);
		}
		const groups = [...bySys.entries()].map(([name, zones]) => ({ name, zones }));
		return {
			mode: groups.length > 1 ? 'pressure_system' : 'single',
			groups
		};
	}

	return {
		mode: 'zone',
		groups: uniqueZones.map((z) => ({ name: z, zones: [z] }))
	};
}

/**
 * Seed a compartment's initial FWL [m TVDSS] from Multi-Well SHF settings or well contacts.
 */
export function seedChooShfFwlM(
	groupName: string,
	memberZones: string[],
	contacts: ChooShfContactInput[],
	shfFwlByZone: Record<string, number> | null | undefined,
	shfFwlFallback: number | null | undefined
): number | null {
	const byZone = shfFwlByZone ?? {};
	const direct = byZone[groupName];
	if (typeof direct === 'number' && Number.isFinite(direct) && direct > 0) {
		return direct;
	}
	for (const z of memberZones) {
		const zVal = byZone[z];
		if (typeof zVal === 'number' && Number.isFinite(zVal) && zVal > 0) {
			return zVal;
		}
	}

	const waterContacts = (contacts ?? [])
		.map((c) => {
			const ctype = String(c?.type ?? '').trim().toUpperCase();
			const cname = String(c?.name ?? '').trim().toUpperCase();
			const isWater =
				ctype === 'FWL' ||
				ctype === 'OWC' ||
				ctype === 'GWC' ||
				/(FWL|OWC|GWC)/.test(cname);
			const rawDepth = c?.tvdss ?? c?.depth;
			const d = typeof rawDepth === 'number' && Number.isFinite(rawDepth) ? Math.abs(rawDepth) : null;
			return isWater && d !== null && d > 0 ? { cname, d } : null;
		})
		.filter((v): v is { cname: string; d: number } => v !== null);

	const targets = [groupName.toUpperCase(), ...memberZones.map((z) => z.toUpperCase())].filter(
		(t) => t && t !== 'ALL'
	);
	for (const wc of waterContacts) {
		if (targets.some((t) => wc.cname.includes(t))) {
			return wc.d;
		}
	}
	if (waterContacts.length === 1) {
		return waterContacts[0].d;
	}
	if (
		typeof shfFwlFallback === 'number' &&
		Number.isFinite(shfFwlFallback) &&
		shfFwlFallback > 0
	) {
		return shfFwlFallback;
	}
	return null;
}
