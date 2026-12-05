<script lang="ts">
	import { untrack, onDestroy } from 'svelte';
	import { browser } from '$app/environment';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { appStatus } from '$lib/state/status.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthAxisTicks, depthFromMeters } from '$lib/utils/depthUnits';
	import { fmtDepth, fmtNum } from '$lib/utils/formatters';
	import { topMatchesBlockSystemFilter } from '$lib/utils/zoneFilter';

	let plotContainer = $state<HTMLDivElement | null>(null);
	let PlotlyLib: any = $state(null);
	let eventsBound = $state(false);
	let plotAreaLeft = $state(54);
	let plotAreaRight = $state(12);
	let yRange = $state<[number, number] | null>(null);
	let defaultYRange = $state<[number, number] | null>(null);

	let showInspectionLine = $state(false);
	let isInspectionLocked = $state(false);
	let lockedTvd = $state<number | null>(null);
	let cursorTvd = $state<number | null>(null);
	let hoveredWellName = $state<string | null>(null);

	let hoverReadout = $state<{
		well: string | null;
		tvd: number | null;
		md: number | null;
		zone: string | null;
		fault_block?: string | null;
		pressure_system?: string | null;
		bvo: number | null;
		bvoh: number | null;
		phit: number | null;
		swt: number | null;
		shf: number | null;
		hafwl: number | null;
		gr: number | null;
		vcoal: number | null;
		isGas?: boolean;
	}>({
		well: null,
		tvd: null,
		md: null,
		zone: null,
		bvo: null,
		bvoh: null,
		phit: null,
		swt: null,
		shf: null,
		hafwl: null,
		gr: null,
		vcoal: null,
		isGas: false
	});

	function syncPlotBounds() {
		if (!plotContainer) return;
		const fullLayout = (plotContainer as any)._fullLayout;
		const size = fullLayout?._size;
		if (size && typeof size.l === 'number' && typeof size.w === 'number') {
			plotAreaLeft = size.l;
			plotAreaRight = Math.max(0, plotContainer.clientWidth - (size.l + size.w));
		}
	}

	$effect(() => {
		if (!browser) return;
		import('plotly.js-dist-min').then((mod) => {
			PlotlyLib = mod.default || mod;
		});
	});

	// Reload stick plot when project changes
	$effect(() => {
		const pid = workbench.projectId;
		if (
			pid &&
			(!projectData.stickPlotResult ||
				String(projectData.stickPlotResult.project_id) !== String(pid))
		) {
			void projectData.loadStickPlot();
		}
	});

	$effect(() => {
		if (!browser || !plotContainer) return;
		let rafId = 0;
		const ro = new ResizeObserver(() => {
			cancelAnimationFrame(rafId);
			rafId = requestAnimationFrame(() => {
				if (!plotContainer) return;
				if (PlotlyLib && (plotContainer as any)._fullLayout) {
					PlotlyLib.Plots.resize(plotContainer)
						.then(syncPlotBounds)
						.catch(syncPlotBounds);
				} else {
					syncPlotBounds();
				}
			});
		});
		ro.observe(plotContainer);
		return () => {
			cancelAnimationFrame(rafId);
			ro.disconnect();
		};
	});

	let availableZones = $derived.by(() => {
		const fromStick = projectData.stickPlotResult?.available_zones ?? [];
		const fromProj = projectData.allZones ?? [];
		const merged = new Set<string>([...fromStick, ...fromProj].filter((z) => z && z !== 'ALL'));
		return ['ALL', ...Array.from(merged).sort()];
	});

	let availableTops = $derived.by(() => {
		const rawWells = projectData.stickPlotResult?.wells ?? [];
		const set = new Set<string>();
		for (const w of rawWells) {
			for (const t of w.tops || []) {
				if (t.name) set.add(t.name);
			}
		}
		return Array.from(set).sort();
	});

	let effectiveFlattenTop = $derived.by(() => {
		if (
			workbench.stickPlotFlattenTop &&
			availableTops.includes(workbench.stickPlotFlattenTop)
		) {
			return workbench.stickPlotFlattenTop;
		}
		if (
			workbench.stickPlotZoneFilter !== 'ALL' &&
			workbench.stickPlotZoneFilter !== 'SELECTED' &&
			availableTops.includes(workbench.stickPlotZoneFilter)
		) {
			return workbench.stickPlotZoneFilter;
		}
		if (workbench.selectedZones.length > 0) {
			const found = workbench.selectedZones.find((z) => availableTops.includes(z));
			if (found) return found;
		}
		return availableTops[0] ?? '';
	});

	let activeZoneSet = $derived.by(() => {
		const filter = workbench.stickPlotZoneFilter;
		let baseSet: Set<string> | null = null;
		if (filter === 'SELECTED') {
			baseSet = workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
		} else if (filter !== 'ALL') {
			baseSet = new Set([filter]);
		} else if (workbench.selectedZones.length > 0) {
			baseSet = new Set(workbench.selectedZones);
		}
		const hasBlockSys =
			workbench.selectedBlocks.length > 0 || workbench.selectedPressureSystems.length > 0;
		if (!hasBlockSys) return baseSet;
		const matchingZones = new Set<string>();
		for (const w of projectData.stickPlotResult?.wells ?? []) {
			for (const t of w.tops ?? []) {
				if (
					t.name &&
					topMatchesBlockSystemFilter(
						t,
						workbench.selectedBlocks,
						workbench.selectedPressureSystems
					)
				) {
					matchingZones.add(t.name);
				}
			}
		}
		if (!baseSet) return matchingZones;
		return new Set(Array.from(baseSet).filter((z) => matchingZones.has(z)));
	});

	let activeZoneLabel = $derived.by(() => {
		if (workbench.stickPlotZoneFilter === 'SELECTED' && workbench.selectedZones.length > 0) {
			return workbench.selectedZones.join(', ');
		}
		if (workbench.stickPlotZoneFilter === 'ALL' && workbench.selectedZones.length > 0) {
			return workbench.selectedZones.join(', ');
		}
		return workbench.stickPlotZoneFilter;
	});

	function findNearestDepthValue(
		sortedDepths: number[],
		values: number[],
		targetMd: number,
		maxTolerance = 2.0
	): number | undefined {
		const n = sortedDepths.length;
		if (n === 0 || !Number.isFinite(targetMd)) return undefined;
		let lo = 0;
		let hi = n - 1;
		while (lo <= hi) {
			const mid = (lo + hi) >> 1;
			const d = sortedDepths[mid];
			if (d < targetMd) lo = mid + 1;
			else if (d > targetMd) hi = mid - 1;
			else return values[mid];
		}
		let bestIdx = -1;
		let bestDiff = Infinity;
		if (lo < n) {
			const diff = Math.abs(sortedDepths[lo] - targetMd);
			if (diff < bestDiff) {
				bestDiff = diff;
				bestIdx = lo;
			}
		}
		if (hi >= 0) {
			const diff = Math.abs(sortedDepths[hi] - targetMd);
			if (diff < bestDiff) {
				bestDiff = diff;
				bestIdx = hi;
			}
		}
		return bestIdx >= 0 && bestDiff <= maxTolerance ? values[bestIdx] : undefined;
	}

	// Live lookup map for SHF computed in MultiWellShf: Map<well_name, { depths: number[], values: number[] }>
	let liveShfLookup = $derived.by(() => {
		const sr = projectData.shfResult;
		const rawMap = new Map<string, Array<{ d: number; s: number }>>();
		const map = new Map<string, { depths: number[]; values: number[] }>();
		if (!sr || !sr.well_names || !sr.depths || !sr.shf) return map;
		for (let i = 0; i < sr.well_names.length; i++) {
			const wn = sr.well_names[i];
			const d = sr.depths[i];
			const s = sr.shf[i];
			if (
				!wn ||
				typeof d !== 'number' ||
				s === null ||
				s === undefined ||
				!Number.isFinite(s)
			) {
				continue;
			}
			let arr = rawMap.get(wn);
			if (!arr) {
				arr = [];
				rawMap.set(wn, arr);
			}
			arr.push({ d, s });
		}
		for (const [wn, arr] of rawMap.entries()) {
			arr.sort((a, b) => a.d - b.d);
			map.set(wn, {
				depths: arr.map((x) => x.d),
				values: arr.map((x) => x.s)
			});
		}
		return map;
	});

	function getWellMultiZoneBounds(
		w: NonNullable<typeof projectData.stickPlotResult>['wells'][number],
		zoneSet: Set<string> | string | null
	): { startMd: number; endMd: number; startTvd: number; endTvd: number } | null {
		if (!zoneSet) return null;
		const set =
			typeof zoneSet === 'string'
				? zoneSet === 'ALL' || zoneSet === 'SELECTED'
					? null
					: new Set([zoneSet])
				: zoneSet;
		if (!set || set.size === 0) return null;

		let minStartMd = Infinity;
		let minStartTvd = Infinity;
		let maxEndMd = -Infinity;
		let maxEndTvd = -Infinity;
		let foundAny = false;

		if (w.tops && w.tops.length > 0) {
			const sortedTops = [...w.tops]
				.filter((t) => Number.isFinite(t.depth) && Number.isFinite(t.tvd))
				.sort((a, b) => a.depth - b.depth);

			for (let i = 0; i < sortedTops.length; i++) {
				const top = sortedTops[i];
				if (set.has(top.name)) {
					foundAny = true;
					if (top.depth < minStartMd) minStartMd = top.depth;
					if (top.tvd < minStartTvd) minStartTvd = top.tvd;

					const nextTop = sortedTops.find(
						(t, idx) => idx > i && !set.has(t.name) && t.depth > top.depth + 0.5
					);
					const endMd = nextTop ? nextTop.depth : (w.max_tvd ?? top.depth + 200);
					const endTvd = nextTop ? nextTop.tvd : (w.max_tvd ?? top.tvd + 200);

					if (endMd > maxEndMd) maxEndMd = endMd;
					if (endTvd > maxEndTvd) maxEndTvd = endTvd;
				}
			}
		}

		if (!foundAny && w.tvd && w.zones) {
			for (let i = 0; i < w.tvd.length; i++) {
				const t = w.tvd[i];
				const md = w.depths?.[i] ?? t;
				const zn = w.zones[i];
				if (t === null || !Number.isFinite(t) || !zn || !set.has(zn)) continue;
				foundAny = true;
				if (md !== null && md < minStartMd) minStartMd = md;
				if (t < minStartTvd) minStartTvd = t;
				if (md !== null && md > maxEndMd) maxEndMd = md;
				if (t > maxEndTvd) maxEndTvd = t;
			}
		}

		if (!foundAny) return null;
		return {
			startMd: minStartMd,
			endMd: maxEndMd,
			startTvd: minStartTvd,
			endTvd: maxEndTvd
		};
	}

	// Per-well zone-specific Top TVD and cumulative HCPV for sorting and header display
	let wellZoneMetrics = $derived.by(() => {
		const rawWells = projectData.stickPlotResult?.wells ?? [];
		const activeSet = activeZoneSet;
		const result = new Map<string, { topTvd: number; hcpv: number; hasZone: boolean }>();

		for (const w of rawWells) {
			if (!activeSet || activeSet.size === 0) {
				result.set(w.well_name, {
					topTvd: w.top_reservoir_tvd,
					hcpv: w.cum_hcpv,
					hasZone: true
				});
				continue;
			}
			const zb = getWellMultiZoneBounds(w, activeSet);
			let minZoneTvd = zb ? zb.startTvd : Infinity;
			let hcpv = 0;
			let prevTvd: number | null = null;
			let matchedAny = zb !== null;

			for (let i = 0; i < w.tvd.length; i++) {
				const tvd = w.tvd[i];
				const md = w.depths[i] ?? tvd;
				const zn = w.zones[i] ?? 'ALL';
				if (tvd === null || tvd === undefined || !Number.isFinite(tvd)) continue;
				const inZone =
					activeSet.has(zn) ||
					(zb !== null && md !== null && md >= zb.startMd - 0.15 && md <= zb.endMd);
				if (!inZone) continue;
				matchedAny = true;
				if (tvd < minZoneTvd) minZoneTvd = tvd;
				const bvo = w.bvo[i];
				if (bvo !== null && Number.isFinite(bvo) && bvo > 0) {
					const dtvd =
						prevTvd !== null ? Math.max(0, Math.min(3.5, tvd - prevTvd)) : 0.15;
					hcpv += bvo * dtvd;
				}
				prevTvd = tvd;
			}

			result.set(w.well_name, {
				topTvd: Number.isFinite(minZoneTvd) ? minZoneTvd : w.top_reservoir_tvd,
				hcpv: matchedAny ? hcpv : 0,
				hasZone: matchedAny
			});
		}
		return result;
	});

	const MONTH_NAMES = [
		'Jan',
		'Feb',
		'Mar',
		'Apr',
		'May',
		'Jun',
		'Jul',
		'Aug',
		'Sep',
		'Oct',
		'Nov',
		'Dec'
	];
	const MONTH_LOOKUP: Record<string, number> = {
		JAN: 0,
		FEB: 1,
		MAR: 2,
		APR: 3,
		MAY: 4,
		JUN: 5,
		JUL: 6,
		AUG: 7,
		SEP: 8,
		OCT: 9,
		NOV: 10,
		DEC: 11
	};

	function parseClientDateStr(
		raw: string | null | undefined
	): { label: string; iso: string } | null {
		if (!raw) return null;
		const s = String(raw).trim();
		if (!s || /^(none|null|n\/a|na|unknown|-999(\.25)?|0)$/i.test(s)) return null;

		// 4-digit year only
		if (/^(19\d\d|20\d\d)$/.test(s)) {
			return { label: s, iso: `${s}-01-01` };
		}

		// ISO YYYY-MM-DD or YYYY/MM/DD or YYYY-MM
		const isoMatch = s.match(
			/^(19\d\d|20\d\d)[-/.](0?[1-9]|1[0-2])(?:[-/.](0?[1-9]|[12]\d|3[01]))?/
		);
		if (isoMatch) {
			const yr = isoMatch[1];
			const mIdx = parseInt(isoMatch[2], 10) - 1;
			const day = isoMatch[3] ? isoMatch[3].padStart(2, '0') : '01';
			return {
				label: `${MONTH_NAMES[mIdx]} ${yr}`,
				iso: `${yr}-${String(mIdx + 1).padStart(2, '0')}-${day}`
			};
		}

		// DD-MMM-YYYY or DD/MMM/YYYY or DD MMM YYYY or MMM YYYY
		const monMatch = s
			.toUpperCase()
			.match(/\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\b/);
		const yrMatch = s.match(/\b(19\d\d|20\d\d)\b/);
		if (monMatch && yrMatch) {
			const mIdx = MONTH_LOOKUP[monMatch[1]];
			const yr = yrMatch[1];
			const dayMatch = s.match(/\b(0?[1-9]|[12]\d|3[01])\b/);
			const day = dayMatch && dayMatch[1] !== yr ? dayMatch[1].padStart(2, '0') : '01';
			return {
				label: `${MONTH_NAMES[mIdx]} ${yr}`,
				iso: `${yr}-${String(mIdx + 1).padStart(2, '0')}-${day}`
			};
		}

		// DD/MM/YYYY or DD-MM-YYYY or DD.MM.YYYY
		const dmyMatch = s.match(
			/^(0?[1-9]|[12]\d|3[01])[-/.](0?[1-9]|1[0-2])[-/.](19\d\d|20\d\d)$/
		);
		if (dmyMatch) {
			const day = dmyMatch[1].padStart(2, '0');
			const mIdx = parseInt(dmyMatch[2], 10) - 1;
			const yr = dmyMatch[3];
			return {
				label: `${MONTH_NAMES[mIdx]} ${yr}`,
				iso: `${yr}-${String(mIdx + 1).padStart(2, '0')}-${day}`
			};
		}

		const d = new Date(s);
		if (!Number.isNaN(d.getTime()) && d.getFullYear() >= 1900 && d.getFullYear() <= 2100) {
			const yr = d.getFullYear();
			const mIdx = d.getMonth();
			const day = String(d.getDate()).padStart(2, '0');
			return {
				label: `${MONTH_NAMES[mIdx]} ${yr}`,
				iso: `${yr}-${String(mIdx + 1).padStart(2, '0')}-${day}`
			};
		}

		if (yrMatch) {
			return { label: yrMatch[1], iso: `${yrMatch[1]}-01-01` };
		}
		return { label: s.slice(0, 12), iso: '9999-12-31' };
	}

	function getWellDateDisplay(
		w: NonNullable<typeof projectData.stickPlotResult>['wells'][number]
	): {
		label: string | null;
		source: 'spud' | 'log' | null;
		raw: string | null;
		iso: string | null;
		tooltip: string;
	} {
		const pw = projectData.wells.find((item) => item.name === w.well_name) as
			| { spud_date?: string | null; log_date?: string | null }
			| undefined;
		const spudRaw = w.spud_date ?? pw?.spud_date ?? null;
		const logRaw = w.log_date ?? pw?.log_date ?? null;

		if (w.well_date) {
			const src = w.well_date_source ?? (spudRaw ? 'spud' : logRaw ? 'log' : null);
			const rawUsed = src === 'spud' ? spudRaw : src === 'log' ? logRaw : (spudRaw ?? logRaw);
			const srcTitle =
				src === 'spud'
					? 'Well Drilled (Spud Date)'
					: src === 'log'
						? 'Log Acquired Date'
						: 'Well Date';
			return {
				label: w.well_date,
				source: src,
				raw: rawUsed,
				iso: w.well_date_iso ?? parseClientDateStr(rawUsed)?.iso ?? null,
				tooltip: rawUsed ? `${srcTitle}: ${rawUsed}` : `${srcTitle}: ${w.well_date}`
			};
		}

		const parsedSpud = parseClientDateStr(spudRaw);
		if (parsedSpud) {
			return {
				label: parsedSpud.label,
				source: 'spud',
				raw: spudRaw,
				iso: parsedSpud.iso,
				tooltip: `Well Drilled (Spud Date): ${spudRaw}`
			};
		}

		const parsedLog = parseClientDateStr(logRaw);
		if (parsedLog) {
			return {
				label: parsedLog.label,
				source: 'log',
				raw: logRaw,
				iso: parsedLog.iso,
				tooltip: `Log Acquired Date: ${logRaw}`
			};
		}

		return {
			label: null,
			source: null,
			raw: null,
			iso: null,
			tooltip: 'No spud date or log acquisition date in well header'
		};
	}

	function getWellPrimaryBlock(
		w: NonNullable<typeof projectData.stickPlotResult>['wells'][number]
	): string | null {
		for (const t of w.tops ?? []) {
			if (t.fault_block && t.fault_block.trim()) {
				return t.fault_block.trim();
			}
		}
		return null;
	}

	function resolveTopTagsAtDepth(
		w: NonNullable<typeof projectData.stickPlotResult>['wells'][number] | undefined,
		md: number | null,
		zoneName: string | null
	): { fault_block: string | null; pressure_system: string | null } {
		const tops = w?.tops ?? [];
		if (tops.length === 0) return { fault_block: null, pressure_system: null };
		if (typeof md === 'number' && Number.isFinite(md)) {
			const sorted = [...tops]
				.filter((t) => Number.isFinite(t.depth))
				.sort((a, b) => a.depth - b.depth);
			let matched: (typeof tops)[number] | null = null;
			for (const t of sorted) {
				if (t.depth <= md + 1e-6) matched = t;
				else break;
			}
			if (matched) {
				return {
					fault_block: matched.fault_block?.trim() || null,
					pressure_system: matched.pressure_system?.trim() || null
				};
			}
		}
		if (zoneName) {
			const zUp = zoneName.trim().toUpperCase();
			const found = tops.find((t) => t.name.trim().toUpperCase() === zUp);
			if (found) {
				return {
					fault_block: found.fault_block?.trim() || null,
					pressure_system: found.pressure_system?.trim() || null
				};
			}
		}
		return { fault_block: null, pressure_system: null };
	}

	// Filtered & sorted wells
	let orderedWells = $derived.by(() => {
		const rawWells = projectData.stickPlotResult?.wells ?? [];
		if (rawWells.length === 0) return [];

		const allowedSet =
			projectData.wells.length > 0 &&
			projectData.selectedWellNames.length > 0 &&
			projectData.selectedWellNames.length < projectData.wells.length
				? new Set(projectData.selectedWellNames)
				: null;

		const hasBlockSys =
			workbench.selectedBlocks.length > 0 || workbench.selectedPressureSystems.length > 0;
		const filtered = rawWells.filter((w) => {
			if (allowedSet && !allowedSet.has(w.well_name)) return false;
			if (hasBlockSys) {
				const tops = w.tops ?? [];
				const hasMatch = tops.some((t) =>
					topMatchesBlockSystemFilter(
						t,
						workbench.selectedBlocks,
						workbench.selectedPressureSystems
					)
				);
				if (!hasMatch) return false;
			}
			return true;
		});

		const sortMode = workbench.stickPlotSortMode;
		if (sortMode === 'fault-block') {
			return [...filtered].sort((a, b) => {
				const ba = getWellPrimaryBlock(a) ?? '\uffff';
				const bb = getWellPrimaryBlock(b) ?? '\uffff';
				if (ba !== bb) {
					return ba.localeCompare(bb, undefined, { numeric: true, sensitivity: 'base' });
				}
				const ma = wellZoneMetrics.get(a.well_name);
				const mb = wellZoneMetrics.get(b.well_name);
				const tvdA = ma?.topTvd ?? a.top_reservoir_tvd;
				const tvdB = mb?.topTvd ?? b.top_reservoir_tvd;
				return tvdA - tvdB;
			});
		}
		if (sortMode === 'crest-tvd') {
			return [...filtered].sort((a, b) => {
				const ma = wellZoneMetrics.get(a.well_name);
				const mb = wellZoneMetrics.get(b.well_name);
				if (ma && mb && ma.hasZone !== mb.hasZone) {
					return ma.hasZone ? -1 : 1;
				}
				const tvdA = ma?.topTvd ?? a.top_reservoir_tvd;
				const tvdB = mb?.topTvd ?? b.top_reservoir_tvd;
				return tvdA - tvdB;
			});
		}
		if (sortMode === 'chronological') {
			return [...filtered].sort((a, b) => {
				const da = getWellDateDisplay(a).iso ?? '9999-12-31';
				const db = getWellDateDisplay(b).iso ?? '9999-12-31';
				if (da !== db) return da.localeCompare(db);
				return a.well_name.localeCompare(b.well_name);
			});
		}
		if (sortMode === 'custom' && workbench.stickPlotCustomOrder.length > 0) {
			const orderMap = new Map(
				workbench.stickPlotCustomOrder.map((name, idx) => [name, idx])
			);
			return [...filtered].sort(
				(a, b) => (orderMap.get(a.well_name) ?? 999) - (orderMap.get(b.well_name) ?? 999)
			);
		}
		return filtered;
	});

	// Compute horizontal domains [x0, x1] for each well track
	let trackDomains = $derived.by(() => {
		const n = orderedWells.length;
		if (n === 0) return [] as Array<[number, number]>;
		if (n === 1) return [[0, 1]] as Array<[number, number]>;
		const gap = n <= 4 ? 0.025 : n <= 8 ? 0.016 : 0.01;
		const totalGap = gap * (n - 1);
		const width = Math.max(0.02, (1.0 - totalGap) / n);
		return orderedWells.map((_, i) => {
			const x0 = Number((i * (width + gap)).toFixed(4));
			const x1 = Number(Math.min(1.0, x0 + width).toFixed(4));
			return [x0, x1] as [number, number];
		});
	});

	/** Contiguous Fault Block banner spans aligned to trackDomains (shown when any well has a fault_block). */
	let faultBlockHeaderSpans = $derived.by(() => {
		const hasAnyBlock = orderedWells.some((w) => getWellPrimaryBlock(w) !== null);
		if (!hasAnyBlock || orderedWells.length === 0) return [];
		const spans: Array<{
			label: string;
			isUnassigned: boolean;
			leftPct: number;
			widthPct: number;
			wellCount: number;
		}> = [];
		for (let i = 0; i < orderedWells.length; i++) {
			const rawBlk = getWellPrimaryBlock(orderedWells[i]);
			const label = rawBlk ?? 'Unassigned';
			const dom = trackDomains[i] ?? [0, 1];
			const prev = spans[spans.length - 1];
			if (prev && prev.label.toUpperCase() === label.toUpperCase()) {
				prev.widthPct = Math.max(2, (dom[1] - prev.leftPct / 100) * 100);
				prev.wellCount++;
			} else {
				spans.push({
					label,
					isUnassigned: rawBlk === null,
					leftPct: dom[0] * 100,
					widthPct: Math.max(2, (dom[1] - dom[0]) * 100),
					wellCount: 1
				});
			}
		}
		return spans;
	});

	let minTrackWidth = $derived(workbench.stickPlotShowLogs ? 160 : 100);
	let totalPlotMinWidth = $derived(Math.max(100, orderedWells.length * minTrackWidth));

	function moveWellOrder(wellName: string, dir: -1 | 1) {
		const currentNames = orderedWells.map((w) => w.well_name);
		const idx = currentNames.indexOf(wellName);
		if (idx < 0) return;
		const targetIdx = idx + dir;
		if (targetIdx < 0 || targetIdx >= currentNames.length) return;
		const next = [...currentNames];
		const [item] = next.splice(idx, 1);
		next.splice(targetIdx, 0, item);
		workbench.stickPlotCustomOrder = next;
		workbench.stickPlotSortMode = 'custom';
	}

	function resolveEffectiveFwl(
		zoneFilter: string,
		wellZones: string[],
		faultBlock?: string | null,
		pressureSystem?: string | null
	): number | null {
		const sp = projectData.shfParams;
		const fallback = Number.isFinite(sp.fwl) && sp.fwl > 0 ? Number(sp.fwl) : null;
		if (!projectData.shfOptParams.solvePerZone) {
			return fallback;
		}
		const fwlByZone = sp.fwlByZone ?? projectData.shfResult?.fwl_by_zone;
		if (!fwlByZone || Object.keys(fwlByZone).length === 0) {
			return fallback;
		}
		const fb = faultBlock?.trim() || '';
		const ps = pressureSystem?.trim() || '';
		const lookupKey = (key: string): number | null => {
			if (fwlByZone[key] !== undefined && Number.isFinite(Number(fwlByZone[key]))) {
				return Number(fwlByZone[key]);
			}
			const kUp = key.trim().toUpperCase();
			for (const [k, v] of Object.entries(fwlByZone)) {
				if (k.trim().toUpperCase() === kUp && Number.isFinite(Number(v))) {
					return Number(v);
				}
			}
			return null;
		};
		if (fb && ps) {
			const hit = lookupKey(`${fb} · ${ps}`);
			if (hit !== null) return hit;
		}
		if (zoneFilter !== 'ALL' && zoneFilter !== 'SELECTED') {
			if (fb) {
				const hitBlockZone = lookupKey(`${fb}::${zoneFilter}`) ?? lookupKey(`${fb} · ${zoneFilter}`);
				if (hitBlockZone !== null) return hitBlockZone;
			}
			const grp = projectData.shfGroupForZone(zoneFilter);
			if (grp && fwlByZone[grp.name] !== undefined) {
				return Number(fwlByZone[grp.name]);
			}
			const hitDirect = lookupKey(zoneFilter);
			if (hitDirect !== null) return hitDirect;
		}
		const seen = new Set<string>();
		for (const z of wellZones) {
			if (!z || z === 'ALL' || z === 'SELECTED' || seen.has(z)) continue;
			seen.add(z);
			if (fb) {
				const hitBlockZone = lookupKey(`${fb}::${z}`) ?? lookupKey(`${fb} · ${z}`);
				if (hitBlockZone !== null) return hitBlockZone;
			}
			const grp = projectData.shfGroupForZone(z);
			if (grp && fwlByZone[grp.name] !== undefined) {
				return Number(fwlByZone[grp.name]);
			}
			const hitDirect = lookupKey(z);
			if (hitDirect !== null) return hitDirect;
		}
		if (ps) {
			const hitPs = lookupKey(ps);
			if (hitPs !== null) return hitPs;
		}
		return fallback;
	}

	const SYSTEM_BRACKET_COLORS = [
		'#0284C7',
		'#7C3AED',
		'#D97706',
		'#059669',
		'#DB2777',
		'#4F46E5'
	];

	let lastZoneFilter = $state<string>(workbench.stickPlotZoneFilter);
	let lastSelectedZones = $state<string>(workbench.selectedZones.join(','));
	let lastDatumMode = $state<string>(workbench.stickPlotDatumMode);
	let lastFlattenTop = $state<string>(workbench.stickPlotFlattenTop);
	let lastShowLogs = $state<boolean>(workbench.stickPlotShowLogs);

	$effect(() => {
		const zf = workbench.stickPlotZoneFilter;
		const sz = workbench.selectedZones.join(',');
		const dm = workbench.stickPlotDatumMode;
		const ft = workbench.stickPlotFlattenTop;
		const sl = workbench.stickPlotShowLogs;
		if (
			zf !== lastZoneFilter ||
			sz !== lastSelectedZones ||
			dm !== lastDatumMode ||
			ft !== lastFlattenTop ||
			sl !== lastShowLogs
		) {
			lastZoneFilter = zf;
			lastSelectedZones = sz;
			lastDatumMode = dm;
			lastFlattenTop = ft;
			lastShowLogs = sl;
			yRange = null;
		}
	});

	let prevSelectedZonesKey = $state(workbench.selectedZones.join(','));
	$effect(() => {
		const currentKey = workbench.selectedZones.join(',');
		if (currentKey !== prevSelectedZonesKey) {
			prevSelectedZonesKey = currentKey;
			if (workbench.selectedZones.length > 1) {
				workbench.stickPlotZoneFilter = 'SELECTED';
			} else if (workbench.selectedZones.length === 1) {
				workbench.stickPlotZoneFilter = workbench.selectedZones[0];
			} else {
				workbench.stickPlotZoneFilter = 'ALL';
			}
		}
	});

	function resetTvdZoom() {
		yRange = null;
		if (PlotlyLib && plotContainer && (plotContainer as any)._fullLayout) {
			const { layout } = buildStickPlot();
			PlotlyLib.relayout(plotContainer, { 'yaxis.range': layout.yaxis.range });
		}
	}

	let activeInspectionTvd = $derived(
		isInspectionLocked && lockedTvd !== null ? lockedTvd : cursorTvd
	);

	let activePickTargetSystem = $derived.by(() => {
		if (!projectData.shfOptParams.solvePerZone) return null;
		const sys = (projectData.shfParams.activeSystem || 'ALL').trim();
		return sys && sys !== 'ALL' ? sys : null;
	});

	let activePickTargetIs3Phase = $derived.by(() => {
		if (activePickTargetSystem) {
			return projectData.getShfSystemFluid(activePickTargetSystem) === 'gas_oil_water';
		}
		return projectData.shfParams.fluidSystem === 'gas_oil_water';
	});

	function setFwlFromInspection() {
		if (activeInspectionTvd === null || !Number.isFinite(activeInspectionTvd)) return;
		if (workbench.stickPlotDatumMode === 'flattened') return;
		const tvdM = Number(activeInspectionTvd.toFixed(2));
		const dispStr = `${depthFromMeters(tvdM, depthDisplay.unit).toFixed(1)} ${depthDisplay.unit}`;
		if (activePickTargetSystem) {
			projectData.setShfSystemFwl(activePickTargetSystem, tvdM);
			appStatus.success(`Set ${activePickTargetSystem} FWL to ${dispStr} TVDSS.`);
		} else {
			projectData.shfParams.fwl = tvdM;
			appStatus.success(`Set Field FWL to ${dispStr} TVDSS.`);
		}
		void projectData.persistProjectParams([], ['shf']);
	}

	function setGocFromInspection() {
		if (activeInspectionTvd === null || !Number.isFinite(activeInspectionTvd)) return;
		if (workbench.stickPlotDatumMode === 'flattened') return;
		const tvdM = Number(activeInspectionTvd.toFixed(2));
		const dispStr = `${depthFromMeters(tvdM, depthDisplay.unit).toFixed(1)} ${depthDisplay.unit}`;
		if (activePickTargetSystem) {
			projectData.setShfSystemGoc(activePickTargetSystem, tvdM);
			appStatus.success(`Set ${activePickTargetSystem} GOC to ${dispStr} TVDSS.`);
		} else {
			projectData.shfParams.goc = tvdM;
			appStatus.success(`Set Field GOC to ${dispStr} TVDSS.`);
		}
		void projectData.persistProjectParams([], ['shf']);
	}

	function depthToPercent(depth: number): number | null {
		const range = yRange ?? defaultYRange;
		if (!range) return null;
		const [d0, d1] = range;
		if (!Number.isFinite(d0) || !Number.isFinite(d1) || d0 === d1) return null;
		const topD = Math.min(d0, d1);
		const botD = Math.max(d0, d1);
		const span = botD - topD;
		if (span <= 0) return null;
		const ratio = (depth - topD) / span;
		if (ratio < 0 || ratio > 1) return null;
		return ratio * 100;
	}

	let inspectionPct = $derived(
		showInspectionLine && activeInspectionTvd !== null
			? depthToPercent(activeInspectionTvd)
			: null
	);

	function toggleInspectionLock() {
		if (!showInspectionLine) return;
		isInspectionLocked = !isInspectionLocked;
		if (isInspectionLocked) {
			lockedTvd = activeInspectionTvd;
		} else {
			lockedTvd = null;
		}
	}

	function unlockInspection() {
		isInspectionLocked = false;
		lockedTvd = null;
	}

	let pointerMoveRaf = 0;
	function handlePlotPointerMove(e: PointerEvent) {
		if (!plotContainer) return;
		const rect = plotContainer.getBoundingClientRect();
		const plotLeft = rect.left + plotAreaLeft;
		const plotWidth = Math.max(1, rect.width - (plotAreaLeft + plotAreaRight));
		const relX = (e.clientX - plotLeft) / plotWidth;

		if (relX >= 0 && relX <= 1) {
			const foundIdx = trackDomains.findIndex(([x0, x1]) => relX >= x0 && relX <= x1);
			if (foundIdx !== -1 && orderedWells[foundIdx]) {
				hoveredWellName = orderedWells[foundIdx].well_name;
			}
		}

		if (!showInspectionLine || isInspectionLocked) return;

		const plotTop = rect.top + 8;
		const plotHeight = Math.max(1, rect.height - 34);
		const range = yRange ?? defaultYRange;
		if (!range) return;
		const [d0, d1] = range;
		if (!Number.isFinite(d0) || !Number.isFinite(d1) || d0 === d1) return;

		const topD = Math.min(d0, d1);
		const botD = Math.max(d0, d1);
		const relY = Math.min(1, Math.max(0, (e.clientY - plotTop) / plotHeight));
		const nextTvd = Number((topD + relY * (botD - topD)).toFixed(1));

		cancelAnimationFrame(pointerMoveRaf);
		pointerMoveRaf = requestAnimationFrame(() => {
			if (isInspectionLocked) return;
			cursorTvd = nextTvd;
		});
	}

	$effect(() => {
		if (!browser) return;
		const handleKeyDown = (e: KeyboardEvent) => {
			const target = e.target as HTMLElement | null;
			if (target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) return;
			if (e.key === 'i' || e.key === 'I' || e.key === 'c' || e.key === 'C') {
				showInspectionLine = !showInspectionLine;
				if (!showInspectionLine) unlockInspection();
			} else if (e.code === 'Space' || e.key === ' ') {
				if (showInspectionLine) {
					e.preventDefault();
					toggleInspectionLock();
				}
			}
		};
		window.addEventListener('keydown', handleKeyDown);
		return () => {
			window.removeEventListener('keydown', handleKeyDown);
		};
	});

	onDestroy(() => {
		cancelAnimationFrame(pointerMoveRaf);
	});

	interface WellStickReadout {
		well: string;
		tvd: number | null;
		md: number | null;
		zone: string | null;
		fault_block?: string | null;
		pressure_system?: string | null;
		bvo: number | null;
		bvoh: number | null;
		phit: number | null;
		swt: number | null;
		shf: number | null;
		hafwl: number | null;
		gr: number | null;
		vcoal: number | null;
		isGas: boolean;
		statusText?: string;
	}

	function getWellReadoutAtTvd(
		wellName: string | null,
		targetTvd: number | null
	): WellStickReadout | null {
		if (!wellName || targetTvd === null || !Number.isFinite(targetTvd)) return null;
		const w = orderedWells.find((item) => item.well_name === wellName);
		if (!w || !w.tvd || w.tvd.length === 0) return null;

		const isFlattened = workbench.stickPlotDatumMode === 'flattened';
		const targetTop = effectiveFlattenTop;
		let datumDepth = 0;
		if (isFlattened) {
			const mTop = w.tops?.find((t) => t.name === targetTop && Number.isFinite(t.tvd));
			datumDepth = mTop ? mTop.tvd : (w.top_reservoir_tvd ?? w.min_tvd ?? 0);
		}

		const searchTvd = isFlattened ? targetTvd + datumDepth : targetTvd;
		let bestIdx = -1;
		let bestDiff = Infinity;
		for (let i = 0; i < w.tvd.length; i++) {
			const t = w.tvd[i];
			if (t === null || !Number.isFinite(t)) continue;
			const diff = Math.abs(t - searchTvd);
			if (diff < bestDiff) {
				bestDiff = diff;
				bestIdx = i;
			}
		}

		// Find geological zone from tops even if outside logged curve interval
		let zoneFromTops: string | null = null;
		if (w.tops && w.tops.length > 0) {
			const sortedTops = [...w.tops]
				.filter((t) => Number.isFinite(t.tvd))
				.sort((a, b) => a.tvd - b.tvd);
			for (const t of sortedTops) {
				if (t.tvd <= searchTvd) {
					zoneFromTops = t.name;
				}
			}
		}

		const minLogTvd =
			w.min_tvd ?? (w.tvd.find((t) => t !== null && Number.isFinite(t)) ?? null);
		const maxLogTvd = w.max_tvd ?? null;
		const isAboveLog = minLogTvd !== null && searchTvd < minLogTvd - 2;
		const isBelowLog = maxLogTvd !== null && searchTvd > maxLogTvd + 2;

		if (bestIdx === -1 || bestDiff > 25 || isAboveLog || isBelowLog) {
			return {
				well: w.well_name,
				tvd: targetTvd,
				md: null,
				zone: zoneFromTops,
				bvo: null,
				bvoh: null,
				phit: null,
				swt: null,
				shf: null,
				hafwl: null,
				gr: null,
				vcoal: null,
				isGas: false,
				statusText: isAboveLog
					? `Above Log (<${Math.round(minLogTvd!)}m)`
					: isBelowLog
						? `Below Log (>${Math.round(maxLogTvd!)}m)`
						: 'No Log at TVD'
			};
		}

		const i = bestIdx;
		const tvdVal = w.tvd[i];
		if (tvdVal === null || !Number.isFinite(tvdVal)) return null;
		const effTvd = isFlattened ? tvdVal - datumDepth : tvdVal;
		const md = w.depths?.[i] ?? tvdVal;
		const zn = w.zones?.[i] ?? zoneFromTops ?? 'ALL';
		const bvo = w.bvo?.[i] ?? null;
		const phit = w.phit?.[i] ?? null;
		const swt = w.swt?.[i] ?? null;
		let shf = w.shf?.[i] ?? null;

		const wShfMap = liveShfLookup.get(w.well_name);
		if (wShfMap && md !== null) {
			const liveVal = findNearestDepthValue(wShfMap.depths, wShfMap.values, md, 2.5);
			if (liveVal !== undefined) shf = liveVal;
		}

		const bvoh =
			phit !== null && shf !== null && Number.isFinite(phit) && Number.isFinite(shf)
				? Math.max(0, Math.min(1, phit * (1 - shf)))
				: (w.bvoh?.[i] ?? null);

		const isGas = Boolean(
			(w.gas_flag && w.gas_flag[i] === 1) ||
				(w.bvg && w.bvg[i] !== null && Number(w.bvg[i]) > 0.005)
		);

		const activeZone = workbench.stickPlotZoneFilter;
		const topTags = resolveTopTagsAtDepth(w, md, zn);
		const fwl = resolveEffectiveFwl(
			activeZone !== 'ALL' ? activeZone : zn,
			[zn],
			topTags.fault_block,
			topTags.pressure_system
		);

		return {
			well: w.well_name,
			tvd: effTvd,
			md,
			zone: zn,
			fault_block: topTags.fault_block,
			pressure_system: topTags.pressure_system,
			bvo,
			bvoh,
			phit,
			swt,
			shf,
			hafwl: fwl !== null && typeof tvdVal === 'number' ? fwl - tvdVal : null,
			gr: w.gr?.[i] ?? null,
			vcoal: w.vcoal?.[i] ?? null,
			isGas
		};
	}

	let allWellReadouts = $derived.by(() => {
		if (!showInspectionLine || activeInspectionTvd === null) return [];
		return orderedWells.map((well, wIdx) => {
			const dom = trackDomains[wIdx] ?? [0, 1];
			const leftPct = dom[0] * 100;
			const widthPct = Math.max(2, (dom[1] - dom[0]) * 100);
			const isHovered = (hoveredWellName ?? workbench.wellId) === well.well_name;

			let readout: WellStickReadout | null = null;
			if (
				hoverReadout.well === well.well_name &&
				hoverReadout.tvd !== null &&
				Math.abs(hoverReadout.tvd - activeInspectionTvd) < 0.8
			) {
				readout = {
					...hoverReadout,
					well: well.well_name,
					isGas: Boolean(hoverReadout.isGas)
				};
			} else {
				readout = getWellReadoutAtTvd(well.well_name, activeInspectionTvd);
			}

			return {
				well,
				wIdx,
				dom,
				leftPct,
				widthPct,
				isHovered,
				readout
			};
		});
	});

	function buildStickPlot() {
		const wells = orderedWells;
		const domains = trackDomains;
		const traces: any[] = [];
		const shapes: any[] = [];
		const annotations: any[] = [];

		const activeZone = workbench.stickPlotZoneFilter;
		const activeSet = activeZoneSet;
		const globalSelectedZones =
			workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
		const minD = workbench.depthFilter?.min ?? -Infinity;
		const maxD = workbench.depthFilter?.max ?? Infinity;

		const isFlattened = workbench.stickPlotDatumMode === 'flattened';
		const targetTop = effectiveFlattenTop;
		const showLogs = workbench.stickPlotShowLogs;

		let minTvd = Infinity;
		let maxTvd = -Infinity;

		const xMax = 0.4;
		const spGlobal = projectData.shfParams;
		const solvePerZoneActive = projectData.shfOptParams.solvePerZone;
		const globalFwlFallback =
			Number.isFinite(spGlobal.fwl) && spGlobal.fwl > 0 ? Number(spGlobal.fwl) : null;
		const fwlByZoneRaw = spGlobal.fwlByZone ?? projectData.shfResult?.fwl_by_zone ?? {};

		// O(1) lookup maps built once per render instead of per sample
		const zoneToFwlMap = new Map<string, number>();
		if (solvePerZoneActive) {
			for (const [k, v] of Object.entries(fwlByZoneRaw)) {
				if (k && typeof v === 'number' && Number.isFinite(v)) {
					zoneToFwlMap.set(k.trim().toUpperCase(), v);
				}
			}
			for (const grp of spGlobal.zoneGroups ?? []) {
				const gName = grp.name.trim();
				const gFwl = zoneToFwlMap.get(gName.toUpperCase());
				if (gFwl !== undefined) {
					for (const mz of grp.zones) {
						zoneToFwlMap.set(mz.trim().toUpperCase(), gFwl);
					}
				}
			}
		}
		const explicitSystemKeysUpper = new Set<string>();
		if (solvePerZoneActive) {
			for (const k of Object.keys(spGlobal.fwlByZone ?? {})) {
				explicitSystemKeysUpper.add(k.trim().toUpperCase());
			}
			for (const k of Object.keys(spGlobal.fluidSystemByZone ?? {})) {
				explicitSystemKeysUpper.add(k.trim().toUpperCase());
			}
			for (const k of Object.keys(spGlobal.gocByZone ?? {})) {
				explicitSystemKeysUpper.add(k.trim().toUpperCase());
			}
			if (projectData.shfOptParams.useMdtPrior) {
				for (const k of Object.keys(spGlobal.mdtPriorsByZone ?? {})) {
					explicitSystemKeysUpper.add(k.trim().toUpperCase());
				}
			}
		}

		wells.forEach((w, wIdx) => {
			const axisRefA = showLogs ? (wIdx === 0 ? 'x' : `x${2 * wIdx + 1}`) : null;
			const axisRefB = showLogs ? `x${2 * wIdx + 2}` : wIdx === 0 ? 'x' : `x${wIdx + 1}`;

			// Determine well-specific datum TVDSS for flattening
			let datumDepth = 0;
			if (isFlattened) {
				const mTop = w.tops?.find((t) => t.name === targetTop && Number.isFinite(t.tvd));
				if (mTop) {
					datumDepth = mTop.tvd;
				} else {
					datumDepth = w.top_reservoir_tvd ?? w.min_tvd ?? 0;
				}
			}

			// Keep right-anchored top/contact labels clear of the right-edge perforation strip
			const hasPerfStrip = workbench.stickPlotShowPerfs && (w.perforations?.length ?? 0) > 0;
			const rightLabelX = hasPerfStrip ? xMax * 0.8 : xMax * 0.98;
			const wShfMap = liveShfLookup.get(w.well_name);
			const zb = getWellMultiZoneBounds(w, activeSet);

			if (zb !== null && Number.isFinite(zb.startTvd)) {
				const startEff = isFlattened ? zb.startTvd - datumDepth : zb.startTvd;
				const endEff =
					isFlattened && Number.isFinite(zb.endTvd) ? zb.endTvd - datumDepth : zb.endTvd;
				if (startEff < minTvd) minTvd = startEff;
				if (Number.isFinite(endEff) && endEff > maxTvd) maxTvd = endEff;
			}

			// Compute dynamic TVD step threshold per well so downsampled stride never triggers false gaps
			const stepDiffs: number[] = [];
			let lastSampleTvd: number | null = null;
			for (let k = 0; k < w.tvd.length; k++) {
				const tVal = w.tvd[k];
				if (tVal !== null && tVal !== undefined && Number.isFinite(tVal)) {
					if (lastSampleTvd !== null) {
						const dStep = Math.abs(tVal - lastSampleTvd);
						if (dStep > 0.001 && dStep < 50) stepDiffs.push(dStep);
					}
					lastSampleTvd = tVal;
				}
			}
			stepDiffs.sort((a, b) => a - b);
			const medianStep =
				stepDiffs.length > 0 ? stepDiffs[Math.floor(stepDiffs.length / 2)] : 0.5;
			const gapThreshold = Math.max(15.0, medianStep * 8.0);

			const tvdArr: (number | null)[] = [];
			const bvoArr: (number | null)[] = [];
			const bvohArr: (number | null)[] = [];
			const phitArr: (number | null)[] = [];
			const grArr: (number | null)[] = [];
			const customDataArr: any[] = [];

			// Dedicated non-null arrays for SVG 'tozerox' fill so Plotly never bridges diagonally across null gaps
			const fillTvdArr: number[] = [];
			const fillBvoArr: number[] = [];
			const fillGasArr: number[] = [];
			const fillOilArr: number[] = [];
			const fillBvohArr: number[] = [];
			const fillVcoalArr: number[] = [];
			let prevValidTvd: number | null = null;
			const wellEffFwl =
				activeZone !== 'ALL' && activeZone !== 'SELECTED'
					? (zoneToFwlMap.get(activeZone.toUpperCase()) ?? globalFwlFallback)
					: globalFwlFallback;
			// Single-pass per-zone TVD bounds & gas flag collected during the main sample loop (O(N), zero extra scans)
			const wellZoneStats = new Map<
				string,
				{ minTvd: number; maxTvd: number; hasGas: boolean }
			>();

			for (let i = 0; i < w.tvd.length; i++) {
				const tvd = w.tvd[i];
				const md = w.depths[i] ?? tvd;
				const zn = w.zones[i] ?? 'ALL';

				if (tvd === null || tvd === undefined || !Number.isFinite(tvd)) continue;
				if (md !== null && (md < minD || md > maxD)) continue;

				const effTvd = isFlattened ? tvd - datumDepth : tvd;

				const hasDepthGap =
					prevValidTvd !== null && Math.abs(effTvd - prevValidTvd) > gapThreshold;
				if (hasDepthGap && prevValidTvd !== null) {
					// Clamp fill polygon back to x=0 across missing depth intervals
					fillTvdArr.push(prevValidTvd, effTvd);
					fillBvoArr.push(0, 0);
					fillGasArr.push(0, 0);
					fillOilArr.push(0, 0);
					fillBvohArr.push(0, 0);
					fillVcoalArr.push(0, 0);
					// Break stroke lines across missing depth intervals
					if (tvdArr.length > 0 && tvdArr[tvdArr.length - 1] !== null) {
						tvdArr.push(null);
						bvoArr.push(null);
						bvohArr.push(null);
						phitArr.push(null);
						grArr.push(null);
						customDataArr.push(null);
					}
				}
				prevValidTvd = effTvd;

				const inActiveZones = !activeSet || activeSet.has(zn);
				const inZoneBounds =
					zb !== null && md !== null && md >= zb.startMd - 0.15 && md <= zb.endMd;
				const matchesActiveZone = inActiveZones || inZoneBounds;
				const zoneMatches =
					matchesActiveZone && (!globalSelectedZones || globalSelectedZones.has(zn));

				if (!zoneMatches) {
					// Keep fill anchored at x=0 in excluded zones so 'tozerox' never bridges across zones
					fillTvdArr.push(effTvd);
					fillBvoArr.push(0);
					fillGasArr.push(0);
					fillOilArr.push(0);
					fillBvohArr.push(0);
					fillVcoalArr.push(0);
					// Insert null break so line stroke doesn't bridge across excluded zones
					if (tvdArr.length > 0 && tvdArr[tvdArr.length - 1] !== null) {
						tvdArr.push(null);
						bvoArr.push(null);
						bvohArr.push(null);
						phitArr.push(null);
						grArr.push(null);
						customDataArr.push(null);
					}
					continue;
				}

				if (effTvd < minTvd) minTvd = effTvd;
				if (effTvd > maxTvd) maxTvd = effTvd;

				const phit = w.phit[i];
				const swt = w.swt[i];
				const bvo = w.bvo[i];
				const grVal = w.gr ? w.gr[i] : null;
				const vcoalVal = w.vcoal ? w.vcoal[i] : null;

				// Display computed live SHF (projectData.shfResult) or saved w.shf[i] only —
				// never synthesize client-side fallback SHF curves on uncomputed intervals.
				let shf = w.shf[i];
				if (wShfMap && md !== null) {
					const liveVal = findNearestDepthValue(wShfMap.depths, wShfMap.values, md, 2.5);
					if (liveVal !== undefined) {
						shf = liveVal;
					}
				}

				const bvoh =
					phit !== null && shf !== null && Number.isFinite(phit) && Number.isFinite(shf)
						? Math.max(0, Math.min(1, phit * (1 - shf)))
						: w.bvoh[i];

				const isGas =
					(w.gas_flag && w.gas_flag[i] === 1) ||
					(w.bvg && w.bvg[i] !== null && Number(w.bvg[i]) > 0.005);

				// Track single-pass per-zone bounds & gas indicator for fast system overlay rendering
				if (zn && zn !== 'ALL' && zn !== 'Unknown') {
					const zUp = zn.toUpperCase();
					let zStat = wellZoneStats.get(zUp);
					if (!zStat) {
						zStat = { minTvd: tvd, maxTvd: tvd, hasGas: Boolean(isGas) };
						wellZoneStats.set(zUp, zStat);
					} else {
						if (tvd < zStat.minTvd) zStat.minTvd = tvd;
						if (tvd > zStat.maxTvd) zStat.maxTvd = tvd;
						if (isGas) zStat.hasGas = true;
					}
				}
				const bvoVal = bvo !== null && Number.isFinite(bvo) ? Math.max(0, bvo) : 0;
				const gasVal = isGas ? bvoVal : 0;
				const oilVal = !isGas ? bvoVal : 0;

				// Map null BVHC/BVOH to 0 in fill arrays so SVG 'tozerox' drops horizontally to 0 at null boundaries
				fillTvdArr.push(effTvd);
				fillBvoArr.push(bvoVal);
				fillGasArr.push(gasVal);
				fillOilArr.push(oilVal);
				fillBvohArr.push(bvoh !== null && Number.isFinite(bvoh) ? Math.max(0, bvoh) : 0);

				// Scale VCOAL (0-1) across track 1 scale (0-150)
				const vcoalDisplay =
					vcoalVal !== null && Number.isFinite(vcoalVal) && vcoalVal > 0.02
						? Math.min(1.0, vcoalVal) * 150
						: 0;
				fillVcoalArr.push(vcoalDisplay);

				tvdArr.push(effTvd);
				bvoArr.push(bvo);
				bvohArr.push(bvoh);
				phitArr.push(phit);
				grArr.push(grVal);
				customDataArr.push({
					well: w.well_name,
					tvd,
					effTvd,
					dispEffTvd: depthFromMeters(effTvd, depthDisplay.unit),
					md,
					zone: zn,
					bvo,
					bvoh,
					phit,
					swt,
					shf,
					isGas,
					gr: grVal,
					vcoal: vcoalVal
				});
			}

			// Track 1 (Stratigraphy: GR & Coal) Traces on axisRefA
			if (showLogs && axisRefA) {
				// VCOAL Area Fill (Charcoal/Dark gray)
				if (fillTvdArr.length > 0 && fillVcoalArr.some((v) => v > 0)) {
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: wIdx === 0 ? 'VCOAL' : `VCOAL_${wIdx}`,
						showlegend: false,
						xaxis: axisRefA,
						yaxis: 'y',
						x: fillVcoalArr,
						y: fillTvdArr,
						fill: 'tozerox',
						fillcolor: 'rgba(24, 24, 27, 0.75)',
						line: { width: 0.5, color: '#18181B' },
						hoverinfo: 'skip'
					});
				}

				// GR Line Trace (green curve)
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: wIdx === 0 ? 'GR' : undefined,
					showlegend: wIdx === 0,
					xaxis: axisRefA,
					yaxis: 'y',
					x: grArr,
					y: tvdArr,
					customdata: customDataArr,
					line: { color: '#15803D', width: 1.4 },
					hovertemplate:
						`<b>${w.well_name}</b><br>` +
						`${isFlattened ? 'Rel Depth' : 'TVDSS'}: %{customdata.dispEffTvd:.1f} ${depthDisplay.unit}<br>` +
						'GR: %{x:.1f} gAPI<extra></extra>'
				});
			}

			// Track 2 (Fluids / Pay) Traces on axisRefB
			// Optional PHIT envelope curve
			if (workbench.stickPlotShowPhit) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: wIdx === 0 ? 'PHIT' : undefined,
					showlegend: wIdx === 0,
					xaxis: axisRefB,
					yaxis: 'y',
					x: phitArr,
					y: tvdArr,
					customdata: customDataArr,
					line: { color: '#64748B', width: 1.1, dash: 'dot' },
					hoverinfo: 'skip'
				});
			}

			// Gas Fill Trace
			if (fillTvdArr.length > 0 && fillGasArr.some((v) => v > 0)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: wIdx === 0 ? 'Gas (Log)' : `GAS_FILL_${wIdx}`,
					showlegend: false,
					xaxis: axisRefB,
					yaxis: 'y',
					x: fillGasArr,
					y: fillTvdArr,
					fill: 'tozerox',
					fillcolor: 'rgba(239, 68, 68, 0.28)',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip'
				});
			}

			// Oil Fill Trace
			if (fillTvdArr.length > 0 && fillOilArr.some((v) => v > 0)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: wIdx === 0 ? 'Oil (Log)' : `OIL_FILL_${wIdx}`,
					showlegend: false,
					xaxis: axisRefB,
					yaxis: 'y',
					x: fillOilArr,
					y: fillTvdArr,
					fill: 'tozerox',
					fillcolor: 'rgba(22, 163, 74, 0.22)',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip'
				});
			}

			// Primary BVHC_Log Stroke Trace
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: wIdx === 0 ? 'BVHC (Log)' : undefined,
				showlegend: wIdx === 0,
				xaxis: axisRefB,
				yaxis: 'y',
				x: bvoArr,
				y: tvdArr,
				customdata: customDataArr,
				text: customDataArr.map((cd) => (cd ? (cd.isGas ? 'BVG (Gas)' : 'BVO (Oil)') : '')),
				line: { color: '#047857', width: 1.5 },
				hovertemplate:
					`<b>${w.well_name}</b><br>` +
					`${isFlattened ? 'Rel Depth' : 'TVDSS'}: %{customdata.dispEffTvd:.1f} ${depthDisplay.unit}<br>` +
					'%{text}: %{x:.3f} v/v<extra></extra>'
			});

			// BVHC_SHF Fill & Stroke
			if (bvohArr.some((v) => v !== null && Number.isFinite(v))) {
				if (fillTvdArr.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `BVOH_FILL_${wIdx}`,
						showlegend: false,
						xaxis: axisRefB,
						yaxis: 'y',
						x: fillBvohArr,
						y: fillTvdArr,
						fill: 'tozerox',
						fillcolor: 'rgba(185, 28, 28, 0.10)',
						line: { width: 0, color: 'rgba(0,0,0,0)' },
						hoverinfo: 'skip'
					});
				}
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: wIdx === 0 ? 'BVHC (SHF)' : undefined,
					showlegend: wIdx === 0,
					xaxis: axisRefB,
					yaxis: 'y',
					x: bvohArr,
					y: tvdArr,
					customdata: customDataArr,
					text: customDataArr.map((cd) => (cd ? (cd.isGas ? 'BVG (SHF)' : 'BVO (SHF)') : '')),
					line: { color: '#B91C1C', width: 1.6, dash: '4px,2px' },
					hovertemplate:
						`<b>${w.well_name}</b><br>` +
						`${isFlattened ? 'Rel Depth' : 'TVDSS'}: %{customdata.dispEffTvd:.1f} ${depthDisplay.unit}<br>` +
						'%{text}: %{x:.3f} v/v<extra></extra>'
				});
			}

			// Fluid Contact Background Shading Bands & Contact Lines (Consistent: Red=Gas, Green=Oil, Blue=Water)
			if (workbench.stickPlotShowContacts) {
				const sp = projectData.shfParams;
				const activeShfSys = (sp.activeSystem || 'ALL').trim();
				const customGroups = (sp.zoneGroups ?? []).filter(
					(g) => g.name.trim() && g.zones.length > 0
				);
				const hasPerZoneFwls = Object.keys(sp.fwlByZone ?? {}).length > 0;
				const useSystemContacts =
					projectData.shfOptParams.solvePerZone &&
					(customGroups.length > 0 || hasPerZoneFwls);

				const contactMap: Record<string, number> = {};
				for (const c of w.contacts || []) {
					if (Number.isFinite(c.tvd)) {
						contactMap[c.type.toUpperCase()] = c.tvd;
					}
				}
				const effFwl = wellEffFwl;
				const wellTopTvd = isFlattened ? w.min_tvd - datumDepth : w.min_tvd;
				const wellBotTvd = isFlattened ? w.max_tvd - datumDepth : w.max_tvd;

				const fs = sp.fluidSystem ?? 'auto';
				const hasGasLog = Boolean(
					w.gas_flag?.some((f) => f === 1) ||
					(w.bvg && w.bvg.some((v) => v !== null && Number(v) > 0.005))
				);
				const hasOilLog = Boolean(
					w.oil_flag?.some((f) => f === 1) ||
					(w.bvo_pure && w.bvo_pure.some((v) => v !== null && Number(v) > 0.005))
				);

				const goc =
					contactMap['GOC'] !== undefined
						? isFlattened
							? contactMap['GOC'] - datumDepth
							: contactMap['GOC']
						: null;
				const gdt =
					contactMap['GDT'] !== undefined
						? isFlattened
							? contactMap['GDT'] - datumDepth
							: contactMap['GDT']
						: null;
				const gwc =
					contactMap['GWC'] !== undefined
						? isFlattened
							? contactMap['GWC'] - datumDepth
							: contactMap['GWC']
						: null;
				const owc =
					(contactMap['OWC'] ?? contactMap['ODT']) !== undefined
						? isFlattened
							? (contactMap['OWC'] ?? contactMap['ODT']) - datumDepth
							: (contactMap['OWC'] ?? contactMap['ODT'])
						: null;
				const fwl =
					(contactMap['FWL'] ?? effFwl) !== null &&
					(contactMap['FWL'] ?? effFwl) !== undefined
						? isFlattened
							? (contactMap['FWL'] ?? effFwl)! - datumDepth
							: (contactMap['FWL'] ?? effFwl)!
						: null;

				const shfGlobalGoc =
					fs === 'gas_oil_water' &&
					typeof sp.goc === 'number' &&
					Number.isFinite(sp.goc)
						? isFlattened
							? sp.goc - datumDepth
							: sp.goc
						: null;

				const isGasRegime =
					fs === 'gas_water' ||
					fs === 'gas' ||
					(fs === 'auto' && hasGasLog && !hasOilLog) ||
					(fs !== 'gas_oil_water' && gwc !== null && owc === null && goc === null);

				const isOilRegime =
					fs === 'oil_water' ||
					fs === 'oil' ||
					(fs === 'auto' && hasOilLog && !hasGasLog) ||
					(fs !== 'gas_oil_water' && owc !== null && gwc === null && goc === null);

				if (useSystemContacts) {
					// Fast O(T) top-based bounds lookup per well (sorted once per well instead of per system)
					const topZoneBounds = new Map<string, { startTvd: number; endTvd: number }>();
					if (w.tops && w.tops.length > 0) {
						const sortedTops = [...w.tops]
							.filter((t) => Number.isFinite(t.depth) && Number.isFinite(t.tvd))
							.sort((a, b) => a.depth - b.depth);
						for (let ti = 0; ti < sortedTops.length; ti++) {
							const top = sortedTops[ti];
							const tUp = top.name.trim().toUpperCase();
							let nextTvd = w.max_tvd ?? top.tvd + 200;
							for (let tj = ti + 1; tj < sortedTops.length; tj++) {
								if (sortedTops[tj].depth > top.depth + 0.5) {
									nextTvd = sortedTops[tj].tvd;
									break;
								}
							}
							const prev = topZoneBounds.get(tUp);
							if (!prev) {
								topZoneBounds.set(tUp, { startTvd: top.tvd, endTvd: nextTvd });
							} else {
								if (top.tvd < prev.startTvd) prev.startTvd = top.tvd;
								if (nextTvd > prev.endTvd) prev.endTvd = nextTvd;
							}
						}
					}

					const wellSystems: Array<{
						name: string;
						members: string[];
						isGroup: boolean;
						groupIdx: number;
					}> = [];
					const coveredUpper = new Set<string>();
					const activeSysUp = activeShfSys.toUpperCase();

					// 1. Always include custom multi-zone groups present in this well (scoped by fault_block when tagged)
					const wellZoneBlocks = new Map<string, Set<string>>();
					for (const top of w.tops ?? []) {
						const tu = top.name?.trim().toUpperCase();
						const fb = top.fault_block?.trim().toUpperCase();
						if (tu && fb) {
							let bs = wellZoneBlocks.get(tu);
							if (!bs) {
								bs = new Set();
								wellZoneBlocks.set(tu, bs);
							}
							bs.add(fb);
						}
					}
					customGroups.forEach((grp, gIdx) => {
						const grpFbUp = (grp.fault_block ?? '').trim().toUpperCase();
						const presentMembers = grp.zones.filter((mz) => {
							const mu = mz.trim().toUpperCase();
							if (activeSet && !activeSet.has(mz)) return false;
							if (globalSelectedZones && !globalSelectedZones.has(mz)) return false;
							if (grpFbUp) {
								const zBlocks = wellZoneBlocks.get(mu);
								if (zBlocks && zBlocks.size > 0 && !zBlocks.has(grpFbUp)) {
									return false;
								}
							}
							return wellZoneStats.has(mu) || topZoneBounds.has(mu);
						});
						if (presentMembers.length > 0) {
							wellSystems.push({
								name: grp.name.trim(),
								members: presentMembers,
								isGroup: true,
								groupIdx: gIdx
							});
							for (const pm of presentMembers) coveredUpper.add(pm.trim().toUpperCase());
						}
					});

					// 2. Include ungrouped zones ONLY when they have an explicit override or are focused
					// (prevents rendering 80+ identical fallback rects/lines per well that freeze Plotly SVG)
					const candidateUngrouped: string[] = [];
					const seenCand = new Set<string>();
					for (const zKey of [
						...Array.from(wellZoneStats.keys()),
						...Array.from(topZoneBounds.keys())
					]) {
						if (coveredUpper.has(zKey) || seenCand.has(zKey)) continue;
						seenCand.add(zKey);
						const isFocusedZone = activeSysUp !== 'ALL' && zKey === activeSysUp;
						if (isFocusedZone || explicitSystemKeysUpper.has(zKey)) {
							candidateUngrouped.push(zKey);
						}
					}
					// Cap ungrouped per-system overlays per well to keep Plotly SVG layout snappy
					const maxUngroupedOverlays = 14;
					for (const zKey of candidateUngrouped.slice(0, maxUngroupedOverlays)) {
						// Recover original casing if available
						const origName =
							w.tops?.find((t) => t.name.trim().toUpperCase() === zKey)?.name ?? zKey;
						wellSystems.push({
							name: origName,
							members: [origName],
							isGroup: false,
							groupIdx: -1
						});
					}

					// Base subtle global shading underneath when ungrouped zones aren't individually drawn
					if (wellSystems.length === 0 || activeShfSys === 'ALL') {
						const baseContact = owc ?? fwl ?? wellBotTvd;
						if (baseContact > wellTopTvd) {
							shapes.push({
								type: 'rect',
								xref: axisRefB,
								yref: 'y',
								x0: 0,
								x1: xMax,
								y0: wellTopTvd,
								y1: Math.min(wellBotTvd, baseContact),
								fillcolor: isGasRegime
									? 'rgba(239, 68, 68, 0.05)'
									: 'rgba(22, 163, 74, 0.05)',
								line: { width: 0 },
								layer: 'below'
							});
						}
						if (wellBotTvd > baseContact) {
							shapes.push({
								type: 'rect',
								xref: axisRefB,
								yref: 'y',
								x0: 0,
								x1: xMax,
								y0: Math.max(wellTopTvd, baseContact),
								y1: wellBotTvd,
								fillcolor: 'rgba(37, 99, 235, 0.05)',
								line: { width: 0 },
								layer: 'below'
							});
						}
					}

					const renderedSysFwls: number[] = [];
					for (const sys of wellSystems) {
						let startTvd = Infinity;
						let endTvd = -Infinity;
						let sysHasGasFromLogs = false;
						for (const mz of sys.members) {
							const mu = mz.trim().toUpperCase();
							const tb = topZoneBounds.get(mu);
							const zs = wellZoneStats.get(mu);
							if (tb) {
								if (tb.startTvd < startTvd) startTvd = tb.startTvd;
								if (tb.endTvd > endTvd) endTvd = tb.endTvd;
							}
							if (zs) {
								if (zs.minTvd < startTvd) startTvd = zs.minTvd;
								if (zs.maxTvd > endTvd) endTvd = zs.maxTvd;
								if (zs.hasGas) sysHasGasFromLogs = true;
							}
						}
						if (!Number.isFinite(startTvd) || !Number.isFinite(endTvd) || endTvd <= startTvd) {
							continue;
						}
						const sysTopEff = isFlattened ? startTvd - datumDepth : startTvd;
						const sysBotEff = isFlattened ? endTvd - datumDepth : endTvd;
						const isFocused =
							activeShfSys === 'ALL' ||
							activeShfSys.toUpperCase() === sys.name.toUpperCase();
						const fillAlpha = isFocused ? 0.13 : 0.04;

						const sysFwl = projectData.getShfSystemFwl(sys.name);
						const sysFwlEff = isFlattened ? sysFwl - datumDepth : sysFwl;
						const sysFluid = projectData.getShfSystemFluid(sys.name);
						const sysGoc =
							sysFluid === 'gas_oil_water'
								? projectData.getShfSystemGoc(sys.name)
								: null;
						const sysGocEff =
							sysGoc !== null && Number.isFinite(sysGoc)
								? isFlattened
									? sysGoc - datumDepth
									: sysGoc
								: null;
						const sysPrior = projectData.shfOptParams.useMdtPrior
							? projectData.getShfSystemMdtPrior(sys.name)
							: null;

						const wtrFillColor = `rgba(37, 99, 235, ${fillAlpha})`;
						if (sysFluid === 'gas_oil_water' && sysGocEff !== null) {
							// 3-Phase clipped bands: Red Gas Cap -> Green Oil Leg -> Blue Water
							const gasBot = Math.min(sysBotEff, sysGocEff, sysFwlEff);
							if (gasBot > sysTopEff) {
								shapes.push({
									type: 'rect',
									xref: axisRefB,
									yref: 'y',
									x0: 0,
									x1: xMax,
									y0: sysTopEff,
									y1: gasBot,
									fillcolor: `rgba(239, 68, 68, ${fillAlpha})`,
									line: { width: 0 },
									layer: 'below'
								});
							}
							const oilTop = Math.max(sysTopEff, sysGocEff);
							const oilBot = Math.min(sysBotEff, sysFwlEff);
							if (oilBot > oilTop) {
								shapes.push({
									type: 'rect',
									xref: axisRefB,
									yref: 'y',
									x0: 0,
									x1: xMax,
									y0: oilTop,
									y1: oilBot,
									fillcolor: `rgba(22, 163, 74, ${fillAlpha})`,
									line: { width: 0 },
									layer: 'below'
								});
							}
							const wtrTop = Math.max(sysTopEff, sysFwlEff);
							if (sysBotEff > wtrTop) {
								shapes.push({
									type: 'rect',
									xref: axisRefB,
									yref: 'y',
									x0: 0,
									x1: xMax,
									y0: wtrTop,
									y1: sysBotEff,
									fillcolor: wtrFillColor,
									line: { width: 0 },
									layer: 'below'
								});
							}
							// GOC dashed red line
							const gocNear =
								sysGocEff >= sysTopEff - 15 && sysGocEff <= sysBotEff + 15;
							if (gocNear || (activeShfSys !== 'ALL' && isFocused)) {
								shapes.push({
									type: 'line',
									xref: axisRefB,
									yref: 'y',
									x0: 0,
									x1: xMax,
									y0: sysGocEff,
									y1: sysGocEff,
									line: {
										color: '#DC2626',
										width: isFocused ? 1.6 : 1.0,
										dash: 'dash'
									},
									opacity: isFocused ? 0.95 : 0.45
								});
								annotations.push({
									xref: axisRefB,
									yref: 'y',
									x: xMax * 0.04,
									y: sysGocEff,
									xanchor: 'left',
									yanchor: 'bottom',
									showarrow: false,
									text: `${sys.name} GOC ${depthFromMeters(sysGoc!, depthDisplay.unit).toFixed(0)}${depthDisplay.unit}`,
									font: {
										family: 'JetBrains Mono',
										size: isFocused ? 8 : 7,
										color: '#DC2626'
									},
									bgcolor: 'rgba(254, 242, 242, 0.88)',
									opacity: isFocused ? 1.0 : 0.65
								});
							}
						} else {
							const sysHasGas =
								sysFluid === 'gas' || (sysFluid === 'auto' && sysHasGasFromLogs);
							const hcFillColor = sysHasGas
								? `rgba(239, 68, 68, ${fillAlpha})`
								: `rgba(22, 163, 74, ${fillAlpha})`;

							// Clipped HC band above system FWL
							const hcBot = Math.min(sysBotEff, sysFwlEff);
							if (hcBot > sysTopEff) {
								shapes.push({
									type: 'rect',
									xref: axisRefB,
									yref: 'y',
									x0: 0,
									x1: xMax,
									y0: sysTopEff,
									y1: hcBot,
									fillcolor: hcFillColor,
									line: { width: 0 },
									layer: 'below'
								});
							}
							// Clipped Water band below system FWL
							const wtrTop = Math.max(sysTopEff, sysFwlEff);
							if (sysBotEff > wtrTop) {
								shapes.push({
									type: 'rect',
									xref: axisRefB,
									yref: 'y',
									x0: 0,
									x1: xMax,
									y0: wtrTop,
									y1: sysBotEff,
									fillcolor: wtrFillColor,
									line: { width: 0 },
									layer: 'below'
								});
							}
						}

						// Subtle FPT/MDT Prior reference line if active for this system
						if (sysPrior && Number.isFinite(sysPrior.fwl)) {
							const mdtEff = isFlattened ? sysPrior.fwl - datumDepth : sysPrior.fwl;
							const spanPadMdt = Math.max(15, (sysBotEff - sysTopEff) * 0.25);
							if (
								mdtEff >= sysTopEff - spanPadMdt &&
								mdtEff <= sysBotEff + spanPadMdt
							) {
								shapes.push({
									type: 'line',
									xref: axisRefB,
									yref: 'y',
									x0: 0,
									x1: xMax,
									y0: mdtEff,
									y1: mdtEff,
									line: {
										color: '#7C3AED',
										width: isFocused ? 1.3 : 0.9,
										dash: 'dashdot'
									},
									opacity: isFocused ? 0.85 : 0.35
								});
							}
						}

						// Left-edge color-coded system bracket strip for multi-zone groups or focused system
						if (sys.isGroup || (activeShfSys !== 'ALL' && isFocused)) {
							const bracketColor =
								sys.groupIdx >= 0
									? SYSTEM_BRACKET_COLORS[
											sys.groupIdx % SYSTEM_BRACKET_COLORS.length
										]
									: '#2563EB';
							shapes.push({
								type: 'rect',
								xref: axisRefB,
								yref: 'y',
								x0: 0,
								x1: xMax * 0.022,
								y0: sysTopEff,
								y1: sysBotEff,
								fillcolor: bracketColor,
								opacity: isFocused ? 0.85 : 0.3,
								line: { width: 0 },
								layer: 'above'
							});
						}

						// Draw system FWL line when within or near its stratigraphic window (or when explicitly focused)
						const spanPad = Math.max(15, (sysBotEff - sysTopEff) * 0.25);
						const fwlNearSystem =
							sysFwlEff >= sysTopEff - spanPad && sysFwlEff <= sysBotEff + spanPad;
						const shouldDrawFwl =
							Number.isFinite(sysFwl) &&
							(fwlNearSystem || (activeShfSys !== 'ALL' && isFocused)) &&
							!renderedSysFwls.some((prev) => Math.abs(prev - sysFwlEff) < 0.8);

						if (shouldDrawFwl) {
							renderedSysFwls.push(sysFwlEff);
							const lineCol =
								sys.groupIdx >= 0
									? SYSTEM_BRACKET_COLORS[
											sys.groupIdx % SYSTEM_BRACKET_COLORS.length
										]
									: '#1D4ED8';
							shapes.push({
								type: 'line',
								xref: axisRefB,
								yref: 'y',
								x0: 0,
								x1: xMax,
								y0: sysFwlEff,
								y1: sysFwlEff,
								line: {
									color: lineCol,
									width: isFocused ? 1.8 : 1.1,
									dash: 'dash'
								},
								opacity: isFocused ? 1.0 : 0.45
							});
							annotations.push({
								xref: axisRefB,
								yref: 'y',
								x: xMax * 0.04,
								y: sysFwlEff,
								xanchor: 'left',
								yanchor: 'top',
								showarrow: false,
								text: `${sys.name} FWL ${depthFromMeters(sysFwl, depthDisplay.unit).toFixed(0)}${depthDisplay.unit}`,
								font: {
									family: 'JetBrains Mono',
									size: isFocused ? 8.5 : 7.5,
									color: lineCol
								},
								bgcolor: 'rgba(255, 255, 255, 0.88)',
								opacity: isFocused ? 1.0 : 0.65
							});
						}
					}
				} else if (isGasRegime) {
					// 1. Gas-Water Regime: Red for Gas above GWC/FWL, Blue for Water below
					const gasWaterContact = gwc ?? gdt ?? fwl ?? wellBotTvd;
					if (gasWaterContact > wellTopTvd) {
						shapes.push({
							type: 'rect',
							xref: axisRefB,
							yref: 'y',
							x0: 0,
							x1: xMax,
							y0: wellTopTvd,
							y1: Math.min(wellBotTvd, gasWaterContact),
							fillcolor: 'rgba(239, 68, 68, 0.12)', // Red for Gas
							line: { width: 0 },
							layer: 'below'
						});
					}
					if (wellBotTvd > gasWaterContact) {
						shapes.push({
							type: 'rect',
							xref: axisRefB,
							yref: 'y',
							x0: 0,
							x1: xMax,
							y0: Math.max(wellTopTvd, gasWaterContact),
							y1: wellBotTvd,
							fillcolor: 'rgba(37, 99, 235, 0.12)', // Blue for Water
							line: { width: 0 },
							layer: 'below'
						});
					}
				} else if (isOilRegime) {
					// 2. Oil-Water Regime: Green for Oil above OWC/FWL, Blue for Water below
					const oilWaterContact = owc ?? fwl ?? wellBotTvd;
					if (oilWaterContact > wellTopTvd) {
						shapes.push({
							type: 'rect',
							xref: axisRefB,
							yref: 'y',
							x0: 0,
							x1: xMax,
							y0: wellTopTvd,
							y1: Math.min(wellBotTvd, oilWaterContact),
							fillcolor: 'rgba(22, 163, 74, 0.12)', // Green for Oil
							line: { width: 0 },
							layer: 'below'
						});
					}
					if (wellBotTvd > oilWaterContact) {
						shapes.push({
							type: 'rect',
							xref: axisRefB,
							yref: 'y',
							x0: 0,
							x1: xMax,
							y0: Math.max(wellTopTvd, oilWaterContact),
							y1: wellBotTvd,
							fillcolor: 'rgba(37, 99, 235, 0.12)', // Blue for Water
							line: { width: 0 },
							layer: 'below'
						});
					}
				} else {
					// 3. Mixed / 3-Phase Regime (Gas Cap over Oil Leg over Water)
					const gasBase =
						shfGlobalGoc ?? goc ?? gdt ?? gwc ?? (fwl !== null ? fwl - 15 : wellTopTvd);
					const oilBase = owc ?? fwl ?? wellBotTvd;

					// Red for Gas
					if (gasBase > wellTopTvd) {
						shapes.push({
							type: 'rect',
							xref: axisRefB,
							yref: 'y',
							x0: 0,
							x1: xMax,
							y0: wellTopTvd,
							y1: Math.min(wellBotTvd, gasBase),
							fillcolor: 'rgba(239, 68, 68, 0.12)', // Red for Gas
							line: { width: 0 },
							layer: 'below'
						});
					}
					// Green for Oil
					if (oilBase > gasBase) {
						shapes.push({
							type: 'rect',
							xref: axisRefB,
							yref: 'y',
							x0: 0,
							x1: xMax,
							y0: Math.max(wellTopTvd, gasBase),
							y1: Math.min(wellBotTvd, oilBase),
							fillcolor: 'rgba(22, 163, 74, 0.12)', // Green for Oil
							line: { width: 0 },
							layer: 'below'
						});
					}
					// Blue for Water
					if (wellBotTvd > oilBase) {
						shapes.push({
							type: 'rect',
							xref: axisRefB,
							yref: 'y',
							x0: 0,
							x1: xMax,
							y0: Math.max(wellTopTvd, oilBase),
							y1: wellBotTvd,
							fillcolor: 'rgba(37, 99, 235, 0.12)', // Blue for Water
							line: { width: 0 },
							layer: 'below'
						});
					}
				}

				// Render Contact Lines
				const renderedContactTvds: number[] = [];
				for (const c of w.contacts || []) {
					if (!Number.isFinite(c.tvd)) continue;
					const cType = c.type.toUpperCase();
					const col = cType.startsWith('G')
						? '#DC2626'
						: cType.startsWith('O')
							? '#15803D'
							: '#1D4ED8';
					const cTvdEff = isFlattened ? c.tvd - datumDepth : c.tvd;
					renderedContactTvds.push(c.tvd);
					shapes.push({
						type: 'line',
						xref: axisRefB,
						yref: 'y',
						x0: 0,
						x1: xMax,
						y0: cTvdEff,
						y1: cTvdEff,
						line: { color: col, width: 1.6, dash: 'dot' }
					});
					annotations.push({
						xref: axisRefB,
						yref: 'y',
						x: rightLabelX,
						y: cTvdEff,
						xanchor: 'right',
						yanchor: 'bottom',
						showarrow: false,
						text: `${cType} ${depthFromMeters(c.tvd, depthDisplay.unit).toFixed(0)}${depthDisplay.unit}`,
						font: { family: 'JetBrains Mono', size: 8.5, color: col },
						bgcolor: 'rgba(255,255,255,0.85)'
					});
				}

				// Modeled Contact Line from SHF (GWC for Gas, OWC for Oil) — global mode only
				const optContactTvd = projectData.shfResult?.owc;
				if (
					!useSystemContacts &&
					typeof optContactTvd === 'number' &&
					Number.isFinite(optContactTvd) &&
					!renderedContactTvds.some((tv) => Math.abs(tv - optContactTvd) < 1.0)
				) {
					const optEff = isFlattened ? optContactTvd - datumDepth : optContactTvd;
					const modeledType = isGasRegime ? 'GWC' : isOilRegime ? 'OWC' : 'Contact';
					const modeledCol = isGasRegime
						? '#DC2626'
						: isOilRegime
							? '#15803D'
							: '#D97706';
					shapes.push({
						type: 'line',
						xref: axisRefB,
						yref: 'y',
						x0: 0,
						x1: xMax,
						y0: optEff,
						y1: optEff,
						line: { color: modeledCol, width: 1.6, dash: 'dot' }
					});
					annotations.push({
						xref: axisRefB,
						yref: 'y',
						x: rightLabelX,
						y: optEff,
						xanchor: 'right',
						yanchor: 'bottom',
						showarrow: false,
						text: `${modeledType} ${depthFromMeters(optContactTvd, depthDisplay.unit).toFixed(0)}${depthDisplay.unit}`,
						font: { family: 'JetBrains Mono', size: 8.5, color: modeledCol },
						bgcolor: 'rgba(255,255,255,0.85)'
					});
				}

				// Active Global Field FWL (and optional 3-Phase GOC & MDT Prior) Lines
				if (!useSystemContacts && shfGlobalGoc !== null) {
					shapes.push({
						type: 'line',
						xref: axisRefB,
						yref: 'y',
						x0: 0,
						x1: xMax,
						y0: shfGlobalGoc,
						y1: shfGlobalGoc,
						line: { color: '#DC2626', width: 1.7, dash: 'dash' }
					});
					annotations.push({
						xref: axisRefB,
						yref: 'y',
						x: xMax * 0.04,
						y: shfGlobalGoc,
						xanchor: 'left',
						yanchor: 'bottom',
						showarrow: false,
						text: `GOC ${depthFromMeters(sp.goc!, depthDisplay.unit).toFixed(0)}${depthDisplay.unit}`,
						font: { family: 'JetBrains Mono', size: 8.5, color: '#DC2626' },
						bgcolor: 'rgba(254, 242, 242, 0.9)'
					});
				}
				if (
					!useSystemContacts &&
					projectData.shfOptParams.useMdtPrior &&
					Number.isFinite(projectData.shfOptParams.mdtFwl)
				) {
					const mdtVal = projectData.shfOptParams.mdtFwl;
					const mdtEff = isFlattened ? mdtVal - datumDepth : mdtVal;
					shapes.push({
						type: 'line',
						xref: axisRefB,
						yref: 'y',
						x0: 0,
						x1: xMax,
						y0: mdtEff,
						y1: mdtEff,
						line: { color: '#7C3AED', width: 1.4, dash: 'dashdot' }
					});
					annotations.push({
						xref: axisRefB,
						yref: 'y',
						x: rightLabelX,
						y: mdtEff,
						xanchor: 'right',
						yanchor: 'top',
						showarrow: false,
						text: `MDT ${depthFromMeters(mdtVal, depthDisplay.unit).toFixed(0)}${depthDisplay.unit}`,
						font: { family: 'JetBrains Mono', size: 8, color: '#7C3AED' },
						bgcolor: 'rgba(245, 243, 255, 0.88)'
					});
				}
				if (!useSystemContacts && effFwl !== null && Number.isFinite(effFwl)) {
					const fwlEff = isFlattened ? effFwl - datumDepth : effFwl;
					shapes.push({
						type: 'line',
						xref: axisRefB,
						yref: 'y',
						x0: 0,
						x1: xMax,
						y0: fwlEff,
						y1: fwlEff,
						line: { color: '#1D4ED8', width: 1.8, dash: 'dash' }
					});
					annotations.push({
						xref: axisRefB,
						yref: 'y',
						x: xMax * 0.04,
						y: fwlEff,
						xanchor: 'left',
						yanchor: 'top',
						showarrow: false,
						text: `FWL ${depthFromMeters(effFwl, depthDisplay.unit).toFixed(0)}${depthDisplay.unit}`,
						font: { family: 'JetBrains Mono', size: 8.5, color: '#1D4ED8' },
						bgcolor: 'rgba(239, 246, 255, 0.88)'
					});
				}
			}

			// Formation Tops Horizontal Markers (group co-depth tops within 0.6m TVD to prevent overlapping labels)
			if (workbench.stickPlotShowTops && w.tops?.length) {
				const groupedTops: Array<{ tvd: number; names: string[] }> = [];
				for (const top of w.tops) {
					if (!Number.isFinite(top.tvd) || !top.name) continue;
					const lastGrp = groupedTops[groupedTops.length - 1];
					if (lastGrp && Math.abs(top.tvd - lastGrp.tvd) <= 0.6) {
						if (!lastGrp.names.includes(top.name)) {
							lastGrp.names.push(top.name);
						}
					} else {
						groupedTops.push({ tvd: top.tvd, names: [top.name] });
					}
				}
				for (const grp of groupedTops) {
					const isHighlighted =
						(activeSet !== null && grp.names.some((name) => activeSet.has(name))) ||
						(isFlattened && grp.names.includes(targetTop));
					const labelText =
						grp.names.length <= 2
							? grp.names.join(' / ')
							: `${grp.names.slice(0, 2).join(' / ')} +${grp.names.length - 2}`;
					const grpTvdEff = isFlattened ? grp.tvd - datumDepth : grp.tvd;

					if (showLogs && axisRefA) {
						shapes.push({
							type: 'line',
							xref: axisRefA,
							yref: 'y',
							x0: 0,
							x1: 150,
							y0: grpTvdEff,
							y1: grpTvdEff,
							line: {
								color: isHighlighted ? '#0F172A' : '#64748B',
								width: isHighlighted ? 1.4 : 1,
								dash: 'dashdot'
							},
							layer: 'below'
						});
					}

					shapes.push({
						type: 'line',
						xref: axisRefB,
						yref: 'y',
						x0: 0,
						x1: xMax,
						y0: grpTvdEff,
						y1: grpTvdEff,
						line: {
							color: isHighlighted ? '#0F172A' : '#64748B',
							width: isHighlighted ? 1.4 : 1,
							dash: 'dashdot'
						},
						layer: 'below'
					});
					annotations.push({
						xref: axisRefB,
						yref: 'y',
						x: rightLabelX,
						y: grpTvdEff,
						xanchor: 'right',
						yanchor: 'top',
						showarrow: false,
						text: labelText,
						font: {
							family: 'Inter',
							size: 8,
							color: isHighlighted ? '#0F172A' : '#475569'
						},
						bgcolor: 'rgba(248, 250, 252, 0.85)'
					});
				}
			}

			// Perforation intervals (TVDSS): orange perf-gun strip on the right edge + hoverable markers
			if (workbench.stickPlotShowPerfs && w.perforations?.length) {
				for (const perf of w.perforations) {
					const tTop = perf.top_tvd;
					const tBot = perf.bottom_tvd;
					if (
						tTop === null ||
						tBot === null ||
						tTop === undefined ||
						tBot === undefined ||
						!Number.isFinite(tTop) ||
						!Number.isFinite(tBot)
					)
						continue;
					const y0 = isFlattened
						? Math.min(tTop, tBot) - datumDepth
						: Math.min(tTop, tBot);
					const y1 = isFlattened
						? Math.max(tTop, tBot) - datumDepth
						: Math.max(tTop, tBot);
					const descTxt = perf.description ? `<br>${perf.description}` : '';
					const hoverTxt =
						`<b>${w.well_name} — Perf ${perf.name}</b><br>` +
						`${isFlattened ? 'Rel Depth' : 'TVDSS'}: ${depthFromMeters(y0, depthDisplay.unit).toFixed(1)} – ${depthFromMeters(y1, depthDisplay.unit).toFixed(1)} ${depthDisplay.unit}<br>` +
						`MD: ${depthFromMeters(Number(perf.top), depthDisplay.unit).toFixed(1)} – ${depthFromMeters(Number(perf.bottom), depthDisplay.unit).toFixed(1)} ${depthDisplay.unit}${descTxt}`;
					shapes.push({
						type: 'rect',
						xref: axisRefB,
						yref: 'y',
						x0: 0,
						x1: xMax,
						y0,
						y1,
						fillcolor: 'rgba(234, 88, 12, 0.08)',
						line: { width: 0 },
						layer: 'below'
					});
					shapes.push({
						type: 'rect',
						xref: axisRefB,
						yref: 'y',
						x0: xMax * 0.955,
						x1: xMax,
						y0,
						y1,
						fillcolor: '#EA580C',
						line: { color: '#9A3412', width: 0.5 }
					});
					const span = y1 - y0;
					const nSamples = Math.max(2, Math.min(30, Math.ceil(span / 0.5) + 1));
					const perfY: number[] = [];
					for (let k = 0; k < nSamples; k++) perfY.push(y0 + (span * k) / (nSamples - 1));
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `PERF_${wIdx}_${perf.name}`,
						showlegend: false,
						xaxis: axisRefB,
						yaxis: 'y',
						x: perfY.map(() => xMax * 0.93),
						y: perfY,
						marker: { color: '#EA580C', size: 5, symbol: 'triangle-left' },
						text: perfY.map(() => hoverTxt),
						hovertemplate: '%{text}<extra></extra>'
					});
					// Vertical perf name label, reading bottom-to-top, just inside the right-edge perf strip
					annotations.push({
						xref: axisRefB,
						yref: 'y',
						x: xMax * 0.875,
						y: (y0 + y1) / 2,
						xanchor: 'center',
						yanchor: 'middle',
						textangle: -90,
						showarrow: false,
						text: perf.name,
						hovertext: hoverTxt,
						font: { family: 'JetBrains Mono', size: 8, color: '#9A3412' },
						bgcolor: 'rgba(255, 247, 237, 0.9)',
						bordercolor: '#FDBA74',
						borderwidth: 0.5,
						borderpad: 1
					});
				}
			}
		});

		if (!Number.isFinite(minTvd) || !Number.isFinite(maxTvd) || maxTvd <= minTvd) {
			minTvd = isFlattened ? -100 : (projectData.stickPlotResult?.min_tvd ?? 2000);
			maxTvd = isFlattened ? 300 : (projectData.stickPlotResult?.max_tvd ?? 2500);
		}
		const pad = Math.max(5, (maxTvd - minTvd) * 0.04);
		const currentYRange = untrack(() =>
			yRange ? ([yRange[0], yRange[1]] as [number, number]) : null
		);
		const computedRange: [number, number] = currentYRange ?? [
			Number((maxTvd + pad).toFixed(1)),
			Number((minTvd - pad).toFixed(1))
		];
		defaultYRange = computedRange;

		// Stratigraphic Datum flattening horizontal reference line at y = 0
		if (isFlattened) {
			shapes.push({
				type: 'line',
				xref: 'paper',
				yref: 'y',
				x0: 0,
				x1: 1,
				y0: 0,
				y1: 0,
				line: { color: '#2563EB', width: 2, dash: 'solid' },
				layer: 'above'
			});
			annotations.push({
				xref: 'paper',
				yref: 'y',
				x: 0.005,
				y: 0,
				xanchor: 'left',
				yanchor: 'bottom',
				showarrow: false,
				text: `DATUM: ${targetTop || 'Top'} (0 ${depthDisplay.unit})`,
				font: { family: 'Inter', size: 9, color: '#1D4ED8' },
				bgcolor: 'rgba(239, 246, 255, 0.92)',
				bordercolor: '#93C5FD',
				borderwidth: 1
			});
		}

		const dUnit = depthDisplay.unit;
		const footTicks =
			dUnit === 'ft'
				? {
						tickmode: 'array',
						...depthAxisTicks(computedRange, 'ft')
					}
				: {};
		const layout: any = {
			autosize: true,
			margin: { l: 54, r: 12, t: 8, b: 26 },
			paper_bgcolor: '#FFFFFF',
			plot_bgcolor: '#F8FAFC',
			hovermode: 'closest',
			dragmode: 'pan',
			showlegend: false,
			yaxis: {
				title: {
					text: isFlattened
						? `Stratigraphic Depth Relative to ${targetTop || 'Top'} (${dUnit})`
						: `True Vertical Depth Subsea — TVDSS (${dUnit})`,
					font: { family: 'Inter', size: 10, color: '#334155' }
				},
				range: computedRange,
				...footTicks,
				showgrid: true,
				gridcolor: '#E2E8F0',
				zeroline: isFlattened,
				zerolinecolor: isFlattened ? '#2563EB' : undefined,
				zerolinewidth: isFlattened ? 2 : undefined,
				tickfont: { family: 'JetBrains Mono', size: 9.5, color: '#475569' }
			},
			shapes,
			annotations
		};

		domains.forEach((dom, wIdx) => {
			if (!showLogs) {
				const axisKey = wIdx === 0 ? 'xaxis' : `xaxis${wIdx + 1}`;
				// Emphasized 0.2 v/v midline for quick eyeballing of BVO magnitude across wells
				shapes.push({
					type: 'line',
					xref: wIdx === 0 ? 'x' : `x${wIdx + 1}`,
					yref: 'paper',
					x0: 0.2,
					x1: 0.2,
					y0: 0,
					y1: 1,
					line: { color: '#94A3B8', width: 1, dash: 'dash' },
					layer: 'below'
				});
				layout[axisKey] = {
					domain: dom,
					range: [0, xMax],
					showgrid: true,
					gridcolor: '#E2E8F0',
					zeroline: true,
					zerolinecolor: '#CBD5E1',
					tickvals: [0, 0.1, 0.2, 0.3, 0.4],
					ticktext: ['0', '', '.2', '', '.4'],
					tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' },
					fixedrange: true
				};
			} else {
				const [x0, x1] = dom;
				const w = x1 - x0;
				const domA: [number, number] = [x0, Number((x0 + w * 0.44).toFixed(4))];
				const domB: [number, number] = [Number((x0 + w * 0.48).toFixed(4)), x1];

				const axisKeyA = wIdx === 0 ? 'xaxis' : `xaxis${2 * wIdx + 1}`;
				const axisKeyB = `xaxis${2 * wIdx + 2}`;
				const refA = wIdx === 0 ? 'x' : `x${2 * wIdx + 1}`;
				const refB = `x${2 * wIdx + 2}`;

				// Track A (GR 0-150 gAPI) midline at 75
				shapes.push({
					type: 'line',
					xref: refA,
					yref: 'paper',
					x0: 75,
					x1: 75,
					y0: 0,
					y1: 1,
					line: { color: '#E2E8F0', width: 0.8, dash: 'dot' },
					layer: 'below'
				});
				layout[axisKeyA] = {
					domain: domA,
					range: [0, 150],
					showgrid: true,
					gridcolor: '#E2E8F0',
					zeroline: true,
					zerolinecolor: '#CBD5E1',
					tickvals: [0, 50, 100, 150],
					ticktext: ['0', '50', '100', '150'],
					tickfont: { family: 'JetBrains Mono', size: 7.5, color: '#15803D' },
					fixedrange: true
				};

				// Track B (Fluids 0-0.4 v/v) midline at 0.2
				shapes.push({
					type: 'line',
					xref: refB,
					yref: 'paper',
					x0: 0.2,
					x1: 0.2,
					y0: 0,
					y1: 1,
					line: { color: '#94A3B8', width: 1, dash: 'dash' },
					layer: 'below'
				});
				layout[axisKeyB] = {
					domain: domB,
					range: [0, xMax],
					showgrid: true,
					gridcolor: '#E2E8F0',
					zeroline: true,
					zerolinecolor: '#CBD5E1',
					tickvals: [0, 0.1, 0.2, 0.3, 0.4],
					ticktext: ['0', '', '.2', '', '.4'],
					tickfont: { family: 'JetBrains Mono', size: 7.5, color: '#64748B' },
					fixedrange: true
				};
			}
		});

		return { traces, layout };
	}

	let stickPlotDebounceId: ReturnType<typeof setTimeout> | null = null;
	onDestroy(() => {
		if (stickPlotDebounceId) clearTimeout(stickPlotDebounceId);
	});

	$effect(() => {
		if (!PlotlyLib || !plotContainer) return;
		void orderedWells;
		void trackDomains;
		void liveShfLookup;
		void projectData.shfParams.fwl;
		void projectData.shfParams.fwlByZone;
		void projectData.shfParams.goc;
		void projectData.shfParams.gocByZone;
		void projectData.shfParams.mdtPriorsByZone;
		void projectData.shfParams.zoneGroups;
		void projectData.shfParams.activeSystem;
		void projectData.shfParams.fluidSystem;
		void projectData.shfParams.fluidSystemByZone;
		void projectData.shfOptParams.solvePerZone;
		void projectData.shfOptParams.useMdtPrior;
		void projectData.shfOptParams.mdtFwl;
		void workbench.stickPlotZoneFilter;
		void workbench.stickPlotShowPhit;
		void workbench.stickPlotShowContacts;
		void workbench.stickPlotShowTops;
		void workbench.stickPlotShowPerfs;
		void workbench.stickPlotShowLogs;
		void workbench.stickPlotDatumMode;
		void workbench.stickPlotFlattenTop;
		void workbench.selectedZones;
		void workbench.depthFilter;
		void depthDisplay.unit;

		const runRender = () => {
			if (!PlotlyLib || !plotContainer) return;
			const { traces, layout } = untrack(() => buildStickPlot());
			untrack(() =>
				PlotlyLib.react(plotContainer, traces, layout, {
					responsive: true,
					displaylogo: false,
					scrollZoom: true,
					modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d']
				})
			).then(() => {
				syncPlotBounds();
				if (!eventsBound && plotContainer) {
					eventsBound = true;
					(plotContainer as any).on('plotly_hover', (ev: any) => {
						const pt = ev?.points?.[0];
						const cd = pt?.customdata;
						if (cd && typeof cd === 'object') {
							if (cd.well) hoveredWellName = cd.well;
							if (typeof cd.tvd === 'number' && !isInspectionLocked) {
								cursorTvd = cd.tvd;
							}
							const hoveredWellObj = orderedWells.find((w) => w.well_name === cd.well);
							const hTags = resolveTopTagsAtDepth(hoveredWellObj, cd.md, cd.zone);
							const fwl = resolveEffectiveFwl(
								workbench.stickPlotZoneFilter,
								[cd.zone],
								hTags.fault_block,
								hTags.pressure_system
							);
							hoverReadout = {
								well: cd.well,
								tvd: cd.tvd,
								md: cd.md,
								zone: cd.zone,
								fault_block: hTags.fault_block,
								pressure_system: hTags.pressure_system,
								bvo: cd.bvo,
								bvoh: cd.bvoh,
								phit: cd.phit,
								swt: cd.swt,
								shf: cd.shf,
								hafwl: fwl !== null && typeof cd.tvd === 'number' ? fwl - cd.tvd : null,
								gr: typeof cd.gr === 'number' ? cd.gr : null,
								vcoal: typeof cd.vcoal === 'number' ? cd.vcoal : null,
								isGas: Boolean(cd.isGas)
							};
							if (typeof cd.md === 'number') {
								workbench.cursorDepth = cd.md;
							}
						}
					});
					(plotContainer as any).on('plotly_relayout', (ev: any) => {
						let nextRange: [number, number] | null = null;
						if (
							typeof ev?.['yaxis.range[0]'] === 'number' &&
							typeof ev?.['yaxis.range[1]'] === 'number'
						) {
							nextRange = [ev['yaxis.range[0]'], ev['yaxis.range[1]']];
						} else if (
							Array.isArray(ev?.['yaxis.range']) &&
							ev['yaxis.range'].length === 2
						) {
							nextRange = [ev['yaxis.range'][0], ev['yaxis.range'][1]];
						}
						if (nextRange) {
							yRange = nextRange;
							if (depthDisplay.unit === 'ft' && PlotlyLib && plotContainer) {
								const { tickvals, ticktext } = depthAxisTicks(nextRange, 'ft');
								PlotlyLib.relayout(plotContainer, {
									'yaxis.tickmode': 'array',
									'yaxis.tickvals': tickvals,
									'yaxis.ticktext': ticktext
								});
							}
						}
					});
				}
			});
		};

		if (stickPlotDebounceId) clearTimeout(stickPlotDebounceId);
		const isInitialRender = !(plotContainer as any)._fullLayout;
		if (isInitialRender) {
			runRender();
		} else {
			stickPlotDebounceId = setTimeout(runRender, 150);
		}
		return () => {
			if (stickPlotDebounceId) {
				clearTimeout(stickPlotDebounceId);
				stickPlotDebounceId = null;
			}
		};
	});
</script>

<div class="flex h-full w-full flex-col overflow-hidden bg-[var(--bg-surface)] select-none">
	<!-- Top Toolbar: Center Pane Mode Switcher + Stick Plot Controls -->
	<div
		class="flex h-8 shrink-0 items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 text-xs"
	>
		<div class="flex min-w-0 items-center gap-2 overflow-x-auto">
			<!-- Center Pane View Toggle -->
			<div
				class="flex h-6 shrink-0 items-center rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[10px]"
			>
				<button
					type="button"
					onclick={() => (workbench.centerPaneMultiWellView = 'logs')}
					class="h-5 rounded-xs px-2 font-medium transition-colors {workbench.centerPaneMultiWellView ===
					'logs'
						? 'bg-[var(--accent-primary)] font-semibold text-white'
						: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					Single-Well Logs
				</button>
				<button
					type="button"
					onclick={() => (workbench.centerPaneMultiWellView = 'stick-plot')}
					class="h-5 rounded-xs px-2 font-medium transition-colors {workbench.centerPaneMultiWellView ===
					'stick-plot'
						? 'bg-[var(--accent-primary)] font-semibold text-white'
						: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					Multi-Well Stick Plot
				</button>
			</div>

			<!-- Sort Selector -->
			<div class="flex shrink-0 items-center gap-1 text-[11px]">
				<span class="text-[var(--text-muted)]">Sort:</span>
				<select
					bind:value={workbench.stickPlotSortMode}
					class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0 pr-5 pl-1.5 text-[10.5px] font-medium text-[var(--text-primary)]"
				>
					<option value="crest-tvd">Crest → Flank (Top TVDSS)</option>
					{#if projectData.allBlocks.length > 0}
						<option value="fault-block">Group by Fault Block</option>
					{/if}
					<option value="chronological">Chronological (Well Date)</option>
					<option value="project">Project Order</option>
					<option value="custom">Custom Order (◀/▶)</option>
				</select>
			</div>

			<!-- Zone Filter -->
			<div class="flex shrink-0 items-center gap-1 text-[11px]">
				<span class="text-[var(--text-muted)]">Zone:</span>
				<select
					bind:value={workbench.stickPlotZoneFilter}
					class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0 pr-5 pl-1.5 text-[10.5px] font-medium text-[var(--text-primary)]"
				>
					{#if workbench.selectedZones.length > 1}
						<option value="SELECTED">Selected ({workbench.selectedZones.length} Zones)</option>
					{/if}
					{#each availableZones as zn (zn)}
						<option value={zn}>{zn}</option>
					{/each}
				</select>
			</div>

			<!-- Stratigraphic Datum Flattening Selector -->
			<div class="flex shrink-0 items-center gap-1 text-[11px]">
				<span class="text-[var(--text-muted)]">Datum:</span>
				<select
					bind:value={workbench.stickPlotDatumMode}
					class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0 pr-5 pl-1.5 text-[10.5px] font-medium text-[var(--text-primary)]"
				>
					<option value="structural">Structural (TVDSS)</option>
					<option value="flattened">Stratigraphic (Flattened)</option>
				</select>
			</div>

			{#if workbench.stickPlotDatumMode === 'flattened'}
				<div class="flex shrink-0 items-center gap-1 text-[11px]">
					<span class="text-[var(--text-muted)]">Top:</span>
					<select
						bind:value={workbench.stickPlotFlattenTop}
						class="h-5 rounded-xs border border-blue-300 bg-blue-50/50 py-0 pr-5 pl-1.5 text-[10.5px] font-semibold text-blue-900"
					>
						{#each availableTops as topName (topName)}
							<option value={topName}>{topName}</option>
						{/each}
					</select>
				</div>
			{/if}

			{#if (projectData.stickPlotResult?.skipped_no_tvd_wells?.length ?? projectData.wellsWithoutTvd.length) > 0}
				{@const skippedList = projectData.stickPlotResult?.skipped_no_tvd_wells?.length
					? projectData.stickPlotResult.skipped_no_tvd_wells
					: projectData.wellsWithoutTvd.map((w) => w.name)}
				<span
					title="Wells excluded because they lack TVDSS/TVD curve or directional survey (TVDSS ≠ MD): {skippedList.join(
						', '
					)}"
					class="inline-flex h-5 shrink-0 items-center gap-1 rounded-xs border border-amber-300 bg-amber-50 px-1.5 text-[10px] font-semibold text-amber-800"
				>
					<span
						>⚠ {skippedList.length} well{skippedList.length === 1 ? '' : 's'} without TVDSS
						excluded</span
					>
				</span>
			{/if}
		</div>

		<!-- Right Controls: Overlays & Reset -->
		<div class="flex shrink-0 items-center gap-2">
			<label
				class="flex cursor-pointer items-center gap-1 text-[10.5px] text-[var(--text-secondary)]"
				title="Toggle Log Tracks (GR & Coal Volume) for rapid geological correlation"
			>
				<input
					type="checkbox"
					bind:checked={workbench.stickPlotShowLogs}
					class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
				/>
				<span class="font-medium text-emerald-800">Logs (GR/Coal)</span>
			</label>
			<label
				class="flex cursor-pointer items-center gap-1 text-[10.5px] text-[var(--text-secondary)]"
			>
				<input
					type="checkbox"
					bind:checked={workbench.stickPlotShowContacts}
					class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
				/>
				<span>Contacts</span>
			</label>
			<label
				class="flex cursor-pointer items-center gap-1 text-[10.5px] text-[var(--text-secondary)]"
				title="Show perforation intervals (TVDSS)"
			>
				<input
					type="checkbox"
					bind:checked={workbench.stickPlotShowPerfs}
					class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
				/>
				<span>Perfs</span>
			</label>
			<label
				class="flex cursor-pointer items-center gap-1 text-[10.5px] text-[var(--text-secondary)]"
			>
				<input
					type="checkbox"
					bind:checked={workbench.stickPlotShowTops}
					class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
				/>
				<span>Tops</span>
			</label>
			<label
				class="flex cursor-pointer items-center gap-1 text-[10.5px] text-[var(--text-secondary)]"
			>
				<input
					type="checkbox"
					bind:checked={workbench.stickPlotShowPhit}
					class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
				/>
				<span>PHIT</span>
			</label>
			<button
				type="button"
				title="Toggle horizontal cursor inspection line across all wells (Shortcut: 'I' or 'C')"
				onclick={() => {
					showInspectionLine = !showInspectionLine;
					if (!showInspectionLine) unlockInspection();
				}}
				class="flex h-5 items-center gap-1 rounded-sm border px-1.5 text-[10px] font-semibold transition-colors {showInspectionLine
					? 'border-indigo-600 bg-indigo-50 text-indigo-700 dark:border-indigo-500 dark:bg-indigo-950/60 dark:text-indigo-300'
					: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
			>
				<svg
					class="h-3 w-3"
					viewBox="0 0 24 24"
					fill="none"
					stroke="currentColor"
					stroke-width="2"
				>
					<path d="M4 12h16" stroke-width="2.5" />
					<path d="M12 4v16" stroke-dasharray="2 2" stroke-width="1.5" />
				</svg>
				<span>{showInspectionLine ? 'Inspection ON' : 'Inspection'}</span>
			</button>
			{#if showInspectionLine}
				<button
					type="button"
					title="Lock / freeze inspection line at current depth (Shortcut: Space)"
					onclick={toggleInspectionLock}
					class="flex h-5 items-center gap-1 rounded-sm border px-1.5 text-[10px] font-semibold transition-colors {isInspectionLocked
						? 'border-amber-500 bg-amber-50 text-amber-800 shadow-2xs dark:border-amber-600 dark:bg-amber-950/60 dark:text-amber-200'
						: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
				>
					<span>{isInspectionLocked ? '🔒 Locked' : '🔓 Lock (Space)'}</span>
				</button>
			{/if}
			<button
				type="button"
				disabled={projectData.isLoadingStickPlot}
				onclick={() => void projectData.loadStickPlot(true)}
				title="Reload latest saved curves across all wells"
				class="h-5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
			>
				{projectData.isLoadingStickPlot ? 'Refreshing...' : '↻ Refresh'}
			</button>
			<button
				type="button"
				onclick={resetTvdZoom}
				class="h-5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
			>
				{workbench.stickPlotDatumMode === 'flattened'
					? 'Reset Datum Zoom'
					: 'Reset TVDSS Zoom'}
			</button>
		</div>
	</div>

	<!-- Scrollable Middle Region for Header Strip & Plot Canvas -->
	<div class="flex min-h-0 flex-1 flex-col overflow-x-auto overflow-y-hidden">
		<div style="min-width: {totalPlotMinWidth}px;" class="flex min-h-full flex-1 flex-col">
			<!-- Optional Fault Block Grouping Banner Strip (aligned with Plotly subplot domains) -->
			{#if faultBlockHeaderSpans.length > 0}
				<div
					style="padding-left: {plotAreaLeft}px; padding-right: {plotAreaRight}px;"
					class="flex shrink-0 items-stretch border-b border-[var(--border-hairline)] bg-indigo-50/40 text-[9px] leading-tight"
				>
					<div class="relative flex h-5 w-full">
						{#each faultBlockHeaderSpans as span, sIdx (`${span.label}-${sIdx}`)}
							<div
								style="left: {span.leftPct}%; width: {span.widthPct}%;"
								title="Fault Block / Compartment: {span.label} ({span.wellCount} well{span.wellCount === 1 ? '' : 's'})"
								class="absolute inset-y-0 flex items-center justify-center truncate border-x px-1 text-[8.5px] font-bold tracking-wide uppercase {span.isUnassigned
									? 'border-slate-200 bg-slate-100/70 text-slate-500'
									: 'border-indigo-200 bg-indigo-100/70 text-indigo-800'}"
							>
								<span class="truncate">{span.label}</span>
							</div>
						{/each}
					</div>
				</div>
			{/if}

			<!-- Per-Well Track Header Strip (aligned with Plotly subplot domains) -->
			<div
				style="padding-left: {plotAreaLeft}px; padding-right: {plotAreaRight}px;"
				class="flex shrink-0 items-stretch border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[9px] leading-tight"
			>
				<div class="relative flex h-[76px] w-full">
					{#each orderedWells as well, wIdx (well.well_name)}
						{@const dom = trackDomains[wIdx] ?? [0, 1]}
						{@const leftPct = dom[0] * 100}
						{@const widthPct = Math.max(2, (dom[1] - dom[0]) * 100)}
						{@const isActiveWell = workbench.wellId === well.well_name}
						{@const wMetrics = wellZoneMetrics.get(well.well_name)}
						{@const dispTopTvd = wMetrics?.topTvd ?? well.top_reservoir_tvd}
						{@const dispHcpv = wMetrics?.hcpv ?? well.cum_hcpv}
						{@const wDate = getWellDateDisplay(well)}
						<div
							style="left: {leftPct}%; width: {widthPct}%;"
							class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x px-1 py-0.5 transition-colors {isActiveWell
								? 'border-blue-300 bg-blue-50/40'
								: 'border-slate-200/70'}"
						>
							<!-- Row 1: Reorder Arrows + Clickable Well Name -->
							<div class="flex items-center justify-between gap-0.5">
								<button
									type="button"
									disabled={wIdx === 0}
									onclick={() => moveWellOrder(well.well_name, -1)}
									title="Move well track left"
									class="rounded-2xs px-0.5 text-[8px] text-slate-400 hover:bg-slate-200/70 hover:text-slate-700 disabled:opacity-20"
								>
									◀
								</button>
								<button
									type="button"
									onclick={() => projectData.selectWell(well.well_name)}
									title="Click to inspect {well.well_name} (Top TVDSS: {depthFromMeters(
										dispTopTvd,
										depthDisplay.unit
									).toFixed(1)}{depthDisplay.unit}{wDate.label
										? ` · ${wDate.tooltip}`
										: ''})"
									class="truncate font-sans text-[9.5px] font-bold hover:underline {isActiveWell
										? 'text-[var(--accent-primary)]'
										: 'text-[var(--text-primary)]'}"
								>
									{well.well_name}
								</button>
								<button
									type="button"
									disabled={wIdx === orderedWells.length - 1}
									onclick={() => moveWellOrder(well.well_name, 1)}
									title="Move well track right"
									class="rounded-2xs px-0.5 text-[8px] text-slate-400 hover:bg-slate-200/70 hover:text-slate-700 disabled:opacity-20"
								>
									▶
								</button>
							</div>

							<!-- Row 2: Well Drilled / Log Acquisition Date (Month & Year) -->
							<div
								title={wDate.tooltip}
								class="mono-num rounded-2xs flex items-center justify-center truncate bg-slate-100/80 px-1 py-[1px] text-[7.5px] font-medium text-slate-600"
							>
								{#if wDate.label}
									<span class="truncate">
										<span class="text-[7px] font-normal text-slate-400">
											{wDate.source === 'spud'
												? 'Spud:'
												: wDate.source === 'log'
													? 'Log:'
													: ''}
										</span>
										<span class="font-semibold text-slate-700"
											>{wDate.label}</span
										>
									</span>
								{:else}
									<span class="text-[7px] text-slate-400">Date: —</span>
								{/if}
							</div>

							<!-- Row 3: Top TVDSS & Cumulative Hydrocarbon Column (HCPV·m) -->
							<div
								class="mono-num flex items-center justify-between text-[7.5px] whitespace-nowrap text-[var(--text-muted)]"
							>
								<span title="Top TVDSS ({activeZoneLabel})"
									>Top:{depthFromMeters(dispTopTvd, depthDisplay.unit).toFixed(
										0
									)}{depthDisplay.unit}</span
								>
								<span
									class="font-semibold text-emerald-700"
									title="Cumulative Hydrocarbon Pore Volume Column ({activeZoneLabel})"
								>
									HCPV:{depthFromMeters(dispHcpv, depthDisplay.unit).toFixed(
										2
									)}{depthDisplay.unit}
								</span>
							</div>

							<!-- Row 4: Track Scale Headers (Dual micro-tracks when Logs enabled) -->
							{#if workbench.stickPlotShowLogs}
								<div class="flex items-center gap-1">
									<!-- Track 1 Header: GR 0 - 150 & Coal -->
									<div
										class="flex w-[44%] flex-col border-r border-slate-200 pr-0.5"
									>
										<div
											class="mono-num flex items-center justify-between text-[7px] font-semibold text-emerald-800"
										>
											<span>0</span>
											<span class="font-sans font-bold text-slate-700"
												>GR/Coal</span
											>
											<span>150</span>
										</div>
										<div class="mt-[1px] flex w-full items-center gap-0.5">
											<div
												class="h-[1.5px] flex-1 bg-emerald-700"
												title="Gamma Ray (0-150 gAPI)"
											></div>
											<div
												class="h-[2px] w-2.5 rounded-xs bg-zinc-900"
												title="VCOAL (Coal marker)"
											></div>
										</div>
									</div>
									<!-- Track 2 Header: Fluids -->
									<div class="flex w-[54%] flex-col pl-0.5">
										<div
											class="mono-num flex items-center justify-between text-[7px] font-semibold"
										>
											<span class="text-emerald-700">0</span>
											<span class="font-sans font-bold text-slate-700">
												<span class="text-emerald-700">BVO</span>/<span
													class="text-red-600">BVG</span
												>/<span class="text-red-700">SHF</span>
											</span>
											<span class="text-red-600">0.4</span>
										</div>
										<div class="mt-[1px] flex w-full items-center gap-0.5">
											<div
												class="h-[1.5px] flex-1 bg-emerald-700"
												title="Oil (Log)"
											></div>
											<div
												class="h-[1.5px] flex-1 bg-red-600"
												title="Gas (Log)"
											></div>
											<div
												class="h-[1.5px] flex-1"
												title="SHF Model"
												style="background: repeating-linear-gradient(to right, #B91C1C 0 4px, transparent 4px 6px);"
											></div>
										</div>
									</div>
								</div>
							{:else}
								<div class="flex flex-col">
									<div
										class="mono-num flex items-center justify-between text-[8px] font-semibold"
									>
										<span class="text-emerald-700">0</span>
										<span class="font-sans text-[8px] font-bold text-slate-700">
											<span class="text-emerald-700">BVO</span>
											/
											<span class="text-red-600">BVG</span>
											/
											<span class="font-bold text-red-700">SHF</span>
										</span>
										<span class="text-red-600">0.4</span>
									</div>
									<div class="mt-[1px] flex w-full items-center gap-0.5">
										<div
											class="h-[1.5px] flex-1 bg-emerald-700"
											title="Oil (Log)"
										></div>
										<div
											class="h-[1.5px] flex-1 bg-red-600"
											title="Gas (Log)"
										></div>
										<div
											class="h-[1.5px] flex-1"
											title="SHF Model"
											style="background: repeating-linear-gradient(to right, #B91C1C 0 4px, transparent 4px 6px);"
										></div>
									</div>
								</div>
							{/if}
						</div>
					{/each}
				</div>
			</div>

			<!-- Multi-Well TVDSS Stick Plot Canvas -->
			<div
				role="application"
				aria-label="Multi-well stick plot canvas"
				class="relative min-h-0 flex-1 overflow-hidden"
				onpointermove={handlePlotPointerMove}
			>
				{#if projectData.isLoadingStickPlot && orderedWells.length === 0}
					<div
						class="flex h-full w-full items-center justify-center text-xs text-[var(--text-muted)]"
					>
						Loading multi-well TVDSS stick plot...
					</div>
				{:else if orderedWells.length === 0}
					<div
						class="flex h-full w-full flex-col items-center justify-center gap-2 p-6 text-center"
					>
						<div class="text-xs font-semibold text-[var(--text-primary)]">
							Multi-Well Stick Plot Disabled — No Wells with True Vertical Depth
							Subsea (TVDSS)
						</div>
						<p
							class="max-w-md text-[11px] leading-relaxed text-[var(--text-secondary)]"
						>
							None of the selected wells have a <span class="mono-num font-semibold"
								>TVDSS</span
							>
							/
							<span class="mono-num font-semibold">TVD</span> curve or directional survey
							(&ge; 2 stations). True Vertical Depth Subsea is never assumed equal to Measured
							Depth (MD). Import directional surveys or TVDSS/TVD curves to enable structural
							TVDSS stick plots.
						</p>
						<button
							type="button"
							onclick={() => (workbench.centerPaneMultiWellView = 'logs')}
							class="mt-1 h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--accent-primary)] hover:bg-[var(--bg-subtle)]"
						>
							Switch to Single-Well Logs
						</button>
					</div>
				{:else}
					<div bind:this={plotContainer} class="h-full w-full"></div>

					<!-- Toggleable Horizontal Inspection Crosshair & Active Well Inspection Card -->
					{#if showInspectionLine && inspectionPct !== null}
						{@const isAbove = inspectionPct > 30}
						<div
							style="top: 8px; bottom: 26px; left: {plotAreaLeft}px; right: {plotAreaRight}px;"
							class="pointer-events-none absolute z-20 overflow-visible"
						>
							<!-- Horizontal line spanning all wells -->
							<div
								style="top: {inspectionPct}%;"
								class="pointer-events-none absolute right-0 left-0 z-25 -translate-y-1/2 border-t-[1.5px] {isInspectionLocked
									? 'border-amber-500 shadow-[0_0_8px_rgba(245,158,11,0.55)]'
									: 'border-indigo-500/95 shadow-[0_0_8px_rgba(99,102,241,0.45)]'}"
							>
								<!-- Depth Badge on Left Edge -->
								<div
									class="rounded-2xs pointer-events-auto absolute -top-2.5 left-1 flex items-center gap-1 border px-1.5 py-0.2 text-[8px] font-bold shadow-xs backdrop-blur-xs {isInspectionLocked
										? 'border-amber-400 bg-amber-50/95 text-amber-900'
										: 'border-indigo-300 bg-indigo-50/95 text-indigo-900'}"
								>
									<span>
										{isInspectionLocked ? '🔒 ' : ''}
										{workbench.stickPlotDatumMode === 'flattened' ? 'Rel Depth:' : 'TVDSS:'}
										{activeInspectionTvd !== null
											? `${depthFromMeters(activeInspectionTvd, depthDisplay.unit).toFixed(1)}${depthDisplay.unit}`
											: '—'}
									</span>
									{#if isInspectionLocked && activeInspectionTvd !== null && workbench.stickPlotDatumMode !== 'flattened'}
										<button
											type="button"
											onclick={setFwlFromInspection}
											class="ml-1 cursor-pointer rounded-xs border border-blue-400 bg-blue-600 px-1.5 py-0 text-[7.5px] font-bold text-white hover:bg-blue-700"
											title="Snap {activePickTargetSystem ?? 'Field'} Free Water Level to this locked TVDSS depth"
										>
											Set {activePickTargetSystem ? `${activePickTargetSystem} ` : ''}FWL
										</button>
										{#if activePickTargetIs3Phase}
											<button
												type="button"
												onclick={setGocFromInspection}
												class="cursor-pointer rounded-xs border border-red-400 bg-red-600 px-1.5 py-0 text-[7.5px] font-bold text-white hover:bg-red-700"
												title="Snap {activePickTargetSystem ?? 'Field'} Gas-Oil Contact to this locked TVDSS depth"
											>
												Set GOC
											</button>
										{/if}
									{/if}
									{#if isInspectionLocked}
										<button
											type="button"
											onclick={unlockInspection}
											class="ml-0.5 text-[9px] font-bold text-amber-700 hover:text-amber-950 cursor-pointer"
											title="Unlock inspection line (Space)"
										>
											×
										</button>
									{/if}
								</div>
							</div>

							<!-- Floating Inspection Cards for All Wells Across Crosshair (offset above/below to keep horizontal line and logs visible) -->
							<div
								style="top: {inspectionPct}%;"
								class="pointer-events-none absolute right-0 left-0 z-30"
							>
								{#each allWellReadouts as item (item.well.well_name)}
									{@const r = item.readout}
									<div
										style="left: {item.leftPct}%; width: {item.widthPct}%; {isAbove
											? 'bottom: 22px;'
											: 'top: 22px;'}"
										class="absolute px-1"
									>
										{#if r}
											<div
												class="rounded-xs border p-1 text-[8px] leading-tight shadow-md backdrop-blur-sm transition-all {item.isHovered
													? 'border-indigo-500 bg-white/98 ring-1 ring-indigo-400 dark:border-indigo-400 dark:bg-slate-900/98 text-slate-900 dark:text-slate-100 shadow-indigo-100 dark:shadow-none'
													: 'border-slate-300/80 bg-white/92 dark:border-slate-700/80 dark:bg-slate-900/92 text-slate-800 dark:text-slate-200'}"
											>
												<!-- Card Header: Well & Zone -->
												<div
													class="mb-0.5 flex items-center justify-between border-b border-slate-200/80 pb-0.5 font-semibold dark:border-slate-700/80"
												>
													<button
														type="button"
														onclick={() => projectData.selectWell(item.well.well_name)}
														class="pointer-events-auto truncate text-[8.5px] font-bold hover:underline cursor-pointer {item.isHovered
															? 'text-indigo-600 dark:text-indigo-400'
															: 'text-slate-800 dark:text-slate-100'}"
														title="Select {item.well.well_name}"
													>
														{item.well.well_name}
													</button>
													{#if r.zone && r.zone !== 'ALL' && r.zone !== '—'}
														<span
															class="rounded-2xs truncate bg-slate-100 px-1 py-0 text-[7px] text-slate-600 dark:bg-slate-800 dark:text-slate-300 max-w-[50%]"
															title={r.zone}
														>
															{r.zone}
														</span>
													{/if}
												</div>
												{#if r.fault_block || r.pressure_system}
													<div class="mb-0.5 flex flex-wrap gap-0.5 text-[6.5px]">
														{#if r.fault_block}
															<span
																class="rounded-2xs truncate bg-indigo-50 px-1 py-0 font-semibold text-indigo-700"
																title="Fault Block: {r.fault_block}"
															>
																{r.fault_block}
															</span>
														{/if}
														{#if r.pressure_system}
															<span
																class="rounded-2xs truncate bg-teal-50 px-1 py-0 font-semibold text-teal-700"
																title="Pressure System: {r.pressure_system}"
															>
																{r.pressure_system}
															</span>
														{/if}
													</div>
												{/if}

												{#if r.statusText}
													<!-- Muted Status when outside logged curves -->
													<div
														class="py-1 text-center font-medium text-slate-400 dark:text-slate-500 text-[7.5px]"
													>
														{r.statusText}
													</div>
												{:else}
													<!-- Compact Curves Grid -->
													<div class="mono-num grid grid-cols-2 gap-x-1 gap-y-0.5 text-[7.5px]">
														{#if r.gr !== null}
															<div class="flex items-center justify-between">
																<span class="font-bold text-emerald-700">GR</span>
																<span>{fmtNum(r.gr, 1)}</span>
															</div>
														{/if}
														{#if r.vcoal !== null && r.vcoal > 0.005}
															<div class="flex items-center justify-between">
																<span class="font-bold text-zinc-900 dark:text-zinc-300"
																	>COAL</span
																>
																<span>{fmtNum(r.vcoal, 2)}</span>
															</div>
														{/if}
														<div class="flex items-center justify-between">
															<span class="font-bold text-emerald-700"
																>{r.isGas ? 'BVG' : 'BVO'}</span
															>
															<span class="font-semibold">{fmtNum(r.bvo, 3)}</span>
														</div>
														{#if r.bvoh !== null}
															<div class="flex items-center justify-between">
																<span class="font-bold text-red-600">SHF</span>
																<span class="font-semibold">{fmtNum(r.bvoh, 3)}</span>
															</div>
														{/if}
														{#if r.phit !== null}
															<div class="flex items-center justify-between">
																<span class="font-bold text-blue-700">PHIT</span>
																<span>{fmtNum(r.phit, 3)}</span>
															</div>
														{/if}
														{#if r.swt !== null}
															<div class="flex items-center justify-between">
																<span class="font-bold text-slate-600 dark:text-slate-400"
																	>SWT</span
																>
																<span>{fmtNum(r.swt, 3)}</span>
															</div>
														{/if}
														{#if r.shf !== null}
															<div class="flex items-center justify-between">
																<span class="font-bold text-red-700">SHF_M</span>
																<span>{fmtNum(r.shf, 3)}</span>
															</div>
														{/if}
														{#if r.hafwl !== null}
															<div
																class="col-span-2 flex items-center justify-between border-t border-slate-100 pt-0.5 dark:border-slate-800"
															>
																<span class="font-bold text-blue-700">HAFWL</span>
																<span
																	>{fmtNum(
																		depthFromMeters(
																			r.hafwl,
																			depthDisplay.unit
																		),
																		1
																	)}{depthDisplay.unit}</span
																>
															</div>
														{/if}
													</div>
												{/if}
											</div>
										{/if}
									</div>
								{/each}
							</div>
						</div>
					{/if}
				{/if}
			</div>
		</div>
	</div>

	<!-- Synchronized Bottom Status & Legend Bar -->
	<div
		class="mono-num flex h-7 shrink-0 items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5 text-[11px] text-[var(--text-secondary)]"
	>
		<div class="flex items-center gap-x-2 text-[10.5px]">
			{#if showInspectionLine}
				<span class="inline-flex items-center gap-1 font-medium text-[var(--text-primary)]">
					{#if isInspectionLocked}
						<span class="inline-flex items-center gap-1 text-amber-700 dark:text-amber-400">
							🔒 Locked at {workbench.stickPlotDatumMode === 'flattened' ? 'Rel Depth' : 'TVDSS'}:
							<strong class="mono-num"
								>{activeInspectionTvd != null
									? fmtDepth(
											depthFromMeters(
												activeInspectionTvd,
												depthDisplay.unit
											),
											depthDisplay.unit
										)
									: '—'}</strong
							>
						</span>
						<button
							type="button"
							onclick={unlockInspection}
							class="text-[10px] text-amber-700 underline hover:text-amber-900 cursor-pointer"
						>
							(Unlock: Space)
						</button>
					{:else}
						<span class="inline-flex items-center gap-1 text-indigo-700 dark:text-indigo-400">
							<span>Inspection active:</span>
							<strong class="mono-num"
								>{activeInspectionTvd != null
									? fmtDepth(
											depthFromMeters(
												activeInspectionTvd,
												depthDisplay.unit
											),
											depthDisplay.unit
										)
									: '—'}</strong
							>
						</span>
						<span class="text-[10px] text-[var(--text-muted)]">
							· [Space] to freeze · [I] to toggle
						</span>
					{/if}
				</span>
			{:else}
				<span class="text-[10.5px] text-[var(--text-muted)]">
					Multi-Well Stick Plot · Press <kbd class="rounded-xs border border-slate-300 bg-slate-100 px-1 py-0.2 text-[9.5px] font-sans">I</kbd> to inspect across wells
				</span>
			{/if}
		</div>

		<div class="flex items-center gap-2 text-[10px]">
			{#if workbench.stickPlotShowLogs}
				<span class="inline-flex items-center gap-1">
					<span class="inline-block h-2 w-2 rounded-xs border border-zinc-900 bg-zinc-900"
					></span>
					Coal
				</span>
				<span class="inline-flex items-center gap-1">
					<span
						class="inline-block h-2 w-2 rounded-xs border border-emerald-700 bg-emerald-700"
					></span>
					GR
				</span>
			{/if}
			<span class="inline-flex items-center gap-1">
				<span class="inline-block h-2 w-2 rounded-xs border border-red-500 bg-red-500/30"
				></span>
				Gas
			</span>
			<span class="inline-flex items-center gap-1">
				<span
					class="inline-block h-2 w-2 rounded-xs border border-emerald-600 bg-emerald-500/30"
				></span>
				Oil
			</span>
			<span class="inline-flex items-center gap-1">
				<span class="inline-block h-2 w-2 rounded-xs border border-blue-600 bg-blue-500/30"
				></span>
				Water
			</span>
		</div>
	</div>
</div>
