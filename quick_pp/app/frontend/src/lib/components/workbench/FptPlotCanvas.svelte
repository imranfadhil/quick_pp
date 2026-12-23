<script lang="ts">
	import { onDestroy, untrack } from 'svelte';
	import { browser } from '$app/environment';
	import {
		densityToGradient,
		fpt,
		FPT_EXCLUDED_COLOR,
		FPT_FLUID_COLORS,
		FPT_PHASES,
		type FptFluid,
		type FptPhase,
		type FptPoint,
		type FptQuality
	} from '$lib/state/fpt.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { fmtNum } from '$lib/utils/formatters';
	import {
		classifyQcPointsByRange,
		computeFptPlotXRange,
		computeTightGutterLayout,
		fptPointX,
		gutterXOffset,
		partitionFptPlotPoints
	} from '$lib/utils/fptPlotScale';

	interface Props {
		/** 'pressure' = Pressure vs TVDSS, 'excess' = Excess Pressure vs TVDSS. */
		initialMode?: 'pressure' | 'excess';
		/** Show the mode toggle in the header. */
		allowToggle?: boolean;
	}
	let { initialMode = 'pressure', allowToggle = true }: Props = $props();

	let mode = $state<'pressure' | 'excess'>('pressure');
	$effect(() => {
		mode = initialMode;
	});

	let plotEl = $state<HTMLDivElement | null>(null);
	let PlotlyLib: any = $state(null);
	let eventsBound = false;

	const WELL_PALETTE = [
		'#2563EB',
		'#0D9488',
		'#D97706',
		'#DC2626',
		'#7C3AED',
		'#DB2777',
		'#059669',
		'#4F46E5',
		'#EA580C',
		'#0284C7'
	];
	const ZONE_PALETTE = [
		'#6366F1',
		'#EC4899',
		'#14B8A6',
		'#F59E0B',
		'#8B5CF6',
		'#06B6D4',
		'#84CC16',
		'#E11D48',
		'#0EA5E9',
		'#F97316'
	];
	const SYMBOLS = ['circle', 'square', 'diamond', 'triangle-up', 'triangle-down', 'pentagon', 'hexagon', 'star', 'cross', 'x'];

	$effect(() => {
		if (!browser) return;
		import('plotly.js-dist-min').then((mod) => {
			PlotlyLib = mod.default || mod;
		});
	});

	$effect(() => {
		if (!browser || !plotEl) return;
		let rafId = 0;
		const ro = new ResizeObserver(() => {
			cancelAnimationFrame(rafId);
			rafId = requestAnimationFrame(() => {
				if (PlotlyLib && plotEl && (plotEl as any)._fullLayout) PlotlyLib.Plots.resize(plotEl);
			});
		});
		ro.observe(plotEl);
		return () => {
			cancelAnimationFrame(rafId);
			ro.disconnect();
		};
	});

	function getScopedPoints(res: NonNullable<typeof fpt.result>): FptPoint[] {
		return res.points.filter((p) => {
			if (p.tvdss_display === null || !Number.isFinite(p.tvdss_display)) return false;
			if (fpt.filterPlotToActiveZone && fpt.activeZone !== 'ALL') {
				return (
					(p.zone_group || p.zone || 'Unzoned').trim().toUpperCase() ===
					fpt.activeZone.trim().toUpperCase()
				);
			}
			return true;
		});
	}

	function buildPlot() {
		const res = fpt.result;
		const traces: any[] = [];
		const shapes: any[] = [];
		const annotations: any[] = [];
		if (!res) return { traces, layout: {}, offScaleCount: 0, noPressureCount: 0 };
		const pu = res.units.pressure;
		const du = res.units.depth;
		const sel = fpt.selectedSet;
		const edits = fpt.pointEdits;
		const wells = [...new Set(res.points.map((p) => p.well_name))].sort();
		const wellIdx = new Map(wells.map((w, i) => [w, i]));
		const allZones = fpt.availableZones.length
			? fpt.availableZones
			: [...new Set(res.points.map((p) => (p.zone || 'Unzoned').trim()))].sort();
		const zoneIdx = new Map(allZones.map((z, i) => [z, i]));
		const allGroups = fpt.availableGroups.length
			? fpt.availableGroups
			: [...new Set(res.points.map((p) => (p.zone_group || p.zone || 'Unzoned').trim()))].sort();
		const groupIdx = new Map(allGroups.map((g, i) => [g, i]));
		const allBlocks = [
			...new Set(res.points.map((p) => (p.fault_block || 'Unassigned').trim()))
		].sort();
		const blockIdx = new Map(allBlocks.map((b, i) => [b, i]));
		const allSystems = [
			...new Set(res.points.map((p) => (p.pressure_system || 'Unassigned').trim()))
		].sort();
		const systemIdx = new Map(allSystems.map((s, i) => [s, i]));

		const scopedPts = getScopedPoints(res);
		const { valid, noPressure, qcMeasured } = partitionFptPlotPoints(scopedPts, mode);
		const showTightGutter = fpt.showQcPoints && noPressure.length > 0;
		const gutter = computeTightGutterLayout(showTightGutter);

		const escHtml = (s: string) =>
			s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
		/** Remark + QC provenance lines for the hover (empty when nothing to show). */
		const qcHoverLines = (p: FptPoint): string => {
			const lines: string[] = [];
			if (p.remarks) lines.push(`Remark: ${escHtml(p.remarks)}`);
			if (p.qc_review) lines.push(`<b>⚠ Auto QC, needs review</b>: ${escHtml(p.qc_reason || '')}`);
			else if (p.qc_source === 'manual' && p.qc_reason) lines.push(`QC: ${escHtml(p.qc_reason)}`);
			return lines.length ? `<br>${lines.join('<br>')}` : '';
		};

		const buildCustomData = (p: FptPoint, xLabelOverride?: string) => {
			const rawZ = p.zone || '—';
			const grpZ = p.zone_group && p.zone_group !== 'ALL' ? p.zone_group : '';
			const tagParts: string[] = [];
			if (p.fault_block) tagParts.push(`Block ${p.fault_block}`);
			if (p.pressure_system) tagParts.push(`PS ${p.pressure_system}`);
			if (grpZ && grpZ.toUpperCase() !== rawZ.toUpperCase()) tagParts.push(`Group ${grpZ}`);
			const grpSuffix = tagParts.length > 0 ? ` · ${tagParts.join(' · ')}` : '';
			const residSuffix =
				p.fit_residual !== null &&
				p.fit_residual !== undefined &&
				Number.isFinite(p.fit_residual)
					? ` · Resid ${p.fit_residual >= 0 ? '+' : ''}${p.fit_residual.toFixed(1)} ${pu}`
					: '';
			const rawX = fptPointX(p, mode);
			const defaultXLabel =
				rawX !== null
					? mode === 'excess'
						? `Excess ${fmtNum(rawX, 2)} ${pu}`
						: `P ${fmtNum(rawX, 2)} ${pu}`
					: `No pressure (${fmtNum(p.pressure_display, 1)} ${pu})`;
			return [
				p.id,
				p.well_name,
				typeof p.md === 'number' && Number.isFinite(p.md)
					? depthFromMeters(p.md, du)
					: p.md,
				p.fluid_type,
				p.test_quality,
				typeof p.mobility === 'number' && Number.isFinite(p.mobility)
					? fmtNum(p.mobility, p.mobility >= 10 ? 1 : 2)
					: '—',
				rawZ,
				grpSuffix,
				residSuffix,
				qcHoverLines(p),
				xLabelOverride ?? defaultXLabel
			];
		};

		const hover =
			`<b>%{customdata[1]}</b> · MD %{customdata[2]:.1f} ${du}<br>` +
			`TVDSS %{y:.2f} ${du}<br>` +
			`%{customdata[10]}%{customdata[8]}<br>%{customdata[3]} · %{customdata[4]}<br>` +
			`Mob %{customdata[5]} mD/cP · Zone %{customdata[6]}%{customdata[7]}%{customdata[9]}<extra></extra>`;

		const mkTrace = (
			name: string,
			group: FptPoint[],
			color: string | string[],
			validFlag: boolean,
			symbolOverride?: (p: FptPoint) => string
		) => {
			if (!group.length) return;
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name,
				xaxis: 'x',
				yaxis: 'y',
				x: group.map((p) => fptPointX(p, mode)),
				y: group.map((p) => p.tvdss_display),
				customdata: group.map((p) => buildCustomData(p)),
				hovertemplate: hover,
				marker: {
					size: group.map((p) => (sel.has(p.id) ? 11 : 8)),
					color,
					symbol: group.map((p) => {
						if (symbolOverride) return symbolOverride(p);
						const s = SYMBOLS[(wellIdx.get(p.well_name) ?? 0) % SYMBOLS.length];
						return validFlag ? s : `${s}-open`;
					}),
					line: {
						width: group.map((p) =>
							sel.has(p.id) ? 2.5 : edits[String(p.id)] ? 2 : p.qc_review ? 1.8 : validFlag ? 0.6 : 1.5
						),
						color: group.map((p) =>
							sel.has(p.id)
								? '#0F172A'
								: edits[String(p.id)]
									? '#F59E0B'
									: p.qc_review
										? '#DC2626'
										: validFlag
											? '#FFFFFF'
											: typeof color === 'string'
												? color
												: FPT_EXCLUDED_COLOR
						)
					}
				},
				selected: { marker: { opacity: 1 } },
				unselected: { marker: { opacity: 1 } }
			});
		};

		if (fpt.colorBy === 'fluid') {
			for (const fl of [...FPT_PHASES, 'UNASSIGNED'] as FptFluid[]) {
				const g = valid.filter((p) => p.fluid_type === fl);
				mkTrace(`${fl === 'UNASSIGNED' ? 'Unassigned' : fl[0] + fl.slice(1).toLowerCase()} (${g.length})`, g, FPT_FLUID_COLORS[fl], true);
			}
		} else if (fpt.colorBy === 'well') {
			for (const w of wells) {
				const g = valid.filter((p) => p.well_name === w);
				mkTrace(`${w} (${g.length})`, g, WELL_PALETTE[(wellIdx.get(w) ?? 0) % WELL_PALETTE.length], true);
			}
		} else if (fpt.colorBy === 'group') {
			for (const grp of allGroups) {
				const g = valid.filter((p) => (p.zone_group || p.zone || 'Unzoned').trim() === grp);
				mkTrace(`${grp} (${g.length})`, g, ZONE_PALETTE[(groupIdx.get(grp) ?? 0) % ZONE_PALETTE.length], true);
			}
		} else if (fpt.colorBy === 'block') {
			for (const blk of allBlocks) {
				const g = valid.filter((p) => (p.fault_block || 'Unassigned').trim() === blk);
				mkTrace(`${blk} (${g.length})`, g, ZONE_PALETTE[(blockIdx.get(blk) ?? 0) % ZONE_PALETTE.length], true);
			}
		} else if (fpt.colorBy === 'system') {
			for (const sys of allSystems) {
				const g = valid.filter((p) => (p.pressure_system || 'Unassigned').trim() === sys);
				mkTrace(`${sys} (${g.length})`, g, ZONE_PALETTE[(systemIdx.get(sys) ?? 0) % ZONE_PALETTE.length], true);
			}
		} else {
			for (const z of allZones) {
				const g = valid.filter((p) => (p.zone || 'Unzoned').trim() === z);
				mkTrace(`${z} (${g.length})`, g, ZONE_PALETTE[(zoneIdx.get(z) ?? 0) % ZONE_PALETTE.length], true);
			}
		}

		// Determine which zones to plot lines and contacts for
		const zoneEntries: Array<[string, any]> = [];
		if (res.by_zone && Object.keys(res.by_zone).length > 0) {
			const targetZoneKey =
				fpt.activeZone !== 'ALL'
					? Object.keys(res.by_zone).find(
							(k) => k.trim().toUpperCase() === fpt.activeZone.trim().toUpperCase()
					  )
					: null;
			if (targetZoneKey && res.by_zone[targetZoneKey]) {
				zoneEntries.push([targetZoneKey, res.by_zone[targetZoneKey]]);
			} else {
				for (const [zn, zr] of Object.entries(res.by_zone)) {
					zoneEntries.push([zn, zr]);
				}
			}
		} else {
			zoneEntries.push(['', { gradients: res.gradients, contacts: res.contacts, plot_lines: res.plot_lines, reference: res.reference }]);
		}

		const sharedRef = fpt.excessRefMode === 'shared' && res.shared_reference ? res.shared_reference : null;
		const rw = res.regional_water;
		const rwLine = rw?.plot_line;
		const showUnifiedRegionalWater = Boolean(
			res.shared_regional_water && rw && rwLine?.length && zoneEntries.length > 1
		);
		const lineXs: number[] = [];
		const hydroXs: number[] = [];

		if (showUnifiedRegionalWater && rw && rwLine) {
			const rwRef = sharedRef ?? res.reference;
			const ys = rwLine.map((pt: [number, number]) => pt[1]);
			const xs =
				mode === 'excess' && rwRef
					? ys.map((z: number) => rw.gradient * z + rw.intercept - (rwRef.datum_pressure + rwRef.gradient * (z - rwRef.datum_tvdss)))
					: rwLine.map((pt: [number, number]) => pt[0]);
			lineXs.push(...xs);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `Regional Water ${fmtNum(rw.gradient, 4)} · ρ ${fmtNum(rw.density_gcc, 3)}`,
				xaxis: 'x',
				yaxis: 'y',
				x: xs,
				y: ys,
				hoverinfo: 'skip',
				line: {
					color: FPT_FLUID_COLORS.WATER,
					width: 2.0,
					dash: rw.method.includes('manual') ? 'dash' : rw.method.includes('fixed_gradient') ? 'dashdot' : 'solid'
				}
			});
		}

		for (const [zName, zRes] of zoneEntries) {
			const zRef = sharedRef ?? zRes.reference ?? res.reference;
			const zPrefix = zoneEntries.length > 1 && zName ? `[${zName}] ` : '';
			const zScope = zName || undefined;
			for (const ph of FPT_PHASES) {
				if (!fpt.isFluidAllowed(ph, zScope)) continue;
				const g = zRes.gradients?.[ph];
				const ln = zRes.plot_lines?.[ph];
				if (!g || !ln) continue;
				// Avoid drawing duplicate regional water lines over every compartment when viewing ALL
				if (showUnifiedRegionalWater && ph === 'WATER' && g.method?.startsWith('regional')) {
					continue;
				}
				const ys = ln.map((pt: [number, number]) => pt[1]);
				const xs =
					mode === 'excess'
						? ys.map((z: number) => g.gradient * z + g.intercept - (zRef.datum_pressure + zRef.gradient * (z - zRef.datum_tvdss)))
						: ln.map((pt: [number, number]) => pt[0]);
				lineXs.push(...xs);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${zPrefix}${ph[0] + ph.slice(1).toLowerCase()} ${fmtNum(g.gradient, 4)} · ρ ${fmtNum(g.density_gcc, 3)}`,
					xaxis: 'x',
					yaxis: 'y',
					x: xs,
					y: ys,
					hoverinfo: 'skip',
					line: {
						color: FPT_FLUID_COLORS[ph],
						width: 1.8,
						dash: g.method === 'manual' || g.method?.includes('manual')
							? 'dash'
							: g.method === 'fixed_gradient' || g.method?.includes('fixed_gradient')
								? 'dashdot'
								: 'solid'
					}
				});
			}

			// Contacts with P10–P90 bands per zone
			for (const c of Object.values(zRes.contacts ?? {})) {
				if (!c) continue;
				const upFl = (c as any).upper_fluid as FptPhase;
				const loFl = (c as any).lower_fluid as FptPhase;
				if (!fpt.isFluidAllowed(upFl, zScope) || !fpt.isFluidAllowed(loFl, zScope)) continue;
				const color = FPT_FLUID_COLORS[(c as any).lower_fluid as FptFluid] ?? '#3B82F6';
				const isExtrap = Boolean((c as any).is_extrapolated);
				if ((c as any).tvdss_p90 > (c as any).tvdss_p10) {
					shapes.push({
						type: 'rect',
						xref: 'paper',
						x0: gutter.mainDomain[0],
						x1: gutter.mainDomain[1],
						yref: 'y',
						y0: (c as any).tvdss_p10,
						y1: (c as any).tvdss_p90,
						fillcolor: color,
						opacity: isExtrap ? 0.08 : 0.12,
						line: { width: 0 },
						layer: 'below'
					});
				}
				shapes.push({
					type: 'line',
					xref: 'paper',
					x0: 0,
					x1: 1,
					yref: 'y',
					y0: (c as any).tvdss_p50,
					y1: (c as any).tvdss_p50,
					line: { color, width: 1.4, dash: isExtrap ? 'dot' : 'dash' }
				});
				const half = 0.5 * ((c as any).tvdss_p90 - (c as any).tvdss_p10);
				const extrapTag = isExtrap ? ' (extrap.)' : '';
				const recon = zRes?.log_reconciliation;
				const isFwl =
					(c as any).contact_type === 'FWL' ||
					(c as any).contact_type === 'OWC' ||
					(c as any).contact_type === 'GWC';
				const reconTag =
					isFwl && recon?.status === 'WATER_ABOVE_FWL'
						? ` · ⚠ WUT ${fmtNum(recon.wut_tvdss, 1)} ${du} (${fmtNum(recon.water_above_fwl, 1)} ${du} above FWL)`
						: isFwl && recon?.status === 'HC_BELOW_FWL'
							? ` · ⚠ HC ${fmtNum(recon.hc_below_fwl, 1)} ${du} below FWL`
							: '';
				annotations.push({
					xref: 'paper',
					x: gutter.contactLabelX,
					xanchor: 'left',
					yref: 'y',
					y: (c as any).tvdss_p50,
					yanchor: 'bottom',
					showarrow: false,
					align: 'left',
					font: { family: 'Inter', size: 10, color: '#0F172A' },
					bgcolor: 'rgba(255,255,255,0.88)',
					bordercolor:
						isFwl && recon?.status === 'HC_BELOW_FWL'
							? '#E11D48'
							: isFwl && recon?.status === 'WATER_ABOVE_FWL'
								? '#D97706'
								: color,
					borderwidth: 1,
					borderpad: 2,
					text:
						`<b>${zPrefix}${(c as any).label}${extrapTag}</b> ${fmtNum((c as any).tvdss_p50, 1)} ${du} TVDSS (±${fmtNum(half, 1)})` +
						(mode === 'pressure' ? ` @ ${fmtNum((c as any).pressure_at_contact, 0)} ${pu}` : '') +
						` · ρ ${fmtNum((c as any).upper_density_gcc, 2)} / ${fmtNum((c as any).lower_density_gcc, 2)} g/cc${reconTag}`
				});
			}
		}

		// Regional normal hydrostatic baseline (extrapolated from surface P=0 @ TVDSS=0)
		if (fpt.showHydrostaticLine && scopedPts.length > 0) {
			const tvdssList: number[] = scopedPts
				.map((p) => p.tvdss_display)
				.filter((z): z is number => z !== null && Number.isFinite(z));
			for (const [, zRes] of zoneEntries) {
				for (const ln of Object.values(zRes.plot_lines ?? {})) {
					if (Array.isArray(ln)) {
						for (const pt of ln as Array<[number, number]>) {
							if (Number.isFinite(pt[1])) tvdssList.push(pt[1]);
						}
					}
				}
				for (const c of Object.values(zRes.contacts ?? {})) {
					if (c && Number.isFinite((c as any).tvdss_p50)) {
						tvdssList.push((c as any).tvdss_p50);
					}
				}
			}

			if (tvdssList.length > 0) {
				const zMin = Math.min(...tvdssList);
				const zMax = Math.max(...tvdssList);
				const pad = Math.max((zMax - zMin) * 0.08, 10.0);
				const zLo = Math.max(0, zMin - pad);
				const zHi = zMax + pad;
				const rhoHydro = fpt.hydrostaticDensity ?? 1.03;
				const gradHydro = densityToGradient(rhoHydro, pu, du);
				const zRef = sharedRef ?? res.reference;
				const xs =
					mode === 'excess' && zRef
						? [zLo, zHi].map((z) => gradHydro * z - (zRef.datum_pressure + zRef.gradient * (z - zRef.datum_tvdss)))
						: [gradHydro * zLo, gradHydro * zHi];
				hydroXs.push(...xs);

				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `Hydrostatic (${fmtNum(rhoHydro, 2)} g/cc) · ${fmtNum(gradHydro, 4)} ${pu}/${du}`,
					xaxis: 'x',
					yaxis: 'y',
					x: xs,
					y: [zLo, zHi],
					hovertemplate:
						`<b>Hydrostatic Baseline</b> (${fmtNum(rhoHydro, 2)} g/cc)<br>` +
						`TVDSS: %{y:.1f} ${du}<br>` +
						(mode === 'excess' ? `Excess: %{x:.1f} ${pu}` : `P: %{x:.1f} ${pu}`) +
						`<extra></extra>`,
					line: {
						color: '#0284C7',
						width: 1.6,
						dash: 'dash'
					}
				});
			}
		}

		// Compute X-axis range anchored to VALID stations (or all positive-pressure stations in 'all' mode)
		const xRange = computeFptPlotXRange({
			valid,
			qcMeasured,
			mode,
			scaleMode: fpt.axisScaleMode,
			pressureUnit: pu,
			lineXs,
			hydroXs
		});
		const xSpan = Math.max(xRange[1] - xRange[0], 1e-6);

		// Plot QC-flagged points without distorting the numeric axis:
		//   1. Positive-pressure QC points in range -> distinct hollow markers by QC category
		//   2. Positive-pressure QC points off-scale -> clamped edge chevrons with true values on hover
		//   3. No-pressure tight/dry points (P <= 0) -> dedicated left-edge depth gutter (xaxis2)
		const { inRange, offScaleLeft, offScaleRight } = classifyQcPointsByRange(
			qcMeasured,
			mode,
			xRange,
			fpt.axisScaleMode
		);

		if (fpt.showQcPoints) {
			const inRangeSuper = inRange.filter((p) => p.test_quality === 'SUPERCHARGED');
			const inRangeTightPos = inRange.filter((p) => p.test_quality === 'TIGHT');
			const inRangeOtherQc = inRange.filter(
				(p) => p.test_quality !== 'SUPERCHARGED' && p.test_quality !== 'TIGHT'
			);

			mkTrace(`Supercharged (${inRangeSuper.length})`, inRangeSuper, '#D97706', false, () => 'triangle-up-open');
			mkTrace(`Tight / Partial P (${inRangeTightPos.length})`, inRangeTightPos, '#64748B', false, () => 'diamond-open');
			mkTrace(`Excluded / Seal (${inRangeOtherQc.length})`, inRangeOtherQc, FPT_EXCLUDED_COLOR, false);

			const offScaleCombined = [
				...offScaleLeft.map((p) => ({ p, dir: 'left' as const })),
				...offScaleRight.map((p) => ({ p, dir: 'right' as const }))
			];
			if (offScaleCombined.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Off-scale QC (${offScaleCombined.length})`,
					xaxis: 'x',
					yaxis: 'y',
					x: offScaleCombined.map(({ dir }) =>
						dir === 'left' ? xRange[0] + xSpan * 0.015 : xRange[1] - xSpan * 0.015
					),
					y: offScaleCombined.map(({ p }) => p.tvdss_display),
					customdata: offScaleCombined.map(({ p, dir }) => {
						const rawX = fptPointX(p, mode);
						const arrow = dir === 'left' ? '← off-scale' : 'off-scale →';
						const valText =
							rawX !== null
								? mode === 'excess'
									? `Excess ${fmtNum(rawX, 1)} ${pu} (<b>${arrow}</b>)`
									: `P ${fmtNum(rawX, 1)} ${pu} (<b>${arrow}</b>)`
								: `<b>${arrow}</b>`;
						return buildCustomData(p, valText);
					}),
					hovertemplate: hover,
					marker: {
						size: offScaleCombined.map(({ p }) => (sel.has(p.id) ? 11 : 8.5)),
						symbol: offScaleCombined.map(({ dir }) =>
							dir === 'left' ? 'triangle-left' : 'triangle-right'
						),
						color: offScaleCombined.map(({ p }) =>
							p.test_quality === 'SUPERCHARGED' ? '#F59E0B' : '#94A3B8'
						),
						line: {
							width: offScaleCombined.map(({ p }) =>
								sel.has(p.id) ? 2.2 : edits[String(p.id)] ? 2 : p.qc_review ? 1.8 : 1
							),
							color: offScaleCombined.map(({ p }) =>
								sel.has(p.id)
									? '#0F172A'
									: edits[String(p.id)]
										? '#D97706'
										: p.qc_review
											? '#DC2626'
											: '#FFFFFF'
							)
						}
					},
					selected: { marker: { opacity: 1 } },
					unselected: { marker: { opacity: 1 } }
				});
			}

			if (showTightGutter && gutter.gutterDomain) {
				shapes.push({
					type: 'rect',
					xref: 'paper',
					x0: gutter.gutterDomain[0],
					x1: gutter.gutterDomain[1],
					yref: 'paper',
					y0: 0,
					y1: 1,
					fillcolor: '#F8FAFC',
					line: { width: 0 },
					layer: 'below'
				});
				shapes.push({
					type: 'line',
					xref: 'paper',
					x0: gutter.gutterDomain[1],
					x1: gutter.gutterDomain[1],
					yref: 'paper',
					y0: 0,
					y1: 1,
					line: { color: '#CBD5E1', width: 1, dash: 'dot' }
				});

				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Tight / No P (${noPressure.length})`,
					xaxis: 'x2',
					yaxis: 'y',
					x: noPressure.map((p) => gutterXOffset(wellIdx.get(p.well_name) ?? 0, wells.length)),
					y: noPressure.map((p) => p.tvdss_display),
					customdata: noPressure.map((p) =>
						buildCustomData(
							p,
							`No pressure acquired (${fmtNum(p.pressure_display, 1)} ${pu}) · depth gutter`
						)
					),
					hovertemplate: hover,
					marker: {
						size: noPressure.map((p) => (sel.has(p.id) ? 10.5 : 7.5)),
						symbol: 'x',
						color: noPressure.map((p) =>
							sel.has(p.id)
								? '#0F172A'
								: edits[String(p.id)]
									? '#F59E0B'
									: p.qc_review
										? '#DC2626'
										: '#64748B'
						),
						line: {
							width: noPressure.map((p) =>
								sel.has(p.id) ? 1.5 : edits[String(p.id)] ? 1.2 : 0.4
							),
							color: noPressure.map((p) =>
								sel.has(p.id)
									? '#0F172A'
									: edits[String(p.id)]
										? '#D97706'
										: '#FFFFFF'
							)
						}
					},
					selected: { marker: { opacity: 1 } },
					unselected: { marker: { opacity: 1 } }
				});
			}
		}

		if (mode === 'excess') {
			shapes.push({
				type: 'line',
				xref: 'x',
				x0: 0,
				x1: 0,
				yref: 'paper',
				y0: 0,
				y1: 1,
				line: { color: '#475569', width: 1 }
			});
		}

		const layout: any = {
			autosize: true,
			uirevision: `fpt-${mode}-${pu}-${du}-${fpt.axisScaleMode}-${fpt.showQcPoints}-${showTightGutter}`,
			dragmode: 'lasso',
			margin: { l: 58, r: 14, t: 38, b: 64 },
			paper_bgcolor: '#FFFFFF',
			plot_bgcolor: '#FFFFFF',
			font: { family: 'Inter', size: 11, color: '#334155' },
			hovermode: 'closest',
			showlegend: true,
			legend: {
				orientation: 'h',
				x: 0,
				y: -0.14,
				yanchor: 'top',
				font: { size: 9.5 }
			},
			xaxis: {
				domain: gutter.mainDomain,
				range: xRange,
				title: { text: mode === 'excess' ? `Excess Pressure (${pu})` : `Formation Pressure (${pu})`, font: { size: 11 } },
				gridcolor: '#E2E8F0',
				zeroline: false,
				side: 'top',
				fixedrange: false
			},
			yaxis: {
				title: { text: `TVDSS (${du})`, font: { size: 11 } },
				autorange: 'reversed',
				gridcolor: '#E2E8F0',
				zeroline: false
			},
			shapes,
			annotations
		};
		if (showTightGutter && gutter.gutterDomain) {
			layout.xaxis2 = {
				domain: gutter.gutterDomain,
				range: [-1, 1],
				fixedrange: true,
				showgrid: false,
				zeroline: false,
				showticklabels: false,
				side: 'top',
				title: { text: 'Tight', font: { size: 9.5, color: '#64748B' }, standoff: 6 }
			};
		}
		return {
			traces,
			layout,
			offScaleCount: offScaleLeft.length + offScaleRight.length,
			noPressureCount: noPressure.length
		};
	}

	$effect(() => {
		// Reactive dependencies
		void fpt.result;
		void fpt.selectedIds;
		void fpt.pointEdits;
		void fpt.colorBy;
		void fpt.activeZone;
		void fpt.filterPlotToActiveZone;
		void fpt.groupMode;
		void fpt.groupZones;
		void fpt.zoneGroups;
		void fpt.excessRefMode;
		void fpt.sharedRegionalWater;
		void mode;
		void fpt.showHydrostaticLine;
		void fpt.hydrostaticDensity;
		void fpt.axisScaleMode;
		void fpt.showQcPoints;
		void fpt.allowedFluids;
		void fpt.allowedFluidsByZone;
		void fpt.fluidSystem;
		let cancelled = false;
		const rafId = requestAnimationFrame(() => {
			if (cancelled || !PlotlyLib || !plotEl) return;
			const built = untrack(() => buildPlot());
			const { traces, layout } = built;
			offScaleCount = built.offScaleCount;
			noPressureCount = built.noPressureCount;
			if (!fpt.result) {
				PlotlyLib.purge(plotEl);
				eventsBound = false;
				return;
			}
			untrack(() =>
				PlotlyLib.react(plotEl, traces, layout, {
					responsive: true,
					displaylogo: false,
					scrollZoom: true,
					modeBarButtonsToAdd: ['lasso2d', 'select2d']
				})
			).then(() => {
				if (cancelled || !plotEl || eventsBound) return;
				eventsBound = true;
				(plotEl as any).on('plotly_selected', (ev: any) => {
					if (!ev?.points) return;
					const ids = new Set<number>();
					for (const pt of ev.points) {
						const id = Array.isArray(pt.customdata) ? Number(pt.customdata[0]) : NaN;
						if (Number.isFinite(id)) ids.add(id);
					}
					if (ids.size > 0) fpt.selectedIds = [...ids];
				});
				(plotEl as any).on('plotly_click', (ev: any) => {
					const pt = ev?.points?.[0];
					const id = Array.isArray(pt?.customdata) ? Number(pt.customdata[0]) : NaN;
					if (!Number.isFinite(id)) return;
					const multi = Boolean(ev?.event?.shiftKey || ev?.event?.ctrlKey || ev?.event?.metaKey);
					if (multi) {
						fpt.selectedIds = fpt.selectedSet.has(id)
							? fpt.selectedIds.filter((x) => x !== id)
							: [...fpt.selectedIds, id];
					} else {
						fpt.selectedIds = fpt.selectedIds.length === 1 && fpt.selectedIds[0] === id ? [] : [id];
					}
				});
				(plotEl as any).on('plotly_deselect', () => {
					fpt.selectedIds = [];
				});
			});
		});
		return () => {
			cancelled = true;
			cancelAnimationFrame(rafId);
		};
	});

	onDestroy(() => {
		if (PlotlyLib && plotEl) PlotlyLib.purge(plotEl);
	});

	async function assignFluid(fl: FptFluid) {
		await fpt.assign([...fpt.selectedIds], { fluid_type: fl });
	}
	async function assignQuality(q: FptQuality) {
		await fpt.assign([...fpt.selectedIds], { test_quality: q });
	}

	let offScaleCount = $state(0);
	let noPressureCount = $state(0);

	let qcPointCount = $derived.by(() => {
		const res = fpt.result;
		if (!res) return 0;
		return getScopedPoints(res).filter((p) => p.test_quality !== 'VALID').length;
	});

	let selectedReviewCount = $derived(
		fpt.reviewIds.filter((id) => fpt.selectedSet.has(id)).length
	);

	let selectionSummary = $derived.by(() => {
		const res = fpt.result;
		if (!res || fpt.selectedIds.length === 0) return null;
		const pts = res.points.filter((p) => fpt.selectedSet.has(p.id));
		const wells = new Set(pts.map((p) => p.well_name));
		return { n: pts.length, wells: wells.size };
	});
</script>

<div class="flex h-full w-full flex-col bg-[var(--bg-surface)] select-none">
	<div
		class="flex min-h-7 shrink-0 flex-wrap items-center justify-between gap-x-2 gap-y-1 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px]"
	>
		<div class="flex items-center gap-1.5 font-semibold text-[var(--text-primary)]">
			<span class="mono-num rounded-xs bg-sky-100 px-1 text-[9px] font-bold text-sky-800">FPT</span>
			<span>{mode === 'excess' ? 'Excess Pressure vs. TVDSS' : 'Formation Pressure vs. TVDSS'}</span>
			{#if fpt.result}
				<span class="mono-num text-[10px] font-normal text-[var(--text-muted)]">
					{fpt.result.n_points - fpt.result.n_missing_tvdss} pts
				</span>
			{/if}
		</div>
		<div class="flex items-center gap-1.5">
			{#if fpt.reviewIds.length > 0}
				<button
					type="button"
					onclick={() => fpt.selectReview()}
					class="h-5 rounded-xs border border-amber-400 bg-amber-50 px-1.5 text-[9.5px] font-semibold text-amber-800 hover:bg-amber-100"
					title="QC auto-applied from test remarks / zero pressure. Click to select these points, then accept or reassign the QC."
				>
					⚠ {fpt.reviewIds.length} QC to review
				</button>
				{#if selectedReviewCount > 0}
					<button
						type="button"
						disabled={fpt.isSaving}
						onclick={() => fpt.acceptReview([...fpt.selectedIds])}
						class="h-5 rounded-xs border border-emerald-400 bg-emerald-50 px-1.5 text-[9.5px] font-semibold text-emerald-800 hover:bg-emerald-100 disabled:opacity-50"
						title="Keep the auto-applied QC for the selected points and mark them reviewed"
					>
						✓ Accept QC ({selectedReviewCount})
					</button>
				{/if}
			{/if}
			{#if fpt.activeZone !== 'ALL'}
				<button
					type="button"
					onclick={() => (fpt.filterPlotToActiveZone = !fpt.filterPlotToActiveZone)}
					class="h-5 rounded-xs border px-1.5 text-[9.5px] font-medium transition-colors {fpt.filterPlotToActiveZone
						? 'border-sky-400 bg-sky-100 text-sky-800'
						: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					title="Filter plot points to active zone ({fpt.activeZone})"
				>
					Zone: {fpt.activeZone} {fpt.filterPlotToActiveZone ? '●' : '○'}
				</button>
			{/if}
			<div class="flex h-5 items-center rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[10px]">
				{#each [
					['fluid', 'Fluid'],
					['well', 'Well'],
					['zone', 'Zone'],
					...(fpt.availableBlocks.length > 0 ? [['block', 'Block']] : []),
					...(fpt.availablePressureSystems.length > 0 ? [['system', 'P-Sys']] : []),
					...(fpt.hasCustomGroups || fpt.availableGroups.length > 1
						? [['group', fpt.hasCustomGroups ? 'Group' : 'Comp.']]
						: [])
				] as [k, lbl] (k)}
					<button
						type="button"
						onclick={() =>
							(fpt.colorBy = k as 'fluid' | 'well' | 'zone' | 'group' | 'block' | 'system')}
						class="h-4 rounded-xs px-1.5 font-medium {fpt.colorBy === k
							? 'bg-[var(--accent-primary)] text-white'
							: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						title="Colour points by {lbl.toLowerCase()}"
					>
						{lbl}
					</button>
				{/each}
			</div>
			{#if allowToggle}
				<div class="flex h-5 items-center rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[10px]">
					{#each [['pressure', 'Pressure'], ['excess', 'Excess']] as [k, lbl] (k)}
						<button
							type="button"
							onclick={() => (mode = k as 'pressure' | 'excess')}
							class="h-4 rounded-xs px-1.5 font-medium {mode === k
								? 'bg-[var(--accent-primary)] text-white'
								: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							{lbl}
						</button>
					{/each}
				</div>
			{/if}
			{#if qcPointCount > 0}
				<div
					class="flex h-5 items-center rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[10px]"
					title="X-axis scaling: Valid fits valid reservoir points (clamping off-scale QC outliers to the edge); All fits all positive-pressure stations"
				>
					{#each [['valid', 'Fit Valid'], ['all', 'Fit All']] as [k, lbl] (k)}
						<button
							type="button"
							onclick={() => (fpt.axisScaleMode = k as 'valid' | 'all')}
							class="h-4 rounded-xs px-1.5 font-medium {fpt.axisScaleMode === k
								? 'bg-[var(--accent-primary)] text-white'
								: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							{lbl}
						</button>
					{/each}
				</div>
				{#if fpt.showQcPoints && fpt.axisScaleMode === 'valid' && offScaleCount > 0}
					<button
						type="button"
						onclick={() => (fpt.axisScaleMode = 'all')}
						class="h-5 rounded-xs border border-amber-300 bg-amber-50 px-1.5 text-[9.5px] font-medium text-amber-800 hover:bg-amber-100"
						title="{offScaleCount} positive-pressure QC station(s) lie outside the Valid axis range (shown as edge chevrons). Click to expand axis to Fit All."
					>
						↔ {offScaleCount} off-scale
					</button>
				{/if}
				<label
					class="flex h-5 cursor-pointer items-center gap-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
					title="Show excluded / QC-flagged points{noPressureCount > 0 ? ` and left-edge Tight/No-P gutter (${noPressureCount})` : ''}"
				>
					<input
						type="checkbox"
						bind:checked={fpt.showQcPoints}
						class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
					/>
					<span>QC</span>
				</label>
			{/if}
			<label
				class="flex h-5 items-center gap-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
				title="Show normal hydrostatic baseline from surface ({fmtNum(fpt.hydrostaticDensity, 2)} g/cc)"
			>
				<input
					type="checkbox"
					bind:checked={fpt.showHydrostaticLine}
					class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
				/>
				<span>Hydrostatic</span>
			</label>
		</div>
	</div>

	<div class="relative min-h-0 flex-1">
		<div bind:this={plotEl} class="h-full w-full"></div>

		{#if !fpt.result}
			<div class="absolute inset-0 flex items-center justify-center p-6">
				<div class="max-w-xs text-center text-[11px] text-[var(--text-muted)]">
					{#if fpt.isLoading}
						Analysing formation pressure points…
					{:else if fpt.error}
						<span class="text-[var(--status-error)]">{fpt.error}</span>
					{:else}
						Run <strong>Analyze</strong> in the left panel to plot formation pressure vs. TVDSS,
						fit fluid gradients and estimate contacts.
					{/if}
				</div>
			</div>
		{/if}

		{#if fpt.isLoading && fpt.result}
			<div class="pointer-events-none absolute top-1 right-2 rounded-xs bg-blue-50 px-1.5 py-0.5 text-[10px] font-medium text-blue-700">
				Updating…
			</div>
		{/if}

		{#if selectionSummary}
			<div
				class="absolute top-1 left-1/2 z-20 flex -translate-x-1/2 flex-wrap items-center gap-1 rounded-sm border border-[var(--border-hairline)] bg-white/95 px-1.5 py-1 text-[10px] shadow-md"
			>
				<span class="mono-num mr-0.5 font-semibold text-[var(--text-primary)]">
					{selectionSummary.n} pt{selectionSummary.n === 1 ? '' : 's'}{selectionSummary.wells > 1 ? ` · ${selectionSummary.wells} wells` : ''}
				</span>
				{#each FPT_PHASES as ph (ph)}
					<button
						type="button"
						disabled={fpt.isLoading}
						onclick={() => assignFluid(ph)}
						class="h-5 rounded-xs px-1.5 font-semibold text-white disabled:opacity-50"
						style="background-color: {FPT_FLUID_COLORS[ph]}"
						title="Assign selected points to {ph}"
					>
						{ph[0] + ph.slice(1).toLowerCase()}
					</button>
				{/each}
				<button
					type="button"
					disabled={fpt.isLoading}
					onclick={() => assignFluid('UNASSIGNED')}
					class="h-5 rounded-xs border border-[var(--border-hairline)] px-1.5 font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
				>
					Unassign
				</button>
				<span class="mx-0.5 h-3.5 w-px bg-[var(--border-hairline)]"></span>
				<button
					type="button"
					disabled={fpt.isLoading}
					onclick={() => assignQuality('SUPERCHARGED')}
					class="h-5 rounded-xs border border-amber-300 bg-amber-50 px-1.5 font-medium text-amber-800 hover:bg-amber-100 disabled:opacity-50"
					title="Flag as supercharged (excluded from fits)"
				>
					Supercharged
				</button>
				<button
					type="button"
					disabled={fpt.isLoading}
					onclick={() => assignQuality('TIGHT')}
					class="h-5 rounded-xs border border-slate-300 bg-slate-50 px-1.5 font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
				>
					Tight
				</button>
				<button
					type="button"
					disabled={fpt.isLoading}
					onclick={() => assignQuality('EXCLUDED')}
					class="h-5 rounded-xs border border-red-200 bg-red-50 px-1.5 font-medium text-red-700 hover:bg-red-100 disabled:opacity-50"
				>
					Exclude
				</button>
				<button
					type="button"
					disabled={fpt.isLoading}
					onclick={() => assignQuality('VALID')}
					class="h-5 rounded-xs border border-emerald-300 bg-emerald-50 px-1.5 font-medium text-emerald-800 hover:bg-emerald-100 disabled:opacity-50"
					title="Mark as valid (included in fits)"
				>
					Valid
				</button>
				<button
					type="button"
					onclick={() => (fpt.selectedIds = [])}
					class="h-5 w-5 rounded-xs text-[var(--text-muted)] hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
					title="Clear selection"
				>
					×
				</button>
			</div>
		{/if}
	</div>

	<div
		class="flex h-6 shrink-0 items-center justify-between gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 text-[9.5px] text-[var(--text-muted)]"
	>
		<span class="truncate">
			Lasso / box-select or click (Shift = multi) to assign phases or flag QC · hollow = excluded · × = tight (no P) · ▸ = off-scale · amber outline = unsaved
		</span>
		{#if fpt.pendingCount > 0}
			<span class="mono-num shrink-0 font-semibold text-amber-700">{fpt.pendingCount} unsaved</span>
		{/if}
	</div>
</div>
