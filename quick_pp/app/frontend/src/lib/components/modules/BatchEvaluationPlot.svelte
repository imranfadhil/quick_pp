<script lang="ts">
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { satBasisCurves } from '$lib/utils/satBasis';

	type Curve = 'VCLAY' | 'PHIT' | 'PHIE' | 'PERM' | 'SWT' | 'SWE';
	type Point = { DEPTH: number; before: number | null; after: number | null };
	type TsAutoPicked = {
		dry_sand_poro?: number | null;
		dry_shale_poro?: number | null;
		rh_shale?: number | null;
		rv_shale?: number | null;
		theta?: number | null;
		sand_inherited?: boolean;
		shale_inherited?: boolean;
		rh_inherited?: boolean;
	};
	type ProfileFlags = {
		coal?: number[];
		badhole?: number[];
		tight?: number[];
	};
	type Props = {
		profiles: Partial<Record<Curve, Point[]>>;
		cporePoints?: Array<{ DEPTH: number; value: number }>;
		cpermPoints?: Array<{ DEPTH: number; value: number }>;
		flags?: ProfileFlags | null;
		metrics: Partial<Record<Curve, { paired: number; valid: number }>>;
		rows: number;
		well: string;
		zone: string;
		tsAutoPicked?: TsAutoPicked | null;
	};

	let {
		profiles,
		cporePoints = [],
		cpermPoints = [],
		flags = null,
		metrics,
		rows,
		well,
		zone,
		tsAutoPicked = null
	}: Props = $props();

	let basisContract = $derived(satBasisCurves(projectData.poroSatBasis));
	let phiCurve = $derived<Curve>(
		basisContract.phi === 'PHIE' && (profiles.PHIE?.length ?? 0) > 0 ? 'PHIE' : 'PHIT'
	);
	let swCurve = $derived<Curve>(
		basisContract.sw === 'SWE' && (profiles.SWE?.length ?? 0) > 0 ? 'SWE' : 'SWT'
	);

	let view = $state<'all4' | 'all3' | Curve>('all4');
	let depthZoom = $state(1);
	let showDeltaFill = $state(true);
	let showFlags = $state(true);
	let hasAnyFlags = $derived(
		(flags?.coal?.length ?? 0) > 0 ||
			(flags?.badhole?.length ?? 0) > 0 ||
			(flags?.tight?.length ?? 0) > 0
	);
	let hoverDepth = $state<number | null>(null);
	let containerWidth = $state(720);
	let containerHeight = $state(520);

	let tracks = $derived<Curve[]>(
		view === 'all4'
			? ['VCLAY', phiCurve, 'PERM', swCurve]
			: view === 'all3'
				? [phiCurve, 'PERM', swCurve]
				: [view]
	);

	let sortedProfiles = $derived.by(() => ({
		VCLAY: [...(profiles.VCLAY ?? [])].sort((a, b) => a.DEPTH - b.DEPTH),
		PHIT: [...(profiles.PHIT ?? [])].sort((a, b) => a.DEPTH - b.DEPTH),
		PHIE: [...(profiles.PHIE ?? [])].sort((a, b) => a.DEPTH - b.DEPTH),
		PERM: [...(profiles.PERM ?? [])].sort((a, b) => a.DEPTH - b.DEPTH),
		SWT: [...(profiles.SWT ?? [])].sort((a, b) => a.DEPTH - b.DEPTH),
		SWE: [...(profiles.SWE ?? [])].sort((a, b) => a.DEPTH - b.DEPTH)
	}));

	let depths = $derived(
		tracks.flatMap((curve) => sortedProfiles[curve].map((p) => p.DEPTH)).filter(Number.isFinite)
	);
	let hasAnyBaseline = $derived(tracks.some((c) => (metrics[c]?.paired ?? 0) > 0));
	let medianStepM = $derived.by(() => {
		const sorted = [...new Set(depths)].sort((a, b) => a - b);
		if (sorted.length < 2) return 0.15;
		const diffs: number[] = [];
		for (let i = 1; i < sorted.length; i++) {
			const d = sorted[i] - sorted[i - 1];
			if (d > 0) diffs.push(d);
		}
		if (!diffs.length) return 0.15;
		diffs.sort((a, b) => a - b);
		return diffs[Math.floor(diffs.length / 2)];
	});
	let top = $derived(depths.reduce((min, value) => Math.min(min, value), Infinity));
	let bottom = $derived(depths.reduce((max, value) => Math.max(max, value), -Infinity));

	const left = 68;
	const rightPad = 14;
	const plotTop = 52;
	const plotBottomPad = 16;

	let svgWidth = $derived(Math.max(360, containerWidth - 20));
	let svgHeight = $derived(Math.max(460, Math.round(Math.max(containerHeight - 16, 460) * depthZoom)));
	let plotBottom = $derived(svgHeight - plotBottomPad);
	let trackGap = 8;
	let trackWidth = $derived(
		Math.max(70, (svgWidth - left - rightPad - trackGap * (tracks.length - 1)) / tracks.length)
	);

	const fmt = (n: number | null | undefined, digits = 3) => {
		if (n == null || !Number.isFinite(n)) return '—';
		if (Math.abs(n) >= 1000) return `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k`;
		if (Math.abs(n) >= 100) return n.toFixed(0);
		if (Math.abs(n) >= 10) return n.toFixed(1);
		if (Math.abs(n) < 0.01 && n !== 0) return n.toExponential(0);
		return Number(n.toFixed(digits)).toString();
	};

	const fmtLog = (exp: number) => {
		const val = 10 ** exp;
		if (val >= 1000) return `${val / 1000}k`;
		if (val >= 1) return String(Math.round(val));
		return val.toString();
	};

	function transform(curve: Curve, value: number | null): number | null {
		if (value === null || !Number.isFinite(value) || (curve === 'PERM' && value <= 0))
			return null;
		return curve === 'PERM' ? Math.log10(value) : value;
	}

	let scales = $derived.by(() => {
		const result: Record<Curve, [number, number]> = {
			VCLAY: [0, 1],
			PHIT: [0, 0.5],
			PHIE: [0, 0.5],
			PERM: [-2, 3],
			SWT: [0, 1],
			SWE: [0, 1]
		};
		const curves: Curve[] = ['VCLAY', 'PHIT', 'PHIE', 'PERM', 'SWT', 'SWE'];
		for (const curve of curves) {
			const values = sortedProfiles[curve]
				.flatMap((p) => [transform(curve, p.before), transform(curve, p.after)])
				.filter((v): v is number => v !== null);
			if (curve === 'PERM') {
				const coreVals = cpermPoints
					.map((p) => (p.value > 0 ? Math.log10(p.value) : null))
					.filter((v): v is number => v !== null);
				const allVals = [...values, ...coreVals];
				if (!allVals.length) {
					result[curve] = [-2, 3];
				} else {
					const min = Math.floor(allVals.reduce((a, b) => Math.min(a, b), Infinity));
					const max = Math.ceil(allVals.reduce((a, b) => Math.max(a, b), -Infinity));
					result[curve] = [min, Math.max(min + 1, max)];
				}
			} else if (curve === 'PHIT' || curve === 'PHIE') {
				const coreVals = cporePoints.map((p) => p.value).filter(Number.isFinite);
				const maxVal = [...values, ...coreVals].reduce((m, v) => Math.max(m, v), 0.35);
				const upper = Math.min(1, Math.max(0.4, Math.ceil(maxVal * 10) / 10));
				const minVal = values.reduce((m, v) => Math.min(m, v), 0);
				result[curve] = [Math.min(0, minVal), upper];
			} else {
				const minVal = values.reduce((m, v) => Math.min(m, v), 0);
				const maxVal = values.reduce((m, v) => Math.max(m, v), 1);
				result[curve] = [Math.min(0, minVal), Math.max(1, maxVal)];
			}
		}
		return result;
	});

	let niceDepthTicks = $derived.by(() => {
		if (!Number.isFinite(top) || !Number.isFinite(bottom) || bottom <= top) return [];
		const unit = depthDisplay.unit;
		const topDisp = depthFromMeters(top, unit);
		const botDisp = depthFromMeters(bottom, unit);
		const spanDisp = botDisp - topDisp;
		const targetCount = Math.max(4, Math.min(16, Math.round((plotBottom - plotTop) / 70)));
		const rawStep = spanDisp / targetCount;
		const mag = 10 ** Math.floor(Math.log10(rawStep || 1));
		const residual = rawStep / mag;
		const niceFactor = residual <= 1 ? 1 : residual <= 2 ? 2 : residual <= 5 ? 5 : 10;
		const stepDisp = niceFactor * mag;
		const scaleToMeters = (bottom - top) / (spanDisp || 1);
		const firstTickDisp = Math.ceil(topDisp / stepDisp) * stepDisp;
		const ticks: Array<{ depthM: number; label: string }> = [];
		const decimals = stepDisp < 0.5 ? 2 : stepDisp < 2 ? 1 : 0;
		for (let d = firstTickDisp; d <= botDisp + stepDisp * 1e-6; d += stepDisp) {
			const depthM = top + (d - topDisp) * scaleToMeters;
			if (depthM >= top - 1e-6 && depthM <= bottom + 1e-6) {
				ticks.push({ depthM, label: d.toFixed(decimals) });
			}
		}
		return ticks;
	});

	function trackX0(index: number) {
		return left + index * (trackWidth + trackGap);
	}

	function y(depth: number) {
		return plotTop + ((depth - top) / (bottom - top || 1)) * (plotBottom - plotTop);
	}

	function x(curve: Curve, index: number, value: number) {
		const [min, max] = scales[curve];
		const clamped = Math.max(min, Math.min(max, value));
		return trackX0(index) + 4 + ((clamped - min) / (max - min || 1)) * (trackWidth - 8);
	}

	function linePath(curve: Curve, index: number, kind: 'before' | 'after') {
		let drawing = false;
		return sortedProfiles[curve]
			.map((point) => {
				const value = transform(curve, point[kind]);
				if (value === null || !Number.isFinite(point.DEPTH)) {
					drawing = false;
					return '';
				}
				const command = drawing ? 'L' : 'M';
				drawing = true;
				return `${command}${x(curve, index, value).toFixed(2)},${y(point.DEPTH).toFixed(2)}`;
			})
			.join(' ');
	}

	function deltaFillPaths(curve: Curve, index: number): string[] {
		const pts = sortedProfiles[curve];
		const segments: string[] = [];
		let segBefore: string[] = [];
		let segAfter: string[] = [];
		const flush = () => {
			if (segBefore.length >= 2) {
				segments.push(`M${segAfter.join(' L')} L${segBefore.reverse().join(' L')} Z`);
			}
			segBefore = [];
			segAfter = [];
		};
		for (const p of pts) {
			const b = transform(curve, p.before);
			const a = transform(curve, p.after);
			if (b === null || a === null || !Number.isFinite(p.DEPTH)) {
				flush();
				continue;
			}
			const py = y(p.DEPTH).toFixed(2);
			segBefore.push(`${x(curve, index, b).toFixed(2)},${py}`);
			segAfter.push(`${x(curve, index, a).toFixed(2)},${py}`);
		}
		flush();
		return segments;
	}

	function logGridExponents(limits: [number, number]): number[] {
		const exps: number[] = [];
		for (let e = Math.ceil(limits[0]); e <= Math.floor(limits[1]); e++) {
			exps.push(e);
		}
		return exps;
	}

	function findNearestPoint(curve: Curve, targetDepth: number): Point | null {
		const pts = sortedProfiles[curve];
		if (!pts.length) return null;
		let lo = 0;
		let hi = pts.length - 1;
		while (lo < hi) {
			const mid = (lo + hi) >> 1;
			if (pts[mid].DEPTH < targetDepth) lo = mid + 1;
			else hi = mid;
		}
		if (
			lo > 0 &&
			Math.abs(pts[lo - 1].DEPTH - targetDepth) < Math.abs(pts[lo].DEPTH - targetDepth)
		) {
			return pts[lo - 1];
		}
		return pts[lo];
	}

	function onPointerMove(e: MouseEvent) {
		if (!Number.isFinite(top) || !Number.isFinite(bottom) || bottom <= top) return;
		const svg = e.currentTarget as SVGSVGElement;
		const rect = svg.getBoundingClientRect();
		const localY = e.clientY - rect.top;
		if (localY < plotTop || localY > plotBottom) {
			hoverDepth = null;
			return;
		}
		const frac = (localY - plotTop) / (plotBottom - plotTop || 1);
		hoverDepth = top + frac * (bottom - top);
	}

	let hoverReadout = $derived.by(() => {
		if (hoverDepth == null) return null;
		return tracks.map((curve) => {
			const pt = findNearestPoint(curve, hoverDepth!);
			const before = pt?.before ?? null;
			const after = pt?.after ?? null;
			const delta =
				curve === 'PERM'
					? before != null && after != null && before > 0
						? after / before
						: null
					: before != null && after != null
						? after - before
						: null;
			return { curve, before, after, delta };
		});
	});
</script>

<div class="flex h-full min-h-0 flex-col bg-[var(--bg-surface)] text-xs text-[var(--text-primary)]">
	<div class="shrink-0 border-b border-[var(--border-hairline)] px-3 py-2">
		<div class="flex flex-wrap items-center justify-between gap-2">
			<div class="flex flex-wrap items-center gap-2">
				<strong class="text-[13px]">{well} / {zone}</strong>
				{#if tsAutoPicked}
					<span
						class="rounded bg-indigo-50 px-1.5 py-0.5 font-mono text-[10px] text-indigo-800"
						title="Thomas-Stieber zonal auto-picked endpoints (asterisks indicate well-level fallback)"
					>
						TS auto: φsd {tsAutoPicked.dry_sand_poro?.toFixed(3) ?? '—'}{tsAutoPicked.sand_inherited ? '*' : ''}
						· φsh {tsAutoPicked.dry_shale_poro?.toFixed(3) ?? '—'}{tsAutoPicked.shale_inherited ? '*' : ''}
						· Rh {tsAutoPicked.rh_shale?.toFixed(2) ?? '—'}{tsAutoPicked.rh_inherited ? '*' : ''}
						· Rv {tsAutoPicked.rv_shale?.toFixed(2) ?? '—'}
						· θ {tsAutoPicked.theta?.toFixed(1) ?? '—'}°
					</span>
				{/if}
			</div>
			<div class="flex flex-wrap items-center gap-3 text-[11px]">
				{#if hasAnyFlags}
					<label class="inline-flex items-center gap-1">
						<input type="checkbox" bind:checked={showFlags} />
						Flags
					</label>
				{/if}
				<label class="inline-flex items-center gap-1">
					<input type="checkbox" bind:checked={showDeltaFill} />
					Δ fill
				</label>
				<label class="inline-flex items-center gap-1">
					Tracks
					<select
						bind:value={view}
						class="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[11px]"
					>
						<option value="all4">VCLAY + {phiCurve} + PERM + {swCurve}</option>
						<option value="all3">{phiCurve} + PERM + {swCurve}</option>
						<option value="VCLAY">VCLAY</option>
						<option value={phiCurve}>{phiCurve}</option>
						<option value="PERM">PERM</option>
						<option value={swCurve}>{swCurve}</option>
					</select>
				</label>
			</div>
		</div>
		<div class="mt-1 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-secondary)]">
			<div class="flex flex-wrap items-center gap-2">
				{#if hasAnyBaseline}
					<span><span class="font-mono text-slate-500">╌╌</span> Existing</span>
				{:else}
					<span class="rounded bg-sky-50 px-1 text-[10px] font-medium text-sky-800">New curve</span>
				{/if}
				<span><span class="font-mono text-blue-600">━━</span> Preview</span>
				{#if cporePoints.length > 0}
					<span class="text-red-600">● CPORE ({cporePoints.length})</span>
				{/if}
				{#if cpermPoints.length > 0}
					<span class="text-amber-700">◆ CPERM ({cpermPoints.length})</span>
				{/if}
				{#if showFlags && (flags?.coal?.length ?? 0) > 0}
					<span class="text-slate-700">▮ Coal ({flags?.coal?.length})</span>
				{/if}
				{#if showFlags && (flags?.badhole?.length ?? 0) > 0}
					<span class="text-amber-600">▮ Badhole ({flags?.badhole?.length})</span>
				{/if}
				{#if showFlags && (flags?.tight?.length ?? 0) > 0}
					<span class="text-violet-600">▮ Tight ({flags?.tight?.length})</span>
				{/if}
				<span>· MD ({depthDisplay.unit}) · {rows} rows</span>
			</div>
			<div class="flex items-center gap-1.5">
				<button
					type="button"
					class="underline disabled:opacity-40"
					disabled={depthZoom <= 1}
					onclick={() => (depthZoom = Math.max(1, depthZoom / 2))}>Zoom out</button
				>
				<span class="font-mono">{depthZoom}×</span>
				<button
					type="button"
					class="underline disabled:opacity-40"
					disabled={depthZoom >= 16}
					onclick={() => (depthZoom = Math.min(16, depthZoom * 2))}>Zoom in</button
				>
			</div>
		</div>
		<div class="mt-1 flex min-h-[18px] flex-wrap items-center gap-x-3 gap-y-0.5 text-[11px] font-mono">
			{#if hoverDepth != null && hoverReadout}
				<span class="font-semibold text-[var(--text-primary)]">
					MD {depthFromMeters(hoverDepth, depthDisplay.unit).toFixed(2)} {depthDisplay.unit}
				</span>
				{#each hoverReadout as item}
					<span class="text-[var(--text-secondary)]">
						{item.curve}: {fmt(item.before)} → <span class="text-blue-700">{fmt(item.after)}</span>
						{#if item.delta != null}
							({item.curve === 'PERM'
								? `×${fmt(item.delta, 2)}`
								: `${item.delta >= 0 ? '+' : ''}${fmt(item.delta, 3)}`})
						{/if}
					</span>
				{/each}
			{:else}
				<span class="font-sans text-[var(--text-secondary)]">
					{#each tracks as curve}
						{curve}: {metrics[curve]?.paired ?? 0} paired / {metrics[curve]?.valid ?? 0} valid{curve !== tracks[tracks.length - 1] ? ' · ' : ''}
					{/each}
					· Hover tracks for exact depth readout
				</span>
			{/if}
		</div>
	</div>

	<div
		class="min-h-0 flex-1 overflow-auto p-2"
		bind:clientWidth={containerWidth}
		bind:clientHeight={containerHeight}
	>
		{#if depths.length}
			<svg
				width={svgWidth}
				height={svgHeight}
				viewBox={`0 0 ${svgWidth} ${svgHeight}`}
				class="block select-none"
				role="img"
				aria-label={`Full-zone existing and preview curves versus measured depth for ${well}, ${zone}`}
				onmousemove={onPointerMove}
				onmouseleave={() => (hoverDepth = null)}
			>
				{#if showFlags && hasAnyFlags && Number.isFinite(top) && Number.isFinite(bottom) && bottom > top}
					{@const bandH = Math.max(2, (medianStepM / (bottom - top)) * (plotBottom - plotTop))}
					{#each flags?.badhole ?? [] as fd}
						<rect
							x={left}
							y={y(fd) - bandH / 2}
							width={svgWidth - left - rightPad}
							height={bandH}
							fill="#f59e0b"
							fill-opacity="0.16"
							pointer-events="none"
						/>
					{/each}
					{#each flags?.tight ?? [] as fd}
						<rect
							x={left}
							y={y(fd) - bandH / 2}
							width={svgWidth - left - rightPad}
							height={bandH}
							fill="#8b5cf6"
							fill-opacity="0.14"
							pointer-events="none"
						/>
					{/each}
					{#each flags?.coal ?? [] as fd}
						<rect
							x={left}
							y={y(fd) - bandH / 2}
							width={svgWidth - left - rightPad}
							height={bandH}
							fill="#334155"
							fill-opacity="0.22"
							pointer-events="none"
						/>
					{/each}
				{/if}

				{#each niceDepthTicks as tick}
					{@const py = y(tick.depthM)}
					<line
						x1={left}
						x2={svgWidth - rightPad}
						y1={py}
						y2={py}
						stroke="#e2e8f0"
						stroke-width="1"
					/>
					<text
						x={left - 6}
						y={py + 4}
						text-anchor="end"
						font-size="11"
						font-family="monospace"
						fill="#64748b">{tick.label}</text
					>
				{/each}

				{#each tracks as curve, index}
					{@const limits = scales[curve]}
					{@const x0 = trackX0(index)}
					<rect
						x={x0}
						y={plotTop}
						width={trackWidth}
						height={plotBottom - plotTop}
						fill="#fafafa"
						stroke="#cbd5e1"
						stroke-width="1"
					/>

					{#if curve === 'PERM'}
						{#each logGridExponents(limits) as exp}
							{@const gx = x(curve, index, exp)}
							<line
								x1={gx}
								x2={gx}
								y1={plotTop}
								y2={plotBottom}
								stroke="#e2e8f0"
								stroke-dasharray={exp === 0 ? 'none' : '2 2'}
							/>
							{#if trackWidth >= 140 || exp === Math.ceil(limits[0]) || exp === Math.floor(limits[1]) || exp === 0}
								<text
									x={gx}
									y="44"
									text-anchor="middle"
									font-size="9.5"
									font-family="monospace"
									fill="#64748b">{fmtLog(exp)}</text
								>
							{/if}
						{/each}
					{:else}
						{#each [0.25, 0.5, 0.75] as frac}
							{@const gx = x0 + 4 + frac * (trackWidth - 8)}
							<line
								x1={gx}
								x2={gx}
								y1={plotTop}
								y2={plotBottom}
								stroke="#edf2f7"
								stroke-dasharray="2 2"
							/>
						{/each}
						<text
							x={x0 + 4}
							y="44"
							font-size="10"
							font-family="monospace"
							fill="#64748b">{fmt(limits[0], 2)}</text
						>
						<text
							x={x0 + trackWidth - 4}
							y="44"
							text-anchor="end"
							font-size="10"
							font-family="monospace"
							fill="#64748b">{fmt(limits[1], 2)}</text
						>
					{/if}

					<text
						x={x0 + trackWidth / 2}
						y="20"
						text-anchor="middle"
						font-size="12"
						font-weight="600"
						fill="#1e293b">{curve} {curve === 'PERM' ? '(mD)' : '(v/v)'}</text
					>

					{#if showDeltaFill}
						{#each deltaFillPaths(curve, index) as seg}
							<path d={seg} fill="#3b82f6" fill-opacity="0.11" stroke="none" />
						{/each}
					{/if}

					<path
						d={linePath(curve, index, 'before')}
						fill="none"
						stroke="#64748b"
						stroke-width="1.35"
						stroke-dasharray="4 3"
						stroke-linecap="round"
					/>
					<path
						d={linePath(curve, index, 'after')}
						fill="none"
						stroke="#2563eb"
						stroke-width="1.65"
						stroke-linecap="round"
					/>

					{#if (curve === 'PHIT' || curve === 'PHIE') && cporePoints.length > 0}
						{#each cporePoints as cp}
							{#if Number.isFinite(cp.DEPTH) && Number.isFinite(cp.value)}
								<circle
									cx={x(curve, index, cp.value)}
									cy={y(cp.DEPTH)}
									r="3"
									fill="#dc2626"
									stroke="#ffffff"
									stroke-width="0.8"
								/>
							{/if}
						{/each}
					{/if}

					{#if curve === 'PERM' && cpermPoints.length > 0}
						{#each cpermPoints as ck}
							{#if Number.isFinite(ck.DEPTH) && Number.isFinite(ck.value) && ck.value > 0}
								{@const cx = x(curve, index, Math.log10(ck.value))}
								{@const cy = y(ck.DEPTH)}
								<polygon
									points={`${cx},${cy - 3.5} ${cx + 3.5},${cy} ${cx},${cy + 3.5} ${cx - 3.5},${cy}`}
									fill="#b45309"
									stroke="#ffffff"
									stroke-width="0.8"
								/>
							{/if}
						{/each}
					{/if}
				{/each}

				{#if hoverDepth != null && hoverDepth >= top && hoverDepth <= bottom}
					{@const hy = y(hoverDepth)}
					<line
						x1={left}
						x2={svgWidth - rightPad}
						y1={hy}
						y2={hy}
						stroke="#0f172a"
						stroke-width="1"
						stroke-dasharray="3 2"
						pointer-events="none"
					/>
				{/if}
			</svg>
		{:else}
			<p class="p-4 text-[var(--text-secondary)]">No depth samples are available for this result.</p>
		{/if}
	</div>
</div>
