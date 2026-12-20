<script lang="ts">
	import {
		projectData,
		type KhParityTestRow
	} from '$lib/state/projectData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import {
		depthFromMeters,
		khFromMdMeters,
		khUnitLabel
	} from '$lib/utils/depthUnits';
	import { toFiniteOrNull } from '$lib/utils/numericGuards';

	const ZONE_PALETTE = [
		'#2563eb',
		'#0d9488',
		'#d97706',
		'#7c3aed',
		'#db2777',
		'#059669',
		'#ea580c',
		'#4f46e5'
	];

	const CONF_COLORS: Record<string, string> = {
		HIGH: '#16a34a',
		MEDIUM: '#d97706',
		LOW: '#dc2626',
		EXCLUDED: '#94a3b8'
	};

	const DIAG_COLORS: Record<string, string> = {
		CONSISTENT: '#16a34a',
		CORE_DST_CONFLICT: '#ea580c',
		FRACTURE_OR_SUPERK: '#7c3aed',
		DAMAGE_OR_KR_BIAS: '#d97706',
		MODEL_UNDERPREDICT: '#2563eb',
		MODEL_OVERPREDICT: '#dc2626',
		LOW_CONFIDENCE_SCREENING: '#64748b',
		EXCLUDED: '#94a3b8',
		NO_TEST_KH: '#94a3b8'
	};

	let result = $derived(projectData.multiWellKhParityResult);
	let loading = $derived(projectData.isComputingKhParity);
	let errorMsg = $derived(projectData.khParityError);
	let khUnit = $derived(khUnitLabel(depthDisplay.unit));
	let dUnit = $derived(depthDisplay.unit);

	let showPointLabels = $state<boolean>(false);
	let tableTab = $state<'zone' | 'test'>('zone');
	let scatterSvgEl = $state<SVGSVGElement | null>(null);

	let filteredTests = $derived.by(() => {
		const tests = result?.tests ?? [];
		const zf = workbench.mwKhParityZoneFilter;
		if (!zf || zf === 'ALL') return tests;
		return tests.filter(
			(t) => t.zone === zf || (t.zones_spanned ?? []).includes(zf)
		);
	});

	let plottableTests = $derived.by(() =>
		filteredTests.filter((t) => {
			const x = toFiniteOrNull(t.kh_log);
			const y = toFiniteOrNull(t.kh_dst);
			return x !== null && y !== null && x > 0 && y > 0;
		})
	);

	let zoneColorMap = $derived.by(() => {
		const m = new Map<string, string>();
		const zs = result?.zones ?? [];
		zs.forEach((z, idx) => m.set(z, ZONE_PALETTE[idx % ZONE_PALETTE.length]));
		return m;
	});

	function pointColor(t: KhParityTestRow): string {
		if (workbench.mwKhParityColorBy === 'confidence') {
			return CONF_COLORS[t.confidence] ?? '#64748b';
		}
		if (workbench.mwKhParityColorBy === 'diagnosis') {
			return DIAG_COLORS[t.diagnosis] ?? '#64748b';
		}
		return zoneColorMap.get(t.zone) ?? '#2563eb';
	}

	function fmtKh(v: number | null | undefined): string {
		const n = toFiniteOrNull(v);
		if (n === null) return '—';
		const disp = khFromMdMeters(n, depthDisplay.unit);
		if (disp >= 1000) return disp.toFixed(0);
		if (disp >= 10) return disp.toFixed(1);
		return disp.toFixed(2);
	}

	function fmtRatio(v: number | null | undefined): string {
		const n = toFiniteOrNull(v);
		return n === null ? '—' : `${n.toFixed(2)}×`;
	}

	function fmtPct(v: number | null | undefined): string {
		const n = toFiniteOrNull(v);
		return n === null ? '—' : `${n.toFixed(0)}%`;
	}

	function fmtAttrition(res: NonNullable<typeof result>): string {
		const att = res.well_attrition;
		if (!att) return `${res.zones.length} zone(s)`;
		const parts: string[] = [];
		if (att.n_perfs_no_kh > 0) parts.push(`${att.n_perfs_no_kh} no kh/PTA`);
		if (att.n_no_perm > 0) parts.push(`${att.n_no_perm} no PERM`);
		if (att.n_untested > 0) parts.push(`${att.n_untested} untested`);
		return parts.length > 0 ? parts.join(' · ') : `${res.zones.length} zone(s)`;
	}

	function exportScatterSvg() {
		if (!scatterSvgEl) return;
		const clone = scatterSvgEl.cloneNode(true) as SVGSVGElement;
		clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
		clone.style.background = '#ffffff';
		clone.style.color = '#0f172a';
		const xml = new XMLSerializer().serializeToString(clone);
		const blob = new Blob([xml], { type: 'image/svg+xml;charset=utf-8' });
		const url = URL.createObjectURL(blob);
		const a = document.createElement('a');
		a.href = url;
		a.download = `project_${workbench.projectId ?? 'field'}_kh_parity.svg`;
		a.click();
		URL.revokeObjectURL(url);
	}

	// Log-log scatter geometry
	const PLOT_W = 460;
	const PLOT_H = 310;
	const PAD_L = 56;
	const PAD_R = 18;
	const PAD_T = 16;
	const PAD_B = 42;
	const INNER_W = PLOT_W - PAD_L - PAD_R;
	const INNER_H = PLOT_H - PAD_T - PAD_B;

	let logBounds = $derived.by(() => {
		if (plottableTests.length === 0) return { lo: 0, hi: 5 };
		let mn = Infinity;
		let mx = -Infinity;
		for (const t of plottableTests) {
			const x = khFromMdMeters(t.kh_log!, depthDisplay.unit);
			const y = khFromMdMeters(t.kh_dst!, depthDisplay.unit);
			if (x > 0) {
				mn = Math.min(mn, Math.log10(x));
				mx = Math.max(mx, Math.log10(x));
			}
			if (y > 0) {
				mn = Math.min(mn, Math.log10(y));
				mx = Math.max(mx, Math.log10(y));
			}
		}
		if (!Number.isFinite(mn) || !Number.isFinite(mx)) return { lo: 0, hi: 5 };
		const lo = Math.floor(mn - 0.35);
		const hi = Math.ceil(mx + 0.35);
		return { lo, hi: Math.max(hi, lo + 2) };
	});

	let logTicks = $derived.by(() => {
		const arr: number[] = [];
		for (let e = logBounds.lo; e <= logBounds.hi; e++) arr.push(e);
		return arr;
	});

	function sx(val: number): number {
		const l = Math.log10(Math.max(val, 1e-6));
		const frac = (l - logBounds.lo) / (logBounds.hi - logBounds.lo);
		return PAD_L + Math.max(0, Math.min(1, frac)) * INNER_W;
	}

	function sy(val: number): number {
		const l = Math.log10(Math.max(val, 1e-6));
		const frac = (l - logBounds.lo) / (logBounds.hi - logBounds.lo);
		return PAD_T + (1 - Math.max(0, Math.min(1, frac))) * INNER_H;
	}

	let band2xPolygon = $derived.by(() => {
		const loV = 10 ** logBounds.lo;
		const hiV = 10 ** logBounds.hi;
		const pts = [
			[sx(loV), sy(Math.min(hiV, loV * 2.0))],
			[sx(Math.min(hiV, hiV / 2.0)), sy(hiV)],
			[sx(hiV), sy(hiV)],
			[sx(hiV), sy(Math.max(loV, hiV * 0.5))],
			[sx(Math.max(loV, loV * 2.0)), sy(loV)],
			[sx(loV), sy(loV)]
		];
		return pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
	});

	// Forest / scale-ladder ratio axis: exact 0.1x (-1.0) to 10x (+1.0) with clipped chevrons outside
	const RATIO_MIN_LOG = -1.0;
	const RATIO_MAX_LOG = 1.0;
	function ratioToPct(r: number): number {
		const lr = Math.log10(Math.max(r, 1e-6));
		const clamped = Math.max(RATIO_MIN_LOG, Math.min(RATIO_MAX_LOG, lr));
		return ((clamped - RATIO_MIN_LOG) / (RATIO_MAX_LOG - RATIO_MIN_LOG)) * 100;
	}

	function clipState(r: number): 'low' | 'high' | 'in' {
		if (r < 0.1) return 'low';
		if (r > 10.0) return 'high';
		return 'in';
	}

	const BAND_LO_PCT = ratioToPct(0.5);
	const BAND_HI_PCT = ratioToPct(2.0);
	const UNITY_PCT = ratioToPct(1.0);

	function selectTest(key: string) {
		workbench.mwKhParitySelectedTestKey = key;
		workbench.crossplotTemplateOverride = 'mw-kh-parity';
		workbench.rightPaneTab = 'crossplot';
		if (typeof window !== 'undefined') {
			window.dispatchEvent(new CustomEvent('quickpp:open-right-crossplot'));
		}
	}

	function confidenceBadgeClass(conf: string): string {
		if (conf === 'HIGH') return 'bg-emerald-100 text-emerald-800 border-emerald-200';
		if (conf === 'MEDIUM') return 'bg-amber-100 text-amber-800 border-amber-200';
		if (conf === 'LOW') return 'bg-rose-100 text-rose-800 border-rose-200';
		return 'bg-slate-100 text-slate-600 border-slate-200';
	}

	function methodShort(src: string | null): string {
		if (src === 'REPORTED') return 'PTA';
		if (src === 'K_X_H') return 'k×h';
		if (src === 'ESTIMATED') return 'PSS';
		return '—';
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-app)] text-[var(--text-primary)]">
	<!-- Header -->
	<div
		class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2"
	>
		<div class="flex items-center gap-2">
			<h2 class="text-xs font-bold tracking-tight">
				Multi-Well Static–Dynamic kh Parity
			</h2>
			{#if result}
				<span
					class="rounded-sm border px-1.5 py-0.5 text-[10px] font-semibold {result.config.apply_kr
						? 'border-emerald-200 bg-emerald-50 text-emerald-800'
						: 'border-amber-200 bg-amber-50 text-amber-800'}"
				>
					{result.config.apply_kr ? 'Effective k_abs·kr(Sw)·h' : 'Absolute k_abs·h vs. Effective DST'}
				</span>
				<span
					class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[10px] text-[var(--text-secondary)]"
				>
					{result.config.perm_curve ?? 'AUTO'} · {result.config.use_net ? 'NET' : 'GROSS'} · {result.config.use_tvd ? 'TVD' : 'MD'} · {khUnit}
				</span>
			{/if}
		</div>

		<div class="flex items-center gap-2 text-[11px]">
			<label for="kh-zone-filter" class="text-[10px] text-[var(--text-secondary)]">Zone</label>
			<select
				id="kh-zone-filter"
				bind:value={workbench.mwKhParityZoneFilter}
				class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[11px]"
			>
				<option value="ALL">All Zones ({result?.tests.length ?? 0})</option>
				{#each result?.zones ?? [] as z}
					<option value={z}>{z}</option>
				{/each}
			</select>

			<label for="kh-color-by" class="text-[10px] text-[var(--text-secondary)]">Color</label>
			<select
				id="kh-color-by"
				bind:value={workbench.mwKhParityColorBy}
				class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[11px]"
			>
				<option value="zone">Zone</option>
				<option value="confidence">Confidence</option>
				<option value="diagnosis">Diagnosis</option>
			</select>
		</div>
	</div>

	<!-- Body -->
	<div class="min-h-0 flex-1 overflow-y-auto p-3">
		{#if loading}
			<div class="flex h-48 items-center justify-center text-xs text-[var(--text-secondary)]">
				Evaluating multi-well kh parity across project wells...
			</div>
		{:else if errorMsg}
			<div class="rounded-md border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
				{errorMsg}
			</div>
		{:else if !result || result.tests.length === 0}
			<div
				class="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-6 text-center"
			>
				<p class="text-xs font-semibold text-[var(--text-primary)]">
					No DST / Well-Test Intervals Found Across Project Wells
				</p>
				<p class="mt-1 text-[11px] text-[var(--text-secondary)]">
					Add DST / PTA test attributes (<code>kh_reported</code>, <code>k_reported</code> &amp;
					<code>h_reported</code>, or oil flow-rate screening inputs) in <strong>Ancillary &gt; Perfs</strong>
					for one or more wells with a computed <code>PERM</code> curve.
				</p>
			</div>
		{:else}
			{@const fs = result.field_summary}
			{@const fsAll = result.field_summary_all}
			{@const isFiltered =
				result.config.exclude_low_confidence_from_summary &&
				!fs.used_low_confidence_fallback &&
				fs.n_tests_in_stats < fs.n_tests_usable}
			<!-- KPI Strip -->
			<div class="mb-3 grid grid-cols-2 gap-2 sm:grid-cols-5">
				<div class="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
					<div class="flex items-center justify-between gap-1 text-[10px] text-[var(--text-secondary)]">
						<span>Field GM (DST/Log)</span>
						{#if isFiltered}
							<span class="rounded-xs bg-slate-100 px-1 text-[9px] font-semibold text-slate-700">
								HIGH/MED
							</span>
						{/if}
					</div>
					<div class="mono-num mt-0.5 text-sm font-bold">{fmtRatio(fs.geom_mean_ratio)}</div>
					<div class="text-[9.5px] text-[var(--text-muted)]">
						{#if isFiltered && fsAll}
							HIGH/MED n={fs.n_tests_in_stats} · All (n={fsAll.n_tests_in_stats}): {fmtRatio(fsAll.geom_mean_ratio)}
						{:else}
							n={fs.n_tests_in_stats}/{fs.n_tests_total} tests
						{/if}
					</div>
				</div>
				<div class="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
					<div class="flex items-center justify-between gap-1 text-[10px] text-[var(--text-secondary)]">
						<span>Factor Error (10^RMSE)</span>
						{#if fs.geom_mean_ratio !== null && fs.geom_mean_ratio >= 0.5 && fs.geom_mean_ratio <= 2.0 && fs.factor_error !== null && fs.factor_error > 3.0}
							<span
								title="Opposite-signed errors cancel in Field GM"
								class="rounded-xs bg-amber-100 px-1 text-[9px] font-bold text-amber-800"
							>
								CANCEL
							</span>
						{/if}
					</div>
					<div class="mono-num mt-0.5 text-sm font-bold">{fmtRatio(fs.factor_error)}</div>
					<div class="text-[9.5px] text-[var(--text-muted)]">
						{#if isFiltered && fsAll}
							RMSE {fs.log10_rmse !== null ? fs.log10_rmse.toFixed(2) : '—'} · All: {fmtRatio(fsAll.factor_error)}
						{:else}
							log10 RMSE: {fs.log10_rmse !== null ? fs.log10_rmse.toFixed(2) : '—'} dec
						{/if}
					</div>
				</div>
				<div class="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
					<div class="flex items-center justify-between gap-1 text-[10px] text-[var(--text-secondary)]">
						<span>Within 0.5×–2.0×</span>
						{#if isFiltered}
							<span class="rounded-xs bg-slate-100 px-1 text-[9px] font-semibold text-slate-700">
								HIGH/MED
							</span>
						{/if}
					</div>
					<div class="mono-num mt-0.5 text-sm font-bold">{fmtPct(fs.pct_within_2x)}</div>
					<div class="text-[9.5px] text-[var(--text-muted)]">
						{#if isFiltered && fsAll}
							All tests (n={fsAll.n_tests_in_stats}): {fmtPct(fsAll.pct_within_2x)}
						{:else}
							±0.5 dec: {fmtPct(fs.pct_within_half_dec)}
						{/if}
					</div>
				</div>
				<div class="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
					<div class="text-[10px] text-[var(--text-secondary)]">Wells with Tests</div>
					<div class="mono-num mt-0.5 text-sm font-bold">
						{result.wells_with_tests.length} / {result.wells_evaluated.length}
					</div>
					<div class="truncate text-[9.5px] text-[var(--text-muted)]" title={fmtAttrition(result)}>
						{fmtAttrition(result)}
					</div>
				</div>
				<div class="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
					<div class="text-[10px] text-[var(--text-secondary)]">Summary Confidence</div>
					<div class="mt-0.5 flex items-center gap-1.5">
						<span
							class="rounded-sm border px-1.5 py-0.5 text-[10px] font-bold {confidenceBadgeClass(fs.multiplier_confidence)}"
						>
							{fs.multiplier_confidence}
						</span>
					</div>
					<div class="text-[9.5px] text-[var(--text-muted)]">
						{fs.n_tests_high_med} HIGH/MED · {fs.n_tests_usable - fs.n_tests_high_med} LOW · {fs.n_tests_excluded} excl
					</div>
				</div>
			</div>

			<!-- Main 2-column visual: 1:1 Log-Log Crossplot + Scale-Ladder Ratio Strip -->
			<div class="mb-3 grid grid-cols-1 gap-3 lg:grid-cols-2">
				<!-- Left: Log-Log 1:1 Parity Crossplot -->
				<div class="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5">
					<div class="mb-1.5 flex flex-wrap items-center justify-between gap-1.5">
						<span class="text-[11px] font-semibold">
							1:1 Flow-Capacity Parity ({khUnit})
						</span>
						<div class="flex items-center gap-2 text-[10px] text-[var(--text-secondary)]">
							<span>● PTA · ■ k×h · △ PSS · × Excl</span>
							<label class="flex cursor-pointer items-center gap-1 select-none">
								<input
									type="checkbox"
									bind:checked={showPointLabels}
									class="h-3 w-3 accent-[var(--accent-primary)]"
								/>
								<span>Labels</span>
							</label>
							<button
								type="button"
								onclick={exportScatterSvg}
								title="Download 1:1 parity plot as SVG"
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[9.5px] font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
							>
								SVG
							</button>
						</div>
					</div>

					<svg
						bind:this={scatterSvgEl}
						viewBox="0 0 {PLOT_W} {PLOT_H}"
						class="h-auto w-full select-none"
						role="img"
						aria-label="Log-log 1 to 1 parity crossplot of kh_Log versus kh_DST"
					>
						<!-- Shaded 0.5x - 2.0x band -->
						<polygon points={band2xPolygon} fill="rgba(22, 163, 74, 0.09)" />

						<!-- Grid lines -->
						{#each logTicks as e}
							{@const v = 10 ** e}
							{@const gx = sx(v)}
							{@const gy = sy(v)}
							<line
								x1={gx}
								y1={PAD_T}
								x2={gx}
								y2={PLOT_H - PAD_B}
								stroke="currentColor"
								stroke-opacity="0.1"
							/>
							<line
								x1={PAD_L}
								y1={gy}
								x2={PLOT_W - PAD_R}
								y2={gy}
								stroke="currentColor"
								stroke-opacity="0.1"
							/>
							<text
								x={gx}
								y={PLOT_H - PAD_B + 14}
								text-anchor="middle"
								font-size="9"
								fill="currentColor"
								fill-opacity="0.65"
							>
								10^{e}
							</text>
							<text
								x={PAD_L - 6}
								y={gy + 3}
								text-anchor="end"
								font-size="9"
								fill="currentColor"
								fill-opacity="0.65"
							>
								10^{e}
							</text>
						{/each}

						<!-- 1:1 reference line -->
						<line
							x1={sx(10 ** logBounds.lo)}
							y1={sy(10 ** logBounds.lo)}
							x2={sx(10 ** logBounds.hi)}
							y2={sy(10 ** logBounds.hi)}
							stroke="#16a34a"
							stroke-width="1.3"
							stroke-dasharray="4 3"
						/>

						<!-- Plot frame -->
						<rect
							x={PAD_L}
							y={PAD_T}
							width={INNER_W}
							height={INNER_H}
							fill="none"
							stroke="currentColor"
							stroke-opacity="0.25"
						/>

						<!-- Axis labels -->
						<text
							x={PAD_L + INNER_W / 2}
							y={PLOT_H - 6}
							text-anchor="middle"
							font-size="10"
							font-weight="600"
							fill="currentColor"
						>
							kh_Log ({result.config.apply_kr ? 'Effective' : 'Absolute'}, {khUnit})
						</text>
						<text
							x="14"
							y={PAD_T + INNER_H / 2}
							text-anchor="middle"
							font-size="10"
							font-weight="600"
							fill="currentColor"
							transform="rotate(-90, 14, {PAD_T + INNER_H / 2})"
						>
							kh_DST ({khUnit})
						</text>

						<!-- Data points -->
						{#each plottableTests as t}
							{@const cx = sx(khFromMdMeters(t.kh_log!, depthDisplay.unit))}
							{@const cy = sy(khFromMdMeters(t.kh_dst!, depthDisplay.unit))}
							{@const col = pointColor(t)}
							{@const isSel = workbench.mwKhParitySelectedTestKey === t.test_key}
							{@const isLow = t.confidence === 'LOW' || t.confidence === 'EXCLUDED'}
							<g
								role="button"
								tabindex="0"
								aria-label="Inspect {t.well_name} {t.name ?? 'Test'} ({fmtRatio(t.ratio)})"
								class="cursor-pointer outline-none"
								onclick={() => selectTest(t.test_key)}
								onkeydown={(e) => {
									if (e.key === 'Enter' || e.key === ' ') {
										e.preventDefault();
										selectTest(t.test_key);
									}
								}}
							>
								<title>
									{t.well_name} · {t.name ?? 'DST'} ({t.zone_display ?? t.zone})
kh_Log ({t.perm_curve}): {fmtKh(t.kh_log)} {khUnit}
kh_DST: {fmtKh(t.kh_dst)} {khUnit}
Ratio: {fmtRatio(t.ratio)} | Confidence: {t.confidence}
								</title>
								{#if isSel}
									<circle cx={cx} cy={cy} r="9" fill="none" stroke={col} stroke-width="2" />
								{/if}
								{#if t.confidence === 'EXCLUDED'}
									<path
										d="M{cx - 4},{cy - 4} L{cx + 4},{cy + 4} M{cx + 4},{cy - 4} L{cx - 4},{cy + 4}"
										stroke={col}
										stroke-width="1.8"
									/>
								{:else if t.kh_source === 'ESTIMATED'}
									<polygon
										points="{cx},{cy - 5.5} {cx - 5},{cy + 4.5} {cx + 5},{cy + 4.5}"
										fill="white"
										stroke={col}
										stroke-width="1.6"
										opacity={isLow ? 0.75 : 1}
									/>
								{:else if t.kh_source === 'K_X_H'}
									<rect
										x={cx - 4.5}
										y={cy - 4.5}
										width="9"
										height="9"
										fill={col}
										stroke="white"
										stroke-width="1"
										opacity={isLow ? 0.65 : 0.92}
									/>
								{:else}
									<circle
										cx={cx}
										cy={cy}
										r="5"
										fill={col}
										stroke="white"
										stroke-width="1"
										opacity={isLow ? 0.65 : 0.92}
									/>
								{/if}
								{#if showPointLabels}
									<text
										x={cx > PLOT_W - 110 ? cx - 7 : cx + 7}
										y={cy + 3}
										text-anchor={cx > PLOT_W - 110 ? 'end' : 'start'}
										font-size="8.5"
										font-weight="600"
										fill="currentColor"
										fill-opacity="0.85"
									>
										{t.well_name}·{t.name ?? 'DST'}
									</text>
								{/if}
							</g>
						{/each}
					</svg>
				</div>

				<!-- Right: Multi-Scale Ratio Strip (Core / MDT / DST vs Log) -->
				<div class="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5">
					<div class="mb-1.5 flex items-center justify-between">
						<span class="text-[11px] font-semibold">
							Scale-Ladder Ratio Strip (0.1× – 10×)
						</span>
						<span class="text-[10px] text-[var(--text-secondary)]">
							● DST · ◆ Core · ■ MDT · ◂/▸ Clipped
						</span>
					</div>

					<div class="max-h-[300px] space-y-1 overflow-y-auto pr-1">
						<!-- Axis scale header -->
						<div class="grid grid-cols-[155px_1fr_56px] items-center gap-2 text-[9.5px] text-[var(--text-muted)]">
							<span>Well · Test</span>
							<div class="relative h-3.5">
								<span class="absolute left-0">0.1×</span>
								<span class="absolute -translate-x-1/2" style="left:{BAND_LO_PCT}%">0.5×</span>
								<span class="absolute -translate-x-1/2 font-semibold" style="left:{UNITY_PCT}%">1×</span>
								<span class="absolute -translate-x-1/2" style="left:{BAND_HI_PCT}%">2×</span>
								<span class="absolute right-0">10×</span>
							</div>
							<span class="text-right">DST/Log</span>
						</div>

						{#each filteredTests as t}
							{@const isSel = workbench.mwKhParitySelectedTestKey === t.test_key}
							{@const col = pointColor(t)}
							{@const dstClip = t.ratio !== null && t.ratio > 0 ? clipState(t.ratio) : 'in'}
							{@const coreClip =
								t.core_to_log_ratio !== null && t.core_to_log_ratio > 0
									? clipState(t.core_to_log_ratio)
									: 'in'}
							{@const mdtClip =
								t.mdt_to_log_ratio !== null && t.mdt_to_log_ratio > 0
									? clipState(t.mdt_to_log_ratio)
									: 'in'}
							<button
								type="button"
								onclick={() => selectTest(t.test_key)}
								class="grid w-full grid-cols-[155px_1fr_56px] items-center gap-2 rounded-sm border px-1.5 py-1 text-left transition-colors {isSel
									? 'border-[var(--accent-primary)] bg-[var(--accent-primary)]/10'
									: 'border-transparent hover:bg-[var(--bg-app)]'}"
							>
								<div class="min-w-0">
									<div class="flex items-center gap-1 truncate text-[10.5px] font-semibold">
										<span class="truncate">{t.well_name} · {t.name ?? 'DST'}</span>
										{#if t.core_to_log_ratio === null}
											<span
												class="shrink-0 rounded-xs bg-slate-100 px-1 text-[8.5px] font-medium text-slate-500"
												title="No core plugs overlapping this test interval"
											>
												No core
											</span>
										{/if}
									</div>
									<div class="truncate text-[9.5px] text-[var(--text-secondary)]" title={t.zone_display ?? t.zone}>
										{t.zone_display ?? t.zone} · {t.perm_curve} · {depthFromMeters(t.top, depthDisplay.unit).toFixed(0)}–{depthFromMeters(t.bottom, depthDisplay.unit).toFixed(0)} {dUnit}
									</div>
								</div>

								<div class="relative h-5 rounded-xs bg-[var(--bg-app)]">
									<!-- 0.5x - 2.0x shaded band -->
									<div
										class="absolute inset-y-0 bg-emerald-500/12"
										style="left:{BAND_LO_PCT}%; width:{BAND_HI_PCT - BAND_LO_PCT}%"
									></div>
									<!-- 1:1 center line -->
									<div
										class="absolute inset-y-0 w-px bg-emerald-600/50"
										style="left:{UNITY_PCT}%"
									></div>

									{#if t.core_to_log_ratio !== null && t.core_to_log_ratio > 0}
										{#if coreClip === 'low'}
											<span
												title="kh_Core / kh_Log = {fmtRatio(t.core_to_log_ratio)} (<0.1× clipped)"
												class="absolute top-1/2 left-0.5 -translate-y-1/2 text-[10px] leading-none font-bold text-sky-600"
											>◂</span>
										{:else if coreClip === 'high'}
											<span
												title="kh_Core / kh_Log = {fmtRatio(t.core_to_log_ratio)} (>10× clipped)"
												class="absolute top-1/2 right-0.5 -translate-y-1/2 text-[10px] leading-none font-bold text-sky-600"
											>▸</span>
										{:else}
											<span
												title="kh_Core / kh_Log = {fmtRatio(t.core_to_log_ratio)}"
												class="absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rotate-45 border border-sky-700 bg-sky-400/80"
												style="left:{ratioToPct(t.core_to_log_ratio)}%"
											></span>
										{/if}
									{/if}

									{#if t.mdt_to_log_ratio !== null && t.mdt_to_log_ratio > 0}
										{#if mdtClip === 'low'}
											<span
												title="kh_MDT / kh_Log = {fmtRatio(t.mdt_to_log_ratio)} (<0.1× clipped)"
												class="absolute top-1/2 left-0.5 -translate-y-1/2 text-[10px] leading-none font-bold text-violet-600"
											>◂</span>
										{:else if mdtClip === 'high'}
											<span
												title="kh_MDT / kh_Log = {fmtRatio(t.mdt_to_log_ratio)} (>10× clipped)"
												class="absolute top-1/2 right-0.5 -translate-y-1/2 text-[10px] leading-none font-bold text-violet-600"
											>▸</span>
										{:else}
											<span
												title="kh_MDT / kh_Log = {fmtRatio(t.mdt_to_log_ratio)}"
												class="absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 border border-violet-700 bg-violet-400/80"
												style="left:{ratioToPct(t.mdt_to_log_ratio)}%"
											></span>
										{/if}
									{/if}

									{#if t.ratio !== null && t.ratio > 0}
										{#if dstClip === 'low'}
											<span
												title="kh_DST / kh_Log = {fmtRatio(t.ratio)} (<0.1× clipped, {t.confidence})"
												class="absolute top-1/2 left-0.5 -translate-y-1/2 text-xs leading-none font-black"
												style="color:{col}"
											>◂</span>
										{:else if dstClip === 'high'}
											<span
												title="kh_DST / kh_Log = {fmtRatio(t.ratio)} (>10× clipped, {t.confidence})"
												class="absolute top-1/2 right-0.5 -translate-y-1/2 text-xs leading-none font-black"
												style="color:{col}"
											>▸</span>
										{:else}
											<span
												title="kh_DST / kh_Log = {fmtRatio(t.ratio)} ({t.confidence})"
												class="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border border-white shadow-2xs"
												style="left:{ratioToPct(t.ratio)}%; background:{col}; opacity:{t.confidence === 'LOW' || t.confidence === 'EXCLUDED' ? 0.55 : 1}"
											></span>
										{/if}
									{/if}
								</div>

								<div class="mono-num text-right text-[10.5px] font-semibold">
									{fmtRatio(t.ratio)}
								</div>
							</button>
						{/each}
					</div>
				</div>
			</div>

			<!-- Bottom Scorecard Tabs: Per-Zone Summary | Per-Test Summary -->
			<div class="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5">
				<div class="mb-2 flex flex-wrap items-center justify-between gap-2">
					<div class="flex items-center gap-1">
						<button
							type="button"
							onclick={() => (tableTab = 'zone')}
							class="h-6 rounded-sm border px-2 text-[10.5px] font-semibold transition-colors {tableTab === 'zone'
								? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] text-white'
								: 'border-[var(--border-hairline)] bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							Per-Zone Summary ({result.zone_summaries.length})
						</button>
						<button
							type="button"
							onclick={() => (tableTab = 'test')}
							class="h-6 rounded-sm border px-2 text-[10.5px] font-semibold transition-colors {tableTab === 'test'
								? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] text-white'
								: 'border-[var(--border-hairline)] bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							Per-Test Summary ({filteredTests.length})
						</button>
					</div>
					<span class="text-[10px] text-[var(--text-secondary)]">
						{tableTab === 'zone'
							? result.config.exclude_low_confidence_from_summary
								? 'HIGH/MEDIUM confidence tests used when available'
								: 'All usable tests included'
							: 'Click any test row to inspect quality notes & scale ladder'}
					</span>
				</div>

				{#if tableTab === 'zone'}
					<div class="overflow-x-auto">
						<table class="w-full border-collapse text-left text-[10.5px]">
							<thead>
								<tr class="border-b border-[var(--border-hairline)] text-[var(--text-secondary)]">
									<th class="py-1 pr-2 font-semibold">Zone</th>
									<th class="px-2 py-1 text-right font-semibold">n (stats/tot)</th>
									<th class="px-2 py-1 text-right font-semibold">GM Ratio</th>
									<th class="px-2 py-1 text-right font-semibold">Factor Err</th>
									<th class="px-2 py-1 text-right font-semibold">0.5–2×</th>
									<th class="px-2 py-1 text-right font-semibold">Rec. Mult</th>
									<th class="pl-2 py-1 text-right font-semibold">Confidence</th>
								</tr>
							</thead>
							<tbody>
								{#each result.zone_summaries as zs}
									<tr class="border-b border-[var(--border-hairline)]/50 last:border-b-0">
										<td class="py-1 pr-2 font-semibold">{zs.zone}</td>
										<td class="mono-num px-2 py-1 text-right">
											{zs.n_tests_in_stats} / {zs.n_tests_total}
										</td>
										<td class="mono-num px-2 py-1 text-right">{fmtRatio(zs.geom_mean_ratio)}</td>
										<td class="mono-num px-2 py-1 text-right">{fmtRatio(zs.factor_error)}</td>
										<td class="mono-num px-2 py-1 text-right">{fmtPct(zs.pct_within_2x)}</td>
										<td class="mono-num px-2 py-1 text-right font-bold">
											{fmtRatio(zs.recommended_multiplier)}
										</td>
										<td class="pl-2 py-1 text-right">
											<span
												class="rounded-sm border px-1.5 py-0.5 text-[9.5px] font-bold {confidenceBadgeClass(zs.multiplier_confidence)}"
											>
												{zs.multiplier_confidence}
											</span>
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				{:else}
					<div class="overflow-x-auto">
						<table class="w-full border-collapse text-left text-[10px]">
							<thead>
								<tr class="border-b border-[var(--border-hairline)] text-[var(--text-secondary)]">
									<th class="py-1 pr-2 font-semibold">Well</th>
									<th class="px-1.5 py-1 font-semibold">DST</th>
									<th class="px-1.5 py-1 font-semibold">Zone(s)</th>
									<th class="px-1.5 py-1 font-semibold">Method</th>
									<th class="px-1.5 py-1 font-semibold">Fluid / WC</th>
									<th class="px-1.5 py-1 text-right font-semibold">TVT ({dUnit})</th>
									<th class="px-1.5 py-1 text-right font-semibold">kh_DST ({khUnit})</th>
									<th class="px-1.5 py-1 text-right font-semibold">kh_Log ({khUnit})</th>
									<th class="px-1.5 py-1 text-right font-semibold">Core/Log</th>
									<th class="px-1.5 py-1 text-right font-semibold">DST/Log</th>
									<th class="px-1.5 py-1 text-right font-semibold">DST/Core</th>
									<th class="pl-1.5 py-1 text-right font-semibold">Conf</th>
								</tr>
							</thead>
							<tbody>
								{#each filteredTests as t}
									{@const isSel = workbench.mwKhParitySelectedTestKey === t.test_key}
									<tr
										onclick={() => selectTest(t.test_key)}
										class="cursor-pointer border-b border-[var(--border-hairline)]/50 transition-colors last:border-b-0 {isSel
											? 'bg-[var(--accent-primary)]/10'
											: 'hover:bg-[var(--bg-app)]'}"
									>
										<td class="py-1 pr-2 font-semibold">{t.well_name}</td>
										<td class="px-1.5 py-1 font-medium">{t.name ?? 'DST'}</td>
										<td class="max-w-[140px] truncate px-1.5 py-1" title={t.zone_display ?? t.zone}>
											{t.zone_display ?? t.zone}
										</td>
										<td class="px-1.5 py-1">{methodShort(t.kh_source)}</td>
										<td class="px-1.5 py-1">
											{t.fluid_type ?? 'OIL'}{t.water_cut_frac !== null
												? ` (${(t.water_cut_frac * 100).toFixed(0)}%)`
												: ''}
										</td>
										<td class="mono-num px-1.5 py-1 text-right">
											{depthFromMeters(t.gross_thickness, depthDisplay.unit).toFixed(1)}
										</td>
										<td class="mono-num px-1.5 py-1 text-right">{fmtKh(t.kh_dst)}</td>
										<td class="mono-num px-1.5 py-1 text-right">{fmtKh(t.kh_log)}</td>
										<td class="mono-num px-1.5 py-1 text-right">{fmtRatio(t.core_to_log_ratio)}</td>
										<td class="mono-num px-1.5 py-1 text-right font-bold">{fmtRatio(t.ratio)}</td>
										<td class="mono-num px-1.5 py-1 text-right">
											{fmtRatio(t.dst_to_core_ratio)}
										</td>
										<td class="pl-1.5 py-1 text-right">
											<span
												class="rounded-sm border px-1 py-0.5 text-[9px] font-bold {confidenceBadgeClass(t.confidence)}"
											>
												{t.confidence}
											</span>
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				{/if}
			</div>
		{/if}
	</div>
</div>
