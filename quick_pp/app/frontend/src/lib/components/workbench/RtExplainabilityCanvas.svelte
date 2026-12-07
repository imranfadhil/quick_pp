<script lang="ts">
	import { browser } from '$app/environment';
	import { onDestroy } from 'svelte';
	import { API_BASE, authHeaders } from '$lib/api/client';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { getRockTypeColor, getRockTypeFillRgba } from '$lib/utils/petrophysicsColors';

	interface ExplainPoint {
		well_name: string;
		depth: number;
		zone: string;
		drt: number | null;
		cpore: number;
		cperm: number;
		phie: number | null;
		phit: number | null;
		log_poro: number | null;
		excluded_reason: 'badhole' | 'poro_mismatch' | 'manual' | null;
		features: Record<string, number | null>;
	}

	interface PerRtFeatureStat {
		drt: number;
		count: number;
		valid_count: number;
		missing_pct: number;
		mean: number | null;
		std: number | null;
		min: number | null;
		q1: number | null;
		median: number | null;
		q3: number | null;
		max: number | null;
	}

	interface FeatureStat {
		feature: string;
		eta_squared: number | null;
		anova_f: number | null;
		anova_p: number | null;
		mutual_info: number | null;
		valid_count: number;
		total_active: number;
		missing_pct: number;
		per_rt: PerRtFeatureStat[];
	}

	interface ExplainPayload {
		supported: boolean;
		reason?: string;
		data_source: string;
		method?: string;
		cutoffs?: number[];
		poro_mismatch_curve?: 'PHIE' | 'PHIT';
		poro_mismatch_threshold?: number;
		exclude_badhole_core?: boolean;
		exclude_poro_mismatch?: boolean;
		labels?: number[];
		all_labels?: number[];
		features?: string[];
		ranked_features?: string[];
		feature_stats?: FeatureStat[];
		counts?: {
			total_core: number;
			active: number;
			active_labeled: number;
			excluded: number;
			excluded_badhole: number;
			excluded_poro_mismatch: number;
			excluded_manual: number;
		};
		points?: ExplainPoint[];
	}

	interface ValMisclassified {
		well_name: string;
		depth: number;
		true_drt: number;
		pred_drt: number;
	}

	const FEATURE_DISPLAY: Record<string, { label: string; unit: string }> = {
		GR: { label: 'GR', unit: 'API' },
		NPHI: { label: 'NPHI', unit: 'v/v' },
		RHOB: { label: 'RHOB', unit: 'g/cc' },
		NPHI_HC: { label: 'NPHI_HC', unit: 'v/v' },
		RHOB_HC: { label: 'RHOB_HC', unit: 'g/cc' },
		RHOB_DEN_CORR: { label: 'RHOB_DC', unit: 'g/cc' },
		NPHI_NEU_CORR: { label: 'NPHI_NC', unit: 'v/v' },
		LOG_RT: { label: 'log₁₀(RT)', unit: 'log Ω·m' },
		PEF: { label: 'PEF', unit: 'b/e' },
		VDL: { label: 'VDL', unit: 'v/v' },
		PHIT: { label: 'PHIT', unit: 'v/v' },
		VSAND: { label: 'VSAND', unit: 'v/v' },
		VSHALE: { label: 'VSHALE', unit: 'v/v' },
		VSILT: { label: 'VSILT', unit: 'v/v' },
		VCLAY: { label: 'VCLAY', unit: 'v/v' }
	};

	const DENSITY_FEATURES = new Set(['RHOB', 'RHOB_HC', 'RHOB_DEN_CORR']);

	const PLOT_CONFIG = {
		responsive: true,
		displaylogo: false,
		displayModeBar: 'hover' as const,
		modeBarButtonsToRemove: [
			'lasso2d',
			'select2d',
			'autoScale2d',
			'hoverClosestCartesian',
			'hoverCompareCartesian',
			'toggleSpikelines'
		]
	};

	type SectionFilter = 'all' | 'distributions' | 'pairwise' | 'cpore-qc' | 'table' | 'model';
	type DistChartKind = 'box' | 'violin';
	type SortMetric = 'eta' | 'mi' | 'mdi';

	let plotly = $state<any>(null);
	let loading = $state<boolean>(false);
	let errorMsg = $state<string | null>(null);
	let explainData = $state<ExplainPayload | null>(null);

	let activeSection = $state<SectionFilter>('all');
	let distKind = $state<DistChartKind>('box');
	let sortMetric = $state<SortMetric>('eta');
	let showExcluded = $state<boolean>(true);
	let showMisclassified = $state<boolean>(true);
	let showMisclassList = $state<boolean>(false);

	let pairX = $state<string>('');
	let pairY = $state<string>('');
	let invertPairY = $state<boolean>(false);

	let fetchSeq = 0;
	let debounceTimer: ReturnType<typeof setTimeout> | null = null;

	// Dynamically load Plotly on the client
	$effect(() => {
		if (!browser || plotly) return;
		let cancelled = false;
		import('plotly.js-dist-min').then((mod) => {
			if (!cancelled) plotly = mod.default || mod;
		});
		return () => {
			cancelled = true;
		};
	});

	onDestroy(() => {
		if (debounceTimer) clearTimeout(debounceTimer);
	});

	function featLabel(key: string): string {
		return FEATURE_DISPLAY[key]?.label ?? key;
	}

	function featAxisTitle(key: string): string {
		const meta = FEATURE_DISPLAY[key];
		return meta ? `${meta.label} (${meta.unit})` : key;
	}

	function rtLabel(drt: number): string {
		return drt === 0 ? 'RT 0 (NR)' : `RT ${drt}`;
	}

	function fmtVal(v: number | null | undefined, digits = 3): string {
		if (v === null || v === undefined || !Number.isFinite(v)) return '—';
		if (Math.abs(v) >= 100) return v.toFixed(1);
		if (Math.abs(v) >= 10) return v.toFixed(2);
		return v.toFixed(digits);
	}

	function fmtDepthDisp(depthMeters: number): string {
		const u = depthDisplay.unit;
		const v = depthFromMeters(depthMeters, u);
		return `${v.toFixed(2)} ${u}`;
	}

	// Svelte action that mounts/updates/resizes/purges a Plotly chart cleanly
	function plotlyChart(
		node: HTMLDivElement,
		params: { plotly: any; traces: any[]; layout: Record<string, any>; config?: any }
	) {
		let curPlotly = params.plotly;
		let ro: ResizeObserver | null = null;

		const render = (p: typeof params) => {
			curPlotly = p.plotly;
			if (!curPlotly || !node) return;
			void curPlotly
				.react(node, p.traces, p.layout, p.config ?? PLOT_CONFIG)
				.catch(() => {});
		};

		if (typeof ResizeObserver !== 'undefined') {
			ro = new ResizeObserver(() => {
				if (curPlotly && (node as any)._fullLayout) {
					void curPlotly.Plots.resize(node);
				}
			});
			ro.observe(node);
		}

		render(params);

		return {
			update(next: typeof params) {
				render(next);
			},
			destroy() {
				ro?.disconnect();
				if (curPlotly) {
					try {
						curPlotly.purge(node);
					} catch {
						// ignore
					}
				}
			}
		};
	}

	// Trained classifier diagnostics for Part 5 overlay
	let classifierDiag = $derived<Record<string, any> | null>(
		(projectData.rockTypingResult?.diagnostics?.classifier as Record<string, any> | null) ?? null
	);

	let mdiByFeature = $derived.by<Record<string, number>>(() => {
		const out: Record<string, number> = {};
		const imps: Array<{ feature: string; importance: number }> =
			classifierDiag?.feature_importances ?? [];
		for (const item of imps) {
			if (item?.feature) out[String(item.feature)] = Number(item.importance ?? 0);
		}
		return out;
	});

	let hasTrainedModel = $derived(Object.keys(mdiByFeature).length > 0);

	let valMisclassifiedList = $derived<ValMisclassified[]>(
		Array.isArray(classifierDiag?.val_misclassified) ? classifierDiag.val_misclassified : []
	);

	// Build a fast lookup of misclassified validation points by well_name -> array of {depth, true_drt, pred_drt}
	let misclassLookup = $derived.by(() => {
		const map = new Map<string, ValMisclassified[]>();
		for (const m of valMisclassifiedList) {
			const wn = String(m.well_name ?? '');
			const arr = map.get(wn) ?? [];
			arr.push(m);
			map.set(wn, arr);
		}
		return map;
	});

	function matchMisclassified(pt: ExplainPoint): ValMisclassified | null {
		const arr = misclassLookup.get(pt.well_name);
		if (!arr || arr.length === 0) return null;
		for (const m of arr) {
			if (Math.abs(Number(m.depth) - pt.depth) <= 0.025) return m;
		}
		return null;
	}

	// Fetch explainability payload whenever core/classifier configuration changes
	async function fetchExplainData() {
		if (!workbench.projectId) return;
		if (projectData.drtDataSource !== 'core') {
			explainData = {
				supported: false,
				data_source: projectData.drtDataSource,
				reason:
					'Core Explainability currently inspects core-depth datapoints (CPORE & CPERM) against input logs. Switch Target DRT Label Source to Core Data to view it.'
			};
			loading = false;
			errorMsg = null;
			return;
		}

		const seq = ++fetchSeq;
		loading = true;
		errorMsg = null;
		try {
			const sortedCutoffs = [...projectData.activeDrtCutoffs].sort((a, b) => a - b);
			const activeMinDepth =
				workbench.depthFilter?.min != null ? workbench.depthFilter.min : null;
			const activeMaxDepth =
				workbench.depthFilter?.max != null ? workbench.depthFilter.max : null;
			const activeZones = workbench.selectedZones.length > 0 ? workbench.selectedZones : null;

			const res = await fetch(
				`${API_BASE}/quick_pp/workspace/projects/${workbench.projectId}/rock_typing/explain`,
				{
					method: 'POST',
					headers: authHeaders({ 'Content-Type': 'application/json' }),
					body: JSON.stringify({
						well_names:
							projectData.selectedWellNames.length > 0 &&
							projectData.selectedWellNames.length < projectData.wells.length
								? projectData.selectedWellNames
								: null,
						method: projectData.drtMethod,
						vsh_curve: projectData.drtVshCurve,
						data_source: 'core',
						log_poro_curve: projectData.drtLogPoroCurve,
						exclude_badhole_core: projectData.drtExcludeBadholeCore,
						exclude_poro_mismatch: projectData.drtExcludePoroMismatch,
						poro_mismatch_curve: projectData.drtPoroMismatchCurve,
						poro_mismatch_threshold: projectData.drtPoroMismatchThreshold,
						cutoffs: sortedCutoffs,
						auto_find_cutoffs: false,
						use_interparticle_porosity: projectData.useInterparticlePorosity,
						lucia_vuggy_override: projectData.luciaVuggyOverride,
						phi_sec_cutoff: projectData.phiSecCutoff,
						lucia_cutoffs: [...projectData.luciaCutoffs].sort((a, b) => a - b),
						dt_matrix: projectData.dtMatrix,
						dt_fluid: projectData.dtFluid,
						include_non_reservoir: projectData.drtIncludeNonReservoir,
						non_res_phit_cutoff: projectData.drtNonResPhitCutoff,
						non_res_vsh_cutoff: projectData.drtNonResVshCutoff,
						non_res_perm_cutoff: projectData.drtNonResPermCutoff,
						selected_features: projectData.drtSelectedFeatures,
						include_pef: projectData.drtSelectedFeatures.includes('PEF'),
						include_vdl: projectData.drtSelectedFeatures.includes('VDL'),
						zones: activeZones,
						min_depth: activeMinDepth,
						max_depth: activeMaxDepth
					})
				}
			);
			if (seq !== fetchSeq) return;
			if (!res.ok) {
				const body = await res.json().catch(() => ({}));
				throw new Error(String(body?.detail ?? `Explainability request failed (${res.status})`));
			}
			const payload: ExplainPayload = await res.json();
			if (seq !== fetchSeq) return;
			explainData = payload;
		} catch (e: any) {
			if (seq !== fetchSeq) return;
			errorMsg = e?.message || 'Failed to load core explainability data';
		} finally {
			if (seq === fetchSeq) loading = false;
		}
	}

	// Reactive trigger with light debounce
	$effect(() => {
		// Track all relevant dependencies
		void workbench.projectId;
		void projectData.drtDataSource;
		void projectData.drtMethod;
		void projectData.activeDrtCutoffs.join(',');
		void projectData.drtSelectedFeatures.join(',');
		void projectData.drtVshCurve;
		void projectData.drtLogPoroCurve;
		void projectData.drtExcludeBadholeCore;
		void projectData.drtExcludePoroMismatch;
		void projectData.drtPoroMismatchCurve;
		void projectData.drtPoroMismatchThreshold;
		void projectData.coreManualExclusions.length;
		void projectData.coreManualExclusions.map((e) => `${e.well_name}:${e.depth}`).join('|');
		void projectData.drtIncludeNonReservoir;
		void projectData.drtNonResPhitCutoff;
		void projectData.drtNonResVshCutoff;
		void projectData.drtNonResPermCutoff;
		void projectData.useInterparticlePorosity;
		void projectData.luciaVuggyOverride;
		void projectData.phiSecCutoff;
		void projectData.dtMatrix;
		void projectData.dtFluid;
		void projectData.selectedWellNames.join(',');
		void workbench.selectedZones.join(',');
		void workbench.depthFilter?.min;
		void workbench.depthFilter?.max;

		if (debounceTimer) clearTimeout(debounceTimer);
		debounceTimer = setTimeout(() => {
			void fetchExplainData();
		}, 160);
	});

	// Sorted feature stats according to sortMetric
	let sortedFeatureStats = $derived.by<FeatureStat[]>(() => {
		const list = [...(explainData?.feature_stats ?? [])];
		if (sortMetric === 'mi') {
			list.sort((a, b) => (b.mutual_info ?? -1) - (a.mutual_info ?? -1));
		} else if (sortMetric === 'mdi' && hasTrainedModel) {
			list.sort((a, b) => (mdiByFeature[b.feature] ?? -1) - (mdiByFeature[a.feature] ?? -1));
		} else {
			list.sort(
				(a, b) =>
					(b.eta_squared ?? -1) - (a.eta_squared ?? -1) ||
					(b.mutual_info ?? -1) - (a.mutual_info ?? -1)
			);
		}
		return list;
	});

	// Keep pairwise X / Y defaulted to top 2 valid ranked features (or NPHI/RHOB if tied)
	$effect(() => {
		const stats = explainData?.feature_stats ?? [];
		if (stats.length === 0) return;
		const keys = stats.map((s) => s.feature);
		const validKeys = stats.filter((s) => s.valid_count >= 2).map((s) => s.feature);
		const pool = validKeys.length >= 2 ? validKeys : keys;

		const hasNphi = pool.find((k) => k === 'NPHI_HC' || k === 'NPHI');
		const hasRhob = pool.find((k) => k === 'RHOB_HC' || k === 'RHOB_DEN_CORR' || k === 'RHOB');

		const needX = !pairX || !keys.includes(pairX);
		const needY = !pairY || !keys.includes(pairY);
		if (needX || needY) {
			const topEta = stats[0]?.eta_squared ?? 0;
			let defX = pool[0] ?? '';
			let defY = pool[1] ?? pool[0] ?? '';
			if (topEta <= 0 && hasNphi && hasRhob) {
				defX = hasNphi;
				defY = hasRhob;
			}
			if (needX) pairX = defX;
			if (needY) {
				pairY = defY === pairX && pool.length > 1 ? pool.find((k) => k !== pairX) ?? defY : defY;
				invertPairY = DENSITY_FEATURES.has(pairY);
			}
		}
	});

	function handleChangePairY(nextY: string) {
		pairY = nextY;
		invertPairY = DENSITY_FEATURES.has(nextY);
	}

	function swapPairAxes() {
		const tmp = pairX;
		pairX = pairY;
		pairY = tmp;
		invertPairY = DENSITY_FEATURES.has(pairY);
	}

	let activePoints = $derived<ExplainPoint[]>(
		(explainData?.points ?? []).filter((p) => p.excluded_reason === null && p.drt !== null)
	);
	let excludedPoints = $derived<ExplainPoint[]>(
		(explainData?.points ?? []).filter((p) => p.excluded_reason !== null)
	);
	let drtLabels = $derived<number[]>(explainData?.labels ?? []);

	// Part 1: Build Plotly traces & layout for a single feature distribution card
	function buildDistPlot(fs: FeatureStat) {
		const traces: any[] = [];
		for (const lbl of drtLabels) {
			const ys: number[] = [];
			const texts: string[] = [];
			for (const p of activePoints) {
				if (p.drt !== lbl) continue;
				const v = p.features?.[fs.feature];
				if (v === null || v === undefined || !Number.isFinite(v)) continue;
				ys.push(v);
				texts.push(
					`${p.well_name} @ ${fmtDepthDisp(p.depth)}<br>${featLabel(fs.feature)}: ${fmtVal(v, 4)}<br>CPORE: ${fmtVal(p.cpore, 3)}, CPERM: ${fmtVal(p.cperm, 2)} mD`
				);
			}
			if (ys.length === 0) continue;
			const color = getRockTypeColor(lbl);
			if (distKind === 'violin') {
				traces.push({
					type: 'violin',
					name: rtLabel(lbl),
					x: ys.map(() => rtLabel(lbl)),
					y: ys,
					text: texts,
					hovertemplate: '%{text}<extra>' + rtLabel(lbl) + '</extra>',
					box: { visible: true, width: 0.25 },
					meanline: { visible: true, color: '#0f172a' },
					points: 'outliers',
					line: { color, width: 1.2 },
					fillcolor: getRockTypeFillRgba(lbl, 0.35),
					marker: { color, size: 3.5, opacity: 0.75 },
					showlegend: false
				});
			} else {
				traces.push({
					type: 'box',
					name: rtLabel(lbl),
					x: ys.map(() => rtLabel(lbl)),
					y: ys,
					text: texts,
					hovertemplate: '%{text}<extra>' + rtLabel(lbl) + '</extra>',
					boxpoints: 'all',
					jitter: 0.35,
					pointpos: 0,
					boxmean: true,
					line: { color, width: 1.2 },
					fillcolor: getRockTypeFillRgba(lbl, 0.28),
					marker: { color, size: 3.2, opacity: 0.65 },
					showlegend: false
				});
			}
		}

		const layout: Record<string, any> = {
			margin: { l: 44, r: 8, t: 8, b: 28 },
			paper_bgcolor: 'transparent',
			plot_bgcolor: '#ffffff',
			font: { family: 'Inter, system-ui, sans-serif', size: 9, color: '#334155' },
			xaxis: {
				showgrid: false,
				tickfont: { size: 8.5 },
				fixedrange: false
			},
			yaxis: {
				title: { text: featAxisTitle(fs.feature), font: { size: 8.5 } },
				gridcolor: '#f1f5f9',
				zerolinecolor: '#e2e8f0',
				autorange: DENSITY_FEATURES.has(fs.feature) ? 'reversed' : true,
				tickfont: { size: 8.5 }
			},
			hovermode: 'closest'
		};

		return { traces, layout };
	}

	// Helper to build excluded reason overlay traces on any 2D scatter
	function buildExcludedScatterTraces(
		getX: (p: ExplainPoint) => number | null,
		getY: (p: ExplainPoint) => number | null,
		xLbl: string,
		yLbl: string
	) {
		if (!showExcluded || excludedPoints.length === 0) return [];
		const groups: Array<{
			reason: 'badhole' | 'poro_mismatch' | 'manual';
			name: string;
			symbol: string;
			color: string;
		}> = [
			{ reason: 'badhole', name: 'Excl: Badhole', symbol: 'circle-open', color: '#64748b' },
			{
				reason: 'poro_mismatch',
				name: 'Excl: Φ Mismatch',
				symbol: 'triangle-up-open',
				color: '#d97706'
			},
			{ reason: 'manual', name: 'Excl: Manual', symbol: 'square-open', color: '#475569' }
		];

		const out: any[] = [];
		for (const g of groups) {
			const xs: number[] = [];
			const ys: number[] = [];
			const texts: string[] = [];
			for (const p of excludedPoints) {
				if (p.excluded_reason !== g.reason) continue;
				const xv = getX(p);
				const yv = getY(p);
				if (xv === null || yv === null || !Number.isFinite(xv) || !Number.isFinite(yv)) continue;
				xs.push(xv);
				ys.push(yv);
				texts.push(
					`<b>${g.name}</b><br>${p.well_name} @ ${fmtDepthDisp(p.depth)} (${p.zone})<br>` +
						`${xLbl}: ${fmtVal(xv, 4)} · ${yLbl}: ${fmtVal(yv, 4)}<br>` +
						`CPORE: ${fmtVal(p.cpore, 3)}, CPERM: ${fmtVal(p.cperm, 2)} mD` +
						(p.drt !== null ? `<br>Unfiltered DRT: ${rtLabel(p.drt)}` : '')
				);
			}
			if (xs.length > 0) {
				out.push({
					type: 'scatter',
					mode: 'markers',
					name: `${g.name} (${xs.length})`,
					x: xs,
					y: ys,
					text: texts,
					hovertemplate: '%{text}<extra></extra>',
					marker: {
						symbol: g.symbol,
						size: 7,
						color: g.color,
						line: { width: 1.5, color: g.color },
						opacity: 0.8
					}
				});
			}
		}
		return out;
	}

	// Helper to build held-out misclassified overlay trace on any 2D scatter
	function buildMisclassifiedScatterTrace(
		getX: (p: ExplainPoint) => number | null,
		getY: (p: ExplainPoint) => number | null,
		xLbl: string,
		yLbl: string
	) {
		if (!showMisclassified || valMisclassifiedList.length === 0) return null;
		const xs: number[] = [];
		const ys: number[] = [];
		const texts: string[] = [];
		for (const p of activePoints) {
			const m = matchMisclassified(p);
			if (!m) continue;
			const xv = getX(p);
			const yv = getY(p);
			if (xv === null || yv === null || !Number.isFinite(xv) || !Number.isFinite(yv)) continue;
			xs.push(xv);
			ys.push(yv);
			texts.push(
				`<b>Held-out Misclassified</b><br>${p.well_name} @ ${fmtDepthDisp(p.depth)}<br>` +
					`True: <b>${rtLabel(m.true_drt)}</b> → Pred: <b>${rtLabel(m.pred_drt)}</b><br>` +
					`${xLbl}: ${fmtVal(xv, 4)} · ${yLbl}: ${fmtVal(yv, 4)}`
			);
		}
		if (xs.length === 0) return null;
		return {
			type: 'scatter',
			mode: 'markers',
			name: `Val Misclassified (${xs.length})`,
			x: xs,
			y: ys,
			text: texts,
			hovertemplate: '%{text}<extra></extra>',
			marker: {
				symbol: 'x-thin',
				size: 10,
				color: '#dc2626',
				line: { width: 2, color: '#dc2626' }
			}
		};
	}

	// Part 2: Pairwise scatter plot
	let pairwisePlot = $derived.by(() => {
		const traces: any[] = [];
		if (pairX && pairY && explainData?.supported) {
			for (const lbl of drtLabels) {
				const xs: number[] = [];
				const ys: number[] = [];
				const texts: string[] = [];
				for (const p of activePoints) {
					if (p.drt !== lbl) continue;
					const xv = p.features?.[pairX];
					const yv = p.features?.[pairY];
					if (
						xv === null ||
						xv === undefined ||
						yv === null ||
						yv === undefined ||
						!Number.isFinite(xv) ||
						!Number.isFinite(yv)
					) {
						continue;
					}
					xs.push(xv);
					ys.push(yv);
					texts.push(
						`<b>${rtLabel(lbl)}</b> · ${p.well_name} @ ${fmtDepthDisp(p.depth)} (${p.zone})<br>` +
							`${featLabel(pairX)}: ${fmtVal(xv, 4)} · ${featLabel(pairY)}: ${fmtVal(yv, 4)}<br>` +
							`CPORE: ${fmtVal(p.cpore, 3)} v/v · CPERM: ${fmtVal(p.cperm, 2)} mD`
					);
				}
				if (xs.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `${rtLabel(lbl)} (${xs.length})`,
						x: xs,
						y: ys,
						text: texts,
						hovertemplate: '%{text}<extra></extra>',
						marker: {
							size: 6.5,
							color: getRockTypeColor(lbl),
							opacity: 0.85,
							line: { width: 0.6, color: '#ffffff' }
						}
					});
				}
			}

			traces.push(
				...buildExcludedScatterTraces(
					(p) => p.features?.[pairX] ?? null,
					(p) => p.features?.[pairY] ?? null,
					featLabel(pairX),
					featLabel(pairY)
				)
			);

			const mcTrace = buildMisclassifiedScatterTrace(
				(p) => p.features?.[pairX] ?? null,
				(p) => p.features?.[pairY] ?? null,
				featLabel(pairX),
				featLabel(pairY)
			);
			if (mcTrace) traces.push(mcTrace);
		}

		const layout: Record<string, any> = {
			margin: { l: 48, r: 12, t: 10, b: 36 },
			paper_bgcolor: 'transparent',
			plot_bgcolor: '#ffffff',
			font: { family: 'Inter, system-ui, sans-serif', size: 9.5, color: '#334155' },
			xaxis: {
				title: { text: featAxisTitle(pairX), font: { size: 9.5 } },
				gridcolor: '#f1f5f9',
				zerolinecolor: '#e2e8f0'
			},
			yaxis: {
				title: { text: featAxisTitle(pairY), font: { size: 9.5 } },
				gridcolor: '#f1f5f9',
				zerolinecolor: '#e2e8f0',
				autorange: invertPairY ? 'reversed' : true
			},
			legend: {
				orientation: 'h',
				y: -0.22,
				x: 0,
				font: { size: 8.5 },
				bgcolor: 'rgba(255,255,255,0.8)'
			},
			hovermode: 'closest'
		};

		return { traces, layout };
	});

	// Part 3: CPORE vs Log Porosity (PHIE / PHIT) sanity strip + mismatch threshold band
	let cporeSanityMetrics = $derived.by(() => {
		const pts = explainData?.points ?? [];
		const curve = projectData.drtPoroMismatchCurve;
		const thr = Math.max(0, Number(projectData.drtPoroMismatchThreshold ?? 0.05));
		const getLogPhi = (p: ExplainPoint) => (curve === 'PHIT' ? p.phit : p.phie);

		let nAll = 0;
		let nWithin = 0;
		let sqErrSum = 0;
		let biasSum = 0;
		for (const p of pts) {
			const lp = getLogPhi(p);
			if (lp === null || !Number.isFinite(lp) || !Number.isFinite(p.cpore)) continue;
			nAll++;
			const diff = p.cpore - lp;
			sqErrSum += diff * diff;
			biasSum += diff;
			if (Math.abs(diff) <= thr) nWithin++;
		}
		return {
			count: nAll,
			withinPct: nAll > 0 ? (100 * nWithin) / nAll : null,
			outsideCount: nAll - nWithin,
			rmse: nAll > 0 ? Math.sqrt(sqErrSum / nAll) : null,
			bias: nAll > 0 ? biasSum / nAll : null
		};
	});

	let cporeQcPlot = $derived.by(() => {
		const curve = projectData.drtPoroMismatchCurve;
		const thr = Math.max(0, Number(projectData.drtPoroMismatchThreshold ?? 0.05));
		const getLogPhi = (p: ExplainPoint) => (curve === 'PHIT' ? p.phit : p.phie);
		const traces: any[] = [];

		let maxPhi = 0.4;
		for (const p of explainData?.points ?? []) {
			const lp = getLogPhi(p);
			if (lp !== null && Number.isFinite(lp) && lp > maxPhi) maxPhi = lp;
			if (Number.isFinite(p.cpore) && p.cpore > maxPhi) maxPhi = p.cpore;
		}
		const axisMax = Math.min(0.65, Math.ceil((maxPhi + 0.03) * 20) / 20);

		// Shaded mismatch tolerance band (y = x ± thr)
		if (thr > 0) {
			const xBand = [0, axisMax, axisMax, 0];
			const yBand = [
				Math.min(axisMax, thr),
				Math.min(axisMax, axisMax + thr),
				Math.max(0, axisMax - thr),
				0
			];
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `±${thr.toFixed(2)} v/v band`,
				x: xBand,
				y: yBand,
				fill: 'toself',
				fillcolor: 'rgba(16, 185, 129, 0.10)',
				line: { color: 'rgba(16, 185, 129, 0.45)', width: 1, dash: 'dot' },
				hoverinfo: 'skip'
			});
		}

		// 1:1 Unity line
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: '1:1 Line',
			x: [0, axisMax],
			y: [0, axisMax],
			line: { color: '#475569', width: 1.2, dash: 'dash' },
			hoverinfo: 'skip'
		});

		for (const lbl of drtLabels) {
			const xs: number[] = [];
			const ys: number[] = [];
			const texts: string[] = [];
			for (const p of activePoints) {
				if (p.drt !== lbl) continue;
				const lp = getLogPhi(p);
				if (lp === null || !Number.isFinite(lp)) continue;
				xs.push(lp);
				ys.push(p.cpore);
				const diff = p.cpore - lp;
				texts.push(
					`<b>${rtLabel(lbl)}</b> · ${p.well_name} @ ${fmtDepthDisp(p.depth)}<br>` +
						`${curve}: ${fmtVal(lp, 4)} · CPORE: ${fmtVal(p.cpore, 4)}<br>` +
						`Δ(CPORE−${curve}): ${diff >= 0 ? '+' : ''}${diff.toFixed(4)} v/v`
				);
			}
			if (xs.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `${rtLabel(lbl)} (${xs.length})`,
					x: xs,
					y: ys,
					text: texts,
					hovertemplate: '%{text}<extra></extra>',
					marker: {
						size: 6,
						color: getRockTypeColor(lbl),
						opacity: 0.85,
						line: { width: 0.5, color: '#ffffff' }
					}
				});
			}
		}

		traces.push(...buildExcludedScatterTraces(getLogPhi, (p) => p.cpore, curve, 'CPORE'));

		const mcTrace = buildMisclassifiedScatterTrace(getLogPhi, (p) => p.cpore, curve, 'CPORE');
		if (mcTrace) traces.push(mcTrace);

		const layout: Record<string, any> = {
			margin: { l: 48, r: 12, t: 10, b: 36 },
			paper_bgcolor: 'transparent',
			plot_bgcolor: '#ffffff',
			font: { family: 'Inter, system-ui, sans-serif', size: 9.5, color: '#334155' },
			xaxis: {
				title: { text: `${curve} (v/v)`, font: { size: 9.5 } },
				range: [0, axisMax],
				gridcolor: '#f1f5f9'
			},
			yaxis: {
				title: { text: 'CPORE (v/v)', font: { size: 9.5 } },
				range: [0, axisMax],
				gridcolor: '#f1f5f9'
			},
			legend: {
				orientation: 'h',
				y: -0.24,
				x: 0,
				font: { size: 8.5 }
			},
			hovermode: 'closest'
		};

		return { traces, layout };
	});

	// Part 5: Raw Discriminability (eta^2) vs Trained Model Feature Importance (MDI)
	let rankVsMdiAnalysis = $derived.by(() => {
		const stats = explainData?.feature_stats ?? [];
		if (!hasTrainedModel || stats.length === 0) {
			return { rows: [], collinearFlags: [] as string[], plot: null };
		}

		// Rank by eta_squared and by MDI
		const etaOrdered = [...stats].sort((a, b) => (b.eta_squared ?? -1) - (a.eta_squared ?? -1));
		const etaRankMap = new Map<string, number>();
		etaOrdered.forEach((s, i) => etaRankMap.set(s.feature, i + 1));

		const mdiOrdered = [...stats].sort(
			(a, b) => (mdiByFeature[b.feature] ?? -1) - (mdiByFeature[a.feature] ?? -1)
		);
		const mdiRankMap = new Map<string, number>();
		mdiOrdered.forEach((s, i) => mdiRankMap.set(s.feature, i + 1));

		const maxEta = Math.max(0.0001, ...stats.map((s) => s.eta_squared ?? 0));
		const maxMdi = Math.max(0.0001, ...stats.map((s) => mdiByFeature[s.feature] ?? 0));

		const collinearFlags: string[] = [];
		const rows = etaOrdered.map((s) => {
			const eta = s.eta_squared ?? 0;
			const mdi = mdiByFeature[s.feature] ?? null;
			const eRank = etaRankMap.get(s.feature) ?? 0;
			const mRank = mdiRankMap.get(s.feature) ?? 0;
			const isCollinearSuspect =
				mdi !== null && eta >= 0.2 && (mdi < 0.05 || (eta / maxEta >= 0.6 && mdi / maxMdi <= 0.25));
			if (isCollinearSuspect) collinearFlags.push(s.feature);
			return {
				feature: s.feature,
				eta,
				mi: s.mutual_info ?? 0,
				mdi,
				eRank,
				mRank,
				isCollinearSuspect
			};
		});

		const rev = [...rows].reverse();
		const yLabels = rev.map((r) => featLabel(r.feature));
		const traces = [
			{
				type: 'bar',
				orientation: 'h',
				name: 'Raw Discriminability (η²)',
				y: yLabels,
				x: rev.map((r) => r.eta),
				marker: { color: '#0284c7' },
				hovertemplate: '%{y}<br>Raw η²: %{x:.3f}<extra></extra>'
			},
			{
				type: 'bar',
				orientation: 'h',
				name: 'Model Importance (MDI)',
				y: yLabels,
				x: rev.map((r) => r.mdi ?? 0),
				marker: { color: '#7c3aed' },
				hovertemplate: '%{y}<br>Model MDI: %{x:.1%}<extra></extra>'
			}
		];

		const layout: Record<string, any> = {
			barmode: 'group',
			margin: { l: 68, r: 12, t: 8, b: 32 },
			paper_bgcolor: 'transparent',
			plot_bgcolor: '#ffffff',
			font: { family: 'Inter, system-ui, sans-serif', size: 9, color: '#334155' },
			xaxis: {
				title: { text: 'Score (0 – 1)', font: { size: 9 } },
				range: [0, Math.min(1, Math.max(maxEta, maxMdi) * 1.15 + 0.05)],
				gridcolor: '#f1f5f9'
			},
			yaxis: { automargin: true, tickfont: { size: 9 } },
			legend: { orientation: 'h', y: -0.25, x: 0, font: { size: 8.5 } }
		};

		return { rows, collinearFlags, plot: { traces, layout } };
	});

	function isFeatureCollinear(feature: string): boolean {
		return rankVsMdiAnalysis.collinearFlags.includes(feature);
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)] text-[var(--text-primary)]">
	<!-- Top Toolbar & Section Switcher -->
	<div
		class="shrink-0 space-y-1 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)]/70 px-2 py-1.5"
	>
		<div class="flex flex-wrap items-center justify-between gap-1.5">
			<div class="flex flex-wrap items-center gap-1">
				{#each [['all', 'All'], ['distributions', '1. Dist'], ['pairwise', '2. Pairwise'], ['cpore-qc', '3. Φ QC'], ['table', '4. Table'], ['model', '5. Rank vs MDI']] as [secKey, secLbl]}
					<button
						type="button"
						onclick={() => (activeSection = secKey as SectionFilter)}
						class="h-5 rounded-xs border px-1.5 text-[9.5px] font-medium transition-colors {activeSection ===
						secKey
							? 'border-slate-800 bg-slate-800 text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{secLbl}
					</button>
				{/each}
			</div>

			<div class="flex items-center gap-2 text-[9.5px]">
				<label
					class="flex cursor-pointer items-center gap-1 text-[var(--text-secondary)]"
					title="Overlay excluded core points (badhole, porosity mismatch, manual) as hollow markers"
				>
					<input type="checkbox" bind:checked={showExcluded} class="h-3 w-3" />
					Excluded
				</label>
				{#if valMisclassifiedList.length > 0}
					<label
						class="flex cursor-pointer items-center gap-1 font-medium text-red-700"
						title="Overlay held-out validation misclassifications from the latest trained classifier"
					>
						<input type="checkbox" bind:checked={showMisclassified} class="h-3 w-3" />
						Misclf ({valMisclassifiedList.length})
					</label>
				{/if}
				<button
					type="button"
					onclick={() => void fetchExplainData()}
					disabled={loading}
					class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
					title="Refresh core explainability statistics"
				>
					{loading ? '…' : '↻'}
				</button>
			</div>
		</div>

		{#if explainData?.supported && explainData.counts}
			{@const c = explainData.counts}
			<div
				class="mono-num flex flex-wrap items-center justify-between gap-1 text-[9px] text-[var(--text-muted)]"
			>
				<span>
					Core: <strong class="text-[var(--text-primary)]">{c.active_labeled}</strong> active /
					{c.total_core} total · <strong>{drtLabels.length}</strong> DRTs ({(
						explainData.method ?? projectData.drtMethod
					).toUpperCase()})
				</span>
				{#if c.excluded > 0}
					<span class="rounded-xs bg-amber-50 px-1.5 py-0.5 text-amber-900 ring-1 ring-amber-200/80">
						{c.excluded} excluded ({c.excluded_badhole} BH · {c.excluded_poro_mismatch} Φ ·
						{c.excluded_manual} man)
					</span>
				{/if}
			</div>
		{/if}
	</div>

	<!-- Body -->
	<div class="min-h-0 flex-1 overflow-y-auto p-2">
		{#if projectData.drtDataSource !== 'core' || (explainData && !explainData.supported)}
			<div
				class="flex h-full flex-col items-center justify-center gap-2 rounded-xs border border-amber-200 bg-amber-50/70 p-4 text-center"
			>
				<div class="text-xs font-semibold text-amber-950">Core Data Source Required</div>
				<p class="max-w-md text-[10.5px] text-amber-900">
					{explainData?.reason ??
						'Core Explainability visualizes the raw relationship between input log curves, core datapoints (CPORE & CPERM), exclusions, and target DRT labels.'}
				</p>
				<button
					type="button"
					onclick={() => (projectData.drtDataSource = 'core')}
					class="mt-1 rounded-xs bg-blue-600 px-2.5 py-1 text-[10.5px] font-semibold text-white hover:bg-blue-700"
				>
					Switch Target Label Source to Core Data
				</button>
			</div>
		{:else if errorMsg}
			<div class="rounded-xs border border-red-200 bg-red-50 p-3 text-[10.5px] text-red-800">
				<strong>Explainability unavailable:</strong> {errorMsg}
			</div>
		{:else if loading && !explainData}
			<div class="flex h-40 items-center justify-center text-[11px] text-[var(--text-muted)]">
				Computing core-to-log explainability diagnostics…
			</div>
		{:else if explainData?.supported}
			<div class="space-y-3">
				<!-- SECTION 1: Feature vs. RT Distributions -->
				{#if activeSection === 'all' || activeSection === 'distributions'}
					<section class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2">
						<div class="mb-1.5 flex flex-wrap items-center justify-between gap-1.5">
							<div>
								<h3 class="text-[10.5px] font-semibold text-[var(--text-primary)]">
									1. Input Feature Distributions by Target RT
								</h3>
								<p class="text-[9px] text-[var(--text-muted)]">
									Ranked by raw discriminability (η² = variance explained by RT; MI = mutual
									information). Clean box separation indicates strong signal.
								</p>
							</div>
							<div class="flex items-center gap-1 text-[9px]">
								<span class="text-[var(--text-muted)]">Sort:</span>
								{#each [['eta', 'η²'], ['mi', 'MI'], ...(hasTrainedModel ? [['mdi', 'MDI']] : [])] as [sKey, sLbl]}
									<button
										type="button"
										onclick={() => (sortMetric = sKey as SortMetric)}
										class="h-5 rounded-xs border px-1.5 font-mono font-semibold {sortMetric === sKey
											? 'border-blue-600 bg-blue-600 text-white'
											: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
									>
										{sLbl}
									</button>
								{/each}
								<div
									class="ml-1 flex overflow-hidden rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
								>
									{#each [['box', 'Box'], ['violin', 'Violin']] as [kKey, kLbl]}
										<button
											type="button"
											onclick={() => (distKind = kKey as DistChartKind)}
											class="h-5 px-1.5 font-medium {distKind === kKey
												? 'bg-slate-800 text-white'
												: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
										>
											{kLbl}
										</button>
									{/each}
								</div>
							</div>
						</div>

						{#if sortedFeatureStats.length === 0}
							<div class="p-3 text-center text-[10px] text-[var(--text-muted)]">
								No input features selected.
							</div>
						{:else}
							<div class="grid grid-cols-1 gap-2 xl:grid-cols-2">
								{#each sortedFeatureStats as fs, idx (fs.feature)}
									{@const distPlot = buildDistPlot(fs)}
									{@const mdiVal = mdiByFeature[fs.feature]}
									<div
										class="flex flex-col rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
									>
										<div
											class="flex flex-wrap items-center justify-between gap-1 border-b border-[var(--border-hairline)] bg-slate-50/80 px-2 py-1 text-[9.5px]"
										>
											<div class="flex items-center gap-1.5">
												<span class="mono-num text-[8.5px] font-bold text-slate-400"
													>#{idx + 1}</span
												>
												<span class="font-mono font-bold text-slate-900"
													>{featLabel(fs.feature)}</span
												>
												{#if fs.missing_pct > 0}
													<span
														class="mono-num rounded-xs px-1 py-0.2 text-[8px] font-semibold {fs.missing_pct >=
														20
															? 'bg-amber-100 text-amber-900'
															: 'bg-slate-200/80 text-slate-700'}"
														title="{fs.total_active - fs.valid_count} of {fs.total_active} active core points lack {fs.feature} (median-imputed during training)"
													>
														{fs.missing_pct.toFixed(0)}% NaN
													</span>
												{/if}
												{#if isFeatureCollinear(fs.feature)}
													<span
														class="rounded-xs bg-purple-100 px-1 py-0.2 text-[8px] font-semibold text-purple-800"
														title="High raw separation (η²) but low trained model importance (MDI) — likely correlated with another selected input curve"
													>
														Collinear?
													</span>
												{/if}
											</div>
											<div class="mono-num flex items-center gap-1.5 text-[8.5px]">
												<span
													class="rounded-xs bg-sky-50 px-1 text-sky-900 ring-1 ring-sky-200/70"
													title="Eta-squared: fraction of feature variance explained by RT groups (0–1)"
												>
													η² {fs.eta_squared !== null ? fs.eta_squared.toFixed(2) : '—'}
												</span>
												<span
													class="text-slate-600"
													title="Mutual Information with target RT (nats)"
												>
													MI {fs.mutual_info !== null ? fs.mutual_info.toFixed(2) : '—'}
												</span>
												{#if fs.anova_f !== null}
													<span class="text-slate-500" title="One-way ANOVA F-statistic">
														F {fs.anova_f >= 100 ? fs.anova_f.toFixed(0) : fs.anova_f.toFixed(1)}
													</span>
												{/if}
												{#if mdiVal !== undefined}
													<span
														class="rounded-xs bg-violet-50 px-1 font-semibold text-violet-900 ring-1 ring-violet-200/80"
														title="Trained model MDI feature importance"
													>
														MDI {(mdiVal * 100).toFixed(1)}%
													</span>
												{/if}
											</div>
										</div>
										{#if fs.valid_count === 0}
											<div
												class="flex h-[160px] items-center justify-center text-[10px] text-[var(--text-muted)]"
											>
												No valid {featLabel(fs.feature)} values at active core depths
											</div>
										{:else}
											<div
												class="h-[185px] w-full"
												use:plotlyChart={{
													plotly,
													traces: distPlot.traces,
													layout: distPlot.layout
												}}
											></div>
										{/if}
									</div>
								{/each}
							</div>
						{/if}
					</section>
				{/if}

				<!-- SECTION 2: Pairwise Crossplot with RT Colouring -->
				{#if activeSection === 'all' || activeSection === 'pairwise'}
					<section class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2">
						<div class="mb-1.5 flex flex-wrap items-center justify-between gap-1.5">
							<div>
								<h3 class="text-[10.5px] font-semibold text-[var(--text-primary)]">
									2. Pairwise Input Feature Crossplot (Core Depths)
								</h3>
								<p class="text-[9px] text-[var(--text-muted)]">
									Defaults to top-ranked curves. Hollow markers show excluded core points; red ×
									marks held-out misclassifications.
								</p>
							</div>
							<div class="flex flex-wrap items-center gap-1 text-[9.5px]">
								<span class="text-[var(--text-muted)]">X:</span>
								<select
									bind:value={pairX}
									class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 font-mono text-[9.5px]"
								>
									{#each sortedFeatureStats as fs}
										<option value={fs.feature}>{featLabel(fs.feature)}</option>
									{/each}
								</select>
								<button
									type="button"
									onclick={swapPairAxes}
									class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[9.5px] hover:bg-slate-100"
									title="Swap X and Y axes"
								>
									⇄
								</button>
								<span class="text-[var(--text-muted)]">Y:</span>
								<select
									value={pairY}
									onchange={(e) => handleChangePairY((e.currentTarget as HTMLSelectElement).value)}
									class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 font-mono text-[9.5px]"
								>
									{#each sortedFeatureStats as fs}
										<option value={fs.feature}>{featLabel(fs.feature)}</option>
									{/each}
								</select>
								<label class="ml-1 flex cursor-pointer items-center gap-1 text-[9px] text-slate-600">
									<input type="checkbox" bind:checked={invertPairY} class="h-3 w-3" />
									Invert Y
								</label>
							</div>
						</div>
						<div
							class="h-[290px] w-full rounded-xs border border-[var(--border-hairline)] bg-white"
							use:plotlyChart={{
								plotly,
								traces: pairwisePlot.traces,
								layout: pairwisePlot.layout
							}}
						></div>
					</section>
				{/if}

				<!-- SECTION 3: Core vs. Log Porosity Sanity Strip -->
				{#if activeSection === 'all' || activeSection === 'cpore-qc'}
					<section class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2">
						<div class="mb-1.5 flex flex-wrap items-center justify-between gap-1.5">
							<div>
								<h3 class="text-[10.5px] font-semibold text-[var(--text-primary)]">
									3. Core vs. Log Porosity Sanity Strip (CPORE vs. {projectData.drtPoroMismatchCurve})
								</h3>
								<p class="text-[9px] text-[var(--text-muted)]">
									Shaded band shows ±{Number(projectData.drtPoroMismatchThreshold).toFixed(2)} v/v
									mismatch filter threshold.
								</p>
							</div>
							<div class="mono-num flex flex-wrap items-center gap-2 text-[9px]">
								{#if cporeSanityMetrics.count > 0}
									<span>
										Within band:
										<strong class="text-emerald-700"
											>{cporeSanityMetrics.withinPct?.toFixed(0)}%</strong
										>
										({cporeSanityMetrics.outsideCount} outside)
									</span>
									<span>RMSE: <strong>{fmtVal(cporeSanityMetrics.rmse, 4)}</strong></span>
									<span>
										Bias:
										<strong
											>{cporeSanityMetrics.bias !== null && cporeSanityMetrics.bias >= 0
												? '+'
												: ''}{fmtVal(cporeSanityMetrics.bias, 4)}</strong
										>
									</span>
								{/if}
								<select
									bind:value={projectData.drtPoroMismatchCurve}
									class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 font-mono text-[9px]"
									title="Log porosity curve compared against CPORE"
								>
									<option value="PHIE">PHIE</option>
									<option value="PHIT">PHIT</option>
								</select>
							</div>
						</div>
						<div
							class="h-[265px] w-full rounded-xs border border-[var(--border-hairline)] bg-white"
							use:plotlyChart={{
								plotly,
								traces: cporeQcPlot.traces,
								layout: cporeQcPlot.layout
							}}
						></div>
					</section>
				{/if}

				<!-- SECTION 4: Per-RT Feature Summary Table -->
				{#if activeSection === 'all' || activeSection === 'table'}
					<section class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2">
						<div class="mb-1.5 flex items-center justify-between">
							<div>
								<h3 class="text-[10.5px] font-semibold text-[var(--text-primary)]">
									4. Per-RT Feature Summary (Mean ± Std &amp; Missingness)
								</h3>
								<p class="text-[9px] text-[var(--text-muted)]">
									Computed on active non-excluded core points. Hover any cell for median [Q1–Q3] and
									min–max. Missing values are median-imputed at training.
								</p>
							</div>
						</div>
						<div class="overflow-x-auto rounded-xs border border-[var(--border-hairline)] bg-white">
							<table class="mono-num w-full border-collapse text-left text-[9px]">
								<thead>
									<tr class="border-b border-[var(--border-hairline)] bg-slate-50 text-slate-700">
										<th class="px-1.5 py-1 font-semibold">Feature</th>
										<th class="px-1.5 py-1 text-right font-semibold" title="Variance explained by RT"
											>η²</th
										>
										<th class="px-1.5 py-1 text-right font-semibold" title="Mutual information"
											>MI</th
										>
										<th class="px-1.5 py-1 text-right font-semibold" title="Missing values %"
											>Miss%</th
										>
										{#if hasTrainedModel}
											<th
												class="px-1.5 py-1 text-right font-semibold text-violet-800"
												title="Trained classifier MDI importance">MDI%</th
											>
										{/if}
										{#each drtLabels as lbl}
											{@const rtCount = activePoints.filter((p) => p.drt === lbl).length}
											<th class="px-1.5 py-1 text-right font-semibold whitespace-nowrap">
												<span class="inline-flex items-center gap-1">
													<span
														class="inline-block h-2 w-2 rounded-full"
														style="background: {getRockTypeColor(lbl)};"
													></span>
													{rtLabel(lbl)}
													<span class="font-normal text-slate-400">({rtCount})</span>
												</span>
											</th>
										{/each}
									</tr>
								</thead>
								<tbody>
									{#each sortedFeatureStats as fs (fs.feature)}
										{@const mdiVal = mdiByFeature[fs.feature]}
										<tr
											class="border-b border-slate-100 last:border-b-0 hover:bg-slate-50/70"
										>
											<td class="px-1.5 py-1 font-semibold text-slate-900">
												{featLabel(fs.feature)}
											</td>
											<td class="px-1.5 py-1 text-right font-semibold text-sky-900">
												{fs.eta_squared !== null ? fs.eta_squared.toFixed(2) : '—'}
											</td>
											<td class="px-1.5 py-1 text-right text-slate-700">
												{fs.mutual_info !== null ? fs.mutual_info.toFixed(2) : '—'}
											</td>
											<td
												class="px-1.5 py-1 text-right {fs.missing_pct >= 15
													? 'bg-amber-50 font-semibold text-amber-900'
													: 'text-slate-600'}"
											>
												{fs.missing_pct.toFixed(0)}%
											</td>
											{#if hasTrainedModel}
												<td class="px-1.5 py-1 text-right font-semibold text-violet-800">
													{mdiVal !== undefined ? `${(mdiVal * 100).toFixed(1)}%` : '—'}
												</td>
											{/if}
											{#each drtLabels as lbl}
												{@const cell = fs.per_rt.find((r) => r.drt === lbl)}
												<td
													class="px-1.5 py-1 text-right whitespace-nowrap text-slate-700"
													title={cell && cell.valid_count > 0
														? `${rtLabel(lbl)} · ${featLabel(fs.feature)}\nValid: ${cell.valid_count}/${cell.count} (${cell.missing_pct}% missing)\nMedian: ${fmtVal(cell.median, 4)} [Q1 ${fmtVal(cell.q1, 4)} – Q3 ${fmtVal(cell.q3, 4)}]\nRange: ${fmtVal(cell.min, 4)} – ${fmtVal(cell.max, 4)}`
														: `No valid ${featLabel(fs.feature)} values in ${rtLabel(lbl)}`}
												>
													{#if cell && cell.valid_count > 0}
														{fmtVal(cell.mean, 3)}
														<span class="text-slate-400">±{fmtVal(cell.std, 2)}</span>
													{:else}
														<span class="text-slate-300">—</span>
													{/if}
												</td>
											{/each}
										</tr>
									{/each}
								</tbody>
							</table>
						</div>
					</section>
				{/if}

				<!-- SECTION 5: Post-Training Overlay — Raw Rank vs. Model MDI & Validation Errors -->
				{#if activeSection === 'all' || activeSection === 'model'}
					<section class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2">
						<div class="mb-1.5 flex flex-wrap items-center justify-between gap-1.5">
							<div>
								<h3 class="text-[10.5px] font-semibold text-[var(--text-primary)]">
									5. Raw Discriminability vs. Trained Model Importance (Post-Training)
								</h3>
								<p class="text-[9px] text-[var(--text-muted)]">
									High raw η² paired with low model MDI usually indicates feature collinearity
									(another correlated curve absorbed the split gain).
								</p>
							</div>
							{#if classifierDiag?.metrics?.accuracy !== undefined}
								<span
									class="mono-num rounded-xs bg-emerald-50 px-1.5 py-0.5 text-[9px] font-semibold text-emerald-800 ring-1 ring-emerald-200"
								>
									Val Acc {(Number(classifierDiag.metrics.accuracy) * 100).toFixed(1)}% ·
									{valMisclassifiedList.length}/{classifierDiag.metrics.val_samples ?? '?'} errors
								</span>
							{/if}
						</div>

						{#if !hasTrainedModel}
							<div
								class="rounded-xs border border-dashed border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 text-center text-[10px] text-[var(--text-muted)]"
							>
								Train &amp; Validate the RT Classifier in the left panel to overlay held-out
								misclassified core points (red ×) on the scatter plots and compare raw
								discriminability (η²) against model MDI importance here.
							</div>
						{:else}
							{#if rankVsMdiAnalysis.collinearFlags.length > 0}
								<div
									class="mb-1.5 rounded-xs border border-purple-200 bg-purple-50/80 px-2 py-1 text-[9.5px] text-purple-950"
								>
									<strong>Collinearity hint:</strong>
									{rankVsMdiAnalysis.collinearFlags.map((f) => featLabel(f)).join(', ')} show strong
									raw RT separation (η²) but low tree split importance (MDI), suggesting overlap
									with another selected input curve.
								</div>
							{/if}

							{#if rankVsMdiAnalysis.plot}
								<div
									class="w-full rounded-xs border border-[var(--border-hairline)] bg-white"
									style="height: {Math.max(175, rankVsMdiAnalysis.rows.length * 26 + 56)}px;"
									use:plotlyChart={{
										plotly,
										traces: rankVsMdiAnalysis.plot.traces,
										layout: rankVsMdiAnalysis.plot.layout
									}}
								></div>
							{/if}

							{#if valMisclassifiedList.length > 0}
								<div class="mt-2 rounded-xs border border-red-200/80 bg-red-50/40 p-1.5">
									<button
										type="button"
										onclick={() => (showMisclassList = !showMisclassList)}
										class="flex w-full items-center justify-between text-left text-[9.5px] font-semibold text-red-900"
									>
										<span>
											Held-out Misclassified Core Points ({valMisclassifiedList.length})
										</span>
										<span class="text-[9px] text-red-700"
											>{showMisclassList ? 'Hide ▲' : 'Inspect ▼'}</span
										>
									</button>
									{#if showMisclassList}
										<div
											class="mono-num mt-1 max-h-36 overflow-y-auto rounded-xs border border-red-100 bg-white"
										>
											<table class="w-full border-collapse text-[9px]">
												<thead>
													<tr class="border-b border-red-100 bg-red-50/60 text-red-950">
														<th class="px-1.5 py-0.5 text-left">Well</th>
														<th class="px-1.5 py-0.5 text-right">Depth</th>
														<th class="px-1.5 py-0.5 text-right">True RT</th>
														<th class="px-1.5 py-0.5 text-right">Pred RT</th>
													</tr>
												</thead>
												<tbody>
													{#each valMisclassifiedList as mc}
														<tr class="border-b border-slate-100 last:border-b-0">
															<td class="px-1.5 py-0.5 font-medium">{mc.well_name}</td>
															<td class="px-1.5 py-0.5 text-right"
																>{fmtDepthDisp(mc.depth)}</td
															>
															<td class="px-1.5 py-0.5 text-right">
																<span
																	class="rounded-xs px-1 font-semibold text-white"
																	style="background: {getRockTypeColor(mc.true_drt)};"
																	>{rtLabel(mc.true_drt)}</span
																>
															</td>
															<td class="px-1.5 py-0.5 text-right">
																<span
																	class="rounded-xs px-1 font-semibold text-white"
																	style="background: {getRockTypeColor(mc.pred_drt)};"
																	>{rtLabel(mc.pred_drt)}</span
																>
															</td>
														</tr>
													{/each}
												</tbody>
											</table>
										</div>
									{/if}
								</div>
							{/if}
						{/if}
					</section>
				{/if}
			</div>
		{/if}
	</div>
</div>
