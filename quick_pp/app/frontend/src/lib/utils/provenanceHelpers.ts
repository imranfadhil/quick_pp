import { formatLatexToHtml } from './mathFormat.ts';

export interface ProvenanceInputItem {
	role: string;
	curve: string;
	tier?: string;
	sha256?: string | null;
}

export interface ProvenanceClosureCheck {
	label: string;
	status: 'pass' | 'warn' | 'fail' | string;
	detail?: string;
}

export interface ProvenanceCoreParity {
	curve?: string;
	basis?: string;
	n?: number | null;
	r2?: number | null;
	rmse?: number | null;
	mae?: number | null;
	shifted?: boolean | null;
}

export interface ProvenanceScope {
	mode?: 'full_well' | 'zones' | 'depth_range' | 'zones_and_depth' | 'brushed_selection' | string;
	zones?: string[];
	min_depth?: number | null;
	max_depth?: number | null;
	n_rows?: number | null;
}

export interface ProvenanceDatum {
	reference?: string | null;
	elevation_m?: number | null;
	tvd_source?: string | null;
	temp_range_c?: [number, number] | null;
}

export interface ProvenanceQcCounts {
	n_total?: number;
	n_valid?: number;
	n_nan?: number;
	n_clipped?: number;
	n_clipped_low?: number;
	n_clipped_high?: number;
	clipped_pct?: number;
}

export interface StaleUpstreamReason {
	curve: string;
	stage?: string;
	reasons: Array<{
		stage?: string;
		module?: string;
		run_id?: string;
		ts_utc?: string;
	}>;
}

export interface CalculationProvenanceEnvelope {
	run_id?: string | null;
	module?: string | null;
	method?: string | null;
	ssot_anchor?: string | null;
	ssot_anchors?: string[];
	code_version?: string | null;
	git_sha?: string | null;
	triggered_by?: 'ui' | 'api' | 'cli' | 'mcp_agent' | string;
	ts_utc?: string | null;
	saved?: boolean | null;
	parameter_set_version?: number | null;
	basis?: string | null;
	scope?: ProvenanceScope | null;
	params_used?: Record<string, { value?: any; origin?: string } | any>;
	inputs?: Record<string, string>;
	inputs_used?: ProvenanceInputItem[];
	output_curves?: string[];
	units?: Record<string, string>;
	qc?: ProvenanceQcCounts;
	closure_checks?: ProvenanceClosureCheck[];
	core_parity?: ProvenanceCoreParity | null;
	datum?: ProvenanceDatum | null;
	warnings?: string[];
	override_metadata?: Record<string, any> | null;
	stale_upstream?: StaleUpstreamReason[];
	stale_downstream?: string[];
}

export interface ManualOverrideSummary {
	run_id?: string | null;
	curve: string;
	md_top: number | null;
	md_bottom: number | null;
	operation: string;
	value: number | null;
	reason: string;
	ts_utc?: string | null;
}

export interface MixedScopeAdvisory {
	scopes: string[];
	methods: string[];
	count: number;
	message: string;
}

export function normalizeProvenanceModuleKey(key: string): string {
	const k = String(key || '').trim().toLowerCase();
	if (k === 'perm') return 'permeability';
	if (k === 'toc') return 'source_rock';
	if (k === 'rock-typing') return 'rock_typing';
	if (k === 'perm-transform') return 'perm_transform';
	if (k === 'swirr-corr') return 'swirr_corr';
	if (k === 'ml-training') return 'ml_training';
	if (k === 'rt-classifier') return 'rt_classifier';
	return k;
}

export function computeClippingQc(
	values: ArrayLike<number | null | undefined> | null | undefined,
	clipMin?: number | null,
	clipMax?: number | null
): ProvenanceQcCounts {
	const arr = values ?? [];
	const nTotal = arr.length;
	let nValid = 0;
	let nNan = 0;
	let nClippedLow = 0;
	let nClippedHigh = 0;
	let nClipped = 0;
	const hasMin = clipMin !== undefined && clipMin !== null && Number.isFinite(clipMin);
	const hasMax = clipMax !== undefined && clipMax !== null && Number.isFinite(clipMax);

	for (let i = 0; i < nTotal; i++) {
		const v = arr[i];
		if (typeof v === 'number' && Number.isFinite(v)) {
			nValid += 1;
			const isLow = hasMin && v <= (clipMin as number) + 1e-12;
			const isHigh = hasMax && v >= (clipMax as number) - 1e-12;
			if (isLow) nClippedLow += 1;
			if (isHigh) nClippedHigh += 1;
			if (isLow || isHigh) nClipped += 1;
		} else {
			nNan += 1;
		}
	}

	const out: ProvenanceQcCounts = {
		n_total: nTotal,
		n_valid: nValid,
		n_nan: nNan,
		n_clipped: nClipped
	};
	if (hasMin || hasMax) {
		out.n_clipped_low = nClippedLow;
		out.n_clipped_high = nClippedHigh;
		out.clipped_pct = nValid > 0 ? Number(((100 * nClipped) / nValid).toFixed(1)) : 0;
	}
	return out;
}

export function splitStalenessForOutputs(
	outputCurves: readonly string[],
	staleCurvesMeta: Record<string, any> | null | undefined,
	allStaleNames: readonly string[]
): {
	staleUpstream: StaleUpstreamReason[];
	staleDownstream: string[];
} {
	const outputSet = new Set(outputCurves.map((c) => String(c).trim().toUpperCase()).filter(Boolean));
	const staleUpstream: StaleUpstreamReason[] = [];
	const staleDownstream: string[] = [];

	for (const rawName of allStaleNames ?? []) {
		const name = String(rawName).trim().toUpperCase();
		if (!name) continue;
		if (outputSet.has(name)) {
			const meta = staleCurvesMeta?.[name];
			staleUpstream.push({
				curve: name,
				stage: meta?.stage,
				reasons: Array.isArray(meta?.stale_reasons) ? meta.stale_reasons : []
			});
		} else {
			staleDownstream.push(name);
		}
	}

	return { staleUpstream, staleDownstream };
}

function valuesRoughlyEqual(a: any, b: any): boolean {
	if (a === b) return true;
	if (a === null || a === undefined || b === null || b === undefined) return false;
	if (typeof a === 'number' && typeof b === 'number') {
		if (!Number.isFinite(a) && !Number.isFinite(b)) return true;
		return Math.abs(a - b) <= 1e-6 * Math.max(1, Math.abs(a), Math.abs(b));
	}
	if (typeof a === 'string' && typeof b === 'string') {
		return a.trim().toLowerCase() === b.trim().toLowerCase();
	}
	return JSON.stringify(a) === JSON.stringify(b);
}

export function detectDraftParamDiffs(
	committedParams: Record<string, any> | null | undefined,
	draftParams: Record<string, any> | null | undefined
): Record<string, { committed: any; draft: any }> {
	if (!committedParams || !draftParams) return {};
	const diffs: Record<string, { committed: any; draft: any }> = {};
	for (const [key, draftVal] of Object.entries(draftParams)) {
		if (!(key in committedParams)) continue;
		const entry = committedParams[key];
		const committedVal =
			entry !== null && typeof entry === 'object' && 'value' in entry ? entry.value : entry;
		// Skip comparing complex zone-override objects against scalar fallback controls
		if (committedVal !== null && typeof committedVal === 'object' && typeof draftVal !== 'object') {
			continue;
		}
		if (!valuesRoughlyEqual(committedVal, draftVal)) {
			diffs[key] = { committed: committedVal, draft: draftVal };
		}
	}
	return diffs;
}

export function formatProvenanceValue(val: any): string {
	if (val === null || val === undefined) return '—';
	if (typeof val === 'boolean') return val ? 'Yes' : 'No';
	if (typeof val === 'number') {
		if (!Number.isFinite(val)) return 'NaN';
		if (Math.abs(val) >= 1000 || (Math.abs(val) > 0 && Math.abs(val) < 1e-3)) {
			return Number(val).toPrecision(4);
		}
		return String(Number(val.toFixed(4)));
	}
	if (typeof val === 'string') return val;
	if (Array.isArray(val)) return val.map(formatProvenanceValue).join(', ');
	if (typeof val === 'object') {
		const mapObj =
			'zones' in val && val.zones && typeof val.zones === 'object'
				? val.zones
				: 'systems' in val && val.systems && typeof val.systems === 'object'
					? val.systems
					: null;
		if (mapObj) {
			const entryParts = Object.entries(mapObj).map(
				([k, v]) => `${k}: ${formatProvenanceValue(v)}`
			);
			if (val.fallback && typeof val.fallback === 'object') {
				const fb = val.fallback;
				const fbLabel =
					fb.value !== undefined
						? `${fb.mode ?? 'const'}=${formatProvenanceValue(fb.value)}`
						: String(fb.mode ?? 'fallback');
				entryParts.push(`fallback (${fb.rows ?? '?'} rows): ${fbLabel}`);
			}
			return entryParts.join(' · ');
		}
		return Object.entries(val)
			.map(([k, v]) => `${k}=${formatProvenanceValue(v)}`)
			.join(', ');
	}
	return String(val);
}

export interface FluidSalinityProvenanceInput {
	useFluidSystems: boolean;
	defaultSalinity: number;
	fallbackMode?: string;
	appliedMeta?: {
		fallback_rows?: number;
		propagated_rows?: number;
		fallback_mode?: string;
		systems?: Record<string, { value?: number | null; rw_p50?: number | null; rows?: number }>;
	} | null;
	fluidSystems?: Array<{
		pressure_system?: string | null;
		formation_water_salinity_ppm?: number | null;
		rw_ref?: number | null;
	}> | null;
}

export function buildFluidSalinityProvenance(opts: FluidSalinityProvenanceInput): {
	value:
		| number
		| {
				systems: Record<string, number>;
				fallback?: { rows?: number; mode: string; value?: number };
		  };
	origin: string;
} {
	const { useFluidSystems, defaultSalinity, fallbackMode = 'default', appliedMeta, fluidSystems } =
		opts;
	if (!useFluidSystems) {
		return { value: Math.round(defaultSalinity), origin: 'user' };
	}

	const appliedSystems = appliedMeta?.systems;
	if (appliedSystems && Object.keys(appliedSystems).length > 0) {
		const sysMap: Record<string, number> = {};
		for (const [name, info] of Object.entries(appliedSystems)) {
			const v = info?.value;
			if (typeof v === 'number' && Number.isFinite(v)) {
				sysMap[name] = Math.round(v);
			}
		}
		if (Object.keys(sysMap).length > 0) {
			const fbRows = Number(appliedMeta?.fallback_rows ?? 0);
			const propRows = Number(appliedMeta?.propagated_rows ?? 0);
			const fbMode = String(appliedMeta?.fallback_mode ?? fallbackMode);
			const valObj: {
				systems: Record<string, number>;
				fallback?: { rows?: number; mode: string; value?: number };
			} = { systems: sysMap };
			if (fbRows > 0) {
				valObj.fallback = {
					rows: fbRows,
					mode: fbMode,
					value: Math.round(defaultSalinity)
				};
				return { value: valObj, origin: 'fluid_system + fallback' };
			}
			if (propRows > 0) {
				valObj.fallback = { rows: propRows, mode: 'nearest_salinity' };
				return { value: valObj, origin: 'fluid_system + nearest' };
			}
			return { value: valObj, origin: 'fluid_system' };
		}
	}

	if (Array.isArray(fluidSystems) && fluidSystems.length > 0) {
		const sysMap: Record<string, number> = {};
		for (const fs of fluidSystems) {
			const name = String(fs?.pressure_system ?? '').trim();
			const sal = fs?.formation_water_salinity_ppm;
			if (name && typeof sal === 'number' && Number.isFinite(sal) && sal > 0) {
				sysMap[name] = Math.round(sal);
			}
		}
		if (Object.keys(sysMap).length > 0) {
			return {
				value: {
					systems: sysMap,
					fallback: { mode: fallbackMode, value: Math.round(defaultSalinity) }
				},
				origin: 'fluid_system'
			};
		}
	}

	return { value: Math.round(defaultSalinity), origin: 'user' };
}

export function formatProvenanceAuditMarkdown(
	title: string,
	envelope: CalculationProvenanceEnvelope
): string {
	const lines: string[] = [];
	lines.push(`### ${title}`);
	const metaParts: string[] = [];
	if (envelope.method) metaParts.push(`Method: \`${envelope.method}\``);
	if (envelope.basis) metaParts.push(`Basis: \`${envelope.basis}\``);
	if (envelope.run_id) metaParts.push(`Run ID: \`${envelope.run_id}\``);
	if (envelope.code_version) {
		metaParts.push(
			`Version: \`v${envelope.code_version}${envelope.git_sha ? ` (${envelope.git_sha})` : ''}\``
		);
	}
	if (envelope.ts_utc) metaParts.push(`UTC: \`${envelope.ts_utc}\``);
	if (metaParts.length > 0) lines.push(metaParts.join(' | '));
	lines.push('');

	if (envelope.inputs_used && envelope.inputs_used.length > 0) {
		lines.push('**Inputs Used:** ' + envelope.inputs_used.map((i) => `${i.role}=\`${i.curve}\` (${i.tier ?? 'raw'})`).join(', '));
		lines.push('');
	}

	const entries = Object.entries(envelope.params_used ?? {});
	if (entries.length > 0) {
		lines.push('| Parameter | Value | Unit | Origin |');
		lines.push('| :--- | :--- | :--- | :--- |');
		for (const [key, entry] of entries) {
			const isStructured =
				entry !== null && typeof entry === 'object' && ('value' in entry || 'origin' in entry);
			const val = isStructured ? entry.value : entry;
			const origin = isStructured && entry.origin ? String(entry.origin) : 'user';
			const unit = envelope.units?.[key] ?? '—';
			lines.push(`| \`${key}\` | ${formatProvenanceValue(val)} | ${unit} | ${origin} |`);
		}
		lines.push('');
	}

	if (envelope.closure_checks && envelope.closure_checks.length > 0) {
		lines.push('**Closure Checks:**');
		for (const chk of envelope.closure_checks) {
			lines.push(`- [${String(chk.status).toUpperCase()}] ${chk.label}${chk.detail ? ` (${chk.detail})` : ''}`);
		}
		lines.push('');
	}

	if (envelope.warnings && envelope.warnings.length > 0) {
		lines.push('**Warnings:**');
		for (const w of envelope.warnings) lines.push(`- ⚠ ${w}`);
	}

	return lines.join('\n').trim();
}

function escapeHtml(text: string): string {
	return text
		.replace(/&/g, '&amp;')
		.replace(/</g, '&lt;')
		.replace(/>/g, '&gt;')
		.replace(/"/g, '&quot;');
}

function formatInlineMarkdown(raw: string): string {
	const mathTokens: string[] = [];
	// Stash inline math before escaping/formatting so underscores/asterisks inside LaTeX are preserved
	const withMathPlaceholders = raw.replace(/\$([^$\n]+?)\$/g, (_, eq: string) => {
		const idx = mathTokens.length;
		mathTokens.push(`<span class="ssot-math-inline">${formatLatexToHtml(eq.trim())}</span>`);
		return `@@MATH${idx}@@`;
	});

	const codeTokens: string[] = [];
	const withCodePlaceholders = withMathPlaceholders.replace(/`([^`]+)`/g, (_, code: string) => {
		const idx = codeTokens.length;
		codeTokens.push(
			`<code class="mono-num rounded-2xs bg-slate-100 px-1 py-0 text-[9px] text-slate-800">${escapeHtml(code)}</code>`
		);
		return `@@CODE${idx}@@`;
	});

	let html = escapeHtml(withCodePlaceholders)
		.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
		.replace(/\*([^*]+)\*/g, '<em>$1</em>');

	html = html.replace(/@@CODE(\d+)@@/g, (_, i) => codeTokens[Number(i)] ?? '');
	html = html.replace(/@@MATH(\d+)@@/g, (_, i) => mathTokens[Number(i)] ?? '');
	return html;
}

/**
 * Render SSOT Tier 1 / Tier 2 Markdown (headings, tables, lists, blockquotes,
 * inline code, and LaTeX `$...$` / `$$...$$` math) into compact sanitized HTML.
 */
export function renderSsotMarkdownToHtml(markdown: string): string {
	if (!markdown || !markdown.trim()) return '';

	// Extract display math blocks $$...$$ first so multiline equations stay intact
	const displayMath: string[] = [];
	const prepared = markdown.replace(/\r\n/g, '\n').replace(/\$\$([\s\S]+?)\$\$/g, (_, eq: string) => {
		const idx = displayMath.length;
		displayMath.push(
			`<div class="ssot-math-block my-1.5 overflow-x-auto rounded-xs border border-slate-200 bg-slate-50/90 px-2 py-1 text-center text-[10.5px]">${formatLatexToHtml(eq.trim())}</div>`
		);
		return `\n@@DMATH${idx}@@\n`;
	});

	const lines = prepared.split('\n');
	const out: string[] = [];
	let i = 0;

	while (i < lines.length) {
		const line = lines[i].trimEnd();
		const trimmed = line.trim();

		if (!trimmed) {
			i++;
			continue;
		}

		const dmathMatch = trimmed.match(/^@@DMATH(\d+)@@$/);
		if (dmathMatch) {
			out.push(displayMath[Number(dmathMatch[1])] ?? '');
			i++;
			continue;
		}

		if (/^---+$/.test(trimmed)) {
			out.push('<hr class="my-1.5 border-slate-200" />');
			i++;
			continue;
		}

		const headingMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
		if (headingMatch) {
			const level = headingMatch[1].length;
			const cleanTitle = headingMatch[2].replace(/\s*\{#[\w-]+\}\s*$/, '').trim();
			const cls =
				level <= 2
					? 'mt-2 mb-1 text-[11px] font-bold text-slate-900'
					: 'mt-1.5 mb-0.5 text-[10px] font-semibold text-slate-800';
			out.push(`<div class="${cls}">${formatInlineMarkdown(cleanTitle)}</div>`);
			i++;
			continue;
		}

		// Markdown pipe table
		if (trimmed.startsWith('|') && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
			const splitRow = (row: string) =>
				row
					.trim()
					.replace(/^\|/, '')
					.replace(/\|$/, '')
					.split('|')
					.map((c) => c.trim());
			const headers = splitRow(trimmed);
			i += 2; // skip header + separator
			const bodyRows: string[][] = [];
			while (i < lines.length && lines[i].trim().startsWith('|')) {
				bodyRows.push(splitRow(lines[i]));
				i++;
			}
			const thHtml = headers
				.map((h) => `<th class="border-b border-slate-200 bg-slate-50 px-1.5 py-0.5 text-left font-semibold text-slate-700">${formatInlineMarkdown(h)}</th>`)
				.join('');
			const trHtml = bodyRows
				.map(
					(cells) =>
						`<tr class="border-b border-slate-100 last:border-b-0">${cells
							.map((c) => `<td class="px-1.5 py-0.5 align-top text-slate-800">${formatInlineMarkdown(c)}</td>`)
							.join('')}</tr>`
				)
				.join('');
			out.push(
				`<div class="my-1.5 overflow-x-auto rounded-xs border border-slate-200"><table class="w-full border-collapse text-[9.5px]"><thead><tr>${thHtml}</tr></thead><tbody>${trHtml}</tbody></table></div>`
			);
			continue;
		}

		// Blockquote
		if (trimmed.startsWith('>')) {
			const quoteLines: string[] = [];
			while (i < lines.length && lines[i].trim().startsWith('>')) {
				quoteLines.push(lines[i].trim().replace(/^>\s?/, ''));
				i++;
			}
			out.push(
				`<blockquote class="my-1 border-l-2 border-blue-300 bg-blue-50/40 pl-2 py-0.5 text-[9.5px] text-slate-700">${formatInlineMarkdown(quoteLines.join(' '))}</blockquote>`
			);
			continue;
		}

		// Bullet list
		if (/^[-*]\s+/.test(trimmed)) {
			const items: string[] = [];
			while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
				items.push(`<li>${formatInlineMarkdown(lines[i].trim().replace(/^[-*]\s+/, ''))}</li>`);
				i++;
			}
			out.push(`<ul class="my-1 list-disc space-y-0.5 pl-4 text-[9.5px] text-slate-800">${items.join('')}</ul>`);
			continue;
		}

		// Paragraph
		const paraLines: string[] = [trimmed];
		i++;
		while (
			i < lines.length &&
			lines[i].trim() &&
			!lines[i].trim().startsWith('#') &&
			!lines[i].trim().startsWith('|') &&
			!lines[i].trim().startsWith('>') &&
			!/^[-*]\s+/.test(lines[i].trim()) &&
			!/^@@DMATH\d+@@$/.test(lines[i].trim())
		) {
			paraLines.push(lines[i].trim());
			i++;
		}
		out.push(`<p class="my-1 text-[9.5px] leading-relaxed text-slate-800">${formatInlineMarkdown(paraLines.join(' '))}</p>`);
	}

	return out.join('\n');
}

/**
 * Extract audited manual interval override CalcRuns affecting any curve in ``outputCurves``.
 */
export function extractActiveManualOverrides(
	allCalcRuns: readonly CalculationProvenanceEnvelope[],
	outputCurves: readonly string[]
): ManualOverrideSummary[] {
	const outSet = new Set(outputCurves.map((c) => String(c).trim().toUpperCase()).filter(Boolean));
	if (outSet.size === 0) return [];
	const matches: ManualOverrideSummary[] = [];
	for (const run of allCalcRuns ?? []) {
		if (normalizeProvenanceModuleKey(String(run.module ?? '')) !== 'manual_override') continue;
		const meta = run.override_metadata ?? {};
		const curve = String(
			meta.curve_name ?? run.output_curves?.[0] ?? ''
		)
			.trim()
			.toUpperCase();
		if (!curve || !outSet.has(curve)) continue;
		matches.push({
			run_id: run.run_id ?? null,
			curve,
			md_top: typeof meta.md_top === 'number' ? meta.md_top : null,
			md_bottom: typeof meta.md_bottom === 'number' ? meta.md_bottom : null,
			operation: String(meta.operation ?? 'constant'),
			value: typeof meta.value === 'number' ? meta.value : null,
			reason: String(meta.reason_comment ?? ''),
			ts_utc: run.ts_utc ?? null
		});
	}
	return matches;
}

/**
 * Detect whether recent persisted runs for a module cover distinct partial depth/zone scopes
 * after the latest full-well run (indicating mixed-model/mixed-run coverage across intervals).
 */
export function detectMixedScopeRuns(
	runHistory: readonly CalculationProvenanceEnvelope[]
): MixedScopeAdvisory | null {
	if (!runHistory || runHistory.length < 2) return null;
	const partialScopes = new Set<string>();
	const methods = new Set<string>();
	let partialCount = 0;

	for (const run of runHistory) {
		const mode = run.scope?.mode;
		if (!mode || mode === 'full_well') {
			// Stop at the latest full-well run because it overwrote all intervals beneath it
			break;
		}
		partialCount += 1;
		const zLabel =
			run.scope?.zones && run.scope.zones.length > 0
				? `zones:${run.scope.zones.join(',')}`
				: `md:${run.scope?.min_depth ?? '?'}–${run.scope?.max_depth ?? '?'}`;
		partialScopes.add(zLabel);
		if (run.method) methods.add(run.method);
	}

	if (partialScopes.size < 2) return null;
	const scopeList = Array.from(partialScopes);
	const methodList = Array.from(methods);
	const methodNote =
		methodList.length > 1 ? ` across multiple methods (${methodList.join(', ')})` : '';
	return {
		scopes: scopeList,
		methods: methodList,
		count: partialCount,
		message: `Mixed partial-interval CalcRuns detected (${scopeList.join(' vs ')})${methodNote}; verify full-well consistency before sign-off.`
	};
}

export interface ProvenanceParamRowBase {
	key: string;
	value: unknown;
	draftValue?: string | null;
}

export interface ProvenanceParamGroup<T extends ProvenanceParamRowBase = ProvenanceParamRowBase> {
	id: string;
	label: string;
	defaultOpen: boolean;
	rows: T[];
	activeRows: T[];
	hiddenCount: number;
}

export interface GroupedProvenanceParams<T extends ProvenanceParamRowBase = ProvenanceParamRowBase> {
	groups: ProvenanceParamGroup<T>[];
	totalCount: number;
	activeCount: number;
	hiddenCount: number;
}

const PARAM_GROUP_DEFS: ReadonlyArray<{ id: string; label: string; defaultOpen: boolean }> = [
	{ id: 'model', label: 'Model & Core Parameters', defaultOpen: true },
	{ id: 'vsh_gamma', label: 'Vshale & Gamma', defaultOpen: true },
	{ id: 'hc_cond', label: 'HC Correction & Conditioning', defaultOpen: false },
	{ id: 'badhole_qc', label: 'Badhole & QC Weighting', defaultOpen: false },
	{ id: 'flags', label: 'Special Lithology Flags (Tight / Coal)', defaultOpen: false },
	{ id: 'carbonate', label: 'Carbonate', defaultOpen: false },
	{ id: 'multi_mineral', label: 'Multi-Mineral & Kerogen', defaultOpen: false },
	{ id: 'other', label: 'Other Parameters', defaultOpen: false }
];

function classifyParamGroup(key: string): string {
	const k = key.toLowerCase();
	if (
		k === 'model' ||
		k === 'method' ||
		k === 'lithology_model' ||
		k === 'phit_source' ||
		k === 'rho_ma_source' ||
		k === 'fluid_density_mode' ||
		k === 'rho_fl_default' ||
		k === 'sonic_fluid_dt' ||
		k === 'silt_line_angle' ||
		k.startsWith('dry_') ||
		k === 'fluid_point' ||
		k === 'a' ||
		k === 'm' ||
		k === 'm_p50' ||
		k === 'n' ||
		k === 'rw' ||
		k === 'rw_p50' ||
		k === 'water_salinity_ppm' ||
		k === 'temp_source' ||
		k === 'fluid_typing_method' ||
		k === 'porosity_curve' ||
		k === 'choo_b_effective' ||
		k === 'choo_prefactor_source' ||
		k === 'choo_rg_um_p50' ||
		k === 'matrix_porosity_only' ||
		k === 'use_thomas_stieber'
	) {
		return 'model';
	}
	if (
		k.startsWith('vsh_') ||
		k.startsWith('gamma_') ||
		k.startsWith('gr_') ||
		k.startsWith('cgr_') ||
		k === 'thorium_curve' ||
		k === 'potassium_curve' ||
		k.startsWith('sp_')
	) {
		return 'vsh_gamma';
	}
	if (
		k.startsWith('hc_') ||
		k.startsWith('correction_') ||
		k.startsWith('mean_corr_') ||
		k === 'corr_angle' ||
		k === 'use_fluid_systems' ||
		k === 'rho_hc' ||
		k === 'use_hc_corrected' ||
		k === 'use_env_corrected' ||
		k === 'use_enhanced_logs' ||
		k === 'use_raw_ori_logs' ||
		k === 'use_imputed_logs' ||
		k === 'use_normalized_logs'
	) {
		return 'hc_cond';
	}
	if (
		k.startsWith('badhole_') ||
		k.startsWith('qc_') ||
		k.startsWith('confidence_')
	) {
		return 'badhole_qc';
	}
	if (
		k.startsWith('tight_') ||
		k.startsWith('coal_') ||
		k === 'enable_tight_flagging' ||
		k === 'enable_coal_flagging'
	) {
		return 'flags';
	}
	if (k.startsWith('carbonate_') || k.startsWith('vug_')) {
		return 'carbonate';
	}
	if (
		k.startsWith('mm_') ||
		k === 'mineral_preset' ||
		k.startsWith('kerogen_') ||
		k === 'apply_kerogen_correction'
	) {
		return 'multi_mineral';
	}
	return 'other';
}

function isParamActiveInContext(
	key: string,
	row: ProvenanceParamRowBase,
	valueMap: Map<string, unknown>
): boolean {
	// Always surface rows that have an unapplied draft diff
	if (row.draftValue) return true;

	const k = key.toLowerCase();
	const tightEnabled = valueMap.get('enable_tight_flagging');
	if (k.startsWith('tight_') && tightEnabled === false) return false;
	if (tightEnabled !== false && k.startsWith('tight_')) {
		const tightModeRaw = valueMap.get('tight_litho_mode');
		const tightMode =
			typeof tightModeRaw === 'string' ? tightModeRaw.trim().toLowerCase() : null;
		if (
			k === 'tight_cement_fraction' &&
			tightMode !== null &&
			tightMode !== 'pore_filling_fixed' &&
			tightMode !== 'pore_filling_sonic_density'
		) {
			return false;
		}
		if (
			k === 'tight_cement_max_fraction' &&
			tightMode !== null &&
			tightMode !== 'pore_filling_sonic_density'
		) {
			return false;
		}
		if (k === 'tight_rhob_sonic_min' && valueMap.get('tight_sonic_candidate') === false) {
			return false;
		}
		if (k === 'tight_gr_shale_nphi_min' && valueMap.get('tight_gr_max') == null) {
			return false;
		}
	}

	const coalEnabled = valueMap.get('enable_coal_flagging');
	if (k.startsWith('coal_') && coalEnabled === false) return false;

	const gammaSourceRaw = valueMap.get('gamma_source');
	const gammaSource =
		typeof gammaSourceRaw === 'string' ? gammaSourceRaw.trim().toLowerCase() : null;
	if (gammaSource) {
		if (
			(k.startsWith('cgr_') || k === 'thorium_curve' || k === 'potassium_curve') &&
			gammaSource !== 'cgr'
		) {
			return false;
		}
		if (k.startsWith('sp_') && gammaSource !== 'sp') {
			return false;
		}
		if (gammaSource === 'sp' && (k === 'gamma_clean' || k === 'gamma_shale')) {
			return false;
		}
	}

	const modelRaw = valueMap.get('model') ?? valueMap.get('lithology_model');
	const model = typeof modelRaw === 'string' ? modelRaw.trim().toLowerCase() : null;
	if (model) {
		if ((k.startsWith('carbonate_') || k.startsWith('vug_')) && model !== 'carbonate') {
			return false;
		}
		if ((k.startsWith('mm_') || k === 'mineral_preset') && model !== 'multi_mineral') {
			return false;
		}
		if (
			(k.startsWith('vsh_gr_') || k === 'gamma_clean' || k === 'gamma_shale') &&
			model !== 'vsh_gr' &&
			model !== 'ssc' &&
			model !== 'sand_shale' &&
			model !== 'carbonate'
		) {
			return false;
		}
	}

	const kerogenOn = valueMap.get('apply_kerogen_correction');
	const kerogenStripped = valueMap.get('kerogen_stripped');
	if (
		k.startsWith('kerogen_') &&
		k !== 'kerogen_stripped' &&
		(kerogenOn === false || kerogenStripped === false)
	) {
		return false;
	}

	return true;
}

/**
 * Group provenance parameters into collapsible domain sections matching the
 * left-pane inspector mental model, while flagging inactive feature branches
 * so the drawer can default to a concise active-only view.
 */
export function groupProvenanceParams<T extends ProvenanceParamRowBase>(
	rows: readonly T[]
): GroupedProvenanceParams<T> {
	const valueMap = new Map<string, unknown>();
	for (const r of rows) {
		valueMap.set(r.key.toLowerCase(), r.value);
	}

	const buckets = new Map<string, { all: T[]; active: T[] }>();
	for (const def of PARAM_GROUP_DEFS) {
		buckets.set(def.id, { all: [], active: [] });
	}

	let activeCount = 0;
	for (const row of rows) {
		const groupId = classifyParamGroup(row.key);
		const bucket = buckets.get(groupId)!;
		bucket.all.push(row);
		if (isParamActiveInContext(row.key, row, valueMap)) {
			bucket.active.push(row);
			activeCount += 1;
		}
	}

	const groups: ProvenanceParamGroup<T>[] = [];
	for (const def of PARAM_GROUP_DEFS) {
		const bucket = buckets.get(def.id)!;
		if (bucket.all.length === 0) continue;
		groups.push({
			id: def.id,
			label: def.label,
			defaultOpen: def.defaultOpen,
			rows: bucket.all,
			activeRows: bucket.active,
			hiddenCount: bucket.all.length - bucket.active.length
		});
	}

	return {
		groups,
		totalCount: rows.length,
		activeCount,
		hiddenCount: rows.length - activeCount
	};
}
