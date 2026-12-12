import { depthFromMeters, depthToMeters, isDepthScaledUnit, type DepthUnit } from './depthUnits.ts';

export interface GridColumnSpec {
	key: string;
	label: string;
	unit?: string;
	numeric?: boolean;
	boolean?: boolean;
	decimals?: number;
	editable?: boolean;
	width?: string;
	options?: string[];
	sortable?: boolean;
}

export interface CellCoord {
	row: number;
	col: number;
}

export interface CellRange {
	start: CellCoord;
	end: CellCoord;
}

export interface NormalizedRange {
	minRow: number;
	maxRow: number;
	minCol: number;
	maxCol: number;
}

export interface GridCellChange {
	rowIndex: number;
	key: string;
	oldValue: any;
	newValue: any;
}

export interface SelectionStats {
	totalCells: number;
	nonEmptyCount: number;
	numericCount: number;
	sum: number;
	avg: number;
	min: number;
	max: number;
}

export interface SortState {
	key: string;
	dir: 'asc' | 'desc';
}

export function normalizeRange(range: CellRange): NormalizedRange {
	return {
		minRow: Math.min(range.start.row, range.end.row),
		maxRow: Math.max(range.start.row, range.end.row),
		minCol: Math.min(range.start.col, range.end.col),
		maxCol: Math.max(range.start.col, range.end.col)
	};
}

export function singleCellRange(coord: CellCoord): NormalizedRange {
	return {
		minRow: coord.row,
		maxRow: coord.row,
		minCol: coord.col,
		maxCol: coord.col
	};
}

export function rangeCellCount(range: NormalizedRange | null): number {
	if (!range) return 0;
	return (range.maxRow - range.minRow + 1) * (range.maxCol - range.minCol + 1);
}

export function isCellInRange(
	row: number,
	col: number,
	range: NormalizedRange | null
): boolean {
	if (!range) return false;
	return row >= range.minRow && row <= range.maxRow && col >= range.minCol && col <= range.maxCol;
}

/**
 * Resolves whether a column is editable, properly honoring explicit `col.editable === false`
 * even when the grid itself is `editable={true}`.
 */
export function isColumnEditable(
	col: GridColumnSpec | undefined,
	gridEditable: boolean,
	includeBoolean = false
): boolean {
	if (!col) return false;
	if (col.editable === false) return false;
	if (!includeBoolean && col.boolean) return false;
	return gridEditable || Boolean(col.editable);
}

export function cellValuesEqual(a: any, b: any): boolean {
	if (a === b) return true;
	if ((a === null || a === undefined || a === '') && (b === null || b === undefined || b === '')) {
		return true;
	}
	if (typeof a === 'number' && typeof b === 'number' && Number.isNaN(a) && Number.isNaN(b)) {
		return true;
	}
	return false;
}

export function parseGridCellInput(
	raw: string,
	col: GridColumnSpec,
	depthUnit: DepthUnit
): any {
	const trimmed = raw.trim();
	if (col.boolean) {
		const s = trimmed.toLowerCase();
		if (s === '') return null;
		if (['1', 'true', 'yes', 'y', 't', 'barite'].includes(s)) return true;
		if (['0', 'false', 'no', 'n', 'f'].includes(s)) return false;
		return null;
	}
	if (col.numeric) {
		if (trimmed === '' || trimmed === '—' || trimmed === '-') return null;
		const normalized = trimmed.replace(/,/g, '');
		const n = Number(normalized);
		if (!Number.isFinite(n)) return null;
		return isDepthScaledUnit(col.unit) ? depthToMeters(n, depthUnit) : n;
	}
	return trimmed;
}

export function toDisplayValue(
	value: any,
	col: GridColumnSpec,
	depthUnit: DepthUnit
): any {
	if (value === null || value === undefined || value === '') return null;
	if (col.numeric && isDepthScaledUnit(col.unit)) {
		const n = Number(value);
		if (Number.isFinite(n)) {
			return depthFromMeters(n, depthUnit);
		}
	}
	return value;
}

export function formatCellForClipboard(
	row: Record<string, any>,
	col: GridColumnSpec,
	depthUnit: DepthUnit
): string {
	const raw = row?.[col.key];
	if (raw === null || raw === undefined || raw === '') return '';
	if (col.boolean) return raw ? 'true' : 'false';
	if (col.numeric && isDepthScaledUnit(col.unit)) {
		const n = Number(raw);
		if (Number.isFinite(n)) {
			const converted = depthFromMeters(n, depthUnit);
			// Avoid float noise like 11022.000000000002 while keeping full engineering precision
			return String(Number(converted.toPrecision(10)));
		}
	}
	return String(raw);
}

export function serializeRangeToTsv(
	rows: Record<string, any>[],
	columns: GridColumnSpec[],
	range: NormalizedRange,
	depthUnit: DepthUnit,
	includeHeaders = false
): string {
	const r0 = Math.max(0, range.minRow);
	const r1 = Math.min(rows.length - 1, range.maxRow);
	const c0 = Math.max(0, range.minCol);
	const c1 = Math.min(columns.length - 1, range.maxCol);
	if (r0 > r1 || c0 > c1) return '';

	const lines: string[] = [];
	if (includeHeaders) {
		const hdrs: string[] = [];
		for (let c = c0; c <= c1; c++) {
			hdrs.push(columns[c].label || columns[c].key);
		}
		lines.push(hdrs.join('\t'));
	}
	for (let r = r0; r <= r1; r++) {
		const cells: string[] = [];
		for (let c = c0; c <= c1; c++) {
			cells.push(formatCellForClipboard(rows[r], columns[c], depthUnit));
		}
		lines.push(cells.join('\t'));
	}
	return lines.join('\n');
}

export function matrixHasMatchingHeaders(
	matrix: string[][],
	columns: GridColumnSpec[]
): boolean {
	if (matrix.length === 0) return false;
	const firstLower = matrix[0].map((c) => c.trim().toLowerCase());
	let matches = 0;
	for (const col of columns) {
		const keyL = col.key.toLowerCase();
		const labelL = col.label.toLowerCase();
		if (firstLower.includes(keyL) || firstLower.includes(labelL)) {
			matches++;
		}
	}
	if (matrix[0].length === 1) return matches >= 1 && matrix.length > 1;
	return matches >= 2 || (columns.length === 1 && matches >= 1);
}

export function mapMatrixToNewRows(
	dataRows: string[][],
	columns: GridColumnSpec[],
	depthUnit: DepthUnit
): Record<string, any>[] {
	return dataRows.map((cells) => {
		const obj: Record<string, any> = {};
		columns.forEach((col, cIdx) => {
			const cellVal = cells[cIdx] ?? '';
			obj[col.key] = parseGridCellInput(cellVal, col, depthUnit);
		});
		return obj;
	});
}

export interface AnchoredPasteResult {
	mode: 'append-rows' | 'in-place';
	nextRows: Record<string, any>[];
	appendedRows: Record<string, any>[];
	changes: GridCellChange[];
	appliedRange: NormalizedRange | null;
}

/**
 * Excel-style clipboard paste:
 * - If no cell is focused or the clipboard starts with matching column headers, appends whole rows.
 * - If a 1x1 value is pasted onto a multi-cell selection, fills every editable cell in the selection.
 * - Otherwise, pastes a 2D block anchored at `anchor` (top-left of selection), creating extra rows
 *   if the pasted block overflows past the bottom of the table.
 */
export function applyAnchoredPaste(params: {
	rows: Record<string, any>[];
	columns: GridColumnSpec[];
	matrix: string[][];
	anchor: CellCoord | null;
	selection: NormalizedRange | null;
	gridEditable: boolean;
	depthUnit: DepthUnit;
	allowRowAppend?: boolean;
}): AnchoredPasteResult {
	const {
		rows,
		columns,
		matrix,
		anchor,
		selection,
		gridEditable,
		depthUnit,
		allowRowAppend = true
	} = params;

	if (matrix.length === 0 || columns.length === 0) {
		return { mode: 'in-place', nextRows: rows, appendedRows: [], changes: [], appliedRange: null };
	}

	const hasHeader = matrixHasMatchingHeaders(matrix, columns);
	if (anchor === null || hasHeader) {
		const dataRows = hasHeader ? matrix.slice(1) : matrix;
		const mapped = mapMatrixToNewRows(dataRows, columns, depthUnit);
		return {
			mode: 'append-rows',
			nextRows: [...rows, ...mapped],
			appendedRows: mapped,
			changes: [],
			appliedRange:
				mapped.length > 0
					? {
							minRow: rows.length,
							maxRow: rows.length + mapped.length - 1,
							minCol: 0,
							maxCol: Math.min(columns.length - 1, (dataRows[0]?.length ?? 1) - 1)
						}
					: null
		};
	}

	const nextRows = rows.map((r) => ({ ...r }));
	const changes: GridCellChange[] = [];

	// Case 1: Single clipboard value pasted across a multi-cell selection -> fill entire selection
	if (
		matrix.length === 1 &&
		matrix[0].length === 1 &&
		selection &&
		rangeCellCount(selection) > 1
	) {
		const rawVal = matrix[0][0];
		for (let r = selection.minRow; r <= selection.maxRow; r++) {
			if (r < 0 || r >= nextRows.length) continue;
			for (let c = selection.minCol; c <= selection.maxCol; c++) {
				const col = columns[c];
				if (!isColumnEditable(col, gridEditable, true)) continue;
				const parsed = parseGridCellInput(rawVal, col, depthUnit);
				const prev = nextRows[r][col.key];
				if (!cellValuesEqual(prev, parsed)) {
					nextRows[r][col.key] = parsed;
					changes.push({ rowIndex: r, key: col.key, oldValue: prev, newValue: parsed });
				}
			}
		}
		return {
			mode: 'in-place',
			nextRows,
			appendedRows: [],
			changes,
			appliedRange: selection
		};
	}

	// Case 2: Anchored 2D block paste starting at top-left of selection (or anchor)
	const startRow = selection ? selection.minRow : anchor.row;
	const startCol = selection ? selection.minCol : anchor.col;
	const appendedRows: Record<string, any>[] = [];
	let maxAppliedRow = startRow;
	let maxAppliedCol = startCol;

	for (let dr = 0; dr < matrix.length; dr++) {
		const targetRowIdx = startRow + dr;
		if (targetRowIdx < 0) continue;
		if (targetRowIdx >= nextRows.length) {
			if (!allowRowAppend) break;
			const blank: Record<string, any> = {};
			for (const col of columns) {
				blank[col.key] = col.numeric || col.boolean ? null : '';
			}
			nextRows.push(blank);
			appendedRows.push(blank);
		}
		const pasteRow = matrix[dr];
		for (let dc = 0; dc < pasteRow.length; dc++) {
			const targetColIdx = startCol + dc;
			if (targetColIdx < 0 || targetColIdx >= columns.length) continue;
			const col = columns[targetColIdx];
			if (!isColumnEditable(col, gridEditable, true)) continue;
			const parsed = parseGridCellInput(pasteRow[dc], col, depthUnit);
			const prev = nextRows[targetRowIdx][col.key];
			if (!cellValuesEqual(prev, parsed)) {
				nextRows[targetRowIdx][col.key] = parsed;
				changes.push({
					rowIndex: targetRowIdx,
					key: col.key,
					oldValue: prev,
					newValue: parsed
				});
			}
			if (targetRowIdx > maxAppliedRow) maxAppliedRow = targetRowIdx;
			if (targetColIdx > maxAppliedCol) maxAppliedCol = targetColIdx;
		}
	}

	return {
		mode: 'in-place',
		nextRows,
		appendedRows,
		changes,
		appliedRange: {
			minRow: startRow,
			maxRow: Math.min(nextRows.length - 1, maxAppliedRow),
			minCol: startCol,
			maxCol: Math.min(columns.length - 1, maxAppliedCol)
		}
	};
}

export function applyRangeClear(params: {
	rows: Record<string, any>[];
	columns: GridColumnSpec[];
	range: NormalizedRange;
	gridEditable: boolean;
}): { nextRows: Record<string, any>[]; changes: GridCellChange[] } {
	const { rows, columns, range, gridEditable } = params;
	const nextRows = rows.map((r) => ({ ...r }));
	const changes: GridCellChange[] = [];

	for (let r = range.minRow; r <= range.maxRow; r++) {
		if (r < 0 || r >= nextRows.length) continue;
		for (let c = range.minCol; c <= range.maxCol; c++) {
			const col = columns[c];
			if (!isColumnEditable(col, gridEditable, true)) continue;
			const cleared = col.numeric || col.boolean ? null : '';
			const prev = nextRows[r][col.key];
			if (!cellValuesEqual(prev, cleared)) {
				nextRows[r][col.key] = cleared;
				changes.push({ rowIndex: r, key: col.key, oldValue: prev, newValue: cleared });
			}
		}
	}
	return { nextRows, changes };
}

function detectLinearStep(values: any[]): number | null {
	if (values.length < 2) return null;
	const nums: number[] = [];
	for (const v of values) {
		if (v === null || v === undefined || v === '' || typeof v === 'boolean') return null;
		const n = Number(v);
		if (!Number.isFinite(n)) return null;
		nums.push(n);
	}
	const step = nums[1] - nums[0];
	const tol = Math.max(1e-9, Math.abs(step) * 1e-6);
	for (let i = 2; i < nums.length; i++) {
		if (Math.abs(nums[i] - nums[i - 1] - step) > tol) return null;
	}
	return step;
}

/**
 * Excel fill operation (supports drag fill-handle in any direction, plus Ctrl+D / Ctrl+R).
 * If >=2 numeric source cells along the fill direction form a constant arithmetic progression,
 * extrapolates the series; otherwise tiles/copies the source cells.
 */
export function applyFillOperation(params: {
	rows: Record<string, any>[];
	columns: GridColumnSpec[];
	source: NormalizedRange;
	target: NormalizedRange;
	gridEditable: boolean;
}): { nextRows: Record<string, any>[]; changes: GridCellChange[] } {
	const { rows, columns, source, target, gridEditable } = params;
	const nextRows = rows.map((r) => ({ ...r }));
	const changes: GridCellChange[] = [];

	const srcHeight = source.maxRow - source.minRow + 1;
	const srcWidth = source.maxCol - source.minCol + 1;
	const fillVertical = target.minRow < source.minRow || target.maxRow > source.maxRow;
	const fillHorizontal = target.minCol < source.minCol || target.maxCol > source.maxCol;

	if (fillVertical && !fillHorizontal) {
		for (let c = source.minCol; c <= source.maxCol; c++) {
			const col = columns[c];
			if (!isColumnEditable(col, gridEditable, true)) continue;
			const srcVals: any[] = [];
			for (let r = source.minRow; r <= source.maxRow; r++) {
				srcVals.push(rows[r]?.[col.key] ?? null);
			}
			const linearStep = col.numeric ? detectLinearStep(srcVals) : null;

			for (let r = target.minRow; r <= target.maxRow; r++) {
				if (r >= source.minRow && r <= source.maxRow) continue;
				if (r < 0 || r >= nextRows.length) continue;
				let val: any;
				if (linearStep !== null) {
					if (r > source.maxRow) {
						val = Number(srcVals[srcVals.length - 1]) + linearStep * (r - source.maxRow);
					} else {
						val = Number(srcVals[0]) - linearStep * (source.minRow - r);
					}
					val = Number(val.toPrecision(12));
				} else {
					const offset = ((r - source.minRow) % srcHeight + srcHeight) % srcHeight;
					val = srcVals[offset];
				}
				const prev = nextRows[r][col.key];
				if (!cellValuesEqual(prev, val)) {
					nextRows[r][col.key] = val;
					changes.push({ rowIndex: r, key: col.key, oldValue: prev, newValue: val });
				}
			}
		}
		return { nextRows, changes };
	}

	if (fillHorizontal && !fillVertical) {
		for (let r = source.minRow; r <= source.maxRow; r++) {
			if (r < 0 || r >= nextRows.length) continue;
			const srcVals: any[] = [];
			for (let c = source.minCol; c <= source.maxCol; c++) {
				srcVals.push(rows[r]?.[columns[c].key] ?? null);
			}
			const allNumeric = Array.from({ length: srcWidth }, (_, i) => columns[source.minCol + i]).every(
				(col) => Boolean(col?.numeric)
			);
			const linearStep = allNumeric ? detectLinearStep(srcVals) : null;

			for (let c = target.minCol; c <= target.maxCol; c++) {
				if (c >= source.minCol && c <= source.maxCol) continue;
				const col = columns[c];
				if (!isColumnEditable(col, gridEditable, true)) continue;
				let val: any;
				if (linearStep !== null && col.numeric) {
					if (c > source.maxCol) {
						val = Number(srcVals[srcVals.length - 1]) + linearStep * (c - source.maxCol);
					} else {
						val = Number(srcVals[0]) - linearStep * (source.minCol - c);
					}
					val = Number(val.toPrecision(12));
				} else {
					const offset = ((c - source.minCol) % srcWidth + srcWidth) % srcWidth;
					val = srcVals[offset];
				}
				const prev = nextRows[r][col.key];
				if (!cellValuesEqual(prev, val)) {
					nextRows[r][col.key] = val;
					changes.push({ rowIndex: r, key: col.key, oldValue: prev, newValue: val });
				}
			}
		}
		return { nextRows, changes };
	}

	// Fallback: 2D tiling across target
	for (let r = target.minRow; r <= target.maxRow; r++) {
		if (r < 0 || r >= nextRows.length) continue;
		const sr = source.minRow + (((r - source.minRow) % srcHeight + srcHeight) % srcHeight);
		for (let c = target.minCol; c <= target.maxCol; c++) {
			if (isCellInRange(r, c, source)) continue;
			const col = columns[c];
			if (!isColumnEditable(col, gridEditable, true)) continue;
			const sc = source.minCol + (((c - source.minCol) % srcWidth + srcWidth) % srcWidth);
			const val = rows[sr]?.[columns[sc].key] ?? null;
			const prev = nextRows[r][col.key];
			if (!cellValuesEqual(prev, val)) {
				nextRows[r][col.key] = val;
				changes.push({ rowIndex: r, key: col.key, oldValue: prev, newValue: val });
			}
		}
	}
	return { nextRows, changes };
}

export function computeSelectionStats(
	rows: Record<string, any>[],
	columns: GridColumnSpec[],
	range: NormalizedRange,
	depthUnit: DepthUnit
): SelectionStats {
	let totalCells = 0;
	let nonEmptyCount = 0;
	let numericCount = 0;
	let sum = 0;
	let min = Infinity;
	let max = -Infinity;

	const r0 = Math.max(0, range.minRow);
	const r1 = Math.min(rows.length - 1, range.maxRow);
	const c0 = Math.max(0, range.minCol);
	const c1 = Math.min(columns.length - 1, range.maxCol);

	for (let r = r0; r <= r1; r++) {
		const row = rows[r];
		if (!row) continue;
		for (let c = c0; c <= c1; c++) {
			totalCells++;
			const col = columns[c];
			const raw = row[col.key];
			if (raw === null || raw === undefined || raw === '') continue;
			nonEmptyCount++;
			if (col.numeric) {
				const displayVal = toDisplayValue(raw, col, depthUnit);
				const n = Number(displayVal);
				if (Number.isFinite(n)) {
					numericCount++;
					sum += n;
					if (n < min) min = n;
					if (n > max) max = n;
				}
			}
		}
	}

	return {
		totalCells,
		nonEmptyCount,
		numericCount,
		sum,
		avg: numericCount > 0 ? sum / numericCount : 0,
		min: numericCount > 0 ? min : 0,
		max: numericCount > 0 ? max : 0
	};
}

export function sortRowIndices(
	rows: Record<string, any>[],
	columns: GridColumnSpec[],
	sort: SortState | null,
	depthUnit: DepthUnit
): number[] {
	const indices = rows.map((_, idx) => idx);
	if (!sort) return indices;
	const col = columns.find((c) => c.key === sort.key);
	if (!col) return indices;
	const mult = sort.dir === 'asc' ? 1 : -1;

	return indices.sort((ia, ib) => {
		const va = rows[ia]?.[col.key];
		const vb = rows[ib]?.[col.key];
		const aEmpty = va === null || va === undefined || va === '';
		const bEmpty = vb === null || vb === undefined || vb === '';
		if (aEmpty && bEmpty) return ia - ib;
		if (aEmpty) return 1; // Always push blanks to bottom
		if (bEmpty) return -1;

		if (col.numeric) {
			const na = Number(toDisplayValue(va, col, depthUnit));
			const nb = Number(toDisplayValue(vb, col, depthUnit));
			const aNan = !Number.isFinite(na);
			const bNan = !Number.isFinite(nb);
			if (aNan && bNan) return ia - ib;
			if (aNan) return 1;
			if (bNan) return -1;
			if (na !== nb) return (na - nb) * mult;
			return ia - ib;
		}
		if (col.boolean) {
			const ba = va ? 1 : 0;
			const bb = vb ? 1 : 0;
			if (ba !== bb) return (ba - bb) * mult;
			return ia - ib;
		}
		const cmp = String(va).localeCompare(String(vb), undefined, {
			numeric: true,
			sensitivity: 'base'
		});
		return cmp !== 0 ? cmp * mult : ia - ib;
	});
}

export function isPrintableEditKey(e: {
	key: string;
	ctrlKey: boolean;
	metaKey: boolean;
	altKey: boolean;
}): boolean {
	if (e.ctrlKey || e.metaKey || e.altKey) return false;
	return e.key.length === 1 && e.key !== ' ';
}

export interface IntervalOverlayMetrics {
	status: 'above' | 'below' | 'in-view';
	topPct: number;
	heightPct: number;
	topInView: boolean;
	bottomInView: boolean;
	coverageFraction: number;
	/**
	 * True when the selected interval spans almost all (or encloses all) of the current depth window.
	 * In this case, rendering a full-width translucent tint washes out the entire well plot, so the
	 * UI should render a slim left-edge bracket + compact chip instead.
	 */
	useEdgeBracketOnly: boolean;
}

export function classifyIntervalOverlay(
	topDepth: number,
	bottomDepth: number,
	viewMin: number,
	viewMax: number,
	washoutThreshold = 0.85
): IntervalOverlayMetrics | null {
	const vMin = Math.min(viewMin, viewMax);
	const vMax = Math.max(viewMin, viewMax);
	const span = vMax - vMin;
	if (!Number.isFinite(span) || span <= 0) return null;

	const lo = Math.min(topDepth, bottomDepth);
	const hi = Math.max(topDepth, bottomDepth);
	if (!Number.isFinite(lo) || !Number.isFinite(hi)) return null;

	if (hi < vMin) {
		return {
			status: 'above',
			topPct: 0,
			heightPct: 0,
			topInView: false,
			bottomInView: false,
			coverageFraction: 0,
			useEdgeBracketOnly: false
		};
	}
	if (lo > vMax) {
		return {
			status: 'below',
			topPct: 100,
			heightPct: 0,
			topInView: false,
			bottomInView: false,
			coverageFraction: 0,
			useEdgeBracketOnly: false
		};
	}

	const clippedTop = Math.max(vMin, lo);
	const clippedBot = Math.min(vMax, hi);
	const coverageFraction = Math.max(0, Math.min(1, (clippedBot - clippedTop) / span));
	const topInView = lo >= vMin && lo <= vMax;
	const bottomInView = hi >= vMin && hi <= vMax;
	const topPct = ((clippedTop - vMin) / span) * 100;
	const heightPct = Math.max(0.35, coverageFraction * 100);
	const useEdgeBracketOnly =
		(!topInView && !bottomInView) || coverageFraction >= washoutThreshold;

	return {
		status: 'in-view',
		topPct,
		heightPct,
		topInView,
		bottomInView,
		coverageFraction,
		useEdgeBracketOnly
	};
}
