<script lang="ts">
	import { onDestroy, tick } from 'svelte';
	import { fmtNum, parseClipboardTsv } from '$lib/utils/formatters';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import {
		depthFromMeters,
		displayUnitLabel,
		isDepthScaledUnit,
		type DepthUnit
	} from '$lib/utils/depthUnits';
	import {
		columnsHaveDepthKey,
		inferRowDepthTarget,
		type RowDepthTarget
	} from '$lib/utils/depthNavigation';
	import {
		applyAnchoredPaste,
		applyFillOperation,
		applyRangeClear,
		cellValuesEqual,
		computeSelectionStats,
		isCellInRange,
		isColumnEditable,
		isPrintableEditKey,
		normalizeRange,
		parseGridCellInput,
		rangeCellCount,
		serializeRangeToTsv,
		singleCellRange,
		sortRowIndices,
		type CellCoord,
		type CellRange,
		type GridCellChange,
		type GridColumnSpec,
		type NormalizedRange,
		type SortState
	} from '$lib/utils/dataGrid';

	export interface GridColumn extends GridColumnSpec {}

	export interface GridCellMeta {
		text?: string;
		badge?: string;
		badgeTitle?: string;
		muted?: boolean;
		warning?: boolean;
		title?: string;
		editValue?: string | number | null;
	}

	export type GridNavigationMode = 'explicit' | 'pan-on-select' | 'none';

	interface Props {
		columns: GridColumn[];
		rows: Record<string, any>[];
		selectedIndices?: Set<number>;
		stickyKey?: string;
		editable?: boolean;
		sortable?: boolean;
		emptyMessage?: string;
		/**
		 * Controls how row clicks interact with the center well plot:
		 * - 'explicit' (default when editable): clicks select/edit only; use ◎/⌖, Alt+Click, or Sync toggle.
		 * - 'pan-on-select' (default when read-only): clicking a row pans the plot (preserving zoom span).
		 * - 'none': disable plot navigation UI & handlers entirely.
		 */
		navigationMode?: GridNavigationMode;
		/** Explicit depth-target resolver for a row (overrides heuristic column sniffing). */
		getRowDepthTarget?: (row: Record<string, any>, rowIndex: number) => RowDepthTarget | null;
		cellMeta?: (row: Record<string, any>, col: GridColumn, rowIndex: number) => GridCellMeta | null;
		onrowclick?: (row: Record<string, any>, index: number) => void;
		oncellchange?: (rowIndex: number, key: string, newValue: any) => void;
		/** Batched change notification fired once per edit, paste, fill, clear, or undo/redo. */
		oncellschange?: (changes: GridCellChange[]) => void;
		onpasteRows?: (pastedRows: Record<string, any>[]) => void;
		ondeleteRow?: (rowIndex: number, row: Record<string, any>) => void;
		ondeleteRows?: (rowIndices: number[], deletedRows: Record<string, any>[]) => void;
	}

	let {
		columns,
		rows = $bindable([]),
		selectedIndices = $bindable<Set<number>>(new Set()),
		stickyKey,
		editable = false,
		sortable = true,
		emptyMessage = 'No records available.',
		navigationMode,
		getRowDepthTarget,
		cellMeta,
		onrowclick,
		oncellchange,
		oncellschange,
		onpasteRows,
		ondeleteRow,
		ondeleteRows
	}: Props = $props();

	const gridInstanceId = `qpp-grid-${Math.random().toString(36).slice(2, 9)}`;
	const MAX_UNDO_STACK = 40;

	let gridEl: HTMLDivElement | undefined = $state();
	let editingCell = $state<{
		viewRow: number;
		dataRow: number;
		colIdx: number;
		key: string;
		mode: 'enter' | 'edit';
		selectAll: boolean;
	} | null>(null);
	let editDraft = $state<string>('');
	let editDepthUnit: DepthUnit = 'm';
	let selectedRowIdx = $state<number | null>(null); // dataRow index
	let focusedCell = $state<CellCoord | null>(null); // visual (viewRow, col)
	let selectionRange = $state<CellRange | null>(null); // visual coordinates
	let isDraggingSelection = $state<boolean>(false);
	let isDraggingFill = $state<boolean>(false);
	let fillSourceRange = $state<NormalizedRange | null>(null);
	let fillTargetRange = $state<NormalizedRange | null>(null);
	let sortState = $state<SortState | null>(null);
	let columnWidths = $state<Record<string, number>>({});
	let resizingCol = $state<{ key: string; startX: number; startWidth: number } | null>(null);
	let lastToggledIdx = $state<number | null>(null);
	let confirmDeleteAll = $state<boolean>(false);
	let displayLimit = $state<number>(300);
	let readonlySyncPlot = $state<boolean>(true);
	let pendingSyncTimer: ReturnType<typeof setTimeout> | null = null;
	let toastMsg = $state<string | null>(null);
	let toastTimer: ReturnType<typeof setTimeout> | null = null;
	let ownsFocusedPlotDepth = false;

	// Per-grid undo/redo snapshot stacks (plain arrays; Svelte reactive counts for UI indicators)
	let undoStack: Record<string, any>[][] = [];
	let redoStack: Record<string, any>[][] = [];
	let undoCount = $state<number>(0);
	let redoCount = $state<number>(0);

	let sortedIndices = $derived(sortRowIndices(rows, columns, sortState, depthDisplay.unit));
	let visibleViewIndices = $derived(
		sortedIndices.length > displayLimit ? sortedIndices.slice(0, displayLimit) : sortedIndices
	);
	let visibleViewRows = $derived(visibleViewIndices.map((dataIdx) => rows[dataIdx]));
	let canDelete = $derived(Boolean(ondeleteRow || ondeleteRows));
	let hasAnyEditableCol = $derived(
		columns.some((col) => isColumnEditable(col, editable, true))
	);
	let effectiveNavMode = $derived<GridNavigationMode>(
		navigationMode ?? (editable ? 'explicit' : 'pan-on-select')
	);
	let hasNavigableDepth = $derived(
		effectiveNavMode !== 'none' &&
			(Boolean(getRowDepthTarget) || columnsHaveDepthKey(columns))
	);
	let effectiveSyncPlot = $derived(
		effectiveNavMode === 'explicit'
			? workbench.editableGridSyncPlot
			: effectiveNavMode === 'pan-on-select'
				? readonlySyncPlot
				: false
	);
	let normalizedSelection = $derived<NormalizedRange | null>(
		selectionRange
			? normalizeRange(selectionRange)
			: focusedCell
				? singleCellRange(focusedCell)
				: null
	);
	let selectedCellCount = $derived(rangeCellCount(normalizedSelection));
	let selectionStats = $derived(
		normalizedSelection && selectedCellCount > 1
			? computeSelectionStats(visibleViewRows, columns, normalizedSelection, depthDisplay.unit)
			: null
	);
	let showToolbar = $derived(rows.length > 0 && (canDelete || hasNavigableDepth || hasAnyEditableCol || selectedCellCount > 0));
	let extraColCount = $derived((canDelete ? 2 : 0) + (hasNavigableDepth ? 1 : 0));

	function flashToast(msg: string) {
		toastMsg = msg;
		if (toastTimer) clearTimeout(toastTimer);
		toastTimer = setTimeout(() => {
			toastMsg = null;
			toastTimer = null;
		}, 1600);
	}

	function pushUndoSnapshot(snapshotRows: Record<string, any>[]) {
		const clone = snapshotRows.map((r) => ({ ...r }));
		undoStack.push(clone);
		if (undoStack.length > MAX_UNDO_STACK) {
			undoStack.shift();
		}
		redoStack = [];
		undoCount = undoStack.length;
		redoCount = 0;
	}

	function computeSnapshotDiff(
		prevRows: Record<string, any>[],
		nextRows: Record<string, any>[]
	): GridCellChange[] {
		const changes: GridCellChange[] = [];
		const maxLen = Math.max(prevRows.length, nextRows.length);
		for (let r = 0; r < maxLen; r++) {
			const prevRow = prevRows[r];
			const nextRow = nextRows[r];
			for (const col of columns) {
				const oldVal = prevRow?.[col.key];
				const newVal = nextRow?.[col.key];
				if (!cellValuesEqual(oldVal, newVal)) {
					changes.push({ rowIndex: r, key: col.key, oldValue: oldVal, newValue: newVal });
				}
			}
		}
		return changes;
	}

	function emitCellChanges(changes: GridCellChange[]) {
		if (changes.length === 0) return;
		if (oncellschange) {
			oncellschange(changes);
			return;
		}
		if (oncellchange) {
			for (const ch of changes) {
				oncellchange(ch.rowIndex, ch.key, ch.newValue);
			}
		}
	}

	function handleUndo() {
		if (!hasAnyEditableCol || undoStack.length === 0) return;
		const currentSnapshot = rows.map((r) => ({ ...r }));
		const previous = undoStack.pop()!;
		redoStack.push(currentSnapshot);
		undoCount = undoStack.length;
		redoCount = redoStack.length;

		const changes = computeSnapshotDiff(rows, previous);
		editingCell = null;
		rows = previous;
		emitCellChanges(changes);
		flashToast('Undone');
	}

	function handleRedo() {
		if (!hasAnyEditableCol || redoStack.length === 0) return;
		const currentSnapshot = rows.map((r) => ({ ...r }));
		const next = redoStack.pop()!;
		undoStack.push(currentSnapshot);
		undoCount = undoStack.length;
		redoCount = redoStack.length;

		const changes = computeSnapshotDiff(rows, next);
		editingCell = null;
		rows = next;
		emitCellChanges(changes);
		flashToast('Redone');
	}

	function setPlotDepthTarget(target: RowDepthTarget | null) {
		ownsFocusedPlotDepth = target !== null;
		workbench.setFocusedTableDepth(target);
	}

	function toggleSyncPlot() {
		if (effectiveNavMode === 'explicit') {
			workbench.editableGridSyncPlot = !workbench.editableGridSyncPlot;
			if (!workbench.editableGridSyncPlot && ownsFocusedPlotDepth) {
				setPlotDepthTarget(null);
			}
		} else if (effectiveNavMode === 'pan-on-select') {
			readonlySyncPlot = !readonlySyncPlot;
			if (!readonlySyncPlot && ownsFocusedPlotDepth) {
				setPlotDepthTarget(null);
			}
		}
	}

	function cancelPendingSync() {
		if (pendingSyncTimer) {
			clearTimeout(pendingSyncTimer);
			pendingSyncTimer = null;
		}
	}

	function handleWindowMouseMove(e: MouseEvent) {
		if (resizingCol) {
			const delta = e.clientX - resizingCol.startX;
			const nextWidth = Math.max(44, Math.min(480, Math.round(resizingCol.startWidth + delta)));
			columnWidths = { ...columnWidths, [resizingCol.key]: nextWidth };
		}
	}

	function handleWindowMouseUp() {
		if (resizingCol) {
			resizingCol = null;
		}
		if (isDraggingSelection) {
			isDraggingSelection = false;
		}
		if (isDraggingFill) {
			const src = fillSourceRange;
			const tgt = fillTargetRange;
			isDraggingFill = false;
			fillSourceRange = null;
			fillTargetRange = null;
			if (src && tgt) {
				commitFillRange(src, tgt);
			}
		}
	}

	onDestroy(() => {
		cancelPendingSync();
		if (toastTimer) clearTimeout(toastTimer);
		if (ownsFocusedPlotDepth) {
			workbench.setFocusedTableDepth(null);
			ownsFocusedPlotDepth = false;
		}
	});

	// Keep selectedIndices & focus valid when rows array changes
	$effect(() => {
		const len = rows.length;
		const visLen = visibleViewIndices.length;
		const colLen = columns.length;
		confirmDeleteAll = false;
		if (selectedRowIdx !== null && selectedRowIdx >= len) {
			selectedRowIdx = len > 0 ? len - 1 : null;
		}
		if (focusedCell !== null) {
			if (visLen === 0 || colLen === 0) {
				focusedCell = null;
				selectionRange = null;
			} else if (focusedCell.row >= visLen || focusedCell.col >= colLen) {
				const clamped = {
					row: Math.min(focusedCell.row, visLen - 1),
					col: Math.min(focusedCell.col, colLen - 1)
				};
				focusedCell = clamped;
				selectionRange = { start: clamped, end: clamped };
			}
		}
		if (selectedIndices.size > 0) {
			let needsPrune = false;
			for (const idx of selectedIndices) {
				if (idx < 0 || idx >= len) {
					needsPrune = true;
					break;
				}
			}
			if (needsPrune) {
				const next = new Set<number>();
				for (const idx of selectedIndices) {
					if (idx >= 0 && idx < len) next.add(idx);
				}
				selectedIndices = next;
			}
		}
	});

	let allSelected = $derived(rows.length > 0 && selectedIndices.size === rows.length);
	let someSelected = $derived(selectedIndices.size > 0 && selectedIndices.size < rows.length);

	function resolveRowDepth(row: Record<string, any>, dataRowIdx: number): RowDepthTarget | null {
		if (!hasNavigableDepth) return null;
		return getRowDepthTarget
			? getRowDepthTarget(row, dataRowIdx)
			: inferRowDepthTarget(row, columns);
	}

	function panToTarget(target: RowDepthTarget) {
		if (target.kind === 'interval') {
			workbench.panToDepth((target.top + target.bottom) / 2, {
				index: target.index,
				label: target.label
			});
		} else {
			workbench.panToDepth(target.depth, {
				index: target.index,
				label: target.label
			});
		}
	}

	function locateTarget(target: RowDepthTarget, tightZoom = false) {
		if (target.kind === 'interval') {
			workbench.zoomToDepthInterval(target.top, target.bottom, {
				index: target.index,
				label: target.label
			});
		} else {
			workbench.locateDepth(target.depth, {
				index: target.index,
				label: target.label,
				tight: tightZoom
			});
		}
	}

	function handleLocateButtonClick(row: Record<string, any>, dataRowIdx: number, e: MouseEvent) {
		e.stopPropagation();
		cancelPendingSync();
		selectedRowIdx = dataRowIdx;
		const target = resolveRowDepth(row, dataRowIdx);
		if (!target) return;
		setPlotDepthTarget(target);
		locateTarget(target, e.shiftKey);
	}

	function toggleSort(col: GridColumn) {
		if (!sortable || col.sortable === false) return;
		editingCell = null;
		if (!sortState || sortState.key !== col.key) {
			sortState = { key: col.key, dir: 'asc' };
		} else if (sortState.dir === 'asc') {
			sortState = { key: col.key, dir: 'desc' };
		} else {
			sortState = null;
		}
		focusedCell = null;
		selectionRange = null;
	}

	function startColumnResize(col: GridColumn, e: MouseEvent) {
		e.preventDefault();
		e.stopPropagation();
		const th = (e.currentTarget as HTMLElement | null)?.parentElement;
		const startWidth = th ? th.getBoundingClientRect().width : 80;
		resizingCol = { key: col.key, startX: e.clientX, startWidth };
	}

	function resetColumnWidth(col: GridColumn, e: MouseEvent) {
		e.preventDefault();
		e.stopPropagation();
		if (col.key in columnWidths) {
			const next = { ...columnWidths };
			delete next[col.key];
			columnWidths = next;
		}
	}

	function toggleSelectAll() {
		confirmDeleteAll = false;
		if (allSelected) {
			selectedIndices = new Set();
			lastToggledIdx = null;
		} else {
			const next = new Set<number>();
			for (let i = 0; i < rows.length; i++) {
				next.add(i);
			}
			selectedIndices = next;
		}
	}

	function toggleRowSelection(viewRowIdx: number, dataRowIdx: number, e: MouseEvent) {
		e.stopPropagation();
		confirmDeleteAll = false;
		const next = new Set(selectedIndices);
		const shouldSelect = !next.has(dataRowIdx);

		if (e.shiftKey && lastToggledIdx !== null && lastToggledIdx !== viewRowIdx) {
			const start = Math.min(lastToggledIdx, viewRowIdx);
			const end = Math.max(lastToggledIdx, viewRowIdx);
			for (let v = start; v <= end; v++) {
				const dIdx = visibleViewIndices[v];
				if (dIdx !== undefined) {
					if (shouldSelect) next.add(dIdx);
					else next.delete(dIdx);
				}
			}
		} else {
			if (shouldSelect) next.add(dataRowIdx);
			else next.delete(dataRowIdx);
		}

		selectedIndices = next;
		lastToggledIdx = viewRowIdx;
	}

	function deleteIndices(indicesToRemove: number[]) {
		if (!indicesToRemove.length) return;
		const sortedAsc = [...new Set(indicesToRemove)]
			.filter((i) => i >= 0 && i < rows.length)
			.sort((a, b) => a - b);
		if (!sortedAsc.length) return;

		const deletedRows = sortedAsc.map((i) => rows[i]);
		selectedIndices = new Set();
		lastToggledIdx = null;
		confirmDeleteAll = false;

		if (ondeleteRows) {
			ondeleteRows(sortedAsc, deletedRows);
		} else if (ondeleteRow) {
			for (let i = sortedAsc.length - 1; i >= 0; i--) {
				const idx = sortedAsc[i];
				ondeleteRow(idx, rows[idx]);
			}
		}
	}

	function handleDeleteSelected() {
		if (selectedIndices.size === 0) return;
		deleteIndices(Array.from(selectedIndices));
	}

	function handleDeleteAll() {
		if (rows.length === 0) return;
		if (!confirmDeleteAll) {
			confirmDeleteAll = true;
			return;
		}
		const allIdx = Array.from({ length: rows.length }, (_, i) => i);
		deleteIndices(allIdx);
	}

	function scrollCellIntoView(viewRowIdx: number, colIdx: number) {
		const cellEl = gridEl?.querySelector(
			`td[data-vrow="${viewRowIdx}"][data-col="${colIdx}"]`
		);
		if (cellEl && typeof cellEl.scrollIntoView === 'function') {
			cellEl.scrollIntoView({ block: 'nearest', inline: 'nearest' });
			return;
		}
		const rowEl = gridEl?.querySelector(`tr[data-vrow="${viewRowIdx}"]`);
		if (rowEl && typeof rowEl.scrollIntoView === 'function') {
			rowEl.scrollIntoView({ block: 'nearest' });
		}
	}

	function focusEditInput(node: HTMLInputElement, selectAll: boolean) {
		node.focus({ preventScroll: true });
		if (selectAll) {
			node.select();
		} else {
			const len = node.value.length;
			node.setSelectionRange(len, len);
		}
		return {};
	}

	function moveFocusTo(viewRow: number, col: number, extendSelection = false) {
		const totalRows = visibleViewIndices.length;
		const totalCols = columns.length;
		if (totalRows === 0 || totalCols === 0) return;

		const clampedRow = Math.max(0, Math.min(totalRows - 1, viewRow));
		const clampedCol = Math.max(0, Math.min(totalCols - 1, col));
		const nextCoord: CellCoord = { row: clampedRow, col: clampedCol };

		if (extendSelection && selectionRange) {
			selectionRange = { start: selectionRange.start, end: nextCoord };
		} else if (extendSelection && focusedCell) {
			selectionRange = { start: focusedCell, end: nextCoord };
		} else {
			selectionRange = { start: nextCoord, end: nextCoord };
		}

		const prevDataRow = selectedRowIdx;
		focusedCell = nextCoord;
		const dataRowIdx = visibleViewIndices[clampedRow];
		selectedRowIdx = dataRowIdx;
		scrollCellIntoView(clampedRow, clampedCol);

		if (dataRowIdx !== prevDataRow) {
			const row = rows[dataRowIdx];
			if (row) {
				onrowclick?.(row, dataRowIdx);
				const target = resolveRowDepth(row, dataRowIdx);
				if (target && effectiveSyncPlot) {
					setPlotDepthTarget(target);
					panToTarget(target);
				}
			}
		}
	}

	function startEdit(
		viewRowIdx: number,
		col: GridColumn,
		colIdx: number,
		opts: { initialDraft?: string; mode?: 'enter' | 'edit'; selectAll?: boolean } = {}
	) {
		cancelPendingSync();
		if (!isColumnEditable(col, editable, false)) return;
		const dataRowIdx = visibleViewIndices[viewRowIdx];
		if (dataRowIdx === undefined || !rows[dataRowIdx]) return;

		const coord: CellCoord = { row: viewRowIdx, col: colIdx };
		selectedRowIdx = dataRowIdx;
		focusedCell = coord;
		selectionRange = { start: coord, end: coord };
		editDepthUnit = depthDisplay.unit;

		if (opts.initialDraft !== undefined) {
			editDraft = opts.initialDraft;
		} else {
			const meta = cellMeta?.(rows[dataRowIdx], col, dataRowIdx) ?? null;
			const cur =
				meta && meta.editValue !== undefined ? meta.editValue : rows[dataRowIdx]?.[col.key];
			editDraft =
				cur === null || cur === undefined
					? ''
					: String(
							isDepthScaledUnit(col.unit) && Number.isFinite(Number(cur))
								? Number(depthFromMeters(Number(cur), editDepthUnit).toPrecision(10))
								: cur
						);
		}

		editingCell = {
			viewRow: viewRowIdx,
			dataRow: dataRowIdx,
			colIdx,
			key: col.key,
			mode: opts.mode ?? 'edit',
			selectAll: opts.selectAll ?? opts.initialDraft === undefined
		};
		scrollCellIntoView(viewRowIdx, colIdx);
	}

	function commitEdit() {
		if (!editingCell) return;
		const { dataRow, colIdx, key } = editingCell;
		const col = columns[colIdx];
		editingCell = null;
		if (!col || !rows[dataRow]) return;

		const finalVal = parseGridCellInput(editDraft, col, editDepthUnit);
		const prevVal = rows[dataRow][key];
		if (cellValuesEqual(prevVal, finalVal)) return;

		pushUndoSnapshot(rows);
		rows[dataRow] = { ...rows[dataRow], [key]: finalVal };
		emitCellChanges([{ rowIndex: dataRow, key, oldValue: prevVal, newValue: finalVal }]);
	}

	function cancelEdit() {
		editingCell = null;
		gridEl?.focus({ preventScroll: true });
	}

	function applyViewRowsPatch(
		mutator: (viewRows: Record<string, any>[]) => {
			nextRows: Record<string, any>[];
			changes: GridCellChange[];
			appendedRows?: Record<string, any>[];
		},
		toastLabel?: string
	): boolean {
		const viewRows = visibleViewRows;
		const result = mutator(viewRows);
		const hasAppended = Boolean(result.appendedRows && result.appendedRows.length > 0);
		if (result.changes.length === 0 && !hasAppended) return false;

		pushUndoSnapshot(rows);
		const nextUnderlying = rows.map((r) => ({ ...r }));
		const mappedChanges: GridCellChange[] = [];

		for (const ch of result.changes) {
			if (ch.rowIndex < visibleViewIndices.length) {
				const dataIdx = visibleViewIndices[ch.rowIndex];
				nextUnderlying[dataIdx] = { ...nextUnderlying[dataIdx], [ch.key]: ch.newValue };
				mappedChanges.push({ ...ch, rowIndex: dataIdx });
			} else {
				const overflowOffset = ch.rowIndex - visibleViewIndices.length;
				const targetIdx = rows.length + overflowOffset;
				while (nextUnderlying.length <= targetIdx) {
					const blank: Record<string, any> = {};
					for (const c of columns) blank[c.key] = c.numeric || c.boolean ? null : '';
					nextUnderlying.push(blank);
				}
				nextUnderlying[targetIdx] = { ...nextUnderlying[targetIdx], [ch.key]: ch.newValue };
				mappedChanges.push({ ...ch, rowIndex: targetIdx });
			}
		}

		// Ensure any overflow rows without explicit changes are still present
		if (result.appendedRows && result.appendedRows.length > 0) {
			const expectedLen = rows.length + result.appendedRows.length;
			for (let i = nextUnderlying.length; i < expectedLen; i++) {
				nextUnderlying.push({ ...result.appendedRows[i - rows.length] });
			}
		}

		rows = nextUnderlying;
		emitCellChanges(mappedChanges);
		if (toastLabel) flashToast(toastLabel);
		return true;
	}

	function commitFillRange(source: NormalizedRange, target: NormalizedRange) {
		const changed = applyViewRowsPatch(
			(viewRows) =>
				applyFillOperation({
					rows: viewRows,
					columns,
					source,
					target,
					gridEditable: editable
				}),
			'Filled'
		);
		if (changed) {
			selectionRange = {
				start: { row: target.minRow, col: target.minCol },
				end: { row: target.maxRow, col: target.maxCol }
			};
		}
	}

	function handleFillDownShortcut() {
		if (!hasAnyEditableCol || !normalizedSelection) return;
		const sel = normalizedSelection;
		if (sel.minRow === sel.maxRow) {
			// Single row selected: copy from row directly above (classic Excel Ctrl+D)
			if (sel.minRow === 0) return;
			commitFillRange(
				{ minRow: sel.minRow - 1, maxRow: sel.minRow - 1, minCol: sel.minCol, maxCol: sel.maxCol },
				{ minRow: sel.minRow - 1, maxRow: sel.minRow, minCol: sel.minCol, maxCol: sel.maxCol }
			);
		} else {
			commitFillRange(
				{ minRow: sel.minRow, maxRow: sel.minRow, minCol: sel.minCol, maxCol: sel.maxCol },
				sel
			);
		}
	}

	function handleClearSelection() {
		if (!hasAnyEditableCol || !normalizedSelection) return;
		const range = normalizedSelection;
		applyViewRowsPatch(
			(viewRows) =>
				applyRangeClear({
					rows: viewRows,
					columns,
					range,
					gridEditable: editable
				}),
			rangeCellCount(range) > 1 ? `Cleared ${rangeCellCount(range)} cells` : undefined
		);
	}

	async function copySelectionToClipboard(includeHeaders: boolean) {
		if (visibleViewRows.length === 0 || columns.length === 0) return;
		const range: NormalizedRange =
			normalizedSelection && (selectedCellCount > 1 || !includeHeaders)
				? normalizedSelection
				: {
						minRow: 0,
						maxRow: visibleViewRows.length - 1,
						minCol: 0,
						maxCol: columns.length - 1
					};
		const tsv = serializeRangeToTsv(
			visibleViewRows,
			columns,
			range,
			depthDisplay.unit,
			includeHeaders
		);
		if (!tsv) return;
		try {
			await navigator.clipboard.writeText(tsv);
			const n = rangeCellCount(range);
			flashToast(
				includeHeaders
					? `Copied ${n} cell${n === 1 ? '' : 's'} with headers`
					: `Copied ${n} cell${n === 1 ? '' : 's'}`
			);
		} catch {
			// Ignore clipboard permission denials outside secure context
		}
	}

	function handleInputKeydown(e: KeyboardEvent) {
		if (!editingCell) return;
		const { viewRow, colIdx, mode } = editingCell;

		if (e.key === 'Enter') {
			e.preventDefault();
			commitEdit();
			moveFocusTo(viewRow + (e.shiftKey ? -1 : 1), colIdx, false);
			tick().then(() => gridEl?.focus({ preventScroll: true }));
			return;
		}
		if (e.key === 'Tab') {
			e.preventDefault();
			commitEdit();
			let nextCol = colIdx + (e.shiftKey ? -1 : 1);
			let nextRow = viewRow;
			if (nextCol >= columns.length) {
				nextCol = 0;
				nextRow = Math.min(visibleViewIndices.length - 1, viewRow + 1);
			} else if (nextCol < 0) {
				nextCol = columns.length - 1;
				nextRow = Math.max(0, viewRow - 1);
			}
			moveFocusTo(nextRow, nextCol, false);
			tick().then(() => gridEl?.focus({ preventScroll: true }));
			return;
		}
		if (e.key === 'Escape') {
			e.preventDefault();
			cancelEdit();
			return;
		}
		if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
			if (columns[colIdx]?.options?.length) return;
			e.preventDefault();
			commitEdit();
			moveFocusTo(viewRow + (e.key === 'ArrowDown' ? 1 : -1), colIdx, false);
			tick().then(() => gridEl?.focus({ preventScroll: true }));
			return;
		}
		if (mode === 'enter' && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
			e.preventDefault();
			commitEdit();
			moveFocusTo(viewRow, colIdx + (e.key === 'ArrowRight' ? 1 : -1), false);
			tick().then(() => gridEl?.focus({ preventScroll: true }));
		}
	}

	function handleGridKeydown(e: KeyboardEvent) {
		if (editingCell !== null) return;
		const tag = (e.target as HTMLElement | null)?.tagName;
		if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

		const mod = e.ctrlKey || e.metaKey;

		// Undo / Redo
		if (mod && e.key.toLowerCase() === 'z' && !e.shiftKey) {
			if (hasAnyEditableCol && undoStack.length > 0) {
				e.preventDefault();
				handleUndo();
			}
			return;
		}
		if (mod && (e.key.toLowerCase() === 'y' || (e.key.toLowerCase() === 'z' && e.shiftKey))) {
			if (hasAnyEditableCol && redoStack.length > 0) {
				e.preventDefault();
				handleRedo();
			}
			return;
		}

		// Select all cells (Ctrl+A)
		if (mod && e.key.toLowerCase() === 'a') {
			if (visibleViewIndices.length > 0 && columns.length > 0) {
				e.preventDefault();
				const start: CellCoord = { row: 0, col: 0 };
				const end: CellCoord = {
					row: visibleViewIndices.length - 1,
					col: columns.length - 1
				};
				focusedCell = focusedCell ?? start;
				selectionRange = { start, end };
			}
			return;
		}

		// Copy with headers (Ctrl+Shift+C)
		if (mod && e.shiftKey && e.key.toLowerCase() === 'c') {
			e.preventDefault();
			void copySelectionToClipboard(true);
			return;
		}

		// Fill Down (Ctrl+D)
		if (mod && e.key.toLowerCase() === 'd') {
			if (hasAnyEditableCol && normalizedSelection) {
				e.preventDefault();
				handleFillDownShortcut();
			}
			return;
		}

		// Delete / Backspace: delete checked rows if rows are checked and selection is <=1 cell; else clear selected cell(s)
		if (e.key === 'Delete' || e.key === 'Backspace') {
			if (canDelete && selectedIndices.size > 0 && selectedCellCount <= 1) {
				e.preventDefault();
				handleDeleteSelected();
				return;
			}
			if (hasAnyEditableCol && normalizedSelection) {
				e.preventDefault();
				if (e.key === 'Backspace' && selectedCellCount === 1 && focusedCell) {
					const col = columns[focusedCell.col];
					if (isColumnEditable(col, editable, false)) {
						startEdit(focusedCell.row, col, focusedCell.col, {
							initialDraft: '',
							mode: 'enter',
							selectAll: false
						});
						return;
					}
				}
				handleClearSelection();
				return;
			}
		}

		if (visibleViewIndices.length === 0 || columns.length === 0) return;

		// Arrow navigation (with Shift range selection and Ctrl/Cmd edge jump)
		if (
			e.key === 'ArrowDown' ||
			e.key === 'ArrowUp' ||
			e.key === 'ArrowLeft' ||
			e.key === 'ArrowRight'
		) {
			e.preventDefault();
			const base =
				e.shiftKey && selectionRange
					? selectionRange.end
					: (focusedCell ?? { row: 0, col: 0 });
			let nextRow = base.row;
			let nextCol = base.col;

			if (e.key === 'ArrowDown') {
				nextRow = mod ? visibleViewIndices.length - 1 : base.row + 1;
			} else if (e.key === 'ArrowUp') {
				nextRow = mod ? 0 : base.row - 1;
			} else if (e.key === 'ArrowRight') {
				nextCol = mod ? columns.length - 1 : base.col + 1;
			} else if (e.key === 'ArrowLeft') {
				nextCol = mod ? 0 : base.col - 1;
			}

			if (e.shiftKey && selectionRange) {
				const clampedRow = Math.max(0, Math.min(visibleViewIndices.length - 1, nextRow));
				const clampedCol = Math.max(0, Math.min(columns.length - 1, nextCol));
				selectionRange = { start: selectionRange.start, end: { row: clampedRow, col: clampedCol } };
				scrollCellIntoView(clampedRow, clampedCol);
			} else {
				moveFocusTo(nextRow, nextCol, false);
			}
			return;
		}

		// Tab / Shift+Tab navigation across cells
		if (e.key === 'Tab' && focusedCell) {
			e.preventDefault();
			let nextCol = focusedCell.col + (e.shiftKey ? -1 : 1);
			let nextRow = focusedCell.row;
			if (nextCol >= columns.length) {
				if (nextRow < visibleViewIndices.length - 1) {
					nextCol = 0;
					nextRow += 1;
				} else {
					nextCol = columns.length - 1;
				}
			} else if (nextCol < 0) {
				if (nextRow > 0) {
					nextCol = columns.length - 1;
					nextRow -= 1;
				} else {
					nextCol = 0;
				}
			}
			moveFocusTo(nextRow, nextCol, false);
			return;
		}

		// Home / End
		if (e.key === 'Home') {
			e.preventDefault();
			const curRow = focusedCell?.row ?? 0;
			moveFocusTo(mod ? 0 : curRow, 0, e.shiftKey);
			return;
		}
		if (e.key === 'End') {
			e.preventDefault();
			const curRow = focusedCell?.row ?? 0;
			moveFocusTo(
				mod ? visibleViewIndices.length - 1 : curRow,
				columns.length - 1,
				e.shiftKey
			);
			return;
		}

		// Enter / F2 to edit focused cell
		if (e.key === 'Enter' || e.key === 'F2') {
			if (!focusedCell) return;
			const col = columns[focusedCell.col];
			if (isColumnEditable(col, editable, false)) {
				e.preventDefault();
				startEdit(focusedCell.row, col, focusedCell.col, {
					mode: 'edit',
					selectAll: e.key === 'Enter'
				});
				return;
			}
			const firstEditableIdx = columns.findIndex((c) => isColumnEditable(c, editable, false));
			if (firstEditableIdx !== -1) {
				e.preventDefault();
				startEdit(focusedCell.row, columns[firstEditableIdx], firstEditableIdx, {
					mode: 'edit',
					selectAll: e.key === 'Enter'
				});
			}
			return;
		}

		// Space toggles boolean column
		if (e.key === ' ' && focusedCell) {
			const col = columns[focusedCell.col];
			if (col?.boolean && isColumnEditable(col, editable, true)) {
				e.preventDefault();
				const dataRowIdx = visibleViewIndices[focusedCell.row];
				if (dataRowIdx !== undefined && rows[dataRowIdx]) {
					const prev = Boolean(rows[dataRowIdx][col.key]);
					const nextVal = !prev;
					pushUndoSnapshot(rows);
					rows[dataRowIdx] = { ...rows[dataRowIdx], [col.key]: nextVal };
					emitCellChanges([
						{ rowIndex: dataRowIdx, key: col.key, oldValue: prev, newValue: nextVal }
					]);
				}
			}
			return;
		}

		// Escape clears selection & plot highlight
		if (e.key === 'Escape') {
			selectedRowIdx = null;
			focusedCell = null;
			selectionRange = null;
			if (ownsFocusedPlotDepth) {
				setPlotDepthTarget(null);
			}
			return;
		}

		// Type-to-edit (classic Excel: click a cell and start typing immediately!)
		if (focusedCell && isPrintableEditKey(e)) {
			const col = columns[focusedCell.col];
			if (isColumnEditable(col, editable, false)) {
				e.preventDefault();
				startEdit(focusedCell.row, col, focusedCell.col, {
					initialDraft: e.key,
					mode: 'enter',
					selectAll: false
				});
			}
		}
	}

	function handleCellMouseDown(viewRowIdx: number, colIdx: number, e: MouseEvent) {
		if (e.button !== 0) return;
		const targetEl = e.target as HTMLElement | null;
		if (targetEl?.closest('input, textarea, select, button')) return;

		if (editingCell !== null) {
			if (editingCell.viewRow === viewRowIdx && editingCell.colIdx === colIdx) return;
			commitEdit();
		}

		gridEl?.focus({ preventScroll: true });

		const coord: CellCoord = { row: viewRowIdx, col: colIdx };
		if (e.shiftKey && focusedCell) {
			selectionRange = { start: focusedCell, end: coord };
		} else {
			focusedCell = coord;
			selectionRange = { start: coord, end: coord };
			isDraggingSelection = true;
		}
	}

	function handleCellMouseEnter(viewRowIdx: number, colIdx: number) {
		if (isDraggingSelection && selectionRange) {
			selectionRange = { start: selectionRange.start, end: { row: viewRowIdx, col: colIdx } };
			return;
		}
		if (isDraggingFill && fillSourceRange) {
			const src = fillSourceRange;
			const rowDist =
				viewRowIdx > src.maxRow
					? viewRowIdx - src.maxRow
					: viewRowIdx < src.minRow
						? src.minRow - viewRowIdx
						: 0;
			const colDist =
				colIdx > src.maxCol
					? colIdx - src.maxCol
					: colIdx < src.minCol
						? src.minCol - colIdx
						: 0;

			if (rowDist === 0 && colDist === 0) {
				fillTargetRange = src;
			} else if (rowDist >= colDist) {
				fillTargetRange = {
					minRow: Math.min(src.minRow, viewRowIdx),
					maxRow: Math.max(src.maxRow, viewRowIdx),
					minCol: src.minCol,
					maxCol: src.maxCol
				};
			} else {
				fillTargetRange = {
					minRow: src.minRow,
					maxRow: src.maxRow,
					minCol: Math.min(src.minCol, colIdx),
					maxCol: Math.max(src.maxCol, colIdx)
				};
			}
		}
	}

	function handleFillHandleMouseDown(e: MouseEvent) {
		if (e.button !== 0 || !normalizedSelection || !hasAnyEditableCol) return;
		e.preventDefault();
		e.stopPropagation();
		isDraggingFill = true;
		fillSourceRange = normalizedSelection;
		fillTargetRange = normalizedSelection;
	}

	function handleRowClick(row: Record<string, any>, dataRowIdx: number, e: MouseEvent) {
		if (editingCell !== null) return;
		const targetEl = e.target as HTMLElement | null;
		if (targetEl?.closest('input, textarea, select, button')) return;

		selectedRowIdx = dataRowIdx;
		onrowclick?.(row, dataRowIdx);

		const depthTarget = resolveRowDepth(row, dataRowIdx);

		// Alt+Click always locates & highlights the row immediately (even when Sync is OFF)
		if (e.altKey && depthTarget) {
			cancelPendingSync();
			setPlotDepthTarget(depthTarget);
			locateTarget(depthTarget, e.shiftKey);
			return;
		}

		// Only couple to the center well plot when Sync is ON and not dragging a multi-cell range
		if (!effectiveSyncPlot || !depthTarget || e.detail > 1 || selectedCellCount > 1) {
			cancelPendingSync();
			return;
		}

		cancelPendingSync();
		if (hasAnyEditableCol) {
			pendingSyncTimer = setTimeout(() => {
				pendingSyncTimer = null;
				if (editingCell === null) {
					setPlotDepthTarget(depthTarget);
					panToTarget(depthTarget);
				}
			}, 180);
		} else {
			setPlotDepthTarget(depthTarget);
			panToTarget(depthTarget);
		}
	}

	function handleCopy(e: ClipboardEvent) {
		// Never hijack native Ctrl+C inside an active cell editor or form input!
		if (editingCell !== null) return;
		const targetEl = e.target as HTMLElement | null;
		if (targetEl?.closest('input, textarea, select')) return;
		if (!visibleViewRows.length || !columns.length) return;

		const range: NormalizedRange = normalizedSelection ?? {
			minRow: 0,
			maxRow: visibleViewRows.length - 1,
			minCol: 0,
			maxCol: columns.length - 1
		};
		const includeHeaders = normalizedSelection === null;
		const tsv = serializeRangeToTsv(
			visibleViewRows,
			columns,
			range,
			depthDisplay.unit,
			includeHeaders
		);
		e.clipboardData?.setData('text/plain', tsv);
		e.preventDefault();
		const n = rangeCellCount(range);
		flashToast(`Copied ${n} cell${n === 1 ? '' : 's'}`);
	}

	function handlePaste(e: ClipboardEvent) {
		// Never hijack native Ctrl+V inside an active cell editor or form input!
		if (editingCell !== null) return;
		const targetEl = e.target as HTMLElement | null;
		if (targetEl?.closest('input, textarea, select')) return;
		if (!hasAnyEditableCol && !onpasteRows) return;

		const raw = e.clipboardData?.getData('text/plain');
		if (!raw) return;
		e.preventDefault();

		const matrix = parseClipboardTsv(raw);
		if (matrix.length === 0) return;

		const previewRes = applyAnchoredPaste({
			rows: visibleViewRows,
			columns,
			matrix,
			anchor: focusedCell,
			selection: normalizedSelection,
			gridEditable: editable,
			depthUnit: depthDisplay.unit,
			allowRowAppend: true
		});

		if (previewRes.mode === 'append-rows') {
			if (previewRes.appendedRows.length === 0) return;
			pushUndoSnapshot(rows);
			if (onpasteRows) {
				onpasteRows(previewRes.appendedRows);
			} else {
				rows = [...rows, ...previewRes.appendedRows];
			}
			flashToast(
				`Pasted ${previewRes.appendedRows.length} row${previewRes.appendedRows.length === 1 ? '' : 's'}`
			);
			return;
		}

		const applied = applyViewRowsPatch(
			() => ({
				nextRows: previewRes.nextRows,
				changes: previewRes.changes,
				appendedRows: previewRes.appendedRows
			}),
			previewRes.changes.length > 0
				? `Pasted ${previewRes.changes.length} cell${previewRes.changes.length === 1 ? '' : 's'}`
				: undefined
		);

		if (applied && previewRes.appliedRange) {
			selectionRange = {
				start: { row: previewRes.appliedRange.minRow, col: previewRes.appliedRange.minCol },
				end: { row: previewRes.appliedRange.maxRow, col: previewRes.appliedRange.maxCol }
			};
			focusedCell = { row: previewRes.appliedRange.minRow, col: previewRes.appliedRange.minCol };
		}
	}
</script>

<svelte:window onmousemove={handleWindowMouseMove} onmouseup={handleWindowMouseUp} />

<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
<!-- svelte-ignore a11y_no_static_element_interactions -->
<div
	bind:this={gridEl}
	role="grid"
	tabindex="0"
	oncopy={handleCopy}
	onpaste={handlePaste}
	onkeydown={handleGridKeydown}
	class="flex h-full w-full flex-col overflow-hidden border border-[var(--border-hairline)] bg-[var(--bg-surface)] focus:outline-none"
>
	{#if showToolbar}
		<div
			class="flex h-6 shrink-0 items-center justify-between gap-1.5 border-b border-[var(--border-hairline)] px-2 text-[10px] {selectedIndices.size >
			0
				? 'bg-blue-50/70 text-[var(--text-primary)]'
				: 'bg-[var(--bg-app)] text-[var(--text-muted)]'}"
		>
			<div class="flex min-w-0 items-center gap-1.5 truncate">
				{#if toastMsg}
					<span class="font-semibold text-emerald-700">{toastMsg}</span>
				{:else if selectedIndices.size > 0}
					<span class="font-semibold text-[var(--accent-primary)]">
						{selectedIndices.size} of {rows.length} selected
					</span>
				{:else}
					<span class="truncate">
						{rows.length}
						{rows.length === 1 ? 'row' : 'rows'}
						{#if hasAnyEditableCol && hasNavigableDepth}
							· Type/Dbl-click to edit · ◎ or Alt+click to locate
						{:else if hasAnyEditableCol}
							· Click &amp; type to edit · Drag fill handle · Ctrl+C/V
						{:else if canDelete}
							· Check or Shift+click to multi-select
						{:else if hasNavigableDepth}
							· Drag to select · Ctrl+C to copy · ◎ or Alt+click to locate
						{:else}
							· Drag to select · Ctrl+C to copy
						{/if}
					</span>
				{/if}
			</div>
			<div class="flex shrink-0 items-center gap-1">
				{#if hasAnyEditableCol && (undoCount > 0 || redoCount > 0)}
					<button
						type="button"
						disabled={undoCount === 0}
						onclick={handleUndo}
						title="Undo last grid edit (Ctrl+Z)"
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0.5 font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] disabled:opacity-35"
					>
						↶
					</button>
					<button
						type="button"
						disabled={redoCount === 0}
						onclick={handleRedo}
						title="Redo grid edit (Ctrl+Y)"
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0.5 font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] disabled:opacity-35"
					>
						↷
					</button>
				{/if}
				<button
					type="button"
					onclick={() => void copySelectionToClipboard(true)}
					title={selectedCellCount > 1
						? 'Copy selected cells with headers as TSV (Ctrl+Shift+C)'
						: 'Copy table with headers as TSV for Excel (Ctrl+Shift+C)'}
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
				>
					Copy TSV
				</button>
				{#if hasNavigableDepth}
					<button
						type="button"
						aria-pressed={effectiveSyncPlot}
						onclick={toggleSyncPlot}
						title={effectiveSyncPlot
							? 'Auto-pan & highlight well plot on row select / ↑↓ keys (preserves zoom scale). Click to disable.'
							: 'Plot sync off: clicks only select/edit without tinting the well plot. Click to auto-pan on select, or use ◎ / Alt+click.'}
						class="flex items-center gap-0.5 rounded-xs border px-1.5 py-0.5 font-medium transition-colors {effectiveSyncPlot
							? 'border-indigo-500/80 bg-indigo-50 font-semibold text-indigo-700 hover:bg-indigo-100'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
					>
						<span aria-hidden="true">◎</span>
						<span>{effectiveSyncPlot ? 'Sync ON' : 'Sync'}</span>
					</button>
				{/if}
				{#if canDelete}
					<button
						type="button"
						onclick={toggleSelectAll}
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
					>
						{allSelected ? 'Deselect All' : `Select All (${rows.length})`}
					</button>
					{#if selectedIndices.size > 0}
						<button
							type="button"
							onclick={handleDeleteSelected}
							title="Delete selected rows (or press Delete key)"
							class="rounded-xs bg-red-600 px-1.5 py-0.5 font-semibold text-white hover:bg-red-700"
						>
							Delete Selected ({selectedIndices.size})
						</button>
					{/if}
					{#if confirmDeleteAll}
						<button
							type="button"
							onclick={handleDeleteAll}
							class="rounded-xs bg-red-600 px-1.5 py-0.5 font-semibold text-white hover:bg-red-700"
						>
							Confirm Delete All ({rows.length})?
						</button>
						<button
							type="button"
							onclick={() => (confirmDeleteAll = false)}
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
						>
							Cancel
						</button>
					{:else if !allSelected}
						<button
							type="button"
							onclick={handleDeleteAll}
							class="rounded-xs border border-red-200 bg-red-50/70 px-1.5 py-0.5 font-semibold text-red-700 hover:bg-red-100"
						>
							Delete All
						</button>
					{/if}
				{/if}
			</div>
		</div>
	{/if}

	<div class="relative min-h-0 flex-1 overflow-auto">
		<table class="w-full border-collapse text-left text-xs select-none">
			<thead class="sticky top-0 z-20 bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
				<tr class="h-7 border-b border-[var(--border-hairline)]">
					{#if canDelete}
						<th
							class="w-7 border-r border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 text-center"
							title={allSelected ? 'Deselect all rows' : 'Select all rows'}
						>
							<input
								type="checkbox"
								disabled={rows.length === 0}
								checked={allSelected}
								indeterminate={someSelected}
								onchange={toggleSelectAll}
								aria-label="Select all rows"
								class="h-3.5 w-3.5 cursor-pointer rounded-xs border-[var(--border-hairline)] accent-[var(--accent-primary)] disabled:cursor-not-allowed"
							/>
						</th>
					{/if}
					{#if hasNavigableDepth}
						<th
							class="w-7 border-r border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1 py-0.5 text-center text-[10px] font-semibold text-[var(--text-muted)]"
							title="Locate row on well plot (preserves zoom; Shift+click to zoom tight)"
						>
							◎
						</th>
					{/if}
					{#each columns as col, i}
						{@const customW = columnWidths[col.key]}
						{@const isSorted = sortState?.key === col.key}
						{@const canSortCol = sortable && col.sortable !== false}
						<th
							style={customW
								? `width: ${customW}px; min-width: ${customW}px; max-width: ${customW}px;`
								: col.width
									? `width: ${col.width}`
									: undefined}
							onclick={() => toggleSort(col)}
							title={canSortCol ? `Click to sort by ${col.label}` : col.label}
							class="relative border-r border-[var(--border-hairline)] px-2 py-0.5 font-semibold whitespace-nowrap last:border-r-0 {canSortCol
								? 'cursor-pointer hover:bg-slate-200/60'
								: ''} {col.numeric ? 'text-right' : 'text-left'} {((stickyKey &&
								col.key === stickyKey) ||
								(!stickyKey && i === 0)) &&
							!canDelete &&
							!hasNavigableDepth
								? 'sticky left-0 z-30 bg-[var(--bg-subtle)]'
								: ''}"
						>
							<span>{col.label}</span>
							{#if col.unit}
								<span class="mono-num ml-1 text-[10px] font-normal text-[var(--text-muted)]">
									[{displayUnitLabel(col.unit, depthDisplay.unit)}]
								</span>
							{/if}
							{#if isSorted}
								<span class="ml-0.5 text-[9px] text-[var(--accent-primary)]">
									{sortState?.dir === 'asc' ? '▲' : '▼'}
								</span>
							{/if}
							<!-- Column resize handle -->
							<!-- svelte-ignore a11y_click_events_have_key_events -->
							<!-- svelte-ignore a11y_no_static_element_interactions -->
							<span
								onmousedown={(e) => startColumnResize(col, e)}
								ondblclick={(e) => resetColumnWidth(col, e)}
								onclick={(e) => e.stopPropagation()}
								title="Drag to resize column · Double-click to reset width"
								class="absolute top-0 right-0 bottom-0 w-1.5 cursor-col-resize hover:bg-[var(--accent-primary)]/40"
							></span>
						</th>
					{/each}
					{#if canDelete}
						<th class="w-7 px-1 py-0.5 text-center font-semibold"></th>
					{/if}
				</tr>
			</thead>
			<tbody class="divide-y divide-[var(--border-hairline)]">
				{#if rows.length === 0}
					<tr>
						<td
							colspan={columns.length + extraColCount}
							class="h-16 px-3 text-center text-xs text-[var(--text-muted)]"
						>
							{emptyMessage}
						</td>
					</tr>
				{:else}
					{#each visibleViewIndices as dataRowIdx, vRowIdx (dataRowIdx)}
						{@const row = rows[dataRowIdx]}
						{@const isChecked = selectedIndices.has(dataRowIdx)}
						{@const rowDepthTarget = hasNavigableDepth ? resolveRowDepth(row, dataRowIdx) : null}
						<tr
							data-vrow={vRowIdx}
							data-row-idx={dataRowIdx}
							onclick={(e) => handleRowClick(row, dataRowIdx, e)}
							class="h-7 transition-colors hover:bg-[var(--bg-subtle)]/70 {isChecked
								? 'bg-blue-50/90'
								: selectedRowIdx === dataRowIdx
									? 'bg-blue-50/35'
									: ''}"
						>
							{#if canDelete}
								<td
									onclick={(e) => toggleRowSelection(vRowIdx, dataRowIdx, e)}
									class="w-7 border-r border-[var(--border-hairline)] px-1.5 py-0.5 text-center"
									title="Select row (Shift+click for range)"
								>
									<input
										type="checkbox"
										checked={isChecked}
										onclick={(e) => toggleRowSelection(vRowIdx, dataRowIdx, e)}
										aria-label="Select row {vRowIdx + 1}"
										class="h-3.5 w-3.5 cursor-pointer rounded-xs border-[var(--border-hairline)] accent-[var(--accent-primary)]"
									/>
								</td>
							{/if}
							{#if hasNavigableDepth}
								<td class="w-7 border-r border-[var(--border-hairline)] px-0.5 py-0.5 text-center">
									{#if rowDepthTarget}
										<button
											type="button"
											onclick={(e) => handleLocateButtonClick(row, dataRowIdx, e)}
											title={rowDepthTarget.kind === 'interval'
												? 'Zoom well plot to this interval'
												: 'Locate depth on well plot (preserves zoom; Shift+click to zoom tight)'}
											aria-label={rowDepthTarget.kind === 'interval'
												? `Zoom well plot to row ${vRowIdx + 1} interval`
												: `Locate row ${vRowIdx + 1} depth on well plot`}
											class="inline-flex h-5 w-5 cursor-pointer items-center justify-center rounded-xs text-[11px] leading-none text-[var(--text-muted)] transition-colors hover:bg-indigo-100 hover:text-indigo-700"
										>
											{rowDepthTarget.kind === 'interval' ? '⌖' : '◎'}
										</button>
									{:else}
										<span
											class="inline-flex h-5 w-5 items-center justify-center text-[10px] text-[var(--text-muted)] opacity-30"
											title="No valid depth on this row"
										>
											—
										</span>
									{/if}
								</td>
							{/if}
							{#each columns as col, cIdx}
								{@const isSticky =
									((stickyKey && col.key === stickyKey) || (!stickyKey && cIdx === 0)) &&
									!canDelete &&
									!hasNavigableDepth}
								{@const colEditable = isColumnEditable(col, editable, false)}
								{@const boolEditable = isColumnEditable(col, editable, true)}
								{@const isEditing =
									editingCell?.viewRow === vRowIdx && editingCell?.colIdx === cIdx}
								{@const isActive =
									!isEditing &&
									focusedCell?.row === vRowIdx &&
									focusedCell?.col === cIdx}
								{@const inSel = isCellInRange(vRowIdx, cIdx, normalizedSelection)}
								{@const inFillPreview =
									isDraggingFill &&
									fillTargetRange !== null &&
									isCellInRange(vRowIdx, cIdx, fillTargetRange) &&
									!isCellInRange(vRowIdx, cIdx, fillSourceRange)}
								{@const isFillAnchor =
									hasAnyEditableCol &&
									!isEditing &&
									normalizedSelection !== null &&
									normalizedSelection.maxRow === vRowIdx &&
									normalizedSelection.maxCol === cIdx}
								{@const customW = columnWidths[col.key]}
								{@const meta = cellMeta?.(row, col, dataRowIdx) ?? null}
								<td
									data-vrow={vRowIdx}
									data-col={cIdx}
									style={customW
										? `width: ${customW}px; min-width: ${customW}px; max-width: ${customW}px;`
										: undefined}
									onmousedown={(e) => handleCellMouseDown(vRowIdx, cIdx, e)}
									onmouseenter={() => handleCellMouseEnter(vRowIdx, cIdx)}
									ondblclick={() =>
										startEdit(vRowIdx, col, cIdx, { mode: 'edit', selectAll: false })}
									title={meta?.title}
									class="relative h-7 border-r border-[var(--border-hairline)] px-2 py-0.5 whitespace-nowrap last:border-r-0 {customW
										? 'overflow-hidden text-ellipsis'
										: ''} {colEditable ? 'cursor-cell' : 'cursor-default'} {col.boolean
										? 'text-center'
										: col.numeric
											? 'mono-num text-right'
											: 'text-left font-medium'} {isSticky
										? 'sticky left-0 z-10 bg-[var(--bg-surface)]'
										: ''} {inSel && !isActive && selectedCellCount > 1
										? 'bg-blue-100/65'
										: ''} {inFillPreview
										? 'bg-sky-100/60 outline-1 -outline-offset-1 outline-dashed outline-[var(--accent-primary)]'
										: ''} {isActive
										? 'z-10 ring-[1.5px] ring-[var(--border-focus)] ring-inset'
										: ''} {meta?.warning
										? 'bg-amber-50/80 text-amber-900'
										: meta?.muted
											? 'text-[var(--text-muted)] italic'
											: !colEditable && !col.boolean && hasAnyEditableCol
												? 'text-[var(--text-muted)]'
												: ''}"
								>
									{#if col.boolean}
										<input
											type="checkbox"
											checked={Boolean(row[col.key])}
											disabled={!boolEditable}
											onclick={(e) => {
												e.stopPropagation();
												if (!boolEditable) return;
												const prev = Boolean(row[col.key]);
												const nextVal = !prev;
												pushUndoSnapshot(rows);
												rows[dataRowIdx] = { ...rows[dataRowIdx], [col.key]: nextVal };
												emitCellChanges([
													{
														rowIndex: dataRowIdx,
														key: col.key,
														oldValue: prev,
														newValue: nextVal
													}
												]);
											}}
											aria-label={col.label}
											class="h-3.5 w-3.5 cursor-pointer rounded-xs border-[var(--border-hairline)] accent-[var(--accent-primary)] disabled:cursor-not-allowed disabled:opacity-50"
										/>
									{:else if isEditing}
										{@const datalistId =
											col.options && col.options.length > 0
												? `${gridInstanceId}-dl-${cIdx}`
												: undefined}
										<input
											use:focusEditInput={editingCell?.selectAll ?? true}
											type="text"
											inputmode={col.numeric ? 'decimal' : undefined}
											list={datalistId}
											bind:value={editDraft}
											onclick={(e) => e.stopPropagation()}
											ondblclick={(e) => e.stopPropagation()}
											onmousedown={(e) => e.stopPropagation()}
											onblur={() => commitEdit()}
											onkeydown={handleInputKeydown}
											class="mono-num h-5 w-full rounded-xs border border-[var(--border-focus)] bg-white px-1 py-0 text-xs select-text focus:outline-none {col.numeric
												? 'text-right'
												: 'text-left'}"
										/>
									{:else if meta?.text !== undefined}
										<span>{meta.text}</span>
									{:else if col.numeric}
										{fmtNum(
											isDepthScaledUnit(col.unit) &&
												row[col.key] !== null &&
												row[col.key] !== undefined &&
												row[col.key] !== ''
												? depthFromMeters(Number(row[col.key]), depthDisplay.unit)
												: row[col.key],
											col.decimals ?? 3
										)}
									{:else}
										<span>{row[col.key] !== null && row[col.key] !== undefined && row[col.key] !== '' ? row[col.key] : '—'}</span>
									{/if}
									{#if !isEditing && meta?.badge}
										<span
											title={meta.badgeTitle}
											class="rounded-2xs ml-1 inline-flex items-center bg-blue-100/80 px-1 py-0 text-[9px] font-semibold not-italic text-blue-800"
										>
											{meta.badge}
										</span>
									{/if}
									{#if isFillAnchor}
										<!-- Excel drag fill-handle -->
										<!-- svelte-ignore a11y_no_static_element_interactions -->
										<span
											onmousedown={handleFillHandleMouseDown}
											title="Drag to fill cells (copies constant values or extrapolates numeric series) · Ctrl+D fills down"
											class="absolute right-0 bottom-0 z-20 h-[6px] w-[6px] cursor-crosshair border border-white bg-[var(--accent-primary)] shadow-2xs"
										></span>
									{/if}
								</td>
							{/each}
							{#if canDelete}
								<td class="w-7 px-1 py-0.5 text-center">
									<button
										type="button"
										title="Delete row"
										onclick={(e) => {
											e.stopPropagation();
											if (ondeleteRow) {
												ondeleteRow(dataRowIdx, row);
											} else {
												deleteIndices([dataRowIdx]);
											}
										}}
										class="inline-flex h-5 w-5 items-center justify-center rounded-sm text-[var(--text-muted)] hover:bg-red-50 hover:text-[var(--status-error)]"
									>
										×
									</button>
								</td>
							{/if}
						</tr>
					{/each}
					{#if rows.length > displayLimit}
						<tr class="bg-[var(--bg-subtle)]">
							<td
								colspan={columns.length + extraColCount}
								class="px-3 py-1.5 text-center text-[11px] text-[var(--text-secondary)]"
							>
								<span>
									Showing {displayLimit.toLocaleString()} of {rows.length.toLocaleString()} rows
								</span>
								<button
									type="button"
									onclick={() => (displayLimit += 500)}
									class="ml-2 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 font-semibold text-[var(--accent-primary)] hover:bg-blue-50"
								>
									+500 rows
								</button>
								<button
									type="button"
									onclick={() => (displayLimit = rows.length)}
									class="ml-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 font-medium text-[var(--text-secondary)] hover:bg-slate-100"
								>
									Show all
								</button>
							</td>
						</tr>
					{/if}
				{/if}
			</tbody>
		</table>

		<!-- Datalists for columns with constrained enum suggestions -->
		{#each columns as col, cIdx}
			{#if col.options && col.options.length > 0}
				<datalist id="{gridInstanceId}-dl-{cIdx}">
					{#each col.options as opt}
						<option value={opt}></option>
					{/each}
				</datalist>
			{/if}
		{/each}
	</div>

	{#if selectionStats}
		<div
			class="mono-num flex h-5.5 shrink-0 items-center justify-between gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 text-[10px] text-[var(--text-secondary)]"
		>
			<span>
				Selected: <strong>{selectionStats.totalCells}</strong>
				{#if selectionStats.nonEmptyCount !== selectionStats.totalCells}
					<span class="text-[var(--text-muted)]">({selectionStats.nonEmptyCount} non-empty)</span>
				{/if}
			</span>
			{#if selectionStats.numericCount > 0}
				<div class="flex items-center gap-2.5 truncate">
					<span>Avg: <strong>{fmtNum(selectionStats.avg, 3)}</strong></span>
					<span>Min: <strong>{fmtNum(selectionStats.min, 3)}</strong></span>
					<span>Max: <strong>{fmtNum(selectionStats.max, 3)}</strong></span>
					<span>Sum: <strong>{fmtNum(selectionStats.sum, 3)}</strong></span>
				</div>
			{/if}
		</div>
	{/if}
</div>
