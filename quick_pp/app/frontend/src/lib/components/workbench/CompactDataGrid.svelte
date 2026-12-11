<script lang="ts">
	import { onDestroy } from 'svelte';
	import { fmtNum, parseClipboardTsv, toTsv } from '$lib/utils/formatters';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import {
		depthFromMeters,
		depthToMeters,
		displayUnitLabel,
		isDepthScaledUnit,
		type DepthUnit
	} from '$lib/utils/depthUnits';
	import {
		columnsHaveDepthKey,
		inferRowDepthTarget,
		type RowDepthTarget
	} from '$lib/utils/depthNavigation';

	export interface GridColumn {
		key: string;
		label: string;
		unit?: string;
		numeric?: boolean;
		boolean?: boolean;
		decimals?: number;
		editable?: boolean;
		width?: string;
	}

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
		emptyMessage = 'No records available.',
		navigationMode,
		getRowDepthTarget,
		cellMeta,
		onrowclick,
		oncellchange,
		onpasteRows,
		ondeleteRow,
		ondeleteRows
	}: Props = $props();

	let gridEl: HTMLDivElement | undefined = $state();
	let editingCell = $state<{ row: number; key: string } | null>(null);
	let editDraft = $state<string>('');
	let editDepthUnit: DepthUnit = 'm';
	let selectedRowIdx = $state<number | null>(null);
	let focusedCell = $state<{ row: number; colIdx: number } | null>(null);
	let lastToggledIdx = $state<number | null>(null);
	let confirmDeleteAll = $state<boolean>(false);
	let displayLimit = $state<number>(300);
	let readonlySyncPlot = $state<boolean>(true);
	let pendingSyncTimer: ReturnType<typeof setTimeout> | null = null;

	let visibleRows = $derived(rows.length > displayLimit ? rows.slice(0, displayLimit) : rows);
	let canDelete = $derived(Boolean(ondeleteRow || ondeleteRows));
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
	let showToolbar = $derived((canDelete || hasNavigableDepth) && rows.length > 0);
	let extraColCount = $derived((canDelete ? 2 : 0) + (hasNavigableDepth ? 1 : 0));

	function toggleSyncPlot() {
		if (effectiveNavMode === 'explicit') {
			workbench.editableGridSyncPlot = !workbench.editableGridSyncPlot;
		} else if (effectiveNavMode === 'pan-on-select') {
			readonlySyncPlot = !readonlySyncPlot;
		}
	}

	function cancelPendingSync() {
		if (pendingSyncTimer) {
			clearTimeout(pendingSyncTimer);
			pendingSyncTimer = null;
		}
	}

	onDestroy(() => {
		cancelPendingSync();
	});

	// Keep selectedIndices & focus valid when rows array changes
	$effect(() => {
		const len = rows.length;
		confirmDeleteAll = false;
		if (selectedRowIdx !== null && selectedRowIdx >= len) {
			selectedRowIdx = len > 0 ? len - 1 : null;
		}
		if (focusedCell !== null && focusedCell.row >= len) {
			focusedCell = null;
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

	function resolveRowDepth(row: Record<string, any>, rowIndex: number): RowDepthTarget | null {
		if (!hasNavigableDepth) return null;
		return getRowDepthTarget
			? getRowDepthTarget(row, rowIndex)
			: inferRowDepthTarget(row, columns);
	}

	function isColumnEditable(col: GridColumn | undefined): boolean {
		if (!col) return false;
		return (editable || Boolean(col.editable)) && !col.boolean;
	}

	function panToTarget(target: RowDepthTarget) {
		if (target.kind === 'interval') {
			// Passive follow on intervals pans to midpoint without disrupting working zoom scale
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

	function handleLocateButtonClick(row: Record<string, any>, idx: number, e: MouseEvent) {
		e.stopPropagation();
		cancelPendingSync();
		selectedRowIdx = idx;
		const target = resolveRowDepth(row, idx);
		if (!target) return;
		workbench.setFocusedTableDepth(target);
		locateTarget(target, e.shiftKey);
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

	function toggleRowSelection(idx: number, e: MouseEvent) {
		e.stopPropagation();
		confirmDeleteAll = false;
		const next = new Set(selectedIndices);
		const shouldSelect = !next.has(idx);

		if (e.shiftKey && lastToggledIdx !== null && lastToggledIdx !== idx) {
			const start = Math.min(lastToggledIdx, idx);
			const end = Math.max(lastToggledIdx, idx);
			for (let i = start; i <= end; i++) {
				if (i >= 0 && i < rows.length) {
					if (shouldSelect) next.add(i);
					else next.delete(i);
				}
			}
		} else {
			if (shouldSelect) next.add(idx);
			else next.delete(idx);
		}

		selectedIndices = next;
		lastToggledIdx = idx;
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
			// Fallback: invoke single-row delete from highest index to lowest so indices stay aligned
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

	function scrollRowIntoView(rowIdx: number) {
		const rowEl = gridEl?.querySelector(`tr[data-row-idx="${rowIdx}"]`);
		if (rowEl && typeof rowEl.scrollIntoView === 'function') {
			rowEl.scrollIntoView({ block: 'nearest' });
		}
	}

	function findNextEditableCell(
		startRow: number,
		startColIdx: number,
		dir: 1 | -1
	): { row: number; colIdx: number } | null {
		const totalRows = visibleRows.length;
		const totalCols = columns.length;
		if (totalRows === 0 || totalCols === 0) return null;

		let r = startRow;
		let c = startColIdx + dir;
		let steps = totalRows * totalCols;
		while (steps > 0) {
			steps -= 1;
			if (c >= totalCols) {
				c = 0;
				r += 1;
			} else if (c < 0) {
				c = totalCols - 1;
				r -= 1;
			}
			if (r < 0 || r >= totalRows) return null;
			if (isColumnEditable(columns[c])) {
				return { row: r, colIdx: c };
			}
			c += dir;
		}
		return null;
	}

	function handleGridKeydown(e: KeyboardEvent) {
		if (editingCell !== null) return;
		const tag = (e.target as HTMLElement | null)?.tagName;
		if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

		if ((e.key === 'Delete' || e.key === 'Backspace') && canDelete && selectedIndices.size > 0) {
			e.preventDefault();
			handleDeleteSelected();
			return;
		}

		if (visibleRows.length === 0) return;

		if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
			e.preventDefault();
			const delta = e.key === 'ArrowDown' ? 1 : -1;
			const curRow = selectedRowIdx ?? (delta > 0 ? -1 : visibleRows.length);
			const nextRow = Math.max(0, Math.min(visibleRows.length - 1, curRow + delta));
			const colIdx = focusedCell?.colIdx ?? 0;
			selectedRowIdx = nextRow;
			focusedCell = { row: nextRow, colIdx };
			scrollRowIntoView(nextRow);

			const row = visibleRows[nextRow];
			if (row) {
				onrowclick?.(row, nextRow);
				const target = resolveRowDepth(row, nextRow);
				workbench.setFocusedTableDepth(target);
				if (target && effectiveSyncPlot) {
					panToTarget(target);
				}
			}
			return;
		}

		if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
			if (columns.length === 0) return;
			e.preventDefault();
			const rowIdx = selectedRowIdx ?? 0;
			const curCol = focusedCell?.colIdx ?? 0;
			const nextCol = Math.max(
				0,
				Math.min(columns.length - 1, curCol + (e.key === 'ArrowRight' ? 1 : -1))
			);
			selectedRowIdx = rowIdx;
			focusedCell = { row: rowIdx, colIdx: nextCol };
			return;
		}

		if (e.key === 'Enter' || e.key === 'F2') {
			const rowIdx = focusedCell?.row ?? selectedRowIdx;
			if (rowIdx === null || rowIdx < 0 || rowIdx >= visibleRows.length) return;
			const preferredColIdx = focusedCell?.colIdx ?? 0;
			const preferredCol = columns[preferredColIdx];
			if (isColumnEditable(preferredCol)) {
				e.preventDefault();
				startEdit(rowIdx, preferredCol, preferredColIdx);
				return;
			}
			const firstEditableIdx = columns.findIndex((c) => isColumnEditable(c));
			if (firstEditableIdx !== -1) {
				e.preventDefault();
				startEdit(rowIdx, columns[firstEditableIdx], firstEditableIdx);
			}
			return;
		}

		if (e.key === 'Escape') {
			selectedRowIdx = null;
			focusedCell = null;
			workbench.setFocusedTableDepth(null);
		}
	}

	function startEdit(rowIdx: number, col: GridColumn, colIdx?: number) {
		cancelPendingSync();
		if (!editable && !col.editable) return;
		if (col.boolean) return;
		const resolvedColIdx = colIdx ?? columns.findIndex((c) => c.key === col.key);
		selectedRowIdx = rowIdx;
		if (resolvedColIdx >= 0) {
			focusedCell = { row: rowIdx, colIdx: resolvedColIdx };
		}
		editingCell = { row: rowIdx, key: col.key };
		const meta = rows[rowIdx] ? cellMeta?.(rows[rowIdx], col, rowIdx) : null;
		const cur = meta && meta.editValue !== undefined ? meta.editValue : rows[rowIdx]?.[col.key];
		editDepthUnit = depthDisplay.unit;
		editDraft =
			cur === null || cur === undefined
				? ''
				: String(
						isDepthScaledUnit(col.unit) && Number.isFinite(Number(cur))
							? depthFromMeters(Number(cur), editDepthUnit)
							: cur
					);
	}

	function commitEdit(rowIdx: number, col: GridColumn) {
		if (!editingCell || editingCell.row !== rowIdx || editingCell.key !== col.key) return;
		const parsed = col.numeric ? parseFloat(editDraft) : editDraft.trim();
		const finalVal = col.numeric
			? Number.isNaN(parsed as number)
				? null
				: isDepthScaledUnit(col.unit)
					? depthToMeters(parsed as number, editDepthUnit)
					: parsed
			: parsed;
		if (rows[rowIdx]) {
			rows[rowIdx] = { ...rows[rowIdx], [col.key]: finalVal };
			oncellchange?.(rowIdx, col.key, finalVal);
		}
		editingCell = null;
	}

	function handleInputKeydown(e: KeyboardEvent, rowIdx: number, col: GridColumn, colIdx: number) {
		if (e.key === 'Enter') {
			e.preventDefault();
			commitEdit(rowIdx, col);
			const nextRow = Math.max(
				0,
				Math.min(visibleRows.length - 1, rowIdx + (e.shiftKey ? -1 : 1))
			);
			selectedRowIdx = nextRow;
			focusedCell = { row: nextRow, colIdx };
			scrollRowIntoView(nextRow);
			gridEl?.focus({ preventScroll: true });
		} else if (e.key === 'Tab') {
			e.preventDefault();
			commitEdit(rowIdx, col);
			const next = findNextEditableCell(rowIdx, colIdx, e.shiftKey ? -1 : 1);
			if (next) {
				scrollRowIntoView(next.row);
				startEdit(next.row, columns[next.colIdx], next.colIdx);
			} else {
				gridEl?.focus({ preventScroll: true });
			}
		} else if (e.key === 'Escape') {
			e.preventDefault();
			editingCell = null;
			gridEl?.focus({ preventScroll: true });
		}
	}

	function handleRowClick(row: Record<string, any>, idx: number, e: MouseEvent) {
		if (editingCell !== null) return;
		const targetEl = e.target as HTMLElement | null;
		if (targetEl?.closest('input, textarea, select, button')) return;

		selectedRowIdx = idx;
		onrowclick?.(row, idx);

		const depthTarget = resolveRowDepth(row, idx);
		if (depthTarget) {
			workbench.setFocusedTableDepth(depthTarget);
		}

		// Alt+Click always locates the row immediately (even when Sync is OFF)
		if (e.altKey && depthTarget) {
			cancelPendingSync();
			locateTarget(depthTarget, e.shiftKey);
			return;
		}

		// Plain clicks never navigate unless Sync is enabled, and never on double-click's 2nd click
		if (!effectiveSyncPlot || !depthTarget || e.detail > 1) {
			cancelPendingSync();
			return;
		}

		// On editable grids with Sync ON, briefly defer pan so double-clicking a cell to edit
		// cancels the pan cleanly; on read-only grids, pan immediately.
		cancelPendingSync();
		if (editable || columns.some((c) => c.editable)) {
			pendingSyncTimer = setTimeout(() => {
				pendingSyncTimer = null;
				if (editingCell === null) {
					panToTarget(depthTarget);
				}
			}, 180);
		} else {
			panToTarget(depthTarget);
		}
	}

	function handleCopy(e: ClipboardEvent) {
		if (!rows.length) return;
		const keys = columns.map((c) => c.key);
		const displayRows = rows.map((row) => {
			const out = { ...row };
			for (const col of columns) {
				const value = row[col.key];
				if (
					isDepthScaledUnit(col.unit) &&
					value !== null &&
					value !== undefined &&
					value !== '' &&
					Number.isFinite(Number(value))
				) {
					out[col.key] = depthFromMeters(Number(value), depthDisplay.unit);
				}
			}
			return out;
		});
		const tsv = toTsv(keys, displayRows);
		e.clipboardData?.setData('text/plain', tsv);
		e.preventDefault();
	}

	function handlePaste(e: ClipboardEvent) {
		if (!editable && !onpasteRows) return;
		const raw = e.clipboardData?.getData('text/plain');
		if (!raw) return;
		e.preventDefault();
		const matrix = parseClipboardTsv(raw);
		if (matrix.length === 0) return;

		// Check if first row matches column headers
		const firstLower = matrix[0].map((c) => c.toLowerCase());
		const hasHeader = columns.some(
			(col) =>
				firstLower.includes(col.key.toLowerCase()) ||
				firstLower.includes(col.label.toLowerCase())
		);
		const dataRows = hasHeader ? matrix.slice(1) : matrix;

		const mapped: Record<string, any>[] = dataRows.map((cells) => {
			const obj: Record<string, any> = {};
			columns.forEach((col, cIdx) => {
				const cellVal = cells[cIdx] ?? '';
				if (col.boolean) {
					const s = String(cellVal).trim().toLowerCase();
					if (s === '') obj[col.key] = null;
					else if (['1', 'true', 'yes', 'y', 't', 'barite'].includes(s)) obj[col.key] = true;
					else if (['0', 'false', 'no', 'n', 'f'].includes(s)) obj[col.key] = false;
					else obj[col.key] = null;
				} else if (col.numeric) {
					const n = parseFloat(cellVal);
					obj[col.key] = Number.isFinite(n)
						? isDepthScaledUnit(col.unit)
							? depthToMeters(n, depthDisplay.unit)
							: n
						: null;
				} else {
					obj[col.key] = cellVal;
				}
			});
			return obj;
		});

		if (onpasteRows) {
			onpasteRows(mapped);
		} else {
			rows = [...rows, ...mapped];
		}
	}
</script>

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
				{#if selectedIndices.size > 0}
					<span class="font-semibold text-[var(--accent-primary)]">
						{selectedIndices.size} of {rows.length} selected
					</span>
				{:else}
					<span class="truncate">
						{rows.length}
						{rows.length === 1 ? 'row' : 'rows'}
						{#if editable && hasNavigableDepth}
							· Dbl-click/Enter to edit · ◎ or Alt+click to locate
						{:else if canDelete}
							· Check or Shift+click to multi-select
						{:else if hasNavigableDepth}
							· ◎ or Alt+click to locate
						{/if}
					</span>
				{/if}
			</div>
			<div class="flex shrink-0 items-center gap-1">
				{#if hasNavigableDepth}
					<button
						type="button"
						aria-pressed={effectiveSyncPlot}
						onclick={toggleSyncPlot}
						title={effectiveSyncPlot
							? 'Auto-pan well plot on row select / ↑↓ keys (preserves zoom scale). Click to disable.'
							: 'Plot sync off: clicks only select/edit. Click to auto-pan on row select, or use ◎ / Alt+click.'}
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
		<table class="w-full border-collapse text-left text-xs">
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
						<th
							style={col.width ? `width: ${col.width}` : undefined}
							class="border-r border-[var(--border-hairline)] px-2 py-0.5 font-semibold whitespace-nowrap last:border-r-0 {col.numeric
								? 'text-right'
								: 'text-left'} {((stickyKey && col.key === stickyKey) ||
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
					{#each visibleRows as row, rIdx}
						{@const isChecked = selectedIndices.has(rIdx)}
						{@const rowDepthTarget = hasNavigableDepth ? resolveRowDepth(row, rIdx) : null}
						<tr
							data-row-idx={rIdx}
							onclick={(e) => handleRowClick(row, rIdx, e)}
							class="h-7 cursor-pointer transition-colors hover:bg-[var(--bg-subtle)] {isChecked
								? 'bg-blue-50/90'
								: selectedRowIdx === rIdx
									? 'bg-blue-50/50'
									: ''}"
						>
							{#if canDelete}
								<td
									onclick={(e) => toggleRowSelection(rIdx, e)}
									class="w-7 border-r border-[var(--border-hairline)] px-1.5 py-0.5 text-center"
									title="Select row (Shift+click for range)"
								>
									<input
										type="checkbox"
										checked={isChecked}
										onclick={(e) => toggleRowSelection(rIdx, e)}
										aria-label="Select row {rIdx + 1}"
										class="h-3.5 w-3.5 cursor-pointer rounded-xs border-[var(--border-hairline)] accent-[var(--accent-primary)]"
									/>
								</td>
							{/if}
							{#if hasNavigableDepth}
								<td class="w-7 border-r border-[var(--border-hairline)] px-0.5 py-0.5 text-center">
									{#if rowDepthTarget}
										<button
											type="button"
											onclick={(e) => handleLocateButtonClick(row, rIdx, e)}
											title={rowDepthTarget.kind === 'interval'
												? 'Zoom well plot to this interval'
												: 'Locate depth on well plot (preserves zoom; Shift+click to zoom tight)'}
											aria-label={rowDepthTarget.kind === 'interval'
												? `Zoom well plot to row ${rIdx + 1} interval`
												: `Locate row ${rIdx + 1} depth on well plot`}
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
								{@const isEditing =
									editingCell?.row === rIdx && editingCell?.key === col.key}
								{@const isFocused =
									!isEditing &&
									focusedCell?.row === rIdx &&
									focusedCell?.colIdx === cIdx}
								{@const meta = cellMeta?.(row, col, rIdx) ?? null}
								<td
									onclick={() => {
										focusedCell = { row: rIdx, colIdx: cIdx };
									}}
									ondblclick={() => startEdit(rIdx, col, cIdx)}
									title={meta?.title}
									class="h-7 border-r border-[var(--border-hairline)] px-2 py-0.5 whitespace-nowrap last:border-r-0 {col.boolean
										? 'text-center'
										: col.numeric
											? 'mono-num text-right'
											: 'text-left font-medium'} {isSticky
										? 'sticky left-0 z-10 bg-[var(--bg-surface)]'
										: ''} {isFocused
										? 'ring-1 ring-[var(--border-focus)] ring-inset'
										: ''} {meta?.warning
										? 'bg-amber-50/80 text-amber-900'
										: meta?.muted
											? 'text-[var(--text-muted)] italic'
											: ''}"
								>
									{#if col.boolean}
										<input
											type="checkbox"
											checked={Boolean(row[col.key])}
											disabled={!editable && !col.editable}
											onclick={(e) => {
												e.stopPropagation();
												const nextVal = !Boolean(row[col.key]);
												if (rows[rIdx]) {
													rows[rIdx] = { ...rows[rIdx], [col.key]: nextVal };
													oncellchange?.(rIdx, col.key, nextVal);
												}
											}}
											aria-label={col.label}
											class="h-3.5 w-3.5 cursor-pointer rounded-xs border-[var(--border-hairline)] accent-[var(--accent-primary)]"
										/>
									{:else if isEditing}
										<!-- svelte-ignore a11y_autofocus -->
										<input
											autofocus
											type={col.numeric ? 'number' : 'text'}
											step="any"
											bind:value={editDraft}
											onclick={(e) => e.stopPropagation()}
											ondblclick={(e) => e.stopPropagation()}
											onblur={() => commitEdit(rIdx, col)}
											onkeydown={(e) => handleInputKeydown(e, rIdx, col, cIdx)}
											class="mono-num h-5 w-full rounded-sm border border-[var(--border-focus)] bg-white px-1 py-0 text-xs focus:outline-none"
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
										<span>{row[col.key] ?? '—'}</span>
									{/if}
									{#if !isEditing && meta?.badge}
										<span
											title={meta.badgeTitle}
											class="rounded-2xs ml-1 inline-flex items-center bg-blue-100/80 px-1 py-0 text-[9px] font-semibold not-italic text-blue-800"
										>
											{meta.badge}
										</span>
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
												ondeleteRow(rIdx, row);
											} else {
												deleteIndices([rIdx]);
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
	</div>
</div>
