/**
 * layoutActions.svelte.ts
 *
 * Lightweight bridge that lets shell components (WorkflowStepper, etc.)
 * trigger pane-layout actions that are owned by the page component.
 *
 * +page.svelte registers a handler via `setLayoutPresetHandler`.
 * WorkflowStepper (and any other shell component) calls `requestLayoutPreset`.
 */

let _handler: ((key: string) => void) | null = null;

/**
 * Register the pane preset handler.  Call this from +page.svelte onMount
 * (or at module-initialization time inside a $effect).
 */
export function setLayoutPresetHandler(fn: (key: string) => void) {
	_handler = fn;
}

/**
 * Request a preset by key.  Called by WorkflowStepper button clicks.
 * Keys understood by +page.svelte:
 *   '1:2:1' | '1:2:2' | 'center'
 *   '__collapse-left' | '__expand-left'
 *   '__collapse-right' | '__expand-right'
 */
export function requestLayoutPreset(key: string) {
	_handler?.(key);
}
