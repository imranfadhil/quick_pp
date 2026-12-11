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
 * Request a preset by key.  Called by StatusBar button clicks and keyboard shortcuts.
 * Keys understood by +page.svelte:
 *   '1:4:2' | '1:3:3' | 'center'
 *   '__collapse-left' | '__expand-left' | '__toggle-left'
 *   '__collapse-right' | '__expand-right' | '__toggle-right'
 *   '__reset'
 */
export function requestLayoutPreset(key: string) {
	_handler?.(key);
}
