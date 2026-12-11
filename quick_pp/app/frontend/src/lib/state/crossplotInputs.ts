import type { AvailabilityInputs } from '$lib/utils/crossplotFamilies';
import { wellData } from './wellData.svelte';
import { workbench } from './workbench.svelte';

/**
 * Snapshot of what the active well provides, for `crossplotAvailability`. Call it inside a
 * `$derived` so it re-evaluates when curves, core data, mud gas peaks or Thomas-Stieber
 * settings change. Curve names are upper-case, as `AvailabilityInputs` requires.
 */
export function buildAvailabilityInputs(): AvailabilityInputs {
	const curves = new Set<string>();
	for (const [name, values] of Object.entries(wellData.curves)) {
		if (Array.isArray(values) && values.length > 0) curves.add(name.toUpperCase());
	}
	return {
		curves,
		flags: {
			core: wellData.coreSamples.length > 0,
			mudgas: wellData.mudGasPeaks.length > 0,
			tsEnabled: Boolean(workbench.tsParams.enabled)
		}
	};
}
