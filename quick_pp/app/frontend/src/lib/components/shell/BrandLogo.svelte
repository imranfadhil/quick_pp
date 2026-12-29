<script lang="ts">
	export type BrandLogoVariant = 'light' | 'dark' | 'mono-light' | 'mono-dark' | 'current';

	interface Props {
		/** Surface-matched palette: 'dark' for dark chrome (#0f172a), 'light' for white/light canvases. */
		variant?: BrandLogoVariant;
		/** Optional Tailwind / CSS classes controlling size and layout (e.g., "h-6 w-6 shrink-0"). */
		class?: string;
		/** Accessible label when rendered as a meaningful graphic. */
		label?: string;
		/** Mark as decorative (aria-hidden) when adjacent text already names quick_pp. */
		decorative?: boolean;
	}

	let {
		variant = 'light',
		class: className = 'h-6 w-6 shrink-0',
		label = 'quick_pp logo',
		decorative = false
	}: Props = $props();

	const PALETTES: Record<BrandLogoVariant, { upper: string; lower: string; dot: string }> = {
		light: { upper: '#33383b', lower: '#094b58', dot: '#d4a727' },
		dark: { upper: '#f1f5f9', lower: '#2dd4bf', dot: '#fbbf24' },
		'mono-light': { upper: '#f8fafc', lower: '#f8fafc', dot: '#f8fafc' },
		'mono-dark': { upper: '#0f172a', lower: '#0f172a', dot: '#0f172a' },
		current: { upper: 'currentColor', lower: 'currentColor', dot: 'currentColor' }
	};

	let palette = $derived(PALETTES[variant]);
</script>

<svg
	xmlns="http://www.w3.org/2000/svg"
	viewBox="0 0 400 400"
	fill="none"
	class={className}
	role={decorative ? undefined : 'img'}
	aria-label={decorative ? undefined : label}
	aria-hidden={decorative ? 'true' : undefined}
>
	<path
		d="M 200.00 13.50 C 238.07 63.34 269.03 102.36 291.61 136.50 L 270.68 161.50 C 255.38 137.42 232.92 106.67 200.00 66.50 C 96.50 192.78 96.50 225.95 96.50 251.50 A 103.50 103.50 0 0 0 97.09 262.50 L 72.23 293.50 A 134.50 134.50 0 0 1 65.50 251.50 C 65.50 182.06 115.05 124.71 200.00 13.50 Z"
		fill={palette.upper}
	/>
	<path
		fill-rule="evenodd"
		d="M 300.55 150.50 C 322.63 186.43 334.50 217.51 334.50 251.50 A 134.50 134.50 0 0 1 79.88 312.00 L 141.59 232.25 A 27.00 27.00 0 0 0 178.41 232.25 L 204.50 264.00 Z M 294.86 206.50 C 303.50 227.71 303.50 240.34 303.50 251.50 A 103.50 103.50 0 0 1 116.75 313.00 L 160.00 257.50 L 204.00 314.00 Z"
		fill={palette.lower}
	/>
	<circle cx="160.00" cy="212.50" r="16.00" fill={palette.dot} />
</svg>
