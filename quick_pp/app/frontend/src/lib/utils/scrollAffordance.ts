/**
 * Scroll overflow detection utility for Svelte components.
 *
 * Tracks whether a scrollable element (or a nested scrollable child inside a
 * container, such as the active inspector module's `.overflow-y-auto` pane)
 * has hidden content above, below, left, or right of the visible viewport.
 *
 * Used to render non-intrusive edge-fade shadows and "More options ↓" /
 * "More tracks →" affordances so dense engineering panels never clip silently.
 */

export interface ScrollOverflowState {
	canScrollTop: boolean;
	canScrollBottom: boolean;
	canScrollLeft: boolean;
	canScrollRight: boolean;
	scrollTarget: HTMLElement | null;
}

export interface ScrollAffordanceOptions {
	/** Optional CSS selector to locate the scrollable descendant (defaults to the node itself). */
	targetSelector?: string;
	/** Minimum hidden pixels before flagging overflow (avoids 1px sub-pixel jitter). */
	threshold?: number;
	/** Callback invoked whenever overflow flags change. */
	onChange?: (state: ScrollOverflowState) => void;
}

const DEFAULT_THRESHOLD = 4;

function readOverflow(el: HTMLElement | null, threshold: number): ScrollOverflowState {
	if (!el) {
		return {
			canScrollTop: false,
			canScrollBottom: false,
			canScrollLeft: false,
			canScrollRight: false,
			scrollTarget: null
		};
	}
	const canScrollTop = el.scrollTop > threshold;
	const canScrollBottom = el.scrollHeight - el.clientHeight - el.scrollTop > threshold;
	const canScrollLeft = el.scrollLeft > threshold;
	const canScrollRight = el.scrollWidth - el.clientWidth - el.scrollLeft > threshold;
	return {
		canScrollTop,
		canScrollBottom,
		canScrollLeft,
		canScrollRight,
		scrollTarget: el
	};
}

/**
 * Svelte action: observes scroll position, element size, and child DOM mutations
 * to expose overflow state via `data-scroll-*` attributes and `onChange` callback.
 */
export function scrollAffordance(node: HTMLElement, options: ScrollAffordanceOptions = {}) {
	let opts = options;
	let activeTarget: HTMLElement | null = null;
	let rafId: number | null = null;
	let lastState: ScrollOverflowState = {
		canScrollTop: false,
		canScrollBottom: false,
		canScrollLeft: false,
		canScrollRight: false,
		scrollTarget: null
	};

	const findTarget = (): HTMLElement | null => {
		if (!opts.targetSelector) return node;
		return node.querySelector<HTMLElement>(opts.targetSelector);
	};

	const sync = () => {
		rafId = null;
		const threshold = opts.threshold ?? DEFAULT_THRESHOLD;
		const next = readOverflow(activeTarget, threshold);
		const changed =
			next.canScrollTop !== lastState.canScrollTop ||
			next.canScrollBottom !== lastState.canScrollBottom ||
			next.canScrollLeft !== lastState.canScrollLeft ||
			next.canScrollRight !== lastState.canScrollRight ||
			next.scrollTarget !== lastState.scrollTarget;

		if (changed) {
			lastState = next;
			node.dataset.scrollTop = next.canScrollTop ? 'true' : 'false';
			node.dataset.scrollBottom = next.canScrollBottom ? 'true' : 'false';
			node.dataset.scrollLeft = next.canScrollLeft ? 'true' : 'false';
			node.dataset.scrollRight = next.canScrollRight ? 'true' : 'false';
			opts.onChange?.(next);
		}
	};

	const scheduleSync = () => {
		if (rafId !== null) return;
		rafId = requestAnimationFrame(sync);
	};

	const onScroll = () => scheduleSync();

	const resizeObserver = new ResizeObserver(() => scheduleSync());

	const bindTarget = () => {
		const nextTarget = findTarget();
		if (nextTarget === activeTarget) {
			scheduleSync();
			return;
		}
		if (activeTarget) {
			activeTarget.removeEventListener('scroll', onScroll);
			resizeObserver.unobserve(activeTarget);
			if (activeTarget.firstElementChild) {
				resizeObserver.unobserve(activeTarget.firstElementChild);
			}
		}
		activeTarget = nextTarget;
		if (activeTarget) {
			activeTarget.addEventListener('scroll', onScroll, { passive: true });
			resizeObserver.observe(activeTarget);
			if (activeTarget.firstElementChild) {
				resizeObserver.observe(activeTarget.firstElementChild);
			}
		}
		scheduleSync();
	};

	const mutationObserver = new MutationObserver(() => {
		bindTarget();
	});

	resizeObserver.observe(node);
	mutationObserver.observe(node, {
		childList: true,
		subtree: true,
		attributes: false
	});
	bindTarget();

	return {
		update(nextOptions: ScrollAffordanceOptions = {}) {
			opts = nextOptions;
			bindTarget();
		},
		destroy() {
			if (rafId !== null) cancelAnimationFrame(rafId);
			if (activeTarget) {
				activeTarget.removeEventListener('scroll', onScroll);
			}
			resizeObserver.disconnect();
			mutationObserver.disconnect();
		}
	};
}
