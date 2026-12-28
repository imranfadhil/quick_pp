import type { CrossplotId } from '$lib/utils/crossplots';
import type { DepthUnit } from '$lib/utils/depthUnits';
import type { TrackHeaderSpec } from '$lib/utils/trackHeader';

export type SwCompHeaderTrack = TrackHeaderSpec;

export interface CrossplotBuildResult {
	traces: any[];
	layout: any;
	swCompHeaderTracks?: SwCompHeaderTrack[];
}

export interface CrossplotBuildCtx {
	effectiveMode: CrossplotId | null;
	indices: number[];
	deptAll: any[];
	traces: any[];
	shapes: any[];
	baseLayout: any;
	dUnit: DepthUnit;
	toDispDepth: (m: number) => number;
	toDispDepthOrNull: (m: number | null) => number | null;
	GD_GAMMA_FALLBACKS: readonly string[];
	MW_PALETTE: readonly string[];
	SW_COMP_DOMAINS: Record<string, [number, number]>;
	SW_COMP_MARGIN_L: number;
	SW_COMP_MARGIN_R: number;
	TS_ZONE_PALETTE: readonly string[];
	bqvPlotData: any;
	buildHcQcParams: () => any;
	buildRhobReconQcParams: () => any;
	bulkVolQcBasis: any;
	bulkVolQcColorBy: any;
	bulkVolQcViewMode: any;
	computePermParity: () => any;
	corePoroZoom: boolean;
	hingleDtMaOverride: number | null;
	hingleRhoMaOverride: number | null;
	hingleYAxis: any;
	imputationQcZoomResetRev: number;
	mnMudType: any;
	pickettView: any;
	plotEl: HTMLDivElement | null;
	shfLogScale: boolean;
	shfView: any;
	showTsStructuralGrid: boolean;
	spectralReferences: Record<string, { POTA: number; THOR: number; PEF: number }>;
	swCompBasisMode: any;
	swCompHeaderTracks: SwCompHeaderTrack[];
	swCompHiddenTraces: Record<string, boolean>;
	swirrLogY: boolean;
	tsXplotActiveZone: string | null;
}
