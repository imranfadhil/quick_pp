import { buildQaqcPlot } from './buildQaqcPlots';
import { buildLithoPoroPlot } from './buildLithoPoroPlots';
import { buildRockTypingPlot } from './buildRockTypingPlots';
import { buildPhiKPlot } from './buildPhiKPlot';
import { buildSwComparisonPlot } from './buildSwComparisonPlot';
import { buildSaturationPlot } from './buildSaturationPlots';
import { buildShfCorePlot } from './buildShfCorePlots';
import { buildVshSwirrPlot } from './buildVshSwirrPlots';
import type { CrossplotBuildCtx, CrossplotBuildResult } from './types';

export type { CrossplotBuildCtx, CrossplotBuildResult, SwCompHeaderTrack } from './types';

export function dispatchCrossplotBuilder(ctx: CrossplotBuildCtx): CrossplotBuildResult {
	const r_buildQaqcPlots = buildQaqcPlot(ctx);
	if (r_buildQaqcPlots) return r_buildQaqcPlots;
	const r_buildLithoPoroPlots = buildLithoPoroPlot(ctx);
	if (r_buildLithoPoroPlots) return r_buildLithoPoroPlots;
	const r_buildRockTypingPlots = buildRockTypingPlot(ctx);
	if (r_buildRockTypingPlots) return r_buildRockTypingPlots;
	const r_buildPhiKPlot = buildPhiKPlot(ctx);
	if (r_buildPhiKPlot) return r_buildPhiKPlot;
	const r_buildSwComparisonPlot = buildSwComparisonPlot(ctx);
	if (r_buildSwComparisonPlot) return r_buildSwComparisonPlot;
	const r_buildSaturationPlots = buildSaturationPlot(ctx);
	if (r_buildSaturationPlots) return r_buildSaturationPlots;
	const r_buildShfCorePlots = buildShfCorePlot(ctx);
	if (r_buildShfCorePlots) return r_buildShfCorePlots;
	const r_buildVshSwirrPlots = buildVshSwirrPlot(ctx);
	if (r_buildVshSwirrPlots) return r_buildVshSwirrPlots;
	return { traces: ctx.traces, layout: ctx.baseLayout };
}
