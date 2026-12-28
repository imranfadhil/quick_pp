import { buildRawTrackTraces } from './buildRawTrackTraces';
import { buildEvalTrackTraces } from './buildEvalTrackTraces';
import type { LogTrackBuildCtx, LogTrackBuildResult } from './types';

export type { LogTrackBuildCtx, LogTrackBuildResult } from './types';

export function buildLogTrackTracesAndLayout(ctx: LogTrackBuildCtx): LogTrackBuildResult {
	const shared = buildRawTrackTraces(ctx);
	if (!shared) {
		return { traces: [], layout: {}, cporeTraceIdx: -1, cpermTraceIdx: -1 };
	}
	return buildEvalTrackTraces(ctx, shared);
}
