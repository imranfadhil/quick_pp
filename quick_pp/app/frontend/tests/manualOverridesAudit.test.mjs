import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { createServer } from 'vite';

test('manualOverrides audit helpers match Python hash_curve_array and enforce rationale', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		optimizeDeps: { noDiscovery: true },
		appType: 'custom'
	});
	try {
		const { buildManualOverrideAuditPayload, computeCurveHashHex } =
			await server.ssrLoadModule('/src/lib/utils/manualOverrides.ts');

		// 1. Byte-for-byte SHA-256 parity with backend provenance.hash_curve_array
		const sample = [1.25, null, Number.NaN, 0.0, 2.5];
		const expected = crypto
			.createHash('sha256')
			.update('1.25000000,null,null,0.00000000,2.50000000,', 'utf8')
			.digest('hex');

		const actual = await computeCurveHashHex(sample);
		assert.equal(actual, expected);
		assert.equal(actual.length, 64);

		// 2. Non-finite & undefined values normalize to canonical "null"
		const a = await computeCurveHashHex([
			undefined,
			Number.POSITIVE_INFINITY,
			Number.NEGATIVE_INFINITY
		]);
		const b = await computeCurveHashHex([null, null, null]);
		assert.equal(a, b);

		// 3. Enforce mandatory analyst rationale and normalize [mdTop, mdBottom]
		const priorCurve = [0.22, 0.2, 0.18];
		const postCurve = [0.22, 0.15, 0.18];
		const priorHash = await computeCurveHashHex(priorCurve);
		const postHash = await computeCurveHashHex(postCurve);

		await assert.rejects(
			() =>
				buildManualOverrideAuditPayload({
					curveName: 'PHIT',
					mdTop: 1000,
					mdBottom: 1005,
					operation: 'constant',
					value: 0.15,
					reasonComment: 'ok',
					priorCurve
				}),
			/rationale comment/
		);

		await assert.rejects(
			() =>
				buildManualOverrideAuditPayload({
					curveName: '   ',
					mdTop: 1000,
					mdBottom: 1005,
					operation: 'constant',
					value: 0.15,
					reasonComment: 'Core verified tight streak',
					priorCurve
				}),
			/curveName/
		);

		const payload = await buildManualOverrideAuditPayload({
			curveName: ' phit ',
			mdTop: 1005.5,
			mdBottom: 1000.25,
			operation: 'constant',
			value: 0.15,
			reasonComment: '  Core verified tight streak  ',
			priorCurve,
			postCurve,
			userId: 7
		});

		assert.deepEqual(payload, {
			curve_name: 'PHIT',
			md_top: 1000.25,
			md_bottom: 1005.5,
			operation: 'constant',
			value: 0.15,
			reason_comment: 'Core verified tight streak',
			prior_curve_hash: priorHash,
			post_curve_hash: postHash,
			user_id: 7
		});
	} finally {
		await server.close();
	}
});
