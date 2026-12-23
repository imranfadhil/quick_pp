import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'vite';

const vite = await createServer({
	root: process.cwd(),
	logLevel: 'error',
	server: { middlewareMode: true, hmr: false }
});

test.after(async () => {
	await vite.close();
});

function mkPt(overrides) {
	return {
		id: 1,
		well_name: 'W-1',
		md: 3500,
		tvdss: 3500,
		tvdss_source: 'computed',
		pressure: 5400,
		mobility: 15,
		permeability: null,
		temperature: null,
		fluid_type: 'OIL',
		test_quality: 'VALID',
		fluid_type_stored: 'OIL',
		test_quality_stored: 'VALID',
		zone: 'Brent',
		zone_group: 'Brent',
		zone_source: 'stored',
		remarks: '',
		tvdss_display: 11600,
		pressure_display: 5400,
		excess_pressure: 0,
		used_in_fit: true,
		...overrides
	};
}

test('partitionFptPlotPoints routes P <= 0 tight stations to noPressure in both pressure and excess modes', async () => {
	const { partitionFptPlotPoints, isNoPressurePoint } = await vite.ssrLoadModule(
		'/src/lib/utils/fptPlotScale.ts'
	);

	const pts = [
		mkPt({ id: 1, pressure_display: 5342, excess_pressure: 6 }),
		mkPt({ id: 2, pressure_display: 5410, excess_pressure: 22 }),
		mkPt({ id: 3, pressure_display: 6399, excess_pressure: 998.6, test_quality: 'SUPERCHARGED' }),
		mkPt({ id: 4, pressure_display: 0, excess_pressure: null, test_quality: 'TIGHT' }),
		mkPt({ id: 5, pressure_display: -5, excess_pressure: null, test_quality: 'TIGHT' }),
		mkPt({ id: 6, tvdss_display: null, pressure_display: 5350, excess_pressure: 0 })
	];

	assert.equal(isNoPressurePoint(pts[0]), false);
	assert.equal(isNoPressurePoint(pts[3]), true);
	assert.equal(isNoPressurePoint(pts[4]), true);

	for (const mode of ['pressure', 'excess']) {
		const part = partitionFptPlotPoints(pts, mode);
		assert.deepEqual(
			part.valid.map((p) => p.id),
			[1, 2]
		);
		assert.deepEqual(
			part.qcMeasured.map((p) => p.id),
			[3]
		);
		assert.deepEqual(
			part.noPressure.map((p) => p.id),
			[4, 5]
		);
	}
});

test('computeFptPlotXRange fits tightly around VALID points in valid mode and excludes P <= 0 in all mode', async () => {
	const { partitionFptPlotPoints, computeFptPlotXRange, classifyQcPointsByRange } =
		await vite.ssrLoadModule('/src/lib/utils/fptPlotScale.ts');

	const pts = [
		mkPt({ id: 1, pressure_display: 5342, excess_pressure: -10 }),
		mkPt({ id: 2, pressure_display: 5380, excess_pressure: 15 }),
		mkPt({ id: 3, pressure_display: 5412, excess_pressure: 35 }),
		mkPt({ id: 4, pressure_display: 6399, excess_pressure: 998.6, test_quality: 'SUPERCHARGED' }),
		mkPt({ id: 5, pressure_display: 0, excess_pressure: null, test_quality: 'TIGHT' })
	];

	// Pressure mode: Valid scale focuses around ~5200..5500 psi instead of 0..6500 psi
	const partP = partitionFptPlotPoints(pts, 'pressure');
	const rangeValidP = computeFptPlotXRange({
		valid: partP.valid,
		qcMeasured: partP.qcMeasured,
		mode: 'pressure',
		scaleMode: 'valid',
		pressureUnit: 'psi',
		hydroXs: [5200, 5350]
	});
	assert.ok(rangeValidP[0] >= 5000, `Expected lo >= 5000, got ${rangeValidP[0]}`);
	assert.ok(rangeValidP[1] <= 5700, `Expected hi <= 5700, got ${rangeValidP[1]}`);

	// Supercharged 6399 psi point is classified off-scale right in Valid mode
	const clsValidP = classifyQcPointsByRange(partP.qcMeasured, 'pressure', rangeValidP, 'valid');
	assert.equal(clsValidP.inRange.length, 0);
	assert.deepEqual(
		clsValidP.offScaleRight.map((p) => p.id),
		[4]
	);

	// Fit All expands to include 6399 psi supercharged point, but STILL never drops to 0 psi!
	const rangeAllP = computeFptPlotXRange({
		valid: partP.valid,
		qcMeasured: partP.qcMeasured,
		mode: 'pressure',
		scaleMode: 'all',
		pressureUnit: 'psi'
	});
	assert.ok(rangeAllP[0] >= 5000, `Fit All must not include 0 psi tight point, got lo=${rangeAllP[0]}`);
	assert.ok(rangeAllP[1] >= 6399, `Fit All must include 6399 psi supercharged point, got hi=${rangeAllP[1]}`);

	const clsAllP = classifyQcPointsByRange(partP.qcMeasured, 'pressure', rangeAllP, 'all');
	assert.equal(clsAllP.inRange.length, 1);
	assert.equal(clsAllP.offScaleRight.length, 0);

	// Excess mode: Valid scale focuses tightly around -10..+35 psi instead of -6000..+1000 psi
	const partE = partitionFptPlotPoints(pts, 'excess');
	const rangeValidE = computeFptPlotXRange({
		valid: partE.valid,
		qcMeasured: partE.qcMeasured,
		mode: 'excess',
		scaleMode: 'valid',
		pressureUnit: 'psi'
	});
	assert.ok(rangeValidE[0] >= -80 && rangeValidE[0] <= -10, `Unexpected excess lo=${rangeValidE[0]}`);
	assert.ok(rangeValidE[1] >= 35 && rangeValidE[1] <= 120, `Unexpected excess hi=${rangeValidE[1]}`);

	const clsValidE = classifyQcPointsByRange(partE.qcMeasured, 'excess', rangeValidE, 'valid');
	assert.deepEqual(
		clsValidE.offScaleRight.map((p) => p.id),
		[4]
	);
});

test('computeTightGutterLayout and gutterXOffset keep domains disjoint and offsets bounded', async () => {
	const { computeTightGutterLayout, gutterXOffset } = await vite.ssrLoadModule(
		'/src/lib/utils/fptPlotScale.ts'
	);

	const noGutter = computeTightGutterLayout(false);
	assert.deepEqual(noGutter.mainDomain, [0, 1]);
	assert.equal(noGutter.gutterDomain, null);

	const withGutter = computeTightGutterLayout(true);
	assert.ok(withGutter.gutterDomain);
	assert.ok(withGutter.mainDomain[0] > withGutter.gutterDomain[1]);
	assert.ok(withGutter.contactLabelX > withGutter.mainDomain[0]);

	assert.equal(gutterXOffset(0, 1), 0);
	assert.ok(gutterXOffset(0, 3) < 0);
	assert.equal(gutterXOffset(1, 3), 0);
	assert.ok(gutterXOffset(2, 3) > 0);
});
