import assert from 'node:assert/strict';
import test from 'node:test';
import {
	buildPublicationPlotlySpec,
	decodeSvgDataUrl,
	formatPublicationLabel,
	formatPublicationWellName,
	GRAYSCALE_SHADES,
	heightMmForAspect,
	injectSvgPhysicalDimensions,
	mmToPx,
	OKABE_ITO_CATEGORICAL,
	OKABE_ITO_EXTENDED,
	pngScaleForFormat,
	PUBLICATION_DASH_CYCLE,
	PUBLICATION_FONT_FAMILY,
	PUBLICATION_MARKER_SYMBOLS
} from '../src/lib/utils/crossplotExport.ts';

test('mmToPx and heightMmForAspect convert journal widths accurately', () => {
	assert.equal(mmToPx(170, 96), 643);
	assert.equal(mmToPx(80, 96), 302);
	assert.equal(heightMmForAspect(120, '4:3'), 90);
	assert.equal(heightMmForAspect(80, '1:1'), 80);
	assert.equal(heightMmForAspect(170, '16:10'), 106.3);
});

test('formatPublicationLabel and formatPublicationWellName rewrite mnemonics and UKCS wells cleanly', () => {
	assert.equal(
		formatPublicationLabel('CPORE vs PHIT (v/v)', 'publication'),
		'φ core vs φt (v/v)'
	);
	assert.equal(
		formatPublicationLabel('NPHI vs RHOB (g/cc)', 'publication'),
		'φN vs ρb (g/cc)'
	);
	assert.equal(
		formatPublicationLabel('CPERM vs PERM_TRANS (mD)', 'publication'),
		'k core vs k log (mD)'
	);
	assert.equal(formatPublicationLabel('PHIT (v/v)', 'las'), 'PHIT (v/v)');

	assert.equal(formatPublicationWellName('2-5-1 · Ness', 'ukcs'), '2/05-1 · Ness');
	assert.equal(formatPublicationWellName('2-5-H2', 'ukcs'), '2/05-H2');
	assert.equal(formatPublicationWellName('2-5-1', 'raw'), '2-5-1');
});

test('buildPublicationPlotlySpec clones without mutation and applies journal styling', () => {
	const srcData = [{ type: 'scatter', name: '2-5-1 (PHIT)', x: [0.1, 0.2], y: [0.11, 0.19] }];
	const srcLayout = {
		title: { text: 'CPORE vs PHIT' },
		dragmode: 'lasso',
		uirevision: 'keep',
		xaxis: { title: { text: 'CPORE (v/v)' } },
		yaxis: { title: { text: 'PHIT (v/v)' } }
	};

	const spec = buildPublicationPlotlySpec(srcData, srcLayout, {
		widthMm: 120,
		aspectRatio: '4:3',
		notationStyle: 'publication',
		wellNameStyle: 'ukcs',
		showLegend: false
	});

	// Source objects must remain untouched
	assert.equal(srcData[0].name, '2-5-1 (PHIT)');
	assert.equal(srcLayout.dragmode, 'lasso');
	assert.equal(srcLayout.xaxis.title.text, 'CPORE (v/v)');

	// Export spec has publication formatting and clean layout
	assert.equal(spec.data[0].name, '2/05-1 (φt)');
	assert.equal(spec.layout.xaxis.title.text, 'φ core (v/v)');
	assert.equal(spec.layout.yaxis.title.text, 'φt (v/v)');
	assert.equal(spec.layout.paper_bgcolor, '#FFFFFF');
	assert.equal(spec.layout.showlegend, false);
	assert.equal('dragmode' in spec.layout, false);
	assert.equal(spec.layout.xaxis.ticks, 'outside');
});

test('decodeSvgDataUrl and injectSvgPhysicalDimensions preserve viewBox with mm units', () => {
	const encoded = `data:image/svg+xml,${encodeURIComponent('<svg width="454" height="340" xmlns="http://www.w3.org/2000/svg"><g/></svg>')}`;
	const decoded = decodeSvgDataUrl(encoded);
	const sized = injectSvgPhysicalDimensions(decoded, 120, 90, 454, 340);

	assert.match(sized, /viewBox="0 0 454 340"/);
	assert.match(sized, /width="120mm"/);
	assert.match(sized, /height="90mm"/);
});

test('buildPublicationPlotlySpec defaults to Okabe-Ito colorblind-safe palette and distinct cues', () => {
	const srcData = [
		{
			type: 'box',
			name: 'Tarbert',
			x: ['2-5-1'],
			y: [30, 40],
			marker: { color: '#2563EB' },
			line: { color: '#2563EB', width: 1.5 }
		},
		{
			type: 'box',
			name: 'Ness',
			x: ['2-5-1'],
			y: [60, 70],
			marker: { color: '#0D9488' },
			line: { color: '#0D9488', width: 1.5 }
		},
		{
			type: 'box',
			name: 'Rannoch',
			x: ['2-5-1'],
			y: [45, 55],
			marker: { color: '#DC2626' },
			line: { color: '#DC2626', width: 1.5 }
		},
		{
			type: 'scatter',
			mode: 'lines',
			name: '1:1 Parity',
			x: [0, 1],
			y: [0, 1],
			line: { color: '#0F172A', width: 1.2, dash: 'dot' }
		}
	];
	const srcLayout = {
		shapes: [
			{ type: 'line', x0: 0, x1: 1, y0: 30, y1: 30, line: { color: '#D97706', dash: 'dash' } },
			{ type: 'line', x0: 0, x1: 1, y0: 55, y1: 55, line: { color: '#16A34A', dash: 'dash' } },
			{ type: 'line', x0: 0, x1: 1, y0: 95, y1: 95, line: { color: '#DC2626', dash: 'dash' } }
		]
	};

	const spec = buildPublicationPlotlySpec(srcData, srcLayout, {
		widthMm: 120,
		aspectRatio: '4:3',
		notationStyle: 'publication',
		wellNameStyle: 'ukcs',
		showLegend: true
	});

	// Source colors remain unmutated
	assert.equal(srcData[0].marker.color, '#2563EB');
	assert.equal(srcLayout.shapes[1].line.color, '#16A34A');

	// Chromatic box traces remapped into Okabe-Ito; paired marker/line stay matched
	assert.equal(spec.data[0].marker.color, OKABE_ITO_CATEGORICAL[0]);
	assert.equal(spec.data[0].line.color, OKABE_ITO_CATEGORICAL[0]);
	assert.equal(spec.data[1].marker.color, OKABE_ITO_CATEGORICAL[1]);
	assert.equal(spec.data[2].marker.color, OKABE_ITO_CATEGORICAL[2]);

	// Neutral structural trace (#0F172A) is preserved verbatim
	assert.equal(spec.data[3].line.color, '#0F172A');

	// Layout colorway is set to Okabe-Ito extended
	assert.deepEqual(spec.layout.colorway, [...OKABE_ITO_EXTENDED]);

	// Chromatic reference shapes get distinct dash styles and CVD-safe colors;
	// shared source hex (#DC2626) reuses its mapped Okabe-Ito color
	assert.equal(spec.layout.shapes[2].line.color, spec.data[2].marker.color);
	const shapeDashes = new Set(spec.layout.shapes.map((s) => s.line.dash));
	assert.equal(shapeDashes.size, 3);
});

test('colorblind mode preserves already-Okabe-Ito live plots, maps fluid semantics, and fixes non-CVD colorscales', () => {
	const srcData = [
		{
			type: 'scatter',
			mode: 'markers',
			name: 'Zone A',
			x: [0.1],
			y: [2.4],
			marker: { color: OKABE_ITO_CATEGORICAL[0] }
		},
		{
			type: 'scatter',
			mode: 'markers',
			name: 'Zone B',
			x: [0.2],
			y: [2.3],
			marker: { color: OKABE_ITO_CATEGORICAL[1] }
		},
		{
			type: 'scatter',
			mode: 'markers',
			name: 'Gas Interval',
			x: [0.25],
			y: [2.1],
			marker: { color: '#DC2626' }
		},
		{
			type: 'scatter',
			mode: 'markers',
			name: 'Oil Interval',
			x: [0.22],
			y: [2.25],
			marker: { color: '#16A34A' }
		},
		{
			type: 'scatter',
			mode: 'markers',
			name: 'RT Continuous',
			x: [0.15, 0.2],
			y: [2.35, 2.3],
			marker: { color: [1, 2], colorscale: 'Portland' }
		},
		{
			type: 'scatter',
			mode: 'markers',
			name: 'Depth Continuous',
			x: [0.15, 0.2],
			y: [2.35, 2.3],
			marker: { color: [2000, 2100], colorscale: 'YlGnBu' }
		}
	];

	const spec = buildPublicationPlotlySpec(srcData, {}, {
		widthMm: 120,
		aspectRatio: '4:3',
		notationStyle: 'publication',
		wellNameStyle: 'ukcs',
		showLegend: true,
		paletteMode: 'colorblind'
	});

	// Already-Okabe-Ito traces keep exact colors (WYSIWYG parity with live right pane)
	assert.equal(spec.data[0].marker.color, OKABE_ITO_CATEGORICAL[0]);
	assert.equal(spec.data[1].marker.color, OKABE_ITO_CATEGORICAL[1]);

	// Fluid-semantic traces map to Okabe-Ito fluid colors aligned with wellPlotExport.ts
	assert.equal(spec.data[2].marker.color, '#D55E00');
	assert.equal(spec.data[3].marker.color, '#009E73');

	// Categorical scatter traces get distinct marker symbols when originally identical
	assert.equal(spec.data[0].marker.symbol, PUBLICATION_MARKER_SYMBOLS[0]);
	assert.equal(spec.data[1].marker.symbol, PUBLICATION_MARKER_SYMBOLS[1]);
	assert.equal(spec.data[2].marker.symbol, PUBLICATION_MARKER_SYMBOLS[2]);
	assert.equal(spec.data[3].marker.symbol, PUBLICATION_MARKER_SYMBOLS[3]);

	// Non-CVD colorscale (Portland) is remapped to Viridis; YlGnBu is preserved
	assert.equal(spec.data[4].marker.colorscale, 'Viridis');
	assert.equal(spec.data[5].marker.colorscale, 'YlGnBu');
});

test('screen mode preserves live colors and grayscale mode converts to B&W shades with secondary cues', () => {
	const srcData = [
		{
			type: 'box',
			name: 'Tarbert',
			x: ['2-5-1'],
			y: [20, 40],
			marker: { color: '#2563EB' },
			line: { color: '#2563EB' }
		},
		{
			type: 'box',
			name: 'Ness',
			x: ['2-5-1'],
			y: [50, 80],
			marker: { color: '#16A34A' },
			line: { color: '#16A34A' }
		},
		{
			type: 'scatter',
			mode: 'lines',
			name: 'Well A CDF',
			x: [10, 50],
			y: [0, 100],
			line: { color: '#DC2626', dash: 'solid' }
		},
		{
			type: 'scatter',
			mode: 'lines',
			name: 'Well B CDF',
			x: [20, 60],
			y: [0, 100],
			line: { color: '#D97706', dash: 'solid' }
		},
		{
			type: 'histogram',
			name: 'GR Hist',
			x: [20, 30, 40],
			marker: { color: '#7C3AED' }
		},
		{
			type: 'scatter',
			mode: 'markers',
			name: 'Continuous',
			x: [1, 2],
			y: [3, 4],
			marker: { color: [10, 20], colorscale: 'Viridis' }
		}
	];

	const screenSpec = buildPublicationPlotlySpec(srcData, {}, {
		widthMm: 120,
		aspectRatio: '4:3',
		notationStyle: 'las',
		wellNameStyle: 'raw',
		showLegend: true,
		paletteMode: 'screen'
	});
	assert.equal(screenSpec.data[0].marker.color, '#2563EB');
	assert.equal(screenSpec.data[2].line.dash, 'solid');
	assert.equal(screenSpec.data[3].line.dash, 'solid');
	assert.equal(screenSpec.data[5].marker.colorscale, 'Viridis');

	const graySpec = buildPublicationPlotlySpec(srcData, {}, {
		widthMm: 120,
		aspectRatio: '4:3',
		notationStyle: 'publication',
		wellNameStyle: 'ukcs',
		showLegend: true,
		paletteMode: 'grayscale'
	});
	// Boxes get distinct grayscale fills with crisp #111827 borders
	assert.notEqual(graySpec.data[0].fillcolor, graySpec.data[1].fillcolor);
	assert.equal(graySpec.data[0].line.color, '#111827');
	assert.equal(graySpec.data[1].line.color, '#111827');
	assert.deepEqual(graySpec.layout.colorway, [...GRAYSCALE_SHADES]);

	// Multi-line traces get distinct dash styles
	assert.equal(graySpec.data[2].line.dash, PUBLICATION_DASH_CYCLE[0]);
	assert.equal(graySpec.data[3].line.dash, PUBLICATION_DASH_CYCLE[1]);

	// Histogram gets dark outline in grayscale
	assert.equal(graySpec.data[4].marker.line.color, '#111827');

	// Continuous colorscale becomes explicit dark-on-white grayscale ramp
	assert.ok(Array.isArray(graySpec.data[5].marker.colorscale));
	assert.equal(graySpec.data[5].marker.colorscale[0][1], '#D1D5DB');
	assert.equal(graySpec.data[5].marker.colorscale[2][1], '#111827');
});

test('wide aspects, viewport matching, PNG DPI scale, sans-serif fonts, and categorical UKCS ticks', () => {
	assert.equal(heightMmForAspect(170, '2:1'), 85);
	assert.equal(heightMmForAspect(160, '16:9'), 90);
	assert.equal(heightMmForAspect(170, 'match', 2.0), 85);
	assert.equal(heightMmForAspect(170, 'match', 10.0), 65.4); // clamped to 2.6 max ratio
	assert.equal(heightMmForAspect(120, 'match', null), 90); // fallback 4:3

	assert.equal(pngScaleForFormat('svg'), 1);
	assert.equal(pngScaleForFormat('png-300'), 300 / 96);
	assert.equal(pngScaleForFormat('png-600'), 600 / 96);

	const srcData = [
		{
			type: 'box',
			name: 'Tarbert',
			x: ['2-5-1', '2-5-H20', '2-5-13'],
			y: [30, 42, 28],
			marker: { color: OKABE_ITO_CATEGORICAL[0] },
			line: { color: OKABE_ITO_CATEGORICAL[0] }
		}
	];
	const srcLayout = {
		legend: { orientation: 'h', y: 1.02, font: { family: 'Inter', size: 10 } },
		xaxis: {
			title: { text: 'Well' },
			tickfont: { family: 'JetBrains Mono', size: 10, color: '#64748B' },
			titlefont: { family: 'Inter', size: 11 },
			categoryarray: ['2-5-1', '2-5-13', '2-5-H20']
		},
		yaxis: {
			title: { text: 'GR Value' },
			tickfont: { family: 'JetBrains Mono', size: 10, color: '#64748B' }
		},
		annotations: [{ text: '2-5-1 P50', font: { family: 'Inter', size: 9 } }]
	};

	const spec = buildPublicationPlotlySpec(srcData, srcLayout, {
		widthMm: 170,
		aspectRatio: 'match',
		viewportAspect: 2.0,
		notationStyle: 'publication',
		wellNameStyle: 'ukcs',
		showLegend: true
	});

	// Source arrays untouched
	assert.deepEqual(srcData[0].x, ['2-5-1', '2-5-H20', '2-5-13']);

	// Categorical x-axis well names and categoryarray formatted to UKCS
	assert.deepEqual(spec.data[0].x, ['2/05-1', '2/05-H20', '2/05-13']);
	assert.deepEqual(spec.layout.xaxis.categoryarray, ['2/05-1', '2/05-13', '2/05-H20']);
	assert.deepEqual(spec.data[0].y, [30, 42, 28]);

	// Wide aspect matched viewport (170 mm x 85 mm)
	assert.equal(spec.heightMm, 85);

	// All nested font families normalized to installed sans-serif stack; deprecated titlefont removed
	assert.equal(spec.layout.font.family, PUBLICATION_FONT_FAMILY);
	assert.equal(spec.layout.legend.font.family, PUBLICATION_FONT_FAMILY);
	assert.equal(spec.layout.xaxis.tickfont.family, PUBLICATION_FONT_FAMILY);
	assert.equal(spec.layout.xaxis.tickfont.color, '#1E293B');
	assert.equal(spec.layout.xaxis.title.font.family, PUBLICATION_FONT_FAMILY);
	assert.equal('titlefont' in spec.layout.xaxis, false);
	assert.equal(spec.layout.annotations[0].font.family, PUBLICATION_FONT_FAMILY);
	assert.equal(spec.layout.annotations[0].text, '2/05-1 P50');

	// Top legend gets clean top margin clearance
	assert.ok(spec.layout.margin.t >= 38);
});
