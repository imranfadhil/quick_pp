import assert from 'node:assert/strict';
import test from 'node:test';
import {
	buildPublicationPlotlySpec,
	decodeSvgDataUrl,
	formatPublicationLabel,
	formatPublicationWellName,
	heightMmForAspect,
	injectSvgPhysicalDimensions,
	mmToPx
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
