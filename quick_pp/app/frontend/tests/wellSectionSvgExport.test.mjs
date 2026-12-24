import assert from 'node:assert/strict';
import test from 'node:test';
import {
	composeWellSectionSvg,
	normalizeSvgRgbaAttributes,
	parseCssColor,
	parseCssFont,
	splitSerializedSvgOverlay,
	SvgCanvasRecorder
} from '../src/lib/utils/svgCanvasRecorder.ts';

test('parseCssColor normalizes rgba, hex, and globalAlpha into vector-editor-safe hex + opacity', () => {
	assert.deepEqual(parseCssColor('rgba(250, 204, 21, 0.50)', 1), {
		color: '#FACC15',
		opacity: 0.5
	});
	assert.deepEqual(parseCssColor('rgba(250, 204, 21, 0.50)', 0.2), {
		color: '#FACC15',
		opacity: 0.1
	});
	assert.deepEqual(parseCssColor('#0f0', 0.5), {
		color: '#00FF00',
		opacity: 0.5
	});
	assert.deepEqual(parseCssColor('transparent', 1), {
		color: 'none',
		opacity: 0
	});
});

test('parseCssFont extracts weight, style, decimal size, and family list', () => {
	assert.deepEqual(parseCssFont('700 10.5px ui-sans-serif, system-ui, sans-serif'), {
		weight: '700',
		size: '10.5px',
		family: 'ui-sans-serif, system-ui, sans-serif'
	});
	assert.deepEqual(parseCssFont('italic 600 8.5px ui-monospace, monospace'), {
		style: 'italic',
		weight: '600',
		size: '8.5px',
		family: 'ui-monospace, monospace'
	});
});

test('SvgCanvasRecorder records paths, circles, dashed strokes, clips, and text without NaN leakage', () => {
	const rec = new SvgCanvasRecorder('test-sec');

	// Non-contiguous multi-rect clip (mimicking zone filter isolation)
	rec.save();
	rec.beginPath();
	rec.rect(50, 10, 120, 80);
	rec.rect(50, 140, 120, 90);
	rec.clip();

	// Adjacent same-style GR trapezoids should coalesce into one compound <path>
	rec.fillStyle = 'rgba(250, 204, 21, 0.62)';
	rec.beginPath();
	rec.moveTo(50, 10);
	rec.lineTo(90, 10);
	rec.lineTo(95, 20);
	rec.lineTo(50, 20);
	rec.closePath();
	rec.fill();

	rec.beginPath();
	rec.moveTo(50, 20);
	rec.lineTo(95, 20);
	rec.lineTo(88, 30);
	rec.lineTo(50, 30);
	rec.closePath();
	rec.fill();

	// Dashed polyline with NaN coordinate ignored safely
	rec.strokeStyle = '#2563EB';
	rec.lineWidth = 1.15;
	rec.lineJoin = 'round';
	rec.lineCap = 'round';
	rec.setLineDash([3, 2]);
	rec.beginPath();
	rec.moveTo(60, 10);
	rec.lineTo(Number.NaN, 15);
	rec.lineTo(75, 25);
	rec.stroke();

	// Full circle dot with fill() followed by stroke() on the SAME path (core plug sample)
	rec.setLineDash([]);
	rec.beginPath();
	rec.arc(82.5, 44.25, 2.7, 0, Math.PI * 2);
	rec.fillStyle = '#0F172A';
	rec.fill();
	rec.strokeStyle = '#FFFFFF';
	rec.lineWidth = 0.8;
	rec.stroke();

	// Escaped centered text
	rec.fillStyle = '#0F172A';
	rec.font = '700 10px ui-sans-serif, sans-serif';
	rec.textAlign = 'center';
	rec.fillText('Well <2-5-2> & "A"', 110, 18);

	rec.restore();

	const frag = rec.finalize();
	assert.equal(frag.defs.length, 1);
	assert.match(frag.defs[0], /^<clipPath id="test-sec-clip-1"><rect [^>]+><rect [^>]+><\/clipPath>$/);

	const bodyXml = frag.body.join('\n');
	// Balanced <g> and </g>
	assert.equal((bodyXml.match(/<g\b/g) ?? []).length, (bodyXml.match(/<\/g>/g) ?? []).length);
	// No NaN leaked anywhere
	assert.equal(bodyXml.includes('NaN'), false);
	// Coalesced trapezoid fill (single <path> with two M...Z subpaths)
	const yellowPaths = frag.body.filter((el) => el.includes('fill="#FACC15"'));
	assert.equal(yellowPaths.length, 1);
	assert.match(yellowPaths[0], /fill-opacity="0\.62"/);
	assert.equal((yellowPaths[0].match(/Z/g) ?? []).length, 2);
	// Dashed curve stroke
	assert.match(bodyXml, /stroke="#2563EB".*stroke-dasharray="3 2"/);
	// Core circle emitted for both fill and stroke
	const circles = frag.body.filter((el) => el.startsWith('<circle '));
	assert.equal(circles.length, 2);
	assert.match(circles[0], /cx="82\.5" cy="44\.25" r="2\.7" fill="#0F172A"/);
	assert.match(circles[1], /cx="82\.5" cy="44\.25" r="2\.7" fill="none" stroke="#FFFFFF"/);
	// Properly XML-escaped text
	assert.match(bodyXml, /Well &lt;2-5-2&gt; &amp; &quot;A&quot;/);
});

test('normalizeSvgRgbaAttributes folds existing fill-opacity without duplicate XML attributes', () => {
	const raw =
		'<polygon points="0,0 10,0 10,10 0,10" fill="rgba(253, 230, 138, 0.4)" fill-opacity="0.5"/>';
	const normalized = normalizeSvgRgbaAttributes(raw);
	assert.match(normalized, /fill="#FDE68A"/);
	assert.match(normalized, /fill-opacity="0\.2"/);
	// Must have exactly one fill-opacity attribute (valid XML)
	assert.equal((normalized.match(/fill-opacity=/g) ?? []).length, 1);
});

test('composeWellSectionSvg produces standalone multi-layer publication SVG with header, curves, and overlay', () => {
	const hdr = new SvgCanvasRecorder('hdr');
	hdr.fillStyle = '#F8FAFC';
	hdr.fillRect(0, 0, 800, 54);
	hdr.fillStyle = '#0F172A';
	hdr.font = '700 10px sans-serif';
	hdr.textAlign = 'center';
	hdr.fillText('2-5-2', 200, 16);

	const curves = new SvgCanvasRecorder('sec');
	curves.strokeStyle = '#14532D';
	curves.lineWidth = 1.25;
	curves.beginPath();
	curves.moveTo(100, 10);
	curves.lineTo(140, 200);
	curves.stroke();

	const overlaySvg = `<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400">
		<defs><clipPath id="mw-section-plot-clip"><rect x="64" y="10" width="736" height="376"/></clipPath></defs>
		<g clip-path="url(#mw-section-plot-clip)">
			<polygon points="100,20 200,40 200,80 100,60" fill="rgba(34, 197, 94, 0.2)" fill-opacity="0.5"/>
			<text x="104" y="18" fill="#16A34A" font-size="7.5" font-weight="700">Ness</text>
		</g>
	</svg>`;

	const split = splitSerializedSvgOverlay(overlaySvg);
	assert.match(split.defs, /id="mw-section-plot-clip"/);
	assert.doesNotMatch(split.body, /<defs>/);

	const svg = composeWellSectionSvg({
		width: 800,
		headerHeight: 54,
		plotHeight: 400,
		headerFragment: hdr.finalize(),
		curvesFragment: curves.finalize(),
		overlaySvgMarkup: overlaySvg,
		title: 'Multi-Well Section — geological (REL TOP, ft)'
	});

	assert.ok(svg.startsWith('<?xml version="1.0" encoding="UTF-8"?>'));
	assert.match(svg, /<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg" width="800" height="454" viewBox="0 0 800 454"/);
	assert.match(svg, /<title>Multi-Well Section — geological \(REL TOP, ft\)<\/title>/);
	assert.match(svg, /id="mw-section-plot-clip"/);
	assert.match(svg, /<g id="well-section-header">/);
	assert.match(svg, /<g id="well-section-curves" transform="translate\(0, 54\)">/);
	assert.match(svg, /<g id="well-section-overlay" transform="translate\(0, 54\)">/);
	assert.match(svg, /fill="#22C55E" fill-opacity="0\.1"/);
	assert.equal((svg.match(/fill-opacity=/g) ?? []).length, 1);
	// Never embeds raster bitmap <image> tags — true vector output
	assert.equal(svg.includes('<image '), false);
});

test('composeWellSectionSvg layers title banner, header, curves, overlayFragment, and legend footer cleanly', () => {
	const titleRec = new SvgCanvasRecorder('ttl');
	titleRec.fillStyle = '#0F172A';
	titleRec.font = '700 13px sans-serif';
	titleRec.fillText('Structural Cross-Section', 12, 20);

	const hdr = new SvgCanvasRecorder('hdr');
	hdr.fillStyle = '#FFFFFF';
	hdr.fillRect(0, 0, 900, 66);

	const curves = new SvgCanvasRecorder('sec');
	curves.strokeStyle = '#DC2626';
	curves.lineWidth = 1.25;
	curves.beginPath();
	curves.moveTo(120, 10);
	curves.lineTo(150, 500);
	curves.stroke();

	const overlay = new SvgCanvasRecorder('ovl');
	overlay.strokeStyle = '#1D4ED8';
	overlay.setLineDash([6, 3]);
	overlay.beginPath();
	overlay.moveTo(60, 250);
	overlay.lineTo(860, 250);
	overlay.stroke();

	const footer = new SvgCanvasRecorder('ftr');
	footer.fillStyle = '#F8FAFC';
	footer.fillRect(0, 0, 900, 30);

	const svg = composeWellSectionSvg({
		width: 900,
		titleHeight: 74,
		titleFragment: titleRec.finalize(),
		headerHeight: 66,
		headerFragment: hdr.finalize(),
		plotHeight: 1100,
		curvesFragment: curves.finalize(),
		overlayFragment: overlay.finalize(),
		footerHeight: 30,
		footerFragment: footer.finalize(),
		title: 'Structural Cross-Section — 1:2,500'
	});

	assert.match(svg, /width="900" height="1270" viewBox="0 0 900 1270"/);
	assert.match(svg, /<g id="well-section-title">/);
	assert.match(svg, /<g id="well-section-header" transform="translate\(0, 74\)">/);
	assert.match(svg, /<g id="well-section-curves" transform="translate\(0, 140\)">/);
	assert.match(svg, /<g id="well-section-overlay" transform="translate\(0, 140\)">/);
	assert.match(svg, /<g id="well-section-legend" transform="translate\(0, 1240\)">/);
	assert.equal(svg.includes('<image '), false);
});

test('SvgCanvasRecorder preserves outer zone and subtrack clip groups across nested save/restore calls', () => {
	const rec = new SvgCanvasRecorder('nested');

	// Outer zone context clip
	rec.save();
	rec.beginPath();
	rec.rect(100, 200, 180, 120);
	rec.clip();

	// drawWellCurvesInSubtracks outer save (alpha = 0.22)
	rec.save();
	rec.globalAlpha = 0.22;

	// Subtrack 1 (GR) with inner save/restore (like drawPolyline)
	rec.save();
	rec.beginPath();
	rec.rect(100, 10, 60, 400);
	rec.clip();
	rec.save();
	rec.strokeStyle = '#14532D';
	rec.beginPath();
	rec.moveTo(110, 210);
	rec.lineTo(130, 280);
	rec.stroke();
	rec.restore(); // inner drawPolyline restore MUST NOT close subtrack or zone clip!
	rec.restore(); // close subtrack 1 clip ONLY

	// Subtrack 2 (N/D) with TWO sequential drawPolyline calls (NPHI then RHOB)
	rec.save();
	rec.beginPath();
	rec.rect(160, 10, 120, 400);
	rec.clip();

	// Curve 1: NPHI
	rec.save();
	rec.strokeStyle = '#2563EB';
	rec.beginPath();
	rec.moveTo(180, 5);
	rec.lineTo(200, 350);
	rec.stroke();
	rec.restore();

	// Curve 2: RHOB — MUST still be nested inside BOTH zone clip AND subtrack 2 clip!
	rec.save();
	rec.strokeStyle = '#DC2626';
	rec.beginPath();
	rec.moveTo(220, 5);
	rec.lineTo(240, 350);
	rec.stroke();
	rec.restore();

	rec.restore(); // close subtrack 2 clip
	rec.restore(); // close drawWellCurvesInSubtracks save
	rec.restore(); // close outer zone clip

	const frag = rec.finalize();
	assert.equal(frag.defs.length, 3); // clip-1 (zone), clip-2 (subtrack 1), clip-3 (subtrack 2)

	// Walk group nesting depth and assert exact active clip stack at each curve element
	const activeClips = [];
	let grClips = null;
	let nphiClips = null;
	let rhobClips = null;
	for (const line of frag.body) {
		const openMatch = /^<g clip-path="url\(#([^)]+)\)">$/.exec(line);
		if (openMatch) {
			activeClips.push(openMatch[1]);
			continue;
		}
		if (line === '</g>') {
			activeClips.pop();
			continue;
		}
		if (line.includes('#14532D')) grClips = [...activeClips];
		if (line.includes('#2563EB')) nphiClips = [...activeClips];
		if (line.includes('#DC2626')) rhobClips = [...activeClips];
	}

	assert.equal(activeClips.length, 0);
	assert.deepEqual(grClips, ['nested-clip-1', 'nested-clip-2']);
	assert.deepEqual(nphiClips, ['nested-clip-1', 'nested-clip-3']);
	assert.deepEqual(rhobClips, ['nested-clip-1', 'nested-clip-3']);
});
