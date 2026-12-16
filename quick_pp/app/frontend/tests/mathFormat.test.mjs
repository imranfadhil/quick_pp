import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import {
	formatLatexToHtml,
	formatLatexToUnicode,
	normalizeAssistantMath
} from '../src/lib/utils/mathFormat.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SRC_DIR = path.resolve(__dirname, '..', 'src');

function walkSvelteFiles(dir, out = []) {
	for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
		const full = path.join(dir, entry.name);
		if (entry.isDirectory()) {
			walkSvelteFiles(full, out);
		} else if (entry.isFile() && entry.name.endsWith('.svelte')) {
			out.push(full);
		}
	}
	return out;
}

test('formatLatexToHtml converts thin spaces, uppercase Phi, and mathrm cleanly', () => {
	assert.equal(
		formatLatexToHtml('K = a\\,\\phi^{b}'),
		'K = a&thinsp;&phi;<sup>b</sup>'
	);
	assert.equal(
		formatLatexToHtml('\\Phi_e \\ge 0.10'),
		'&Phi;<sub>e</sub> &ge; 0.10'
	);
	assert.equal(
		formatLatexToHtml('R_{w,\\mathrm{ref}} = 0.08\\;\\Omega\\cdot\\text{m}'),
		'R<sub>w,<span class="math-text">ref</span></sub> = 0.08&nbsp;&Omega;&middot;<span class="math-text">m</span>'
	);
	assert.equal(
		formatLatexToHtml('K = a \\cdot 10^{b\\,\\phi}'),
		'K = a &middot; 10<sup>b&thinsp;&phi;</sup>'
	);
});

test('normalizeAssistantMath converts inline and display LaTeX to readable Unicode', () => {
	assert.equal(normalizeAssistantMath('$\\hat{q}_{1-\\alpha}$'), 'q\u0302₁₋ₐ');
	assert.equal(normalizeAssistantMath('$\\hat{\\sigma}(x)$'), 'σ\u0302(x)');
	assert.equal(
		normalizeAssistantMath('$\\sum V_{\\text{mineral}} + \\text{PHIT} = 1.0$'),
		'∑ V_mineral + PHIT = 1.0'
	);
	assert.equal(
		normalizeAssistantMath('$0 \\le \\text{PHIE} \\le \\text{PHIT}$'),
		'0 ≤ PHIE ≤ PHIT'
	);
	assert.equal(
		normalizeAssistantMath('Grouped $\\phi$-$K$ gives $\\Delta R^2 = +0.18$ (Project `None`)'),
		'Grouped φ-K gives Δ R² = +0.18'
	);
	assert.equal(formatLatexToUnicode('P_c = 10^{-3}'), 'P_c = 10⁻³');
});

test('Svelte templates contain no raw LaTeX $...$ markup', () => {
	const offenders = [];
	for (const file of walkSvelteFiles(SRC_DIR)) {
		const raw = fs.readFileSync(file, 'utf8');
		// Strip script, style, HTML comments, and template-literal ${...} expressions
		const tpl = raw
			.replace(/<script\b[^>]*>[\s\S]*?<\/script>/g, '')
			.replace(/<style\b[^>]*>[\s\S]*?<\/style>/g, '')
			.replace(/<!--[\s\S]*?-->/g, '');
		const lines = tpl.split('\n');
		for (let i = 0; i < lines.length; i++) {
			const cleaned = lines[i].replace(/\$\{[^}]*\}/g, '');
			if (/\$(?!\s)([^$\n]{1,100})(?<!\s)\$/.test(cleaned)) {
				offenders.push(`${path.relative(SRC_DIR, file)}: ${lines[i].trim()}`);
			}
		}
	}
	assert.deepEqual(offenders, []);
});
