/**
 * Lightweight LaTeX-to-HTML and LaTeX-to-Unicode formatters for petrophysical
 * reports (ReportPreviewCanvas) and AI assistant responses (PetrophysicalAssistantDrawer).
 */

const HTML_LATEX_SYMBOLS: Record<string, string> = {
	phi: '&phi;',
	varphi: '&phi;',
	Phi: '&Phi;',
	rho: '&rho;',
	sigma: '&sigma;',
	theta: '&theta;',
	mu: '&mu;',
	omega: '&omega;',
	alpha: '&alpha;',
	beta: '&beta;',
	gamma: '&gamma;',
	delta: '&delta;',
	epsilon: '&epsilon;',
	varepsilon: '&epsilon;',
	lambda: '&lambda;',
	kappa: '&kappa;',
	tau: '&tau;',
	pi: '&pi;',
	Delta: '&Delta;',
	Omega: '&Omega;',
	Sigma: '&sum;',
	sum: '&sum;',
	cdot: '&middot;',
	times: '&times;',
	pm: '&plusmn;',
	le: '&le;',
	leq: '&le;',
	ge: '&ge;',
	geq: '&ge;',
	ne: '&ne;',
	neq: '&ne;',
	approx: '&approx;',
	infty: '&infin;',
	partial: '&part;',
	to: '&rarr;',
	rightarrow: '&rarr;',
	circ: '&deg;',
	quad: '<span class="math-quad"></span>',
	qquad: '<span class="math-qquad"></span>',
	ln: '<span class="math-fn">ln</span>',
	log: '<span class="math-fn">log</span>',
	exp: '<span class="math-fn">exp</span>',
	cos: '<span class="math-fn">cos</span>',
	sin: '<span class="math-fn">sin</span>',
	tan: '<span class="math-fn">tan</span>',
	min: '<span class="math-fn">min</span>',
	max: '<span class="math-fn">max</span>'
};

const UNICODE_LATEX_SYMBOLS: Record<string, string> = {
	phi: 'φ',
	varphi: 'φ',
	Phi: 'Φ',
	rho: 'ρ',
	sigma: 'σ',
	theta: 'θ',
	mu: 'μ',
	omega: 'ω',
	alpha: 'α',
	beta: 'β',
	gamma: 'γ',
	delta: 'δ',
	epsilon: 'ε',
	varepsilon: 'ε',
	lambda: 'λ',
	kappa: 'κ',
	tau: 'τ',
	pi: 'π',
	Delta: 'Δ',
	Omega: 'Ω',
	Sigma: '∑',
	sum: '∑',
	cdot: '·',
	times: '×',
	pm: '±',
	le: '≤',
	leq: '≤',
	ge: '≥',
	geq: '≥',
	ne: '≠',
	neq: '≠',
	approx: '≈',
	infty: '∞',
	partial: '∂',
	to: '→',
	rightarrow: '→',
	circ: '°',
	quad: ' ',
	qquad: '  ',
	ln: 'ln',
	log: 'log',
	exp: 'exp',
	cos: 'cos',
	sin: 'sin',
	tan: 'tan',
	min: 'min',
	max: 'max'
};

const SUBSCRIPT_MAP: Record<string, string> = {
	'0': '₀',
	'1': '₁',
	'2': '₂',
	'3': '₃',
	'4': '₄',
	'5': '₅',
	'6': '₆',
	'7': '₇',
	'8': '₈',
	'9': '₉',
	'+': '₊',
	'-': '₋',
	'=': '₌',
	'(': '₍',
	')': '₎',
	α: 'ₐ'
};

const SUPERSCRIPT_MAP: Record<string, string> = {
	'0': '⁰',
	'1': '¹',
	'2': '²',
	'3': '³',
	'4': '⁴',
	'5': '⁵',
	'6': '⁶',
	'7': '⁷',
	'8': '⁸',
	'9': '⁹',
	'+': '⁺',
	'-': '⁻',
	'=': '⁼',
	'(': '⁽',
	')': '⁾',
	n: 'ⁿ',
	i: 'ⁱ'
};

function extractBraced(s: string, pos: number): [string | null, number] {
	let i = pos;
	while (i < s.length && (s[i] === ' ' || s[i] === '\t')) i++;
	if (i >= s.length || s[i] !== '{') return [null, pos];
	let depth = 0;
	const start = i + 1;
	while (i < s.length) {
		if (s[i] === '{') depth++;
		else if (s[i] === '}') {
			depth--;
			if (depth === 0) return [s.slice(start, i), i + 1];
		}
		i++;
	}
	return [s.slice(start), s.length];
}

function mapAllChars(text: string, table: Record<string, string>): string | null {
	if (!text) return null;
	let out = '';
	for (const ch of text) {
		const mapped = table[ch];
		if (!mapped) return null;
		out += mapped;
	}
	return out;
}

/**
 * Convert an inline/display LaTeX math fragment into semantic HTML for report preview.
 */
export function formatLatexToHtml(tex: string): string {
	if (!tex) return '';
	const s = tex
		.replace(/\\left\(/g, '(')
		.replace(/\\right\)/g, ')')
		.replace(/\\left\[/g, '[')
		.replace(/\\right\]/g, ']')
		.replace(/\\left\|/g, '|')
		.replace(/\\right\|/g, '|')
		.replace(/\\%/g, '%');
	let out = '';
	let i = 0;
	while (i < s.length) {
		const ch = s[i];
		if (ch === '\\') {
			const m = s.slice(i).match(/^\\([a-zA-Z]+)/);
			if (m) {
				const cmd = m[1];
				const nextI = i + m[0].length;
				if (cmd === 'frac') {
					const [numStr, p1] = extractBraced(s, nextI);
					if (numStr !== null) {
						const [denStr, p2] = extractBraced(s, p1);
						if (denStr !== null) {
							out += `<span class="math-frac"><span class="math-num">${formatLatexToHtml(numStr)}</span><span class="math-den">${formatLatexToHtml(denStr)}</span></span>`;
							i = p2;
							continue;
						}
					}
				} else if (cmd === 'sqrt') {
					const [radStr, p1] = extractBraced(s, nextI);
					if (radStr !== null) {
						out += `<span class="math-sqrt">&radic;<span class="math-radicand">${formatLatexToHtml(radStr)}</span></span>`;
						i = p1;
						continue;
					}
				} else if (cmd === 'bar' || cmd === 'overline') {
					const [argStr, p1] = extractBraced(s, nextI);
					if (argStr !== null) {
						out += `<span class="math-bar">${formatLatexToHtml(argStr)}</span>`;
						i = p1;
						continue;
					}
				} else if (cmd === 'hat') {
					const [argStr, p1] = extractBraced(s, nextI);
					if (argStr !== null) {
						out += `${formatLatexToHtml(argStr)}&#x0302;`;
						i = p1;
						continue;
					}
				} else if (
					cmd === 'text' ||
					cmd === 'mathrm' ||
					cmd === 'mathbf' ||
					cmd === 'operatorname'
				) {
					const [txtStr, p1] = extractBraced(s, nextI);
					if (txtStr !== null) {
						out += `<span class="math-text">${txtStr}</span>`;
						i = p1;
						continue;
					}
				} else if (cmd in HTML_LATEX_SYMBOLS) {
					out += HTML_LATEX_SYMBOLS[cmd];
					i = nextI;
					continue;
				} else {
					out += cmd;
					i = nextI;
					continue;
				}
			}
			if (i + 1 < s.length) {
				const esc = s[i + 1];
				if (esc === ',' || esc === ':') {
					out += '&thinsp;';
				} else if (esc === ';' || esc === ' ') {
					out += '&nbsp;';
				} else if (esc === '!') {
					// Negative thin space: omit in HTML
				} else {
					out += esc;
				}
				i += 2;
				continue;
			}
			i++;
		} else if (ch === '_' || ch === '^') {
			const tag = ch === '_' ? 'sub' : 'sup';
			const [argStr, p1] = extractBraced(s, i + 1);
			if (argStr !== null) {
				out += `<${tag}>${formatLatexToHtml(argStr)}</${tag}>`;
				i = p1;
				continue;
			}
			if (ch === '^' && s.slice(i + 1).startsWith('\\circ')) {
				out += '&deg;';
				i += 6;
				continue;
			}
			const mCmd = s.slice(i + 1).match(/^\\([a-zA-Z]+)/);
			if (mCmd) {
				const sym = HTML_LATEX_SYMBOLS[mCmd[1]] ?? mCmd[1];
				out += `<${tag}>${sym}</${tag}>`;
				i += 1 + mCmd[0].length;
				continue;
			}
			const mTok = s.slice(i + 1).match(/^([a-zA-Z0-9+\-]+)/);
			if (mTok) {
				out += `<${tag}>${mTok[1]}</${tag}>`;
				i += 1 + mTok[0].length;
				continue;
			}
			out += ch;
			i++;
		} else if (ch === '{') {
			const [inner, p1] = extractBraced(s, i);
			if (inner !== null) {
				out += formatLatexToHtml(inner);
				i = p1;
				continue;
			}
			i++;
		} else if (ch === '}') {
			i++;
		} else {
			out += ch;
			i++;
		}
	}
	return out;
}

/**
 * Convert a LaTeX math fragment into clean plain-text Unicode for inline UI / chat.
 */
export function formatLatexToUnicode(tex: string): string {
	if (!tex) return '';
	const s = tex
		.replace(/\\left\(/g, '(')
		.replace(/\\right\)/g, ')')
		.replace(/\\left\[/g, '[')
		.replace(/\\right\]/g, ']')
		.replace(/\\left\|/g, '|')
		.replace(/\\right\|/g, '|')
		.replace(/\\%/g, '%');
	let out = '';
	let i = 0;
	while (i < s.length) {
		const ch = s[i];
		if (ch === '\\') {
			const m = s.slice(i).match(/^\\([a-zA-Z]+)/);
			if (m) {
				const cmd = m[1];
				const nextI = i + m[0].length;
				if (cmd === 'frac') {
					const [numStr, p1] = extractBraced(s, nextI);
					if (numStr !== null) {
						const [denStr, p2] = extractBraced(s, p1);
						if (denStr !== null) {
							const num = formatLatexToUnicode(numStr).trim();
							const den = formatLatexToUnicode(denStr).trim();
							const numWrap = /[\s+\-]/.test(num) ? `(${num})` : num;
							const denWrap = /[\s+\-*/]/.test(den) ? `(${den})` : den;
							out += `${numWrap}/${denWrap}`;
							i = p2;
							continue;
						}
					}
				} else if (cmd === 'sqrt') {
					const [radStr, p1] = extractBraced(s, nextI);
					if (radStr !== null) {
						const rad = formatLatexToUnicode(radStr).trim();
						out += rad.length > 1 ? `√(${rad})` : `√${rad}`;
						i = p1;
						continue;
					}
				} else if (cmd === 'hat') {
					const [argStr, p1] = extractBraced(s, nextI);
					if (argStr !== null) {
						out += `${formatLatexToUnicode(argStr)}\u0302`;
						i = p1;
						continue;
					}
				} else if (cmd === 'bar' || cmd === 'overline') {
					const [argStr, p1] = extractBraced(s, nextI);
					if (argStr !== null) {
						out += `${formatLatexToUnicode(argStr)}\u0304`;
						i = p1;
						continue;
					}
				} else if (
					cmd === 'text' ||
					cmd === 'mathrm' ||
					cmd === 'mathbf' ||
					cmd === 'operatorname'
				) {
					const [txtStr, p1] = extractBraced(s, nextI);
					if (txtStr !== null) {
						out += txtStr;
						i = p1;
						continue;
					}
				} else if (cmd in UNICODE_LATEX_SYMBOLS) {
					out += UNICODE_LATEX_SYMBOLS[cmd];
					i = nextI;
					continue;
				} else {
					out += cmd;
					i = nextI;
					continue;
				}
			}
			if (i + 1 < s.length) {
				const esc = s[i + 1];
				if (esc === ',' || esc === ':' || esc === ';' || esc === ' ') {
					out += ' ';
				} else if (esc === '!') {
					// omit
				} else {
					out += esc;
				}
				i += 2;
				continue;
			}
			i++;
		} else if (ch === '_' || ch === '^') {
			const table = ch === '_' ? SUBSCRIPT_MAP : SUPERSCRIPT_MAP;
			const [argStr, p1] = extractBraced(s, i + 1);
			if (argStr !== null) {
				const rendered = formatLatexToUnicode(argStr);
				const mapped = mapAllChars(rendered, table);
				out += mapped ?? `${ch}${rendered}`;
				i = p1;
				continue;
			}
			if (ch === '^' && s.slice(i + 1).startsWith('\\circ')) {
				out += '°';
				i += 6;
				continue;
			}
			const mCmd = s.slice(i + 1).match(/^\\([a-zA-Z]+)/);
			if (mCmd) {
				const sym = UNICODE_LATEX_SYMBOLS[mCmd[1]] ?? mCmd[1];
				const mapped = mapAllChars(sym, table);
				out += mapped ?? `${ch}${sym}`;
				i += 1 + mCmd[0].length;
				continue;
			}
			const mTok = s.slice(i + 1).match(/^([a-zA-Z0-9+\-]+)/);
			if (mTok) {
				const mapped = mapAllChars(mTok[1], table);
				out += mapped ?? `${ch}${mTok[1]}`;
				i += 1 + mTok[0].length;
				continue;
			}
			out += ch;
			i++;
		} else if (ch === '{') {
			const [inner, p1] = extractBraced(s, i);
			if (inner !== null) {
				out += formatLatexToUnicode(inner);
				i = p1;
				continue;
			}
			i++;
		} else if (ch === '}') {
			i++;
		} else {
			out += ch;
			i++;
		}
	}
	return out.replace(/\s{2,}/g, ' ').trim();
}

/**
 * Clean up assistant prose by removing `(Project None)` artifacts and converting
 * display (`$$...$$`) and inline (`$...$`) LaTeX expressions into Unicode text.
 */
export function normalizeAssistantMath(raw: string): string {
	return raw
		.replace(/\s*\(Project\s+`?None`?\)/gi, '')
		.replace(/\$\$([\s\S]+?)\$\$/g, (_, eq: string) => formatLatexToUnicode(eq.trim()))
		.replace(/\$(?!\s)([^$\n]+?)(?<!\s)\$/g, (_, eq: string) => formatLatexToUnicode(eq.trim()));
}
