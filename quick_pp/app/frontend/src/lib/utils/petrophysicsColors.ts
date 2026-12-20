/**
 * Subsurface petrophysical color palette, curve metadata, and fill helpers
 * aligned with the "Precision Daylight" design system.
 */

export const PETRO_COLORS = {
	// Lithology fills & strokes
	sandFill: '#FDE047',
	sandStroke: '#CA8A04',
	shaleFill: '#94A3B8',
	shaleStroke: '#475569',
	siltFill: '#FDBA74',
	siltStroke: '#EA580C',
	calcFill: '#38BDF8',
	calcStroke: '#0284C7',
	doloFill: '#C084FC',
	doloStroke: '#7E22CE',
	anhyFill: '#F472B6',
	anhyStroke: '#BE185D',
	haliFill: '#4ADE80',
	haliStroke: '#15803D',
	gypsFill: '#A78BFA',
	gypsStroke: '#6D28D9',
	kaolFill: '#CBD5E1',
	kaolStroke: '#64748B',
	feldFill: '#FBCFE8',
	feldStroke: '#DB2777',
	pyriFill: '#FACC15',
	pyriStroke: '#854D0E',
	coalFill: '#1E293B',
	coalStroke: '#0F172A',
	vshLamFill: '#475569',
	vshLamStroke: '#1E293B',
	vshDisFill: '#CBD5E1',
	vshDisStroke: '#64748B',
	vshStrFill: '#B91C1C',
	vshStrStroke: '#7F1D1D',

	// Extended minerals
	illiFill: '#A1A1AA',
	illiStroke: '#71717A',
	smecFill: '#86EFAC',
	smecStroke: '#22C55E',
	chloFill: '#15803D',
	chloStroke: '#14532D',
	glaucFill: '#047857',
	glaucStroke: '#064E3B',
	muscFill: '#C4B5FD',
	muscStroke: '#7C3AED',
	biotFill: '#92400E',
	biotStroke: '#78350F',
	kfeldFill: '#F472B6',
	kfeldStroke: '#BE185D',
	albiFill: '#E0E7FF',
	albiStroke: '#818CF8',
	sideFill: '#78350F',
	sideStroke: '#451A03',
	ankeFill: '#B45309',
	ankeStroke: '#78350F',
	keroFill: '#09090B',
	keroStroke: '#27272A',

	// Fluids & saturation
	oil: '#16A34A',
	gas: '#DC2626',
	water: '#2563EB',
	waterFill: 'rgba(56, 189, 248, 0.32)',

	// Standard log curves
	gr: '#78350F',
	rt: '#DC2626',
	rm: '#2563EB',
	rs: '#0D9488',
	rxo: '#D97706',
	rxoEst: '#B45309',
	rmed: '#2563EB',
	rshal: '#0D9488',
	rtMod: '#9333EA',
	rhob: '#DC2626',
	nphi: '#2563EB',
	pef: '#A855F7',
	drho: '#D97706',
	dt: '#059669',
	cali: '#475569',
	sp: '#7C3AED',
	core: '#0F172A',
	perm: '#0284C7',
	phie: '#2563EB',
	phit: '#2563EB',
	phid: '#1D4ED8',
	rhoFl: '#0891B2',
	rhoMf: '#7C3AED',
	phitSand: '#047857',
	pota: '#EC4899',
	thor: '#06B6D4',
	uran: '#8B5CF6',
	cgr: '#16A34A'
} as const;

export interface GrEarthShadeBand {
	maxGr: number;
	fillRgba: string;
}

/**
 * Earth-tone horizontal gradient stops for Gamma Ray (0–200 gAPI, 10 gAPI bins):
 * - Low GR (0–50 gAPI, clean sand/carbonate): light warm cream -> golden sand
 * - Medium GR (60–110 gAPI, silty/argillaceous): warm ochre -> earthy amber -> sienna
 * - High GR (120–150 gAPI, shale): chestnut -> anchored dark umber shale (#78350F at 150)
 * - Very High GR (160–200 gAPI, hot/organic shale): deep espresso -> charcoal earth
 */
export const GR_EARTH_SHADE_BANDS: GrEarthShadeBand[] = [
	{ maxGr: 10, fillRgba: 'rgba(254, 249, 195, 0.80)' }, // #FEF9C3 Pale warm cream
	{ maxGr: 20, fillRgba: 'rgba(254, 243, 199, 0.78)' }, // #FEF3C7 Very light warm sand
	{ maxGr: 30, fillRgba: 'rgba(253, 230, 138, 0.74)' }, // #FDE68A Light sand
	{ maxGr: 40, fillRgba: 'rgba(253, 224, 71, 0.68)' }, // #FDE047 Golden sand
	{ maxGr: 50, fillRgba: 'rgba(250, 204, 21, 0.64)' }, // #FACC15 Rich golden sand
	{ maxGr: 60, fillRgba: 'rgba(251, 191, 36, 0.62)' }, // #FBBF24 Warm yellow-ochre
	{ maxGr: 70, fillRgba: 'rgba(245, 158, 11, 0.60)' }, // #F59E0B Warm ochre
	{ maxGr: 80, fillRgba: 'rgba(234, 138, 8, 0.62)' }, // #EA8A08 Deep ochre
	{ maxGr: 90, fillRgba: 'rgba(217, 119, 6, 0.64)' }, // #D97706 Earthy amber
	{ maxGr: 100, fillRgba: 'rgba(194, 97, 8, 0.66)' }, // #C26108 Raw sienna
	{ maxGr: 110, fillRgba: 'rgba(180, 83, 9, 0.68)' }, // #B45309 Sienna brown
	{ maxGr: 120, fillRgba: 'rgba(161, 71, 11, 0.70)' }, // #A1470B Burnt sienna
	{ maxGr: 130, fillRgba: 'rgba(146, 64, 14, 0.72)' }, // #92400E Chestnut brown
	{ maxGr: 140, fillRgba: 'rgba(133, 58, 15, 0.74)' }, // #853A0F Warm umber
	{ maxGr: 150, fillRgba: 'rgba(120, 53, 15, 0.76)' }, // #78350F Dark umber shale (anchor at 150)
	{ maxGr: 160, fillRgba: 'rgba(102, 44, 13, 0.80)' }, // #662C0D Deep umber
	{ maxGr: 170, fillRgba: 'rgba(84, 36, 11, 0.83)' }, // #54240B Dark bistre
	{ maxGr: 180, fillRgba: 'rgba(69, 26, 3, 0.86)' }, // #451A03 Espresso shale
	{ maxGr: 190, fillRgba: 'rgba(48, 20, 4, 0.89)' }, // #301404 Dark roast earth
	{ maxGr: 200, fillRgba: 'rgba(28, 13, 4, 0.92)' } // #1C0D04 Very dark organic shale
];

export interface LithologyTrackSpec {
	mnemonic: string;
	altMnemonic?: string;
	mineralName: string;
	shortLabel: string;
	fillRgba: string;
	fillHex: string;
	strokeHex: string;
	nphiEndpoint: number;
	rhobEndpoint: number;
}

/**
 * Left-to-right stacking order of the lithology track (and its legend). Non-reservoir
 * components sit on the left, the reservoir framework sits next to the pore fluids:
 * clays & micas -> organics -> silt -> heavy minerals / tight cements -> evaporites
 * -> feldspars -> carbonates -> quartz. Mnemonics not listed keep their relative order
 * and are appended before quartz.
 */
export const LITHOLOGY_STACK_ORDER: readonly string[] = [
	'VCLAY',
	'VILLI',
	'VSMEC',
	'VCHLO',
	'VKAOL',
	'VGLAUC',
	'VMUSC',
	'VBIOT',
	'VCOAL',
	'VKERO',
	'VSILT',
	'VPYRI',
	'VSIDE',
	'VANKE',
	'VANHY',
	'VGYPS',
	'VHALI',
	'VALBI',
	'VKFELD',
	'VFELD',
	'VDOLO',
	'VCALC',
	'VSAND'
];

function orderLithologySpecs(specs: LithologyTrackSpec[]): LithologyTrackSpec[] {
	const rank = (m: string): number => {
		const i = LITHOLOGY_STACK_ORDER.indexOf(m);
		if (i >= 0) return i;
		// Unlisted components: just before quartz
		return LITHOLOGY_STACK_ORDER.length - 1.5;
	};
	return specs
		.map((spec, idx) => ({ spec, idx }))
		.sort((a, b) => rank(a.spec.mnemonic) - rank(b.spec.mnemonic) || a.idx - b.idx)
		.map(({ spec }) => spec);
}

const LITHOLOGY_TRACK_SPECS_UNORDERED: LithologyTrackSpec[] = [
	{
		mnemonic: 'VCLAY',
		altMnemonic: 'VSHALE',
		mineralName: 'SHALE',
		shortLabel: 'Shale',
		fillRgba: 'rgba(148, 163, 184, 0.58)',
		fillHex: PETRO_COLORS.shaleFill,
		strokeHex: PETRO_COLORS.shaleStroke,
		nphiEndpoint: 0.3,
		rhobEndpoint: 2.55
	},
	{
		mnemonic: 'VKAOL',
		mineralName: 'KAOLINITE',
		shortLabel: 'Kaolinite',
		fillRgba: 'rgba(203, 213, 225, 0.58)',
		fillHex: PETRO_COLORS.kaolFill,
		strokeHex: PETRO_COLORS.kaolStroke,
		nphiEndpoint: 0.37,
		rhobEndpoint: 2.41
	},
	{
		mnemonic: 'VSILT',
		mineralName: 'SILT',
		shortLabel: 'Silt',
		fillRgba: 'rgba(253, 186, 116, 0.58)',
		fillHex: PETRO_COLORS.siltFill,
		strokeHex: PETRO_COLORS.siltStroke,
		nphiEndpoint: 0.12,
		rhobEndpoint: 2.68
	},
	{
		mnemonic: 'VFELD',
		mineralName: 'FELDSPAR',
		shortLabel: 'Feldspar',
		fillRgba: 'rgba(251, 207, 232, 0.58)',
		fillHex: PETRO_COLORS.feldFill,
		strokeHex: PETRO_COLORS.feldStroke,
		nphiEndpoint: 0.02,
		rhobEndpoint: 2.56
	},
	{
		mnemonic: 'VCALC',
		mineralName: 'CALCITE',
		shortLabel: 'Calcite',
		fillRgba: 'rgba(56, 189, 248, 0.52)',
		fillHex: PETRO_COLORS.calcFill,
		strokeHex: PETRO_COLORS.calcStroke,
		nphiEndpoint: 0.0,
		rhobEndpoint: 2.71
	},
	{
		mnemonic: 'VDOLO',
		mineralName: 'DOLOMITE',
		shortLabel: 'Dolomite',
		fillRgba: 'rgba(192, 132, 252, 0.52)',
		fillHex: PETRO_COLORS.doloFill,
		strokeHex: PETRO_COLORS.doloStroke,
		nphiEndpoint: 0.01,
		rhobEndpoint: 2.85
	},
	{
		mnemonic: 'VANHY',
		mineralName: 'ANHYDRITE',
		shortLabel: 'Anhydrite',
		fillRgba: 'rgba(244, 114, 182, 0.52)',
		fillHex: PETRO_COLORS.anhyFill,
		strokeHex: PETRO_COLORS.anhyStroke,
		nphiEndpoint: -0.02,
		rhobEndpoint: 2.98
	},
	{
		mnemonic: 'VGYPS',
		mineralName: 'GYPSUM',
		shortLabel: 'Gypsum',
		fillRgba: 'rgba(167, 139, 250, 0.52)',
		fillHex: PETRO_COLORS.gypsFill,
		strokeHex: PETRO_COLORS.gypsStroke,
		nphiEndpoint: 0.6,
		rhobEndpoint: 2.35
	},
	{
		mnemonic: 'VHALI',
		mineralName: 'HALITE',
		shortLabel: 'Halite',
		fillRgba: 'rgba(74, 222, 128, 0.48)',
		fillHex: PETRO_COLORS.haliFill,
		strokeHex: PETRO_COLORS.haliStroke,
		nphiEndpoint: -0.03,
		rhobEndpoint: 2.04
	},
	{
		mnemonic: 'VPYRI',
		mineralName: 'PYRITE',
		shortLabel: 'Pyrite',
		fillRgba: 'rgba(250, 204, 21, 0.62)',
		fillHex: PETRO_COLORS.pyriFill,
		strokeHex: PETRO_COLORS.pyriStroke,
		nphiEndpoint: -0.02,
		rhobEndpoint: 5.0
	},
	{
		mnemonic: 'VCOAL',
		mineralName: 'COAL',
		shortLabel: 'Coal',
		fillRgba: 'rgba(30, 41, 59, 0.72)',
		fillHex: PETRO_COLORS.coalFill,
		strokeHex: PETRO_COLORS.coalStroke,
		nphiEndpoint: 0.5,
		rhobEndpoint: 1.3
	},
	{
		mnemonic: 'VILLI',
		mineralName: 'ILLITE',
		shortLabel: 'Illite',
		fillRgba: 'rgba(161, 161, 170, 0.65)',
		fillHex: PETRO_COLORS.illiFill,
		strokeHex: PETRO_COLORS.illiStroke,
		nphiEndpoint: 0.25,
		rhobEndpoint: 2.75
	},
	{
		mnemonic: 'VSMEC',
		mineralName: 'SMECTITE',
		shortLabel: 'Smectite',
		fillRgba: 'rgba(134, 239, 172, 0.55)',
		fillHex: PETRO_COLORS.smecFill,
		strokeHex: PETRO_COLORS.smecStroke,
		nphiEndpoint: 0.45,
		rhobEndpoint: 2.15
	},
	{
		mnemonic: 'VCHLO',
		mineralName: 'CHLORITE',
		shortLabel: 'Chlorite',
		fillRgba: 'rgba(21, 128, 61, 0.65)',
		fillHex: PETRO_COLORS.chloFill,
		strokeHex: PETRO_COLORS.chloStroke,
		nphiEndpoint: 0.32,
		rhobEndpoint: 2.85
	},
	{
		mnemonic: 'VGLAUC',
		mineralName: 'GLAUCONITE',
		shortLabel: 'Glauconite',
		fillRgba: 'rgba(4, 120, 87, 0.65)',
		fillHex: PETRO_COLORS.glaucFill,
		strokeHex: PETRO_COLORS.glaucStroke,
		nphiEndpoint: 0.28,
		rhobEndpoint: 2.85
	},
	{
		mnemonic: 'VMUSC',
		mineralName: 'MUSCOVITE',
		shortLabel: 'Muscovite',
		fillRgba: 'rgba(196, 181, 253, 0.62)',
		fillHex: PETRO_COLORS.muscFill,
		strokeHex: PETRO_COLORS.muscStroke,
		nphiEndpoint: 0.02,
		rhobEndpoint: 2.83
	},
	{
		mnemonic: 'VBIOT',
		mineralName: 'BIOTITE',
		shortLabel: 'Biotite',
		fillRgba: 'rgba(146, 64, 14, 0.62)',
		fillHex: PETRO_COLORS.biotFill,
		strokeHex: PETRO_COLORS.biotStroke,
		nphiEndpoint: 0.04,
		rhobEndpoint: 3.09
	},
	{
		mnemonic: 'VKFELD',
		mineralName: 'KFELD',
		shortLabel: 'K-Feldspar',
		fillRgba: 'rgba(244, 114, 182, 0.58)',
		fillHex: PETRO_COLORS.kfeldFill,
		strokeHex: PETRO_COLORS.kfeldStroke,
		nphiEndpoint: -0.02,
		rhobEndpoint: 2.56
	},
	{
		mnemonic: 'VALBI',
		mineralName: 'ALBITE',
		shortLabel: 'Albite',
		fillRgba: 'rgba(224, 231, 255, 0.65)',
		fillHex: PETRO_COLORS.albiFill,
		strokeHex: PETRO_COLORS.albiStroke,
		nphiEndpoint: -0.01,
		rhobEndpoint: 2.62
	},
	{
		mnemonic: 'VSIDE',
		mineralName: 'SIDERITE',
		shortLabel: 'Siderite',
		fillRgba: 'rgba(120, 53, 15, 0.70)',
		fillHex: PETRO_COLORS.sideFill,
		strokeHex: PETRO_COLORS.sideStroke,
		nphiEndpoint: 0.04,
		rhobEndpoint: 3.96
	},
	{
		mnemonic: 'VANKE',
		mineralName: 'ANKERITE',
		shortLabel: 'Ankerite',
		fillRgba: 'rgba(180, 83, 9, 0.65)',
		fillHex: PETRO_COLORS.ankeFill,
		strokeHex: PETRO_COLORS.ankeStroke,
		nphiEndpoint: 0.02,
		rhobEndpoint: 3.05
	},
	{
		mnemonic: 'VKERO',
		mineralName: 'KEROGEN',
		shortLabel: 'Kerogen',
		fillRgba: 'rgba(9, 9, 11, 0.80)',
		fillHex: PETRO_COLORS.keroFill,
		strokeHex: PETRO_COLORS.keroStroke,
		nphiEndpoint: 0.65,
		rhobEndpoint: 1.20
	},
	{
		mnemonic: 'VSAND',
		mineralName: 'QUARTZ',
		shortLabel: 'Quartz/Sand',
		fillRgba: 'rgba(253, 224, 71, 0.58)',
		fillHex: PETRO_COLORS.sandFill,
		strokeHex: PETRO_COLORS.sandStroke,
		nphiEndpoint: -0.02,
		rhobEndpoint: 2.64
	}
];

export const LITHOLOGY_TRACK_SPECS: LithologyTrackSpec[] = orderLithologySpecs(
	LITHOLOGY_TRACK_SPECS_UNORDERED
);

export const MINERAL_TO_CURVE_MNEMONIC: Record<string, string> = {
	QUARTZ: 'VSAND',
	CALCITE: 'VCALC',
	DOLOMITE: 'VDOLO',
	SHALE: 'VCLAY',
	KAOLINITE: 'VKAOL',
	FELDSPAR: 'VFELD',
	ANHYDRITE: 'VANHY',
	GYPSUM: 'VGYPS',
	HALITE: 'VHALI',
	PYRITE: 'VPYRI',
	COAL: 'VCOAL',
	SILT: 'VSILT',
	ILLITE: 'VILLI',
	SMECTITE: 'VSMEC',
	CHLORITE: 'VCHLO',
	GLAUCONITE: 'VGLAUC',
	MUSCOVITE: 'VMUSC',
	BIOTITE: 'VBIOT',
	KFELD: 'VKFELD',
	ALBITE: 'VALBI',
	SIDERITE: 'VSIDE',
	ANKERITE: 'VANKE',
	KEROGEN: 'VKERO'
};

export const ALL_LITHOLOGY_CURVES = [
	'VSAND',
	'VSILT',
	'VCLAY',
	'VSHALE',
	'VCALC',
	'VDOLO',
	'VKAOL',
	'VFELD',
	'VANHY',
	'VGYPS',
	'VHALI',
	'VPYRI',
	'VCOAL',
	'VILLI',
	'VSMEC',
	'VCHLO',
	'VGLAUC',
	'VMUSC',
	'VBIOT',
	'VKFELD',
	'VALBI',
	'VSIDE',
	'VANKE',
	'VKERO'
] as const;

export const ROCK_TYPE_PALETTE = [
	'#2563EB', // RT 1 - Cobalt
	'#16A34A', // RT 2 - Emerald
	'#D97706', // RT 3 - Amber
	'#DC2626', // RT 4 - Crimson
	'#9333EA', // RT 5 - Purple
	'#0891B2', // RT 6 - Cyan
	'#EA580C', // RT 7 - Orange
	'#64748B' // RT 8 / Non-reservoir - Slate
];

export const ZONE_BAND_COLORS = [
	'rgba(37, 99, 235, 0.08)',
	'rgba(22, 163, 74, 0.08)',
	'rgba(217, 119, 6, 0.08)',
	'rgba(147, 51, 234, 0.08)',
	'rgba(8, 145, 178, 0.08)',
	'rgba(234, 88, 12, 0.08)'
];

export interface CurveMeta {
	mnemonic: string;
	label: string;
	unit: string;
	min: number;
	max: number;
	color: string;
	logScale?: boolean;
	reversed?: boolean;
}

export const STANDARD_CURVE_META: Record<string, CurveMeta> = {
	GR: { mnemonic: 'GR', label: 'Gamma Ray', unit: 'gAPI', min: 0, max: 150, color: PETRO_COLORS.gr },
	CALI: { mnemonic: 'CALI', label: 'Caliper', unit: 'in', min: 6, max: 16, color: PETRO_COLORS.cali },
	SP: { mnemonic: 'SP', label: 'Spontaneous Potential', unit: 'mV', min: -100, max: 20, color: PETRO_COLORS.sp },
	RT: {
		mnemonic: 'RT',
		label: 'Deep Resistivity',
		unit: 'ohm.m',
		min: 0.2,
		max: 2000,
		color: PETRO_COLORS.rt,
		logScale: true
	},
	RM: {
		mnemonic: 'RM',
		label: 'Medium Resistivity',
		unit: 'ohm.m',
		min: 0.2,
		max: 2000,
		color: PETRO_COLORS.rm,
		logScale: true
	},
	RS: {
		mnemonic: 'RS',
		label: 'Shallow Resistivity',
		unit: 'ohm.m',
		min: 0.2,
		max: 2000,
		color: PETRO_COLORS.rs,
		logScale: true
	},
	RXO: {
		mnemonic: 'RXO',
		label: 'Flushed-Zone Resistivity',
		unit: 'ohm.m',
		min: 0.2,
		max: 2000,
		color: PETRO_COLORS.rxo,
		logScale: true
	},
	RXOZ: {
		mnemonic: 'RXOZ',
		label: 'Flushed-Zone Resistivity',
		unit: 'ohm.m',
		min: 0.2,
		max: 2000,
		color: PETRO_COLORS.rxo,
		logScale: true
	},
	MSFL: {
		mnemonic: 'MSFL',
		label: 'Micro-Spherically Focused Resistivity',
		unit: 'ohm.m',
		min: 0.2,
		max: 2000,
		color: PETRO_COLORS.rxo,
		logScale: true
	},
	RXO_EST: {
		mnemonic: 'RXO_EST',
		label: 'Inverted Flushed-Zone Resistivity',
		unit: 'ohm.m',
		min: 0.2,
		max: 2000,
		color: PETRO_COLORS.rxoEst,
		logScale: true
	},
	RMED: {
		mnemonic: 'RMED',
		label: 'Medium Resistivity',
		unit: 'ohm.m',
		min: 0.2,
		max: 2000,
		color: PETRO_COLORS.rmed,
		logScale: true
	},
	RSHAL: {
		mnemonic: 'RSHAL',
		label: 'Shallow Resistivity',
		unit: 'ohm.m',
		min: 0.2,
		max: 2000,
		color: PETRO_COLORS.rshal,
		logScale: true
	},
	NPHI: {
		mnemonic: 'NPHI',
		label: 'Neutron Porosity',
		unit: 'v/v',
		min: -0.15,
		max: 0.45,
		color: PETRO_COLORS.nphi,
		reversed: true
	},
	RHOB: {
		mnemonic: 'RHOB',
		label: 'Bulk Density',
		unit: 'g/cc',
		min: 1.95,
		max: 2.95,
		color: PETRO_COLORS.rhob
	},
	TEMP_FL: { mnemonic: 'TEMP_FL', label: 'Fluid Temperature', unit: '°C', min: 0, max: 250, color: '#DC2626' },
	PRES_FL: { mnemonic: 'PRES_FL', label: 'Fluid Pressure', unit: 'MPa', min: 0, max: 200, color: '#2563EB' },
	RHO_W: { mnemonic: 'RHO_W', label: 'Brine Density', unit: 'g/cc', min: 0.8, max: 1.3, color: '#3B82F6' },
	RHO_O: { mnemonic: 'RHO_O', label: 'Live Oil Density', unit: 'g/cc', min: 0.4, max: 1.1, color: '#10B981' },
	RHO_G: { mnemonic: 'RHO_G', label: 'In-Situ Gas Density', unit: 'g/cc', min: 0.0, max: 1.2, color: '#EF4444' },
	RHO_O_APP: { mnemonic: 'RHO_O_APP', label: 'Apparent Oil Density', unit: 'g/cc', min: 0.0, max: 1.2, color: '#059669' },
	RHO_G_APP: { mnemonic: 'RHO_G_APP', label: 'Apparent Gas Density', unit: 'g/cc', min: 0.0, max: 1.2, color: '#F97316' },
	RHO_H: {
		mnemonic: 'RHO_H',
		label: 'In-Situ Hydrocarbon Density',
		unit: 'g/cc',
		min: 0.0,
		max: 1.2,
		color: '#f97316'
	},
	RHO_H_APP: { mnemonic: 'RHO_H_APP', label: 'Apparent HC Density', unit: 'g/cc', min: 0.0, max: 1.2, color: '#EA580C' },
	HI_W: { mnemonic: 'HI_W', label: 'Brine Hydrogen Index', unit: 'v/v', min: 0.0, max: 1.2, color: '#2563EB' },
	HI_O: { mnemonic: 'HI_O', label: 'Oil Hydrogen Index', unit: 'v/v', min: 0.0, max: 1.05, color: '#059669' },
	HI_G: { mnemonic: 'HI_G', label: 'Gas Hydrogen Index', unit: 'v/v', min: 0.0, max: 1.0, color: '#DC2626' },
	HI_H: {
		mnemonic: 'HI_H',
		label: 'In-Situ Hydrocarbon Hydrogen Index',
		unit: 'v/v',
		min: 0.0,
		max: 1.0,
		color: '#06b6d4'
	},
	SHC_INV: {
		mnemonic: 'SHC_INV',
		label: 'Invaded-Zone HC Saturation',
		unit: 'v/v',
		min: 0.0,
		max: 1.0,
		color: '#7C3AED'
	},
	Z_FACTOR: { mnemonic: 'Z_FACTOR', label: 'Gas Compressibility Factor', unit: '—', min: 0.3, max: 3.0, color: '#7C3AED' },
	DTC: { mnemonic: 'DTC', label: 'Compressional Sonic', unit: 'us/ft', min: 40, max: 140, color: PETRO_COLORS.dt, reversed: true },
	PEF: { mnemonic: 'PEF', label: 'Photoelectric Factor', unit: 'b/e', min: 0, max: 10, color: PETRO_COLORS.pef },
	VSAND: { mnemonic: 'VSAND', label: 'Quartz/Sand Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.sandStroke },
	VSILT: { mnemonic: 'VSILT', label: 'Silt Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.siltStroke },
	VCLAY: { mnemonic: 'VCLAY', label: 'Clay/Shale Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.shaleStroke },
	VCALC: { mnemonic: 'VCALC', label: 'Calcite Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.calcStroke },
	VDOLO: { mnemonic: 'VDOLO', label: 'Dolomite Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.doloStroke },
	VANHY: { mnemonic: 'VANHY', label: 'Anhydrite Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.anhyStroke },
	VHALI: { mnemonic: 'VHALI', label: 'Halite Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.haliStroke },
	VGYPS: { mnemonic: 'VGYPS', label: 'Gypsum Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.gypsStroke },
	VKAOL: { mnemonic: 'VKAOL', label: 'Kaolinite Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.kaolStroke },
	VFELD: { mnemonic: 'VFELD', label: 'Feldspar Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.feldStroke },
	VPYRI: { mnemonic: 'VPYRI', label: 'Pyrite Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.pyriStroke },
	VCOAL: { mnemonic: 'VCOAL', label: 'Coal Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.coalStroke },
	PHIT: { mnemonic: 'PHIT', label: 'Total Porosity', unit: 'v/v', min: 0, max: 0.4, color: PETRO_COLORS.phit, reversed: true },
	PHIE: { mnemonic: 'PHIE', label: 'Effective Porosity', unit: 'v/v', min: 0, max: 0.4, color: PETRO_COLORS.phie, reversed: true },
	PHID: { mnemonic: 'PHID', label: 'Density Porosity', unit: 'v/v', min: 0, max: 0.4, color: PETRO_COLORS.phid, reversed: true },
	PHIS: { mnemonic: 'PHIS', label: 'Sonic Porosity', unit: 'v/v', min: 0, max: 0.4, color: PETRO_COLORS.dt, reversed: true },
	PHI_VUG: { mnemonic: 'PHI_VUG', label: 'Secondary / Vug Porosity', unit: 'v/v', min: 0, max: 0.25, color: '#9333EA', reversed: true },
	PHID_RAW_100: { mnemonic: 'PHID_RAW_100', label: 'Density Porosity (rho_fl = 1.0)', unit: 'v/v', min: 0, max: 0.4, color: '#94A3B8', reversed: true },
	RHO_FL: { mnemonic: 'RHO_FL', label: 'Apparent Fluid Density', unit: 'g/cc', min: 0.5, max: 1.2, color: PETRO_COLORS.rhoFl },
	RHO_MF: { mnemonic: 'RHO_MF', label: 'Mud Filtrate Density', unit: 'g/cc', min: 0.5, max: 1.2, color: PETRO_COLORS.rhoMf },
	SXO_EST: { mnemonic: 'SXO_EST', label: 'Estimated Flushed-Zone Saturation', unit: 'v/v', min: 0, max: 1, color: '#7C3AED', reversed: true },
	RHO_FL_TIER: { mnemonic: 'RHO_FL_TIER', label: 'RHO_FL Solver Tier', unit: 'flag', min: 1, max: 3, color: '#0EA5E9' },
	PERM: {
		mnemonic: 'PERM',
		label: 'Permeability',
		unit: 'mD',
		min: 0.01,
		max: 10000,
		color: PETRO_COLORS.perm,
		logScale: true
	},
	SWT: { mnemonic: 'SWT', label: 'Total Water Saturation', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.water, reversed: true },
	SWE: { mnemonic: 'SWE', label: 'Effective Water Saturation', unit: 'v/v', min: 0, max: 1, color: '#0284C7', reversed: true },
	SXOT: { mnemonic: 'SXOT', label: 'Flushed-Zone Water Saturation (Total)', unit: 'v/v', min: 0, max: 1, color: '#7C3AED', reversed: true },
	SXOE: { mnemonic: 'SXOE', label: 'Flushed-Zone Water Saturation (Effective)', unit: 'v/v', min: 0, max: 1, color: '#7C3AED', reversed: true },
	CBW: { mnemonic: 'CBW', label: 'Clay-Bound Water Bulk Volume', unit: 'v/v', min: 0, max: 0.5, color: '#475569' },
	BVWE: { mnemonic: 'BVWE', label: 'Effective Water Bulk Volume', unit: 'v/v', min: 0, max: 0.5, color: '#38BDF8' },
	BVW: { mnemonic: 'BVW', label: 'Total Bulk Volume Water', unit: 'v/v', min: 0, max: 0.5, color: '#0284C7' },
	BVHC: { mnemonic: 'BVHC', label: 'Bulk Volume Hydrocarbon', unit: 'v/v', min: 0, max: 0.5, color: '#16A34A' },
	BVH_RES: { mnemonic: 'BVH_RES', label: 'Residual Hydrocarbon Bulk Volume', unit: 'v/v', min: 0, max: 0.5, color: '#166534' },
	BVH_MOV: { mnemonic: 'BVH_MOV', label: 'Movable Hydrocarbon Bulk Volume', unit: 'v/v', min: 0, max: 0.5, color: '#22C55E' },
	BS: { mnemonic: 'BS', label: 'Bit Size', unit: 'in', min: 6, max: 16, color: '#64748B' },
	DCALI: { mnemonic: 'DCALI', label: 'Differential Caliper', unit: 'in', min: -2, max: 8, color: '#DC2626' },
	DRHO: { mnemonic: 'DRHO', label: 'Density Correction', unit: 'g/cc', min: -0.25, max: 0.25, color: '#D97706' },
	BADHOLE: { mnemonic: 'BADHOLE', label: 'Badhole Flag', unit: 'flag', min: 0, max: 1, color: '#DC2626' },
	VSH_LAM: { mnemonic: 'VSH_LAM', label: 'Laminated Shale Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.vshLamStroke },
	VSH_DIS: { mnemonic: 'VSH_DIS', label: 'Dispersed Shale Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.vshDisStroke },
	VSH_STR: { mnemonic: 'VSH_STR', label: 'Structural Shale Volume', unit: 'v/v', min: 0, max: 1, color: PETRO_COLORS.vshStrStroke },
	PHIT_SAND: { mnemonic: 'PHIT_SAND', label: 'Sand Lamina Porosity', unit: 'v/v', min: 0, max: 0.45, color: PETRO_COLORS.phitSand },
	PHISAND_TS: { mnemonic: 'PHISAND_TS', label: 'Sand Lamina Porosity (TS)', unit: 'v/v', min: 0, max: 0.45, color: PETRO_COLORS.phitSand },
	PHIT_TS: { mnemonic: 'PHIT_TS', label: 'Total Porosity (TS)', unit: 'v/v', min: 0, max: 0.45, color: PETRO_COLORS.phit },
	PHIE_TS: { mnemonic: 'PHIE_TS', label: 'Effective Porosity (TS)', unit: 'v/v', min: 0, max: 0.45, color: PETRO_COLORS.phie },
	RT_MOD: { mnemonic: 'RT_MOD', label: 'Hagiwara Modeled Resistivity', unit: 'ohm.m', min: 0.2, max: 2000, color: PETRO_COLORS.rtMod, logScale: true },
	ROCK_FLAG: { mnemonic: 'ROCK_FLAG', label: 'Discrete Rock Type (DRT)', unit: 'flag', min: 1, max: 8, color: '#2563EB' },
	FZI: { mnemonic: 'FZI', label: 'Flow Zone Indicator', unit: 'μm', min: 0.01, max: 50, color: '#0284C7', logScale: true },
	R35: { mnemonic: 'R35', label: 'Winland Pore Throat Radius R35', unit: 'μm', min: 0.01, max: 100, color: '#0D9488', logScale: true },
	RFN: { mnemonic: 'RFN', label: 'Lucia Rock Fabric Number', unit: 'RFN', min: 0.5, max: 4.0, color: '#D97706' },
	VDL: { mnemonic: 'VDL', label: 'Velocity Deviation Log', unit: 'm/s', min: -1500, max: 1500, color: '#7C3AED' },
	GR_ENH: { mnemonic: 'GR_ENH', label: 'GR (Resolution Enhanced)', unit: 'API', min: 0, max: 200, color: '#16A34A' },
	NPHI_ENH: { mnemonic: 'NPHI_ENH', label: 'NPHI (Resolution Enhanced)', unit: 'v/v', min: 0.45, max: -0.15, color: '#2563EB', reversed: true },
	RHOB_ENH: { mnemonic: 'RHOB_ENH', label: 'RHOB (Resolution Enhanced)', unit: 'g/cc', min: 1.95, max: 2.95, color: '#DC2626', reversed: true },
	GR_RECON: { mnemonic: 'GR_RECON', label: 'GR Forward Reconstruction', unit: 'API', min: 0, max: 200, color: '#86EFAC' },
	NPHI_RECON: { mnemonic: 'NPHI_RECON', label: 'NPHI Forward Reconstruction', unit: 'v/v', min: 0.45, max: -0.15, color: '#93C5FD', reversed: true },
	RHOB_RECON: { mnemonic: 'RHOB_RECON', label: 'RHOB Forward Reconstruction', unit: 'g/cc', min: 1.95, max: 2.95, color: '#FCA5A5', reversed: true },
	DECONV_WEIGHT: { mnemonic: 'DECONV_WEIGHT', label: 'Deconvolution Reliability Weight', unit: 'frac', min: 0, max: 1, color: '#7C3AED' }
};

export function getCurveUnit(mnemonic: string): string {
	const upper = mnemonic.toUpperCase();
	if (STANDARD_CURVE_META[upper]) return STANDARD_CURVE_META[upper].unit;
	if (upper.includes('CALI') || upper === 'BS' || upper === 'BITSIZE') return 'in';
	if (upper === 'BADHOLE' || upper === 'BAD_HOLE' || upper.endsWith('_FLAG')) return 'flag';
	if (upper.includes('NPHI') || upper.includes('PHI') || upper.startsWith('V') || upper.startsWith('SW') || upper === 'BVW') {
		return 'v/v';
	}
	if (upper.includes('RHOB') || upper.includes('DEN') || upper === 'DRHO') return 'g/cc';
	if (upper.startsWith('DT') || upper === 'AC') return 'us/ft';
	if (upper.includes('PERM')) return 'mD';
	if (upper.startsWith('R') && upper.length <= 5) return 'ohm.m';
	if (upper.includes('DEPTH') || upper.includes('DEPT') || upper === 'TVD') return 'm';
	return '';
}

export const ROCK_FLAG_0_COLOR = 'rgba(148, 163, 184, 0.28)';
export const ROCK_FLAG_0_ACCENT = '#94A3B8';

export function getRockTypeColor(rockFlag: number | string | null | undefined): string {
	const num = Number(rockFlag);
	if (!Number.isFinite(num) || num < 0) return ROCK_FLAG_0_COLOR;
	if (Math.round(num) === 0) return ROCK_FLAG_0_ACCENT;
	const idx = Math.max(0, Math.round(num) - 1);
	return ROCK_TYPE_PALETTE[idx % ROCK_TYPE_PALETTE.length];
}

export function getRockTypeFillRgba(
	rockFlag: number | string | null | undefined,
	alpha: number = 0.78
): string {
	const num = Number(rockFlag);
	if (!Number.isFinite(num) || num <= 0) return 'rgba(148, 163, 184, 0.28)';
	const hex = getRockTypeColor(num);
	if (hex.startsWith('#') && hex.length === 7) {
		const r = parseInt(hex.slice(1, 3), 16);
		const g = parseInt(hex.slice(3, 5), 16);
		const b = parseInt(hex.slice(5, 7), 16);
		return `rgba(${r}, ${g}, ${b}, ${alpha})`;
	}
	return hex;
}

export type FluidPaletteMode = 'standard' | 'colorblind';

export interface PlotlyFillPatternSpec {
	shape: '/' | '\\' | 'x' | '-' | '|' | '+' | '.';
	fgcolor: string;
	bgcolor: string;
	size: number;
	solidity: number;
}

export interface FluidVisualEncoding {
	badhole: {
		fillcolor: string;
		fillpattern?: PlotlyFillPatternSpec;
		swatchBg: string;
		swatchText: string;
	};
	oil: {
		hex: string;
		poreFill: string;
		payFill: string;
		movFill: string;
		resFill: string;
		resPattern: PlotlyFillPatternSpec;
		fillpattern?: PlotlyFillPatternSpec;
	};
	gas: {
		hex: string;
		poreFill: string;
		payFill: string;
		movFill: string;
		resFill: string;
		resPattern: PlotlyFillPatternSpec;
		fillpattern?: PlotlyFillPatternSpec;
	};
	unconfirmed: {
		hex: string;
		payFill: string;
		movFill: string;
		resFill: string;
		resPattern: PlotlyFillPatternSpec;
		fillpattern?: PlotlyFillPatternSpec;
	};
	water: {
		hex: string;
		fill: string;
		bvweFill: string;
	};
	gasXover: {
		fillcolor: string;
		fillpattern?: PlotlyFillPatternSpec;
	};
}

/**
 * Fluid and bad-hole fill encodings for standard interactive daylight viewing vs.
 * Okabe–Ito colorblind-safe / grayscale-distinguishable publication figures.
 *
 * In `colorblind` mode:
 * - Bad-hole uses dark charcoal with diagonal `/` hatching (never red, eliminating collision with gas).
 * - Oil uses Okabe–Ito bluish-green (#009E73, solid mid-dark fill).
 * - Gas uses Okabe–Ito vermilion (#D55E00) paired with stipple `.` pattern so gas vs. oil remains
 *   unambiguous under deuteranopia, protanopia, and grayscale printing.
 * - Water uses lighter sky blue (#56B4E9, low opacity) for clear luminance separation.
 */
export function getFluidVisualEncoding(mode: FluidPaletteMode = 'standard'): FluidVisualEncoding {
	if (mode === 'colorblind') {
		return {
			badhole: {
				fillcolor: 'rgba(30, 41, 59, 0.25)',
				fillpattern: {
					shape: '/',
					fgcolor: '#0F172A',
					bgcolor: 'rgba(30, 41, 59, 0.22)',
					size: 5,
					solidity: 0.45
				},
				swatchBg: '#1E293B',
				swatchText: '#0F172A'
			},
			oil: {
				hex: '#009E73',
				poreFill: 'rgba(0, 158, 115, 0.62)',
				payFill: 'rgba(0, 158, 115, 0.68)',
				movFill: 'rgba(0, 158, 115, 0.78)',
				resFill: 'rgba(0, 95, 70, 0.42)',
				resPattern: {
					shape: '/',
					fgcolor: '#005F46',
					bgcolor: 'rgba(0, 158, 115, 0.24)',
					size: 5,
					solidity: 0.42
				}
			},
			gas: {
				hex: '#D55E00',
				poreFill: 'rgba(213, 94, 0, 0.34)',
				payFill: 'rgba(213, 94, 0, 0.34)',
				movFill: 'rgba(213, 94, 0, 0.38)',
				resFill: 'rgba(154, 52, 18, 0.36)',
				resPattern: {
					shape: 'x',
					fgcolor: '#7C2D12',
					bgcolor: 'rgba(213, 94, 0, 0.24)',
					size: 5,
					solidity: 0.44
				},
				fillpattern: {
					shape: '.',
					fgcolor: '#9A3412',
					bgcolor: 'rgba(213, 94, 0, 0.32)',
					size: 5,
					solidity: 0.48
				}
			},
			unconfirmed: {
				hex: '#CC79A7',
				payFill: 'rgba(204, 121, 167, 0.42)',
				movFill: 'rgba(204, 121, 167, 0.56)',
				resFill: 'rgba(131, 24, 67, 0.36)',
				resPattern: {
					shape: '\\',
					fgcolor: '#831843',
					bgcolor: 'rgba(204, 121, 167, 0.22)',
					size: 5,
					solidity: 0.42
				},
				fillpattern: {
					shape: '+',
					fgcolor: '#831843',
					bgcolor: 'rgba(204, 121, 167, 0.28)',
					size: 6,
					solidity: 0.36
				}
			},
			water: {
				hex: '#56B4E9',
				fill: 'rgba(86, 180, 233, 0.24)',
				bvweFill: 'rgba(86, 180, 233, 0.28)'
			},
			gasXover: {
				fillcolor: 'rgba(240, 228, 66, 0.58)',
				fillpattern: {
					shape: '.',
					fgcolor: '#A16207',
					bgcolor: 'rgba(240, 228, 66, 0.46)',
					size: 6,
					solidity: 0.35
				}
			}
		};
	}

	return {
		badhole: {
			fillcolor: 'rgba(220, 38, 38, 0.78)',
			swatchBg: '#DC2626',
			swatchText: '#B91C1C'
		},
		oil: {
			hex: PETRO_COLORS.oil,
			poreFill: 'rgba(22, 163, 74, 0.55)',
			payFill: 'rgba(34, 197, 94, 0.68)',
			movFill: 'rgba(34, 197, 94, 0.78)',
			resFill: 'rgba(20, 83, 45, 0.42)',
			resPattern: {
				shape: '/',
				fgcolor: '#14532D',
				bgcolor: 'rgba(22, 101, 52, 0.24)',
				size: 5,
				solidity: 0.42
			}
		},
		gas: {
			hex: PETRO_COLORS.gas,
			poreFill: 'rgba(220, 38, 38, 0.55)',
			payFill: 'rgba(239, 68, 68, 0.68)',
			movFill: 'rgba(239, 68, 68, 0.78)',
			resFill: 'rgba(127, 29, 29, 0.42)',
			resPattern: {
				shape: '/',
				fgcolor: '#7F1D1D',
				bgcolor: 'rgba(239, 68, 68, 0.24)',
				size: 5,
				solidity: 0.42
			}
		},
		unconfirmed: {
			hex: '#F59E0B',
			payFill: 'rgba(245, 158, 11, 0.60)',
			movFill: 'rgba(245, 158, 11, 0.72)',
			resFill: 'rgba(120, 53, 15, 0.38)',
			resPattern: {
				shape: '/',
				fgcolor: '#78350F',
				bgcolor: 'rgba(217, 119, 6, 0.22)',
				size: 5,
				solidity: 0.42
			}
		},
		water: {
			hex: PETRO_COLORS.water,
			fill: PETRO_COLORS.waterFill,
			bvweFill: 'rgba(56, 189, 248, 0.38)'
		},
		gasXover: {
			fillcolor: 'rgba(250, 204, 21, 0.52)'
		}
	};
}
