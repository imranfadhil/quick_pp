/**
 * Frontend API TypeScript definitions anchored to the auto-generated OpenAPI contract
 * (`./openapi.generated.d.ts`).
 *
 * - All `/api/v1/*` and typed FastAPI endpoints come directly from `openapi.generated.d.ts`.
 * - `LegacyNarrowedPaths` provides narrowed response shapes for older dict-returning
 *   `/quick_pp/*` endpoints, and is compile-time locked against `GeneratedPaths` so any
 *   renamed/removed backend route immediately fails `npm run check`.
 */
import type {
	components,
	operations,
	paths as GeneratedPaths
} from './openapi.generated';

export type { components, GeneratedPaths, operations };

export interface ZoneAncillarySummary {
	gross_thickness_m: number | null;
	is_td_truncated: boolean;
	occurrences: number;
	rca_plugs: number;
	rca_table_plugs: number;
	rca_curve_pts: number;
	rca_phi_k_pairs: number;
	rca_poro: number;
	rca_perm: number;
	rca_perm_v: number;
	rca_grain_density: number;
	rca_sw_core: number;
	rca_electrical: number;
	rca_shifted: number;
	rca_stress_corrected: number;
	cored_thickness_m: number;
	core_coverage_pct: number | null;
	core_median_spacing_m: number | null;
	core_stress_state: string | null;
	core_perm_basis: string | null;
	scal_pc_points: number;
	scal_pc_plugs: number;
	scal_pc_methods: string[];
	relperm_points: number;
	relperm_plugs: number;
	relperm_systems: string[];
	pressure_total: number;
	pressure_valid: number;
	pressure_zone_conflicts: number;
	contact_count: number;
	contact_types: string[];
	perforation_count: number;
	dst_count: number;
	mud_gas_peaks: number;
}

export interface FieldZoneInventorySummary {
	penetrated_wells: number;
	cored_wells: number;
	scal_pc_wells: number;
	relperm_wells: number;
	pressure_wells: number;
	pressure_valid_wells: number;
	contact_wells: number;
	perf_wells: number;
	dst_wells: number;
	mud_gas_wells: number;
	rca_plugs: number;
	rca_phi_k_pairs: number;
	rca_poro: number;
	rca_perm: number;
	rca_perm_v: number;
	rca_grain_density: number;
	rca_sw_core: number;
	rca_electrical: number;
	rca_shifted: number;
	unshifted_core_wells: number;
	mean_core_coverage_pct: number | null;
	dominant_core_well: string | null;
	dominant_core_share_pct: number | null;
	spatial_bias_warning: boolean;
	blind_well_ml_ready: boolean;
	mixed_core_basis: boolean;
	core_stress_states: string[];
	core_perm_bases: string[];
	scal_pc_points: number;
	scal_pc_plugs: number;
	relperm_points: number;
	relperm_plugs: number;
	pressure_total: number;
	pressure_valid: number;
	pressure_zone_conflicts: number;
	contact_count: number;
	perforation_count: number;
	dst_count: number;
	mud_gas_peaks: number;
}

export interface WellSummaryItem {
	well_id: number;
	name: string;
	uwi: string;
	depth_uom?: string;
	df_elev?: number | null;
	min_depth: number | null;
	max_depth: number | null;
	depth_count: number;
	curves: string[];
	curve_count: number;
	curve_coverage?: Record<
		string,
		{
			coverage_pct: number;
			min_depth: number | null;
			max_depth: number | null;
			valid_count: number;
			source?: string;
		}
	>;
	zones: string[];
	formation_tops_count: number;
	fluid_contacts_count: number;
	pressure_tests_count: number;
	core_samples_count: number;
	core_poro_count: number;
	core_perm_count: number;
	total_depth?: number;
	row_count?: number;
	available_curves?: string[];
	formation_tops?: Array<{
		name: string;
		depth: number | null;
		base_depth?: number | null;
		fault_block?: string | null;
		pressure_system?: string | null;
		curves?: string[];
		computed_curves?: string[];
	}>;
	zone_curves?: Record<string, string[]>;
	zone_ancillary?: Record<string, ZoneAncillarySummary>;
	core_basis?: { stress_state?: string | null; perm_basis?: string | null } | null;
	formation_top_count?: number;
	fluid_contacts?: Array<{ type: string; depth: number | null; zone?: string | null }>;
	fluid_contact_count?: number;
	perforations?: Array<{
		name: string;
		top: number | null;
		bottom: number | null;
		description?: string | null;
		has_well_test?: boolean;
	}>;
	perforation_count?: number;
	pressure_test_count?: number;
	pressure_valid_count?: number;
	mud_gas_peak_count?: number;
	survey_count?: number;
	core_sample_count?: number;
	core_availability_pct?: number;
	scal_pc_count?: number;
	scal_sample_count?: number;
	relperm_count?: number;
	relperm_sample_count?: number;
}

export interface ProjectSummaryResponse {
	project_id: number;
	name: string;
	description?: string;
	well_count: number;
	all_curves: string[];
	all_zones: string[];
	min_depth: number | null;
	max_depth: number | null;
	zone_inventory_summary?: Record<string, FieldZoneInventorySummary>;
	wells: WellSummaryItem[];
}

export interface CurveSummaryStats {
	count: number;
	top?: number | null;
	bottom?: number | null;
	min: number | null;
	max: number | null;
	mean: number | null;
	std?: number | null;
	p10: number | null;
	p50: number | null;
	p90: number | null;
}

export interface CoreComparisonMetrics {
	count: number;
	rmse: number | null;
	mae: number | null;
	bias?: number | null;
	r2: number | null;
	curve?: 'PHIE' | 'PHIT';
	metric_space?: string;
	phie?: {
		curve?: 'PHIE';
		count: number;
		rmse: number | null;
		mae: number | null;
		bias?: number | null;
		r2: number | null;
	};
	phit?: {
		curve?: 'PHIT';
		count: number;
		rmse: number | null;
		mae: number | null;
		bias?: number | null;
		r2: number | null;
	};
}

export interface WellBundleResponse {
	project_id: number;
	well_name: string;
	row_count: number;
	columns: string[];
	curves: Record<string, (number | string | null)[]>;
	stats: Record<string, CurveSummaryStats>;
	tops: Array<{
		id: string;
		name: string;
		depth: number;
		fault_block?: string | null;
		pressure_system?: string | null;
	}>;
	contacts: Array<{ id: string; type: string; name: string; depth: number }>;
	core_samples: Array<Record<string, any>>;
	pressure_tests: Array<Record<string, any>>;
	survey: Array<Record<string, any>>;
	header?: Record<string, any>;
	config: Record<string, any>;
}

export interface LegacyNarrowedPaths {
	'/quick_pp/database/projects': {
		get: {
			responses: {
				200: {
					content: {
						'application/json': Array<{
							project_id: number;
							name: string;
							description?: string;
							created_at?: string;
						}>;
					};
				};
			};
		};
		post: {
			requestBody: {
				content: {
					'application/json': { name: string; description?: string };
				};
			};
			responses: {
				200: {
					content: {
						'application/json': { project_id: number; name: string; description?: string };
					};
				};
			};
		};
	};
	'/quick_pp/database/projects/{project_id}/summary': {
		get: {
			parameters: { path: { project_id: number | string } };
			responses: {
				200: {
					content: {
						'application/json': ProjectSummaryResponse;
					};
				};
			};
		};
	};
	'/quick_pp/workspace/projects/{project_id}/summary': {
		get: {
			parameters: { path: { project_id: number | string } };
			responses: {
				200: {
					content: {
						'application/json': ProjectSummaryResponse;
					};
				};
			};
		};
	};
	'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/bundle': {
		get: {
			parameters: {
				path: { project_id: number | string; well_name: string };
				query?: { min_depth?: number; max_depth?: number; zones?: string };
			};
			responses: {
				200: {
					content: {
						'application/json': WellBundleResponse;
					};
				};
			};
		};
	};
	'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/hc_correction': {
		post: {
			parameters: { path: { project_id: number | string; well_name: string } };
			requestBody: {
				content: {
					'application/json': {
						dry_sand_point?: [number, number];
						dry_silt_point?: [number, number];
						dry_clay_point?: [number, number];
						water_point?: [number, number];
						model?: string;
						corr_angle?: number | null;
						rho_water?: number;
						rho_hc?: number;
						hi_hc?: number;
						mode?: 'constant' | 'dynamic';
						correction_method?: 'crossplot' | 'invaded_zone_standard';
						mud_filtrate_density?: number | null;
						mud_filtrate_salinity?: number | null;
						lithology_coeff?: number;
						use_apparent_elec_density?: boolean;
						temp_grad?: number;
						surf_temp?: number;
						pres_grad?: number;
						surf_pres?: number;
						gas_gravity?: number;
						oil_api?: number;
						gor?: number;
						salinity_ppm?: number;
						buffer?: number;
						flag_mode?: 'strict' | 'vsh_gr';
						vsh_tol?: number;
						target_mode?: 'bulk' | 'solid';
						min_depth?: number | null;
						max_depth?: number | null;
						zones?: string[] | null;
						save?: boolean;
						manual_overrides?: Array<{
							id?: string;
							top?: number;
							bottom?: number;
							coal_mode?: string;
							badhole_mode?: string;
							enabled?: boolean;
							comment?: string;
						}>;
					};
				};
			};
			responses: {
				200: {
					content: {
						'application/json': {
							well_name: string;
							corr_angle: number;
							saved: boolean;
							saved_rows: number;
							stats: Record<string, CurveSummaryStats>;
							columns: string[];
							row_count: number;
							data: Record<string, (number | null)[]>;
						};
					};
				};
			};
		};
	};
	'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/lithology': {
		post: {
			parameters: { path: { project_id: number | string; well_name: string } };
			requestBody: {
				content: {
					'application/json': {
						model?: string;
						use_hc_corrected?: boolean;
						dry_sand_point?: [number, number];
						dry_silt_point?: [number | null, number | null];
						dry_clay_point?: [number | null, number | null];
						fluid_point?: [number, number];
						wet_clay_point?: [number | null, number | null];
						silt_line_angle?: number;
						minerals?: string[];
						porosity_method?: string;
						auto_scale?: boolean;
						min_depth?: number | null;
						max_depth?: number | null;
						zones?: string[] | null;
						save?: boolean;
						manual_overrides?: Array<{
							id?: string;
							top?: number;
							bottom?: number;
							coal_mode?: string;
							badhole_mode?: string;
							enabled?: boolean;
							comment?: string;
						}>;
					};
				};
			};
			responses: {
				200: {
					content: {
						'application/json': {
							well_name: string;
							model: string;
							saved: boolean;
							saved_rows: number;
							crossplot: Record<string, any>;
							stats: Record<string, CurveSummaryStats>;
							columns: string[];
							row_count: number;
							data: Record<string, (number | null)[]>;
						};
					};
				};
			};
		};
	};
	'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/porosity': {
		post: {
			parameters: { path: { project_id: number | string; well_name: string } };
			requestBody: {
				content: {
					'application/json': {
						method?: string;
						crossplot_model?: string;
						use_hc_corrected?: boolean;
						dry_sand_point?: [number, number];
						dry_silt_point?: [number | null, number | null];
						dry_clay_point?: [number | null, number | null];
						fluid_point?: [number, number];
						wet_clay_point?: [number | null, number | null];
						silt_line_angle?: number;
						min_depth?: number | null;
						max_depth?: number | null;
						zones?: string[] | null;
						save?: boolean;
						manual_overrides?: Array<{
							id?: string;
							top?: number;
							bottom?: number;
							coal_mode?: string;
							badhole_mode?: string;
							enabled?: boolean;
							comment?: string;
						}>;
					};
				};
			};
			responses: {
				200: {
					content: {
						'application/json': {
							well_name: string;
							method: string;
							saved: boolean;
							saved_rows: number;
							core_metrics: CoreComparisonMetrics;
							stats: Record<string, CurveSummaryStats>;
							columns: string[];
							row_count: number;
							data: Record<string, (number | null)[]>;
						};
					};
				};
			};
		};
	};
	'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/permeability': {
		post: {
			parameters: { path: { project_id: number | string; well_name: string } };
			requestBody: {
				content: {
					'application/json': {
						method?: string;
						m?: number;
						A?: number;
						B?: number;
						C?: number;
						s?: number;
						swirr?: number;
						min_depth?: number | null;
						max_depth?: number | null;
						zones?: string[] | null;
						save?: boolean;
						manual_overrides?: Array<{
							id?: string;
							top?: number;
							bottom?: number;
							coal_mode?: string;
							badhole_mode?: string;
							enabled?: boolean;
							comment?: string;
						}>;
					};
				};
			};
			responses: {
				200: {
					content: {
						'application/json': {
							well_name: string;
							method: string;
							saved: boolean;
							saved_rows: number;
							core_metrics: CoreComparisonMetrics;
							stats: Record<string, CurveSummaryStats>;
							columns: string[];
							row_count: number;
							data: Record<string, (number | null)[]>;
						};
					};
				};
			};
		};
	};
	'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/saturation': {
		post: {
			parameters: { path: { project_id: number | string; well_name: string } };
			requestBody: {
				content: {
					'application/json': {
						method?: string;
						meas_system?: string;
						water_salinity?: number;
						m?: number;
						a?: number;
						n?: number;
						temp_gradient?: number;
						surface_temp?: number;
						b_method?: string;
						qv_method?: string;
						cec_clay?: number;
						rho_dry_clay?: number;
						min_depth?: number | null;
						max_depth?: number | null;
						zones?: string[] | null;
						save?: boolean;
						manual_overrides?: Array<{
							id?: string;
							top?: number;
							bottom?: number;
							coal_mode?: string;
							badhole_mode?: string;
							enabled?: boolean;
							comment?: string;
						}>;
					};
				};
			};
			responses: {
				200: {
					content: {
						'application/json': {
							well_name: string;
							method: string;
							saved: boolean;
							saved_rows: number;
							stats: Record<string, CurveSummaryStats>;
							columns: string[];
							row_count: number;
							data: Record<string, (number | null)[]>;
						};
					};
				};
			};
		};
	};
	'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/reservoir_summary': {
		post: {
			parameters: { path: { project_id: number | string; well_name: string } };
			requestBody: {
				content: {
					'application/json': {
						cut_offs?: { VSHALE: number; PHIT: number; SWT: number };
						Zone?: string | null;
						include_upscaling?: boolean;
						cell_size?: number;
						agg_methods?: Record<string, string> | null;
						min_depth?: number | null;
						max_depth?: number | null;
						zones?: string[] | null;
						save?: boolean;
						manual_overrides?: Array<{
							id?: string;
							top?: number;
							bottom?: number;
							coal_mode?: string;
							badhole_mode?: string;
							enabled?: boolean;
							comment?: string;
						}>;
					};
				};
			};
			responses: {
				200: {
					content: {
						'application/json': {
							well_name: string;
							cut_offs: { VSHALE: number; PHIT: number; SWT: number };
							saved: boolean;
							saved_rows: number;
							summary: Array<Record<string, any>>;
							flags: {
								columns: string[];
								row_count: number;
								data: Record<string, (number | string | null)[]>;
							};
							upscaling?: {
								cell_size: number;
								n_cells: number;
								columns: string[];
								row_count: number;
								data: Record<string, (number | null)[]>;
							};
						};
					};
				};
			};
		};
	};
	'/quick_pp/workspace/projects/{project_id}/rock_typing/compute': {
		post: {
			parameters: { path: { project_id: number | string } };
			requestBody: {
				content: {
					'application/json': {
						method?: 'fzi' | 'winland' | 'lucia';
						data_source?: 'core' | 'log';
						log_poro_curve?: 'PHIE' | 'PHIT';
						cutoffs: number[];
						higher_is_better?: boolean;
						auto_find_cutoffs?: boolean;
						no_of_cutoffs?: number;
						save?: boolean;
					};
				};
			};
			responses: {
				200: {
					content: {
						'application/json': {
							project_id: number;
							method?: 'fzi' | 'winland' | 'lucia';
							data_source?: 'core' | 'log';
							log_poro_curve?: 'PHIE' | 'PHIT';
							poro_label?: string;
							cutoffs: number[];
							higher_is_better?: boolean;
							saved: boolean;
							saved_wells: number;
							rock_type_counts: Record<string, number>;
							data: {
								well_names: string[];
								depths: number[];
								phit: number[];
								perm: number[];
								fzi: (number | null)[];
								r35?: (number | null)[];
								rfn?: (number | null)[];
								drt_value?: (number | null)[];
								rqi?: (number | null)[];
								phiz?: (number | null)[];
								rock_flags: (number | null)[];
							};
						};
					};
				};
			};
		};
	};
	'/quick_pp/workspace/projects/{project_id}/perm_transform/compute': {
		post: {
			parameters: { path: { project_id: number | string } };
			requestBody: {
				content: {
					'application/json': {
						data_source?: 'core' | 'log';
						log_poro_curve?: 'PHIE' | 'PHIT';
						cutoffs?: number[];
						fit_scope?: 'global' | 'per_rt';
						equation_type?: 'power_law' | 'semilog_exp';
						extra_predictors?: ('VSHALE' | 'SWIRR' | 'DT')[];
						vsh_curve?: string;
						constrain_physical?: boolean;
						fits?: Record<
							string,
							{ a: number; b: number; c?: number | null; extra_coeffs?: Record<string, number> }
						> | null;
						save?: boolean;
					};
				};
			};
			responses: {
				200: {
					content: {
						'application/json': {
							project_id: number;
							data_source?: 'core' | 'log';
							log_poro_curve?: 'PHIE' | 'PHIT';
							poro_label?: string;
							fit_scope?: 'global' | 'per_rt';
							equation_type?: 'power_law' | 'semilog_exp';
							extra_predictors?: ('VSHALE' | 'SWIRR' | 'DT')[];
							vsh_curve?: string;
							vsh_label?: string;
							constrain_physical?: boolean;
							predictor_labels?: Record<string, string>;
							global_fit?: {
								a: number;
								b: number;
								c?: number | null;
								extra_coeffs?: Record<string, number>;
								predictor_medians?: Record<string, number>;
								r2: number | null;
								r2_adj?: number | null;
								rmse?: number | null;
								count: number;
								physical_warning?: boolean;
							};
							fits: Record<
								string,
								{
									a: number;
									b: number;
									c?: number | null;
									extra_coeffs?: Record<string, number>;
									predictor_medians?: Record<string, number>;
									r2: number | null;
									r2_adj?: number | null;
									rmse?: number | null;
									count: number;
									physical_warning?: boolean;
								}
							>;
							saved: boolean;
							saved_wells: number;
							data: {
								well_names: string[];
								depths: number[];
								phit: (number | null)[];
								log_phit?: (number | null)[];
								perm: (number | null)[];
								vsh?: (number | null)[];
								log_vsh?: (number | null)[];
								swirr?: (number | null)[];
								log_swirr?: (number | null)[];
								dt?: (number | null)[];
								log_dt?: (number | null)[];
								rock_flags: (number | null)[];
								perm_pred: (number | null)[];
							};
						};
					};
				};
			};
		};
	};
	'/quick_pp/workspace/projects/{project_id}/shf/compute': {
		post: {
			parameters: { path: { project_id: number | string } };
			requestBody: {
				content: {
					'application/json': {
						cutoffs?: number[];
						fwl?: number;
						ift?: number;
						theta?: number;
						gw?: number;
						ghc?: number;
						fits?: Record<string, { a: number; b: number }> | null;
						save?: boolean;
					};
				};
			};
			responses: {
				200: {
					content: {
						'application/json': {
							project_id: number;
							fits: Record<string, { a: number; b: number; rmse?: number }>;
							saved: boolean;
							saved_wells: number;
							data: {
								well_names: string[];
								depths: number[];
								phit: number[];
								perm: number[];
								rock_flags: (number | null)[];
								shf: (number | null)[];
							};
						};
					};
				};
			};
		};
	};
}

type AssertPathsSubset<T extends keyof GeneratedPaths> = T;

/** Compile-time lock: fails `svelte-check` if any legacy path drifts from FastAPI OpenAPI. */
export type VerifiedLegacyPaths = AssertPathsSubset<keyof LegacyNarrowedPaths>;

/** Unified OpenAPI contract combining all generated FastAPI paths with narrowed legacy responses. */
export type paths = Omit<GeneratedPaths, keyof LegacyNarrowedPaths> & LegacyNarrowedPaths;
