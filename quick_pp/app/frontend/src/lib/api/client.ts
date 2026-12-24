import createClient from 'openapi-fetch';
import { appStatus } from '$lib/state/status.svelte';
import type { paths as GeneratedPaths } from './openapi.generated';
import type { paths } from './schema';

export type { GeneratedPaths };

function resolveApiBase(): string {
	const envUrl = import.meta.env.VITE_BACKEND_URL;
	if (typeof envUrl === 'string' && envUrl.trim().length > 0) {
		return envUrl.trim().replace(/\/+$/, '');
	}
	if (typeof window !== 'undefined') {
		// When running Vite dev server locally on port 5173 or standalone production server on port 5469
		// (`quick_pp app` / `quick_pp frontend`), connect directly to FastAPI on port 6312.
		// When running behind the unified Nginx reverse proxy (port 8080 / Cloudflare Tunnel), use relative paths.
		if (window.location.port === '5173' || window.location.port === '5469') {
			const host = window.location.hostname || 'localhost';
			return `${window.location.protocol}//${host}:6312`;
		}
		return '';
	}
	return 'http://localhost:6312';
}

export const API_BASE = resolveApiBase();
export const TOKEN_STORAGE_KEY = 'qpp_access_token';
export const DEMO_SESSION_STORAGE_KEY = 'qpp_demo_session_id';

let cachedDemoSessionId: string | null = null;
let onDemoCapacityCallback: ((online: number, max: number) => void) | null = null;
let onClientActivityCallback: (() => void) | null = null;

export function registerDemoClientHooks(hooks: {
	onCapacityReached?: (online: number, max: number) => void;
	onActivity?: () => void;
}): void {
	onDemoCapacityCallback = hooks.onCapacityReached ?? null;
	onClientActivityCallback = hooks.onActivity ?? null;
}

export function getDemoSessionId(): string {
	if (cachedDemoSessionId) return cachedDemoSessionId;
	if (typeof window === 'undefined') return '';
	try {
		const existing = sessionStorage.getItem(DEMO_SESSION_STORAGE_KEY);
		if (existing && /^[A-Za-z0-9_-]{6,64}$/.test(existing)) {
			cachedDemoSessionId = existing;
			return existing;
		}
		const bytes = new Uint8Array(12);
		if (typeof crypto !== 'undefined' && crypto.getRandomValues) {
			crypto.getRandomValues(bytes);
		} else {
			for (let i = 0; i < bytes.length; i++) {
				bytes[i] = Math.floor(Math.random() * 256);
			}
		}
		const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
		const generated = `demo_${hex}`;
		sessionStorage.setItem(DEMO_SESSION_STORAGE_KEY, generated);
		cachedDemoSessionId = generated;
		return generated;
	} catch {
		if (!cachedDemoSessionId) {
			cachedDemoSessionId = `demo_${Math.random().toString(36).slice(2, 14)}`;
		}
		return cachedDemoSessionId;
	}
}

export function getStoredToken(): string | null {
	if (typeof window === 'undefined') return null;
	return localStorage.getItem(TOKEN_STORAGE_KEY);
}

export function setStoredToken(token: string | null): void {
	if (typeof window === 'undefined') return;
	if (token) {
		localStorage.setItem(TOKEN_STORAGE_KEY, token);
	} else {
		localStorage.removeItem(TOKEN_STORAGE_KEY);
	}
}

export function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
	const headers: Record<string, string> = { ...extra };
	const token = getStoredToken();
	if (token) {
		headers['Authorization'] = `Bearer ${token}`;
	}
	const demoSid = getDemoSessionId();
	if (demoSid) {
		headers['X-Demo-Session-Id'] = demoSid;
	}
	return headers;
}

interface EndpointStatusDescriptor {
	active: string;
	done: string;
	detail?: string;
	silent?: boolean;
	toast?: boolean;
}

export function describeApiEndpoint(method: string, rawUrl: string): EndpointStatusDescriptor {
	const m = method.toUpperCase();
	let path = rawUrl;
	try {
		const u = new URL(rawUrl, 'http://localhost');
		path = decodeURIComponent(u.pathname);
	} catch {
		path = decodeURIComponent(rawUrl);
	}

	const wellMatch = path.match(/\/wells\/([^/]+)\/([^/]+)$/);
	const wellName = wellMatch ? wellMatch[1] : undefined;
	const action = wellMatch ? wellMatch[2] : undefined;

	if (path.endsWith('/depth-interval/preview')) {
		return {
			active: 'Previewing depth-interval deletion impact…',
			done: 'Depth-interval impact preview ready',
			detail: wellName,
			silent: true
		};
	}
	if (path.endsWith('/depth-interval/apply')) {
		return {
			active: 'Deleting / trimming well depth interval…',
			done: 'Depth interval trimmed & snapshot saved',
			detail: wellName
		};
	}
	if (path.endsWith('/depth-interval/restore')) {
		return {
			active: 'Restoring pre-trim Parquet snapshot…',
			done: 'Restored well curves from Parquet snapshot',
			detail: wellName
		};
	}
	if (path.endsWith('/depth-interval/snapshots')) {
		return {
			active: 'Loading pre-trim snapshots…',
			done: 'Snapshots loaded',
			detail: wellName,
			silent: true
		};
	}

	if (path.endsWith('/auth/me')) {
		return { active: 'Verifying session identity...', done: 'Session verified', silent: true };
	}
	if (path.endsWith('/auth/logout')) {
		return { active: 'Signing out...', done: 'Signed out', silent: true };
	}
	if (path.includes('/auth/')) {
		return { active: 'Authenticating...', done: 'Authenticated', silent: true };
	}
	if (path.includes('/quick_pp/demo/') || path.endsWith('/demo/heartbeat') || path.endsWith('/demo/status') || path.endsWith('/demo/leave')) {
		return { active: 'Syncing demo session...', done: 'Demo session synced', silent: true };
	}
	if (path.endsWith('/assistant/providers')) {
		return { active: 'Checking AI providers...', done: 'Providers loaded', silent: true };
	}
	if (path.includes('/provenance/') && path.endsWith('/stale')) {
		return {
			active: 'Checking curve lineage status...',
			done: 'Lineage status checked',
			silent: true
		};
	}
	if (path.includes('/meta/')) {
		return { active: 'Loading metadata registry...', done: 'Metadata loaded', silent: true };
	}
	if (path.includes('/reference/') || path.endsWith('/reference')) {
		return {
			active: 'Loading SSOT equation reference...',
			done: 'SSOT equation reference loaded',
			silent: true
		};
	}
	if (path.endsWith('/assistant/chat')) {
		return {
			active: 'Running Petrophysical MCP Assistant...',
			done: 'MCP Assistant completed',
			detail: wellName
		};
	}
	if (path.endsWith('/database/projects') && m === 'GET') {
		return { active: 'Loading projects...', done: 'Projects loaded', silent: true };
	}
	if (path.endsWith('/database/projects') && m === 'POST') {
		return { active: 'Creating new project...', done: 'New project created' };
	}
	if (/\/database\/projects\/[^/]+$/.test(path) && m === 'PATCH') {
		return { active: 'Updating project details...', done: 'Project updated' };
	}
	if (/\/database\/projects\/[^/]+$/.test(path) && m === 'DELETE') {
		return { active: 'Deleting project...', done: 'Project deleted' };
	}
	const dbWellMgmtMatch = path.match(/\/database\/projects\/[^/]+\/wells\/([^/]+)$/);
	if (dbWellMgmtMatch && m === 'PATCH') {
		return {
			active: `Renaming well (${dbWellMgmtMatch[1]})...`,
			done: `Well renamed (${dbWellMgmtMatch[1]})`,
			detail: dbWellMgmtMatch[1]
		};
	}
	if (dbWellMgmtMatch && m === 'DELETE') {
		return {
			active: `Deleting well (${dbWellMgmtMatch[1]})...`,
			done: `Well deleted (${dbWellMgmtMatch[1]})`,
			detail: dbWellMgmtMatch[1]
		};
	}
	if (path.endsWith('/summary') && m === 'GET') {
		return { active: 'Loading project inventory & wells...', done: 'Project summary loaded' };
	}
	if (path.endsWith('/demo/reset')) {
		return {
			active: 'Resetting ephemeral demo workspace...',
			done: 'Demo session restored to seed state'
		};
	}
	if (path.endsWith('/read_las')) {
		return {
			active: 'Uploading & parsing LAS/Parquet log files...',
			done: 'Well log files imported'
		};
	}
	if (path.endsWith('/export/preflight') || path.endsWith('/jobs/export-preflight')) {
		return {
			active: 'Running Subsurface Pre-Flight Gate Checks...',
			done: 'Pre-Flight Gate Checks completed'
		};
	}
	if (path.endsWith('/export/deliverables') || path.endsWith('/jobs/export-deliverables')) {
		return {
			active: 'Building Static / Dynamic Deliverables (.zip)...',
			done: 'Deliverables Package (.zip) ready'
		};
	}
	if (path.endsWith('/jobs/import-handover')) {
		return {
			active: 'Importing Handover Package (.zip)...',
			done: 'Handover Package import queued'
		};
	}
	if (path.endsWith('/jobs/multi-well-compute')) {
		return {
			active: 'Running multi-well computation job...',
			done: 'Multi-well computation queued'
		};
	}
	if (path.endsWith('/export')) {
		return {
			active: 'Building Handover Package (.zip)...',
			done: 'Handover Package (.zip) downloaded'
		};
	}
	if (path.includes('/projects/import-handover/inspect')) {
		return {
			active: 'Inspecting Handover Package (.zip)...',
			done: 'Handover Package inspected'
		};
	}
	if (path.includes('/projects/import-handover/commit')) {
		return {
			active: 'Importing Handover Package (.zip)...',
			done: 'Handover Package imported successfully'
		};
	}
	if (path.endsWith('/export_las')) {
		return {
			active: `Exporting LAS 2.0 file (${wellName ?? 'well'})...`,
			done: `LAS 2.0 exported (${wellName ?? 'well'})`,
			detail: wellName
		};
	}
	if (wellName && action) {
		switch (action) {
			case 'bundle':
				return {
					active: `Loading well bundle (${wellName})...`,
					done: `Loaded well ${wellName}`,
					detail: wellName,
					silent: true
				};
			case 'hc_correction':
				return {
					active: `Running NPHI/RHOB hydrocarbon correction (${wellName})...`,
					done: `HC correction updated (${wellName})`,
					detail: wellName
				};
			case 'badhole_rhob_reconstruct':
				return {
					active: `Reconstructing badhole RHOB (${wellName})...`,
					done: `Badhole RHOB reconstructed (${wellName})`,
					detail: wellName
				};
			case 'lithology':
				return {
					active: `Computing lithology model (${wellName})...`,
					done: `Lithology computed (${wellName})`,
					detail: wellName
				};
			case 'porosity':
				return {
					active: `Computing porosity logs (${wellName})...`,
					done: `Lithology & Porosity updated (${wellName})`,
					detail: wellName
				};
			case 'porosity_comparison':
				return {
					active: `Comparing porosity methods (${wellName})...`,
					done: `Porosity comparison updated (${wellName})`,
					detail: wellName,
					toast: false
				};
			case 'permeability':
				return {
					active: `Computing permeability log (${wellName})...`,
					done: `Permeability updated (${wellName})`,
					detail: wellName
				};
			case 'saturation':
				return {
					active: `Computing water saturation (${wellName})...`,
					done: `Water saturation updated (${wellName})`,
					detail: wellName
				};
			case 'source_rock':
				return {
					active: `Computing Source Rock TOC (${wellName})...`,
					done: `Source Rock TOC updated (${wellName})`,
					detail: wellName
				};
			case 'reservoir_summary':
				return {
					active: `Computing reservoir summary & pay flags (${wellName})...`,
					done: `Reservoir summary updated (${wellName})`,
					detail: wellName
				};
			case 'ml_inference':
				return {
					active: `Running pre-trained PIML conformal inference (${wellName})...`,
					done: `PIML conformal bounds computed (${wellName})`,
					detail: wellName
				};
			case 'environmental_corrections':
				return {
					active: `Applying borehole environmental corrections (${wellName})...`,
					done: `Environmental corrections applied (${wellName})`,
					detail: wellName
				};
			case 'depth_alignment':
				return {
					active: `Evaluating inter-log depth alignment (${wellName})...`,
					done: `Depth alignment QC updated (${wellName})`,
					detail: wellName
				};
			case 'curve_edit':
				return {
					active: `Updating well log curve (${wellName})...`,
					done: `Well log curve updated (${wellName})`,
					detail: wellName
				};
			case 'save_computed':
				return {
					active: `Saving computed curves (${wellName})...`,
					done: `Saved computed curves (${wellName})`,
					detail: wellName
				};
			case 'config':
				return {
					active: `Saving well configuration (${wellName})...`,
					done: `Well configuration saved (${wellName})`,
					detail: wellName
				};
			case 'formation_tops':
				return {
					active: `Saving formation tops (${wellName})...`,
					done: `Formation tops saved (${wellName})`,
					detail: wellName
				};
			case 'fluid_contacts':
				return {
					active: `Saving fluid contacts (${wellName})...`,
					done: `Fluid contacts saved (${wellName})`,
					detail: wellName
				};
			case 'perforations':
				return {
					active: `Saving perforations (${wellName})...`,
					done: `Perforations saved (${wellName})`,
					detail: wellName
				};
			case 'hole_sections':
				return {
					active: `Saving hole sections (${wellName})...`,
					done: `Hole sections saved (${wellName})`,
					detail: wellName
				};
			case 'mud_gas_peaks':
				return {
					active: `Saving mud gas peaks (${wellName})...`,
					done: `Mud gas peaks saved (${wellName})`,
					detail: wellName
				};
			case 'core_samples':
				return {
					active: `Saving core plug samples (${wellName})...`,
					done: `Core samples saved (${wellName})`,
					detail: wellName
				};
			case 'pressure_tests':
				return {
					active: `Saving formation pressure tests (${wellName})...`,
					done: `Pressure tests saved (${wellName})`,
					detail: wellName
				};
			case 'well_surveys':
				return {
					active: `Saving deviation survey (${wellName})...`,
					done: `Deviation survey saved (${wellName})`,
					detail: wellName
				};
		}
	}

	if (path.endsWith('/scal/relperm')) {
		return {
			active: 'Computing SCAL relative permeability curves...',
			done: 'SCAL rel-perm curves updated'
		};
	}
	if (path.endsWith('/scal/swof')) {
		return {
			active: 'Generating Eclipse SWOF simulation table...',
			done: 'SCAL rel-perm & SWOF table updated'
		};
	}
	if (path.endsWith('/scal/core_corrections')) {
		return {
			active: 'Applying core overburden stress & Klinkenberg corrections...',
			done: 'Core stress & Klinkenberg corrections applied'
		};
	}
	if (path.endsWith('/scal/pc_lab_to_reservoir')) {
		return {
			active: 'Converting lab capillary pressure to reservoir conditions...',
			done: 'Lab-to-reservoir Pc conversion complete'
		};
	}
	if (path.endsWith('/upscaling/permeability_bounds')) {
		return {
			active: 'Computing Cardwell-Parsons permeability bounds...',
			done: 'Permeability bounds computed',
			silent: true
		};
	}
	if (path.endsWith('/uncertainty/volumetric')) {
		return {
			active: 'Running 5,000-trial LHS volumetric Monte Carlo...',
			done: 'Volumetric STOIIP Monte Carlo (5,000 LHS) complete'
		};
	}
	if (path.endsWith('/rock_typing/compute')) {
		return {
			active: 'Clustering multi-well discrete rock types (DRT)...',
			done: 'Multi-well rock typing updated'
		};
	}
	if (path.endsWith('/batch_evaluation/preview')) {
		return {
			active: 'Previewing multi-well evaluations...',
			done: 'Multi-well evaluation preview complete'
		};
	}
	if (path.endsWith('/batch_evaluation/apply')) {
		return {
			active: 'Applying reviewed well/zone evaluations...',
			done: 'Multi-well evaluation apply complete'
		};
	}
	if (path.endsWith('/rock_typing/models') && m === 'GET') {
		return {
			active: 'Loading saved Rock Type classifiers...',
			done: 'Saved Rock Type classifiers loaded',
			silent: true
		};
	}
	if (path.endsWith('/rock_typing/models/save')) {
		return {
			active: 'Saving trained Rock Type classifier & Contingency Matrix...',
			done: 'Rock Type classifier saved'
		};
	}
	if (path.includes('/module_params') && m === 'DELETE') {
		return {
			active: 'Resetting saved module parameters...',
			done: 'Saved module parameters reset'
		};
	}
	if (path.includes('/fluid_contacts') && m === 'DELETE') {
		return {
			active: 'Deleting fluid contacts...',
			done: 'Fluid contacts deleted'
		};
	}
	if (path.includes('/rock_typing/models/') && m === 'DELETE') {
		return {
			active: 'Deleting saved Rock Type classifier...',
			done: 'Saved Rock Type classifier deleted'
		};
	}
	if (path.endsWith('/perm_transform/compute')) {
		return {
			active: 'Fitting multi-well porosity-permeability transforms...',
			done: 'Multi-well permeability transforms updated'
		};
	}
	if (path.endsWith('/shf/compute')) {
		return {
			active: 'Computing multi-well saturation height function (SHF)...',
			done: 'Multi-well SHF updated'
		};
	}
	if (path.endsWith('/save_multi_well_computed')) {
		return {
			active: 'Saving computed curves across wells...',
			done: 'Saved computed curves across wells'
		};
	}
	if (path.endsWith('/ml_models/train')) {
		return {
			active: 'Training & evaluating multi-well Conformal PIML model...',
			done: 'Conformal PIML model trained & evaluated'
		};
	}
	if (path.endsWith('/ml_models/save')) {
		return {
			active: 'Saving trained model to global bundle...',
			done: 'Model suite saved to global bundle'
		};
	}
	if (path.endsWith('/ml_models') && m === 'GET') {
		return {
			active: 'Checking pre-trained ML model bundle...',
			done: 'Pre-trained ML model status loaded',
			silent: true
		};
	}
	if (path.endsWith('/optimize_fwl')) {
		return {
			active: 'Optimizing field Free Water Level (FWL) & fluid contacts...',
			done: 'Field FWL optimization complete'
		};
	}
	if (path.endsWith('/stratigraphic_normalization')) {
		return {
			active: 'Running multi-well stratigraphic normalization...',
			done: 'Multi-well stratigraphic normalization complete'
		};
	}
	if (path.endsWith('/well_section') || path.endsWith('/stick_plot')) {
		return {
			active: 'Loading multi-well section...',
			done: 'Multi-well section updated',
			toast: false
		};
	}
	if (path.endsWith('/multi_well_qaqc/distributions')) {
		return {
			active: 'Computing multi-well curve distributions & QAQC stats...',
			done: 'Multi-well distributions updated',
			silent: true
		};
	}
	if (path.endsWith('/multi_well_qaqc/badhole_flagging')) {
		return {
			active: 'Running batch badhole flagging across wells...',
			done: 'Batch badhole flagging complete'
		};
	}
	if (path.endsWith('/multi_well_qaqc/environmental_corrections')) {
		return {
			active: 'Applying batch borehole environmental corrections...',
			done: 'Batch environmental corrections complete'
		};
	}
	if (path.endsWith('/multi_well_qaqc/conditioning')) {
		return {
			active: 'Running multi-well curve conditioning & harmonization...',
			done: 'Multi-well curve conditioning complete'
		};
	}
	if (path.includes('/reports/jobs/')) {
		return {
			active: 'Checking report generation status...',
			done: 'Report status checked',
			silent: true
		};
	}
	if (path.endsWith('/reports/generate')) {
		return {
			active: 'Generating petrophysical report & high-DPI figures...',
			done: 'Petrophysical report generated'
		};
	}
	if (path.includes('/uam/audit-logs')) {
		return { active: 'Loading audit logs...', done: 'Audit logs loaded', silent: true };
	}
	if (path.includes('/uam/users')) {
		return {
			active: m === 'GET' ? 'Loading UAM user directory...' : 'Updating UAM user access...',
			done: m === 'GET' ? 'UAM directory loaded' : 'UAM user access updated',
			silent: m === 'GET'
		};
	}

	const shortAction = (
		action ?? path.replace(/^\/(quick_pp|api\/v1)/, '').split('/').filter(Boolean).pop() ?? path
	).replaceAll('_', ' ');
	const suffix = wellName ? ` (${wellName})` : '';
	return {
		active: `${m === 'GET' ? 'Loading' : 'Running'} ${shortAction}${suffix}...`,
		done: `${shortAction.charAt(0).toUpperCase()}${shortAction.slice(1)} ${m === 'GET' ? 'loaded' : 'completed'}${suffix}`,
		detail: wellName,
		toast: m !== 'GET'
	};
}

const inFlightRequests = new WeakMap<
	Request,
	{ taskId: string; desc: EndpointStatusDescriptor }
>();

export const api = createClient<paths>({ baseUrl: API_BASE, credentials: 'include' });

api.use({
	async onRequest({ request }) {
		const token = getStoredToken();
		if (token) {
			request.headers.set('Authorization', `Bearer ${token}`);
		}
		const demoSid = getDemoSessionId();
		if (demoSid) {
			request.headers.set('X-Demo-Session-Id', demoSid);
		}
		if (!request.url.includes('/quick_pp/demo/')) {
			onClientActivityCallback?.();
		}
		const desc = describeApiEndpoint(request.method, request.url);
		if (!desc.silent) {
			const taskId = appStatus.startTask(desc.active, desc.detail);
			inFlightRequests.set(request, { taskId, desc });
		}
		return request;
	},
	async onResponse({ request, response }) {
		const tracked = inFlightRequests.get(request);
		if (tracked) {
			inFlightRequests.delete(request);
			if (response.ok) {
				const isReadOnly = request.method.toUpperCase() === 'GET';
				appStatus.endTask(tracked.taskId, {
					level: 'success',
					message: tracked.desc.done,
					detail: tracked.desc.detail ?? null,
					silent: tracked.desc.silent,
					toast: tracked.desc.toast ?? !isReadOnly
				});
			} else {
				appStatus.endTask(tracked.taskId, {
					level: 'error',
					message: `Error (${response.status}): ${tracked.desc.active.replace(/\.{2,}$/, '')}`,
					detail: tracked.desc.detail ?? null
				});
			}
		}
		return response;
	},
	async onError({ request, error }) {
		const tracked = inFlightRequests.get(request);
		if (tracked) {
			inFlightRequests.delete(request);
			appStatus.endTask(tracked.taskId, {
				level: 'error',
				message: (error as any)?.message || 'Network request failed',
				detail: tracked.desc.detail ?? null
			});
		}
	}
});

async function parseErrorResponse(res: Response, fallbackMsg: string): Promise<Error> {
	const rawText = await res.text();
	let errText = '';
	if (rawText) {
		try {
			const jsonErr = JSON.parse(rawText);
			if (res.status === 429 && jsonErr?.code === 'DEMO_AT_CAPACITY') {
				onDemoCapacityCallback?.(
					Number(jsonErr.online_users || 0),
					Number(jsonErr.max_users || 6)
				);
			}
			errText = jsonErr?.detail
				? typeof jsonErr.detail === 'string'
					? jsonErr.detail
					: JSON.stringify(jsonErr.detail)
				: jsonErr?.message
					? String(jsonErr.message)
					: rawText;
		} catch {
			// If Nginx, Cloudflare, or frontend server returned an HTML error page
			if (res.status === 524 || res.status === 504) {
				errText = `Request timed out at the reverse proxy / Cloudflare (HTTP ${res.status}).`;
			} else if (res.status === 502 || res.status === 503) {
				errText = `Backend server is unreachable or starting up (HTTP ${res.status}).`;
			} else if (
				rawText.trimStart().toLowerCase().startsWith('<!doctype html') ||
				rawText.trimStart().toLowerCase().startsWith('<html')
			) {
				errText = `Backend API endpoint returned HTTP ${res.status}. Ensure the quick_pp backend server is running on port 6312.`;
			} else {
				errText = rawText.slice(0, 200);
			}
		}
	}
	return new Error(errText || `${fallbackMsg} (HTTP ${res.status})`);
}

async function trackedFetch(
	url: string,
	init: RequestInit,
	fallbackErrorMsg: string
): Promise<Response> {
	const desc = describeApiEndpoint(init.method || 'GET', url);
	const taskId = desc.silent ? null : appStatus.startTask(desc.active, desc.detail);
	try {
		const res = await fetch(url, init);
		if (!res.ok) {
			const err = await parseErrorResponse(res, fallbackErrorMsg);
			if (taskId) {
				appStatus.endTask(taskId, {
					level: 'error',
					message: err.message,
					detail: desc.detail ?? null
				});
			} else if (!desc.silent) {
				appStatus.error(err.message, desc.detail);
			}
			throw err;
		}
		if (taskId) {
			const isReadOnly = (init.method || 'GET').toUpperCase() === 'GET';
			appStatus.endTask(taskId, {
				level: 'success',
				message: desc.done,
				detail: desc.detail ?? null,
				silent: desc.silent,
				toast: desc.toast ?? !isReadOnly
			});
		}
		return res;
	} catch (e: any) {
		const isAbort = e?.name === 'AbortError' || init.signal?.aborted;
		// Close active status task quietly on intentional abort; surface real errors.
		if (taskId && appStatus.activeTasks.some((t) => t.id === taskId)) {
			if (isAbort) {
				appStatus.endTask(taskId, { silent: true });
			} else {
				appStatus.endTask(taskId, {
					level: 'error',
					message: e?.message || fallbackErrorMsg,
					detail: desc.detail ?? null
				});
			}
		}
		throw e;
	}
}

/**
 * Helper to save ancillary entities (formation_tops, fluid_contacts, core_samples,
 * scal_pc, pressure_tests, well_surveys) via the FastAPI ancillary routes.
 */
export async function saveAncillaryItems(
	projectId: string | number,
	wellName: string,
	entityType:
		| 'formation_tops'
		| 'fluid_contacts'
		| 'perforations'
		| 'hole_sections'
		| 'mud_gas_peaks'
		| 'core_samples'
		| 'scal_pc'
		| 'scal_kr'
		| 'pressure_tests'
		| 'well_surveys',
	payloadKey:
		| 'tops'
		| 'contacts'
		| 'perforations'
		| 'hole_sections'
		| 'mud_gas_peaks'
		| 'samples'
		| 'pc_data'
		| 'kr_data'
		| 'tests'
		| 'surveys',
	items: Record<string, any>[],
	replace: boolean = true
) {
	const url = `${API_BASE}/quick_pp/database/projects/${projectId}/wells/${encodeURIComponent(wellName)}/${entityType}`;
	const res = await trackedFetch(
		url,
		{
			method: 'POST',
			credentials: 'include',
			headers: authHeaders({ 'Content-Type': 'application/json' }),
			body: JSON.stringify({ [payloadKey]: items, replace })
		},
		`Failed to save ${entityType}`
	);
	return res.json();
}

export type SalinitySourceType =
	| 'water_sample'
	| 'water_chemistry'
	| 'pickett'
	| 'sp'
	| 'regional_analog';

/** Project-level fluid properties for one pressure system (all values optional). */
export interface FluidSystem {
	name: string;
	formation_water_salinity_ppm: number | null;
	rw_ref?: number | null;
	rw_ref_temp_c?: number | null;
	salinity_source?: SalinitySourceType | string | null;
	oil_api: number | null;
	gor_scf_stb: number | null;
	gas_sg: number | null;
}

export interface WaterChemistryResponse {
	nacl_eq_ppm_wt: number;
	tds_ppm_wt: number;
	tds_mg_l: number;
	brine_density_gcc: number;
	temp_c: number;
	rw_at_temp: number;
	rw_25c: number;
	rw_75f: number;
	charge_balance_error_pct: number | null;
	multipliers_used: Record<string, number>;
	warnings: string[];
}

export async function convertWaterChemistry(
	ions: Record<string, number>,
	unit: 'mg_l' | 'ppm_wt' = 'mg_l',
	tempC: number = 25
): Promise<WaterChemistryResponse> {
	return postJson<WaterChemistryResponse>('/quick_pp/saturation/water_chemistry', {
		ions,
		unit,
		temp_c: tempC
	});
}

/**
 * Lists fluid systems. Includes pressure systems named on formation tops that have
 * no stored row yet (with empty properties).
 */
export async function getFluidSystems(projectId: string | number): Promise<FluidSystem[]> {
	const url = `${API_BASE}/quick_pp/database/projects/${encodeURIComponent(String(projectId))}/fluid_systems`;
	const res = await trackedFetch(
		url,
		{ method: 'GET', credentials: 'include', headers: authHeaders() },
		'Failed to load fluid systems'
	);
	const data = await res.json();
	return Array.isArray(data?.fluid_systems) ? data.fluid_systems : [];
}

export async function saveFluidSystems(
	projectId: string | number,
	systems: FluidSystem[],
	replace: boolean = true
) {
	const url = `${API_BASE}/quick_pp/database/projects/${encodeURIComponent(String(projectId))}/fluid_systems`;
	const res = await trackedFetch(
		url,
		{
			method: 'POST',
			credentials: 'include',
			headers: authHeaders({ 'Content-Type': 'application/json' }),
			body: JSON.stringify({ systems, replace })
		},
		'Failed to save fluid systems'
	);
	return res.json();
}

export interface ElectricalZone {
	zone_name: string;
	a?: number | null;
	m_mode?: string | null;
	m?: number | null;
	m_slope?: number | null;
	m_intercept?: number | null;
	n?: number | null;
	m_source?: string | null;
	n_source?: string | null;
	exponent_basis?: string | null;
	wettability?: string | null;
	net_stress_psi?: number | null;
	remarks?: string | null;
}

export interface CoreElectricalZoneSummary {
	zone_name: string;
	m_count: number;
	m_median: number | null;
	m_mean: number | null;
	m_p10: number | null;
	m_p90: number | null;
	n_count: number;
	n_median: number | null;
	n_mean: number | null;
	n_p10: number | null;
	n_p90: number | null;
	wells: string[];
	warnings: string[];
}

export async function getElectricalZones(projectId: string | number): Promise<ElectricalZone[]> {
	const url = `${API_BASE}/quick_pp/database/projects/${encodeURIComponent(String(projectId))}/electrical_zones`;
	const res = await trackedFetch(
		url,
		{ method: 'GET', credentials: 'include', headers: authHeaders() },
		'Failed to load electrical zones'
	);
	const data = await res.json();
	return Array.isArray(data?.electrical_zones) ? data.electrical_zones : [];
}

export async function saveElectricalZones(
	projectId: string | number,
	zones: ElectricalZone[],
	replace: boolean = true
) {
	const url = `${API_BASE}/quick_pp/database/projects/${encodeURIComponent(String(projectId))}/electrical_zones`;
	const res = await trackedFetch(
		url,
		{
			method: 'POST',
			credentials: 'include',
			headers: authHeaders({ 'Content-Type': 'application/json' }),
			body: JSON.stringify({ zones, replace })
		},
		'Failed to save electrical zones'
	);
	return res.json();
}

export async function getCoreElectricalSummary(
	projectId: string | number
): Promise<CoreElectricalZoneSummary[]> {
	const url = `${API_BASE}/quick_pp/database/projects/${encodeURIComponent(String(projectId))}/electrical_zones/core_summary`;
	const res = await trackedFetch(
		url,
		{ method: 'GET', credentials: 'include', headers: authHeaders() },
		'Failed to summarize core electrical properties'
	);
	const data = await res.json();
	return Array.isArray(data?.zones) ? data.zones : [];
}

export async function calculateSurveyTvd(
	projectId: string | number,
	wellName?: string
) {
	const query = wellName ? `?well_name=${encodeURIComponent(wellName)}` : '';
	const url = `${API_BASE}/quick_pp/database/projects/${encodeURIComponent(String(projectId))}/well_surveys/calculate_tvd${query}`;
	const res = await trackedFetch(
		url,
		{
			method: 'POST',
			credentials: 'include',
			headers: authHeaders({ 'Content-Type': 'application/json' }),
			body: JSON.stringify({})
		},
		'Failed to calculate TVD'
	);
	return res.json();
}

export async function deleteAncillaryItem(
	projectId: string | number,
	wellName: string,
	entityType:
		| 'formation_tops'
		| 'fluid_contacts'
		| 'perforations'
		| 'hole_sections'
		| 'mud_gas_peaks'
		| 'core_samples'
		| 'scal_pc'
		| 'pressure_tests',
	identifier: string | number
) {
	const url = `${API_BASE}/quick_pp/database/projects/${projectId}/wells/${encodeURIComponent(wellName)}/${entityType}/${encodeURIComponent(String(identifier))}`;
	const res = await trackedFetch(
		url,
		{
			method: 'DELETE',
			credentials: 'include',
			headers: authHeaders()
		},
		`Failed to delete ${entityType} item`
	);
	return res.json();
}

/**
 * Generic typed HTTP helpers with automatic Bearer token and credentials attachment.
 */
export async function getJson<T = any>(path: string): Promise<T> {
	const url = path.startsWith('http') ? path : `${API_BASE}${path}`;
	const res = await trackedFetch(
		url,
		{
			method: 'GET',
			credentials: 'include',
			headers: authHeaders()
		},
		'Request failed'
	);
	return res.json();
}

export async function postJson<T = any>(
	path: string,
	body: Record<string, any> = {},
	options?: { signal?: AbortSignal }
): Promise<T> {
	const url = path.startsWith('http') ? path : `${API_BASE}${path}`;
	const res = await trackedFetch(
		url,
		{
			method: 'POST',
			credentials: 'include',
			headers: authHeaders({ 'Content-Type': 'application/json' }),
			body: JSON.stringify(body),
			signal: options?.signal
		},
		'Request failed'
	);
	return res.json();
}

export async function patchJson<T = any>(
	path: string,
	body: Record<string, any> = {}
): Promise<T> {
	const url = path.startsWith('http') ? path : `${API_BASE}${path}`;
	const res = await trackedFetch(
		url,
		{
			method: 'PATCH',
			credentials: 'include',
			headers: authHeaders({ 'Content-Type': 'application/json' }),
			body: JSON.stringify(body)
		},
		'Request failed'
	);
	return res.json();
}

export async function deleteJson<T = any>(path: string): Promise<T> {
	const url = path.startsWith('http') ? path : `${API_BASE}${path}`;
	const res = await trackedFetch(
		url,
		{
			method: 'DELETE',
			credentials: 'include',
			headers: authHeaders()
		},
		'Request failed'
	);
	return res.json();
}

export const apiGet = getJson;
export const apiPost = postJson;
export const apiPatch = patchJson;
export const apiDelete = deleteJson;

/**
 * Delete saved single-well module parameters (optionally for a specific module and/or selection key).
 */
export async function deleteWellModuleParams(
	projectId: string | number,
	wellName: string,
	module?: string,
	key?: string
): Promise<{ well_name: string; module_params: Record<string, any>; deleted: boolean }> {
	const params = new URLSearchParams();
	if (module) params.set('module', module);
	if (key) params.set('key', key);
	const qs = params.toString();
	return deleteJson(
		`/quick_pp/workspace/projects/${encodeURIComponent(String(projectId))}/wells/${encodeURIComponent(wellName)}/module_params${qs ? `?${qs}` : ''}`
	);
}

/**
 * Delete saved project-level (multi-well) module parameters (optionally for a specific module and/or zone key).
 */
export async function deleteProjectModuleParams(
	projectId: string | number,
	module?: string,
	key?: string
): Promise<{ project_id: number; module_params: Record<string, any>; deleted: boolean }> {
	const params = new URLSearchParams();
	if (module) params.set('module', module);
	if (key) params.set('key', key);
	const qs = params.toString();
	return deleteJson(
		`/quick_pp/workspace/projects/${encodeURIComponent(String(projectId))}/module_params${qs ? `?${qs}` : ''}`
	);
}

/**
 * Delete fluid contacts across project or for a well (optionally auto-generated only).
 */
export async function deleteFluidContacts(
	projectId: string | number,
	options?: { wellName?: string; autoOnly?: boolean; zone?: string }
): Promise<{ deleted_count: number; wells_affected: string[]; auto_only: boolean }> {
	const params = new URLSearchParams();
	if (options?.wellName) params.set('well_name', options.wellName);
	if (options?.autoOnly !== undefined) params.set('auto_only', String(options.autoOnly));
	if (options?.zone) params.set('zone', options.zone);
	const qs = params.toString();
	return deleteJson(
		`/quick_pp/workspace/projects/${encodeURIComponent(String(projectId))}/fluid_contacts${qs ? `?${qs}` : ''}`
	);
}

export interface ProjectBasisResponse {
	project_id: number;
	poro_sat_basis: 'effective' | 'total';
	label: 'EFFECTIVE' | 'TOTAL';
	phi_col: 'PHIE' | 'PHIT';
	sw_col: 'SWE' | 'SWT';
	pseudo_j_pair: 'phie_swe' | 'phit_swt';
	display_label: string;
	short_label: string;
	banner: string;
	persisted?: boolean;
}

/**
 * Fetch the canonical project-level porosity–saturation basis contract (SSOT).
 */
export async function getProjectBasis(
	projectId: string | number
): Promise<ProjectBasisResponse> {
	return getJson<ProjectBasisResponse>(
		`/quick_pp/database/projects/${encodeURIComponent(String(projectId))}/basis`
	);
}

/**
 * Persist the project-level porosity–saturation basis contract ('total' PHIT/SWT or 'effective' PHIE/SWE).
 */
export async function updateProjectBasis(
	projectId: string | number,
	poroSatBasis: 'effective' | 'total'
): Promise<ProjectBasisResponse> {
	return patchJson<ProjectBasisResponse>(
		`/quick_pp/database/projects/${encodeURIComponent(String(projectId))}/basis`,
		{ poro_sat_basis: poroSatBasis }
	);
}

/** Export package types. `petrophysics_archive` is a legacy alias of `project_archive`. */
export type ExportProfileId =
	| 'project_archive'
	| 'interpretation'
	| 'full_handover'
	| 'static_model'
	| 'dynamic_model'
	| 'resource_assessment'
	| 'petrophysics_archive';

export interface DeliverablesExportPayload {
	profile?: ExportProfileId;
	wells?: string[];
	unit_system?: 'FIELD' | 'METRIC';
	tvdss_sign?: 'positive_down' | 'negative_down';
	simulator?: 'eclipse' | 'cmg';
	curve_set?: 'auto' | 'all' | 'cpi_clean' | 'interpretation';
	poro_sat_basis?: 'auto' | 'effective' | 'total';
	include_las?: boolean;
	/** Ship per-well LAS (raw + interpreted) with dynamic/PRMS deliverables too. Default true. */
	include_raw_logs?: boolean;
	include_excel?: boolean;
	include_blocked_logs?: boolean;
	include_qc_plots?: boolean;
	include_uncertainty_scenarios?: boolean;
	include_resource_assessment?: boolean;
	prms_classification?: 'RESERVES' | 'CONTINGENT' | 'PROSPECTIVE';
	prms_subclass?: string;
	cell_size?: number;
	perm_upscale_method?: 'geometric' | 'arithmetic' | 'harmonic' | 'power_law';
	perm_omega?: number;
	satnum_mapping?: Record<string, number>;
	rock_compressibility?: Array<{
		rocknum?: number;
		label?: string;
		p_ref?: number;
		p_ref_uom?: string;
		cr?: number;
		cr_uom?: string;
		source?: string;
	}>;
	dst_well_tests?: Array<{
		well_name: string;
		interval?: string;
		top_md?: number;
		bottom_md?: number;
		kh_dst: number;
		kh_uom?: string;
		remarks?: string;
	}>;
	persist_settings?: boolean;
}

export interface GateCheckItem {
	code: string;
	category: string;
	status: 'PASS' | 'WARN' | 'FAIL';
	message: string;
	mitigation?: string;
	metrics?: Record<string, any>;
}

export interface DeliverablesPreflightResponse {
	project_id: number;
	project_name: string;
	wells_count: number;
	well_names: string[];
	scope?: 'project' | 'wells';
	project_well_count?: number | null;
	unit_system: 'FIELD' | 'METRIC';
	tvdss_sign: 'positive_down' | 'negative_down';
	poro_sat_basis: 'EFFECTIVE' | 'TOTAL';
	basis_contract_banner: string;
	satnum_map: Record<string, number>;
	rt_satnum_rows: Array<Record<string, any>>;
	equil_compartments: Array<Record<string, any>>;
	rock_compressibility: Array<Record<string, any>>;
	prms_readiness?: {
		classification: 'RESERVES' | 'CONTINGENT' | 'PROSPECTIVE';
		subclass: string;
		recoverable_labels: string[];
		has_volumetrics: boolean;
		status: 'READY' | 'HCPT_ONLY';
		message: string;
		zones_evaluated: number;
	} | null;
	saved_deliverables_config: Record<string, any>;
	lightweight_mode?: boolean;
	validation: {
		overall_status: 'PASS' | 'WARN' | 'FAIL';
		pass_count: number;
		warn_count: number;
		fail_count: number;
		checks: GateCheckItem[];
		reconciliation_rows: Array<Record<string, any>>;
	};
}

export interface AsyncProjectJobStatus<T = Record<string, any>> {
	job_id: string;
	project_id: number;
	job_type: string;
	status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
	progress: number;
	stage: string;
	queue_position?: number | null;
	cancel_requested: boolean;
	download_ready: boolean;
	artifact_filename?: string | null;
	artifact_size_bytes?: number | null;
	result?: T | null;
	error?: string | null;
	error_code?: string | null;
	created_at?: number | null;
	updated_at?: number | null;
	expires_at?: number | null;
	submitted_by_user_id?: number | null;
	submitted_by_username?: string | null;
}

export interface AsyncJobPollOptions {
	onProgress?: (status: AsyncProjectJobStatus<any>) => void;
	onJobStarted?: (jobId: string) => void;
	pollIntervalMs?: number;
	maxWaitMs?: number;
	signal?: AbortSignal;
}

function createAbortError(): Error {
	if (typeof DOMException !== 'undefined') {
		return new DOMException('Operation aborted.', 'AbortError');
	}
	const err = new Error('Operation aborted.');
	err.name = 'AbortError';
	return err;
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
	if (signal?.aborted) {
		return Promise.reject(createAbortError());
	}
	return new Promise((resolve, reject) => {
		const timer = setTimeout(() => {
			if (signal) signal.removeEventListener('abort', onAbort);
			resolve();
		}, ms);
		const onAbort = () => {
			clearTimeout(timer);
			reject(createAbortError());
		};
		if (signal) {
			signal.addEventListener('abort', onAbort, { once: true });
		}
	});
}

/**
 * Request cooperative cancellation of a queued or running asynchronous project job.
 */
export async function cancelProjectJob(
	projectId: string | number,
	jobId: string
): Promise<AsyncProjectJobStatus> {
	const pid = encodeURIComponent(String(projectId));
	const jid = encodeURIComponent(jobId);
	return postJson<AsyncProjectJobStatus>(`/api/v1/projects/${pid}/jobs/${jid}/cancel`, {});
}

function computeBackoffPollDelayMs(
	attempt: number,
	baseMs: number,
	maxMs: number = 4000,
	hiddenMs: number = 5000
): number {
	const scaled = Math.min(maxMs, Math.round(baseMs * Math.pow(1.35, Math.min(attempt, 8))));
	if (typeof document !== 'undefined' && document.visibilityState === 'hidden') {
		return Math.max(scaled, hiddenMs);
	}
	return scaled;
}

/**
 * Poll a disk-backed v1 project job until completion, failure, or cancellation.
 */
export async function pollProjectJob<T = Record<string, any>>(
	projectId: string | number,
	jobId: string,
	options?: AsyncJobPollOptions
): Promise<AsyncProjectJobStatus<T>> {
	const pid = encodeURIComponent(String(projectId));
	const jid = encodeURIComponent(jobId);
	const pollUrl = `${API_BASE}/api/v1/projects/${pid}/jobs/${jid}`;
	const intervalMs = options?.pollIntervalMs ?? 900;
	const maxWaitMs = options?.maxWaitMs ?? 20 * 60 * 1000; // 20 min ceiling for huge multi-well fields
	const signal = options?.signal;
	const startedAt = Date.now();
	let transientFailures = 0;
	let pollAttempt = 0;

	while (Date.now() - startedAt < maxWaitMs) {
		if (signal?.aborted) {
			throw createAbortError();
		}
		try {
			const res = await fetch(pollUrl, {
				method: 'GET',
				credentials: 'include',
				headers: authHeaders(),
				signal
			});
			if (signal?.aborted) {
				throw createAbortError();
			}
			if (!res.ok) {
				if ((res.status === 502 || res.status === 503 || res.status === 504 || res.status === 524) && transientFailures < 5) {
					transientFailures += 1;
					await sleepWithAbort(Math.min(4000, intervalMs * 2), signal);
					continue;
				}
				throw await parseErrorResponse(res, 'Failed to poll background job status');
			}
			transientFailures = 0;
			const status = (await res.json()) as AsyncProjectJobStatus<T>;
			if (signal?.aborted) {
				throw createAbortError();
			}
			options?.onProgress?.(status);
			if (status.status === 'completed') {
				return status;
			}
			if (status.status === 'cancelled') {
				throw new Error('Job was cancelled.');
			}
			if (status.status === 'failed') {
				throw new Error(status.error || 'Background job failed on backend.');
			}
		} catch (err: any) {
			if (err?.name === 'AbortError' || signal?.aborted) {
				throw err?.name === 'AbortError' ? err : createAbortError();
			}
			if (err instanceof TypeError && transientFailures < 5) {
				transientFailures += 1;
				await sleepWithAbort(Math.min(4000, intervalMs * 2), signal);
				continue;
			}
			throw err;
		}
		const waitMs = computeBackoffPollDelayMs(pollAttempt++, intervalMs);
		await sleepWithAbort(waitMs, signal);
	}
	throw new Error('Background job timed out waiting for completion.');
}

/**
 * Execute a heavy multi-well computation (SHF, FWL optimization, ML training) via
 * the bounded async job queue so large projects never hit Cloudflare HTTP 524 timeouts.
 */
export async function runMultiWellComputeJob<T = Record<string, any>>(
	projectId: string | number,
	operation: 'shf_compute' | 'optimize_fwl' | 'ml_train',
	payload: Record<string, any>,
	options?: AsyncJobPollOptions
): Promise<T> {
	const pid = encodeURIComponent(String(projectId));
	const startRes = await postJson<AsyncProjectJobStatus<T>>(
		`/api/v1/projects/${pid}/jobs/multi-well-compute`,
		{ operation, payload }
	);
	options?.onJobStarted?.(startRes.job_id);
	options?.onProgress?.(startRes);
	if (startRes.status === 'completed' && startRes.result) {
		return startRes.result;
	}
	const finalStatus = await pollProjectJob<T>(projectId, startRes.job_id, options);
	if (!finalStatus.result) {
		throw new Error('Multi-well computation completed without returning a result payload.');
	}
	return finalStatus.result;
}

/**
 * Run Pre-Flight Subsurface Gate Checks prior to Static / Dynamic Deliverables export
 * via async job polling to prevent Cloudflare HTTP 524 timeouts on large projects.
 */
export async function runDeliverablesPreflight(
	projectId: string | number,
	payload?: DeliverablesExportPayload & { full_validation?: boolean },
	options?: AsyncJobPollOptions
): Promise<DeliverablesPreflightResponse> {
	const pid = encodeURIComponent(String(projectId));
	const url = `${API_BASE}/api/v1/projects/${pid}/jobs/export-preflight`;
	const res = await trackedFetch(
		url,
		{
			method: 'POST',
			credentials: 'include',
			headers: { ...authHeaders(), 'Content-Type': 'application/json' },
			body: JSON.stringify(payload ?? {}),
			signal: options?.signal
		},
		'Failed to run pre-flight gate checks'
	);
	const startJob = (await res.json()) as AsyncProjectJobStatus<DeliverablesPreflightResponse>;
	options?.onJobStarted?.(startJob.job_id);
	options?.onProgress?.(startJob);
	if (startJob.status === 'completed' && startJob.result) {
		return startJob.result;
	}
	const done = await pollProjectJob<DeliverablesPreflightResponse>(
		projectId,
		startJob.job_id,
		options
	);
	if (!done.result) {
		throw new Error('Pre-flight check completed without returning validation results.');
	}
	return done.result;
}

/**
 * Build and download a profile-specific Static, Dynamic, or Full Deliverables Package (.zip)
 * via streaming disk-backed async job + polling (prevents Cloudflare HTTP 524 timeouts).
 */
export async function downloadDeliverablesPackage(
	projectId: string | number,
	payload: DeliverablesExportPayload,
	options?: AsyncJobPollOptions
): Promise<void> {
	const pid = encodeURIComponent(String(projectId));
	const startUrl = `${API_BASE}/api/v1/projects/${pid}/jobs/export-deliverables`;
	const startRes = await trackedFetch(
		startUrl,
		{
			method: 'POST',
			credentials: 'include',
			headers: { ...authHeaders(), 'Content-Type': 'application/json' },
			body: JSON.stringify(payload),
			signal: options?.signal
		},
		'Failed to start deliverables export job'
	);
	const startJob = (await startRes.json()) as AsyncProjectJobStatus;
	options?.onJobStarted?.(startJob.job_id);
	options?.onProgress?.(startJob);

	const done =
		startJob.status === 'completed' && startJob.download_ready
			? startJob
			: await pollProjectJob(projectId, startJob.job_id, options);

	options?.onProgress?.({
		...done,
		progress: 100,
		stage: 'Downloading archive (.zip)...'
	});

	const dlUrl = `${API_BASE}/api/v1/projects/${pid}/jobs/${encodeURIComponent(done.job_id)}/download`;
	const dlRes = await trackedFetch(
		dlUrl,
		{
			method: 'GET',
			credentials: 'include',
			headers: authHeaders(),
			signal: options?.signal
		},
		'Failed to download completed deliverables package'
	);
	const blob = await dlRes.blob();
	const cd = dlRes.headers.get('Content-Disposition') || '';
	const match = cd.match(/filename="?([^"]+)"?/i);
	const filename =
		match?.[1] || done.artifact_filename || `project_${projectId}_Deliverables.zip`;

	const a = document.createElement('a');
	const objUrl = URL.createObjectURL(blob);
	a.href = objUrl;
	a.download = filename;
	document.body.appendChild(a);
	a.click();
	a.remove();
	URL.revokeObjectURL(objUrl);
}

/**
 * Download the complete Petrophysical Handover Package (.zip) for a project or well.
 */
export async function downloadHandoverPackage(
	projectId: string | number,
	options?: { wellName?: string; wells?: string[]; fallbackFilename?: string }
): Promise<void> {
	const params = new URLSearchParams();
	if (options?.wellName) {
		params.set('well_name', options.wellName);
	} else if (options?.wells && options.wells.length > 0) {
		params.set('wells', options.wells.join(','));
	}
	const qs = params.toString();
	const url = `${API_BASE}/quick_pp/database/projects/${encodeURIComponent(String(projectId))}/export${qs ? `?${qs}` : ''}`;
	const res = await trackedFetch(
		url,
		{
			method: 'GET',
			credentials: 'include',
			headers: authHeaders()
		},
		'Failed to export handover package'
	);
	const blob = await res.blob();
	const cd = res.headers.get('Content-Disposition') || '';
	const match = cd.match(/filename="?([^"]+)"?/i);
	const filename =
		match?.[1] ||
		options?.fallbackFilename ||
		`${options?.wellName || `project_${projectId}`}_Handover.zip`;

	const a = document.createElement('a');
	const objUrl = URL.createObjectURL(blob);
	a.href = objUrl;
	a.download = filename;
	document.body.appendChild(a);
	a.click();
	a.remove();
	URL.revokeObjectURL(objUrl);
}

/**
 * Download an evaluated LAS 2.0 file (including ~Parameter CPI metadata) for a single well.
 */
export async function downloadWellLas(
	projectId: string | number,
	wellName: string
): Promise<void> {
	const url = `${API_BASE}/quick_pp/database/projects/${encodeURIComponent(String(projectId))}/wells/${encodeURIComponent(wellName)}/export_las`;
	const res = await trackedFetch(
		url,
		{
			method: 'GET',
			credentials: 'include',
			headers: authHeaders()
		},
		`Failed to export LAS 2.0 for ${wellName}`
	);
	const blob = await res.blob();
	const cd = res.headers.get('Content-Disposition') || '';
	const match = cd.match(/filename="?([^"]+)"?/i);
	const filename = match?.[1] || `${wellName}.las`;

	const a = document.createElement('a');
	const objUrl = URL.createObjectURL(blob);
	a.href = objUrl;
	a.download = filename;
	document.body.appendChild(a);
	a.click();
	a.remove();
	URL.revokeObjectURL(objUrl);
}

/**
 * Generate a Multi-Well FDP or Single-Well CPI report using background job polling
 * to prevent Cloudflare / reverse-proxy HTTP 524 timeouts on large multi-well fields.
 */
export async function generateProjectReport<T>(
	projectId: string | number,
	payload: Record<string, any>
): Promise<T> {
	const pid = encodeURIComponent(String(projectId));
	const startRes = await postJson<any>(
		`/quick_pp/projects/${pid}/reports/generate?async_job=true`,
		payload
	);
	if (startRes && startRes.report_id) {
		return startRes as T;
	}
	const jobId = startRes?.job_id;
	if (!jobId) {
		throw new Error('Failed to start report generation job.');
	}

	const maxWaitMs = 5 * 60 * 1000; // Up to 5 minutes with exponential backoff + tab-visibility throttling
	const startedAt = Date.now();
	let attempt = 0;
	while (Date.now() - startedAt < maxWaitMs) {
		const delayMs = computeBackoffPollDelayMs(attempt++, 850, 4000, 5000);
		await new Promise((resolve) => setTimeout(resolve, delayMs));
		const jobStatus = await getJson<{
			job_id: string;
			status: 'running' | 'completed' | 'failed';
			report?: T;
			error?: string | null;
		}>(`/quick_pp/projects/${pid}/reports/jobs/${encodeURIComponent(jobId)}`);

		if (jobStatus.status === 'completed' && jobStatus.report) {
			return jobStatus.report;
		}
		if (jobStatus.status === 'failed') {
			throw new Error(jobStatus.error || 'Report generation job failed on backend.');
		}
	}
	throw new Error('Report generation timed out waiting for background job completion.');
}


export interface HandoverInventoryCounts {
	wells?: number;
	formation_tops?: number;
	fluid_contacts?: number;
	fluid_systems?: number;
	electrical_zones?: number;
	perforations?: number;
	hole_sections?: number;
	mud_gas_peaks?: number;
	well_surveys?: number;
	core_rca_samples?: number;
	core_measurements_long?: number;
	pressure_tests?: number;
	scal_pc_points?: number;
	scal_relperm_points?: number;
	scal_relperm_conditions?: number;
	reservoir_summary_rows?: number;
	[key: string]: number | undefined;
}

export interface HandoverInspectionResult {
	project_name: string;
	description?: string;
	export_timestamp?: string;
	quick_pp_version?: string;
	wells_count: number;
	well_names: string[];
	inventory_counts: HandoverInventoryCounts;
	has_las_logs: boolean;
	has_tops: boolean;
	has_contacts: boolean;
	has_fluid_systems?: boolean;
	has_electrical_zones?: boolean;
	has_perforations: boolean;
	has_hole_sections?: boolean;
	has_mud_gas_peaks?: boolean;
	has_surveys: boolean;
	has_core: boolean;
	has_pressure: boolean;
	has_scal: boolean;
	has_summaries: boolean;
	has_manifest: boolean;
	is_duplicate_name?: boolean;
	suggested_name?: string;
	/** project_archive | interpretation | full_handover | static_model | ... */
	package_type?: string;
	/** 'project' (all wells) or 'wells' (selected-wells subset) */
	scope?: 'project' | 'wells';
}

export interface HandoverCommitResult {
	success: boolean;
	project_id: number;
	project_name: string;
	wells_imported: number;
	well_names: string[];
	counts?: HandoverInventoryCounts;
	summary?: HandoverInventoryCounts;
	warnings?: string[];
	package_type?: string;
	scope?: 'project' | 'wells';
	curve_conflict?: 'replace' | 'suffix';
	/** well name -> curves overwritten by this package */
	replaced_curves?: Record<string, string[]>;
}

/**
 * Inspect an uploaded Petrophysical Handover Package (.zip) and return manifest/preview.
 */
export async function inspectHandoverPackage(file: File): Promise<HandoverInspectionResult> {
	const fd = new FormData();
	fd.append('file', file);
	const res = await trackedFetch(
		`${API_BASE}/quick_pp/database/projects/import-handover/inspect`,
		{
			method: 'POST',
			credentials: 'include',
			headers: authHeaders(),
			body: fd
		},
		'Failed to inspect handover package'
	);
	return res.json();
}

/**
 * Commit/ingest an inspected Handover Package (.zip) into the database.
 */
export async function commitHandoverPackage(
	file: File,
	options?: {
		projectName?: string;
		projectId?: number;
		overwriteExisting?: boolean;
		onProgress?: (status: AsyncProjectJobStatus) => void;
	}
): Promise<HandoverCommitResult> {
	const fd = new FormData();
	fd.append('file', file);
	if (options?.projectName) {
		fd.append('project_name', options.projectName);
	}
	if (options?.overwriteExisting !== undefined) {
		fd.append('overwrite_existing', String(options.overwriteExisting));
	}
	if (options?.projectId != null) {
		const pid = encodeURIComponent(String(options.projectId));
		const startRes = await trackedFetch(
			`${API_BASE}/api/v1/projects/${pid}/jobs/import-handover`,
			{
				method: 'POST',
				credentials: 'include',
				headers: authHeaders(),
				body: fd
			},
			'Failed to start handover package import'
		);
		const startJob = (await startRes.json()) as AsyncProjectJobStatus<HandoverCommitResult>;
		options.onProgress?.(startJob);
		if (startJob.status === 'completed' && startJob.result) {
			return startJob.result;
		}
		const done = await pollProjectJob<HandoverCommitResult>(options.projectId, startJob.job_id, {
			onProgress: options.onProgress
		});
		if (!done.result) {
			throw new Error('Handover import completed without returning a summary.');
		}
		return done.result;
	}
	const res = await trackedFetch(
		`${API_BASE}/quick_pp/database/projects/import-handover/commit`,
		{
			method: 'POST',
			credentials: 'include',
			headers: authHeaders(),
			body: fd
		},
		'Failed to import handover package'
	);
	return res.json();
}

export interface MetaConstantsResponse {
	schema_version: string;
	code_version: string;
	units: Record<string, number>;
	electrical: Record<string, number>;
	geothermal: {
		default_surface_temp_c: number;
		default_surface_temp_f: number;
		default_seabed_temp_c: number;
		default_gradient_c_per_km: number;
		default_gradient_f_per_100ft: number;
		temp_clamp_min_c: number;
		temp_clamp_max_c: number;
	};
	hydrostatic: Record<string, any>;
	petrophysics_defaults: Record<string, any>;
	hc_hydrogen_index: Record<string, number>;
	mineral_matrix_densities_gcc: Record<string, number>;
	endpoints: Record<string, Record<string, any>>;
	physical_bounds: Record<string, { min: number; max: number }>;
	citations: Record<string, string>;
}

/**
 * Fetch the canonical physical constants, unified geothermal defaults, cutoffs,
 * and literature citations from the backend registry (`GET /quick_pp/meta/constants`).
 */
export async function fetchMetaConstants(): Promise<MetaConstantsResponse> {
	const res = await trackedFetch(
		`${API_BASE}/quick_pp/meta/constants`,
		{
			method: 'GET',
			credentials: 'include',
			headers: authHeaders()
		},
		'Failed to load canonical physical constants'
	);
	return res.json();
}

export interface MetaUnitsRegistryResponse {
	standard: string;
	code_version: string;
	canonical_units: Record<string, string>;
	dimensions: Record<
		string,
		{
			canonical_unit: string;
			supported_units: Array<{
				symbol: string;
				aliases: string[];
				linear_scale_to_canonical: number | null;
			}>;
		}
	>;
	mnemonic_dimensions: Record<string, string>;
}

/**
 * Fetch the Energistics UoM registry and canonical internal units from the backend
 * (`GET /quick_pp/meta/units`) for interactive unit-mapping prompts.
 */
export async function fetchMetaUnits(): Promise<MetaUnitsRegistryResponse> {
	const res = await trackedFetch(
		`${API_BASE}/quick_pp/meta/units`,
		{
			method: 'GET',
			credentials: 'include',
			headers: authHeaders()
		},
		'Failed to load Energistics UoM registry'
	);
	return res.json();
}

export interface WellStaleCurvesResponse {
	project_id: number;
	well_name: string;
	stale_count: number;
	stale_curve_names: string[];
	stale_curves: Record<string, any>;
	dag_stages: string[];
}

export async function fetchWellStaleCurves(
	projectId: string | number,
	wellName: string
): Promise<WellStaleCurvesResponse> {
	// Background telemetry probe: use silent fetch so transient/legacy 404s never
	// overwrite the main StatusBar with a blocking error banner.
	const res = await fetch(
		`${API_BASE}/quick_pp/provenance/projects/${encodeURIComponent(String(projectId))}/wells/${encodeURIComponent(wellName)}/stale`,
		{
			method: 'GET',
			credentials: 'include',
			headers: authHeaders()
		}
	);
	if (!res.ok) {
		throw new Error(`HTTP ${res.status}`);
	}
	return res.json();
}

export async function fetchWellCalcRuns(
	projectId: string | number,
	wellName: string,
	module?: string
): Promise<{ runs: Array<Record<string, any>> }> {
	const q = module ? `?module=${encodeURIComponent(module)}` : '';
	const res = await trackedFetch(
		`${API_BASE}/quick_pp/provenance/projects/${encodeURIComponent(String(projectId))}/wells/${encodeURIComponent(wellName)}/runs${q}`,
		{
			method: 'GET',
			credentials: 'include',
			headers: authHeaders()
		},
		'Failed to load CalcRun provenance history'
	);
	return res.json();
}

export async function fetchWellCalcRunsSilent(
	projectId: string | number,
	wellName: string,
	module?: string
): Promise<{ runs: Array<Record<string, any>> }> {
	const q = module ? `?module=${encodeURIComponent(module)}` : '';
	const res = await fetch(
		`${API_BASE}/quick_pp/provenance/projects/${encodeURIComponent(String(projectId))}/wells/${encodeURIComponent(wellName)}/runs${q}`,
		{
			method: 'GET',
			credentials: 'include',
			headers: authHeaders()
		}
	);
	if (!res.ok) {
		throw new Error(`HTTP ${res.status}`);
	}
	return res.json();
}

export async function recordWellCalcRun(
	projectId: string | number,
	wellName: string,
	payload: Record<string, any>
): Promise<Record<string, any>> {
	const res = await fetch(
		`${API_BASE}/quick_pp/provenance/projects/${encodeURIComponent(String(projectId))}/wells/${encodeURIComponent(wellName)}/runs`,
		{
			method: 'POST',
			credentials: 'include',
			headers: {
				'Content-Type': 'application/json',
				...authHeaders()
			},
			body: JSON.stringify(payload)
		}
	);
	if (!res.ok) {
		throw new Error(`HTTP ${res.status}`);
	}
	return res.json();
}

export async function fetchProjectCalcRunsSilent(
	projectId: string | number,
	module?: string
): Promise<{ runs: Array<Record<string, any>> }> {
	const q = module ? `?module=${encodeURIComponent(module)}` : '';
	const res = await fetch(
		`${API_BASE}/quick_pp/provenance/projects/${encodeURIComponent(String(projectId))}/runs${q}`,
		{
			method: 'GET',
			credentials: 'include',
			headers: authHeaders()
		}
	);
	if (!res.ok) {
		throw new Error(`HTTP ${res.status}`);
	}
	return res.json();
}

export async function recordProjectCalcRun(
	projectId: string | number,
	payload: Record<string, any>
): Promise<Record<string, any>> {
	const res = await fetch(
		`${API_BASE}/quick_pp/provenance/projects/${encodeURIComponent(String(projectId))}/runs`,
		{
			method: 'POST',
			credentials: 'include',
			headers: {
				'Content-Type': 'application/json',
				...authHeaders()
			},
			body: JSON.stringify(payload)
		}
	);
	if (!res.ok) {
		throw new Error(`HTTP ${res.status}`);
	}
	return res.json();
}

export async function recordManualIntervalOverride(
	projectId: string | number,
	wellName: string,
	payload: Record<string, any>
): Promise<Record<string, any>> {
	return postJson<Record<string, any>>(
		`/quick_pp/provenance/projects/${encodeURIComponent(String(projectId))}/wells/${encodeURIComponent(wellName)}/manual_override`,
		payload
	);
}

export async function applyAssistantPreview(payload: {
	tool_name: string;
	arguments: Record<string, any>;
	agent_tool_call_id?: string | null;
	user_id?: number | null;
}): Promise<Record<string, any>> {
	return postJson<Record<string, any>>('/quick_pp/assistant/apply-preview', payload);
}

/**
 * Download a publication-grade 4-panel (a)-(d) Core-to-Log Parity vector SVG figure.
 */
export async function downloadCoreParityPublicationSvg(
	projectId: string | number,
	payload: {
		parity_result: Record<string, any>;
		width_mm?: number;
		notation_style?: 'publication' | 'las';
		well_name_style?: 'raw' | 'ukcs';
		color_by?: 'diagnosis' | 'well' | 'zone' | 'zone-well' | 'well-zone';
		annotate_perm_floor?: boolean;
		title?: string | null;
	}
): Promise<void> {
	const url = `${API_BASE}/api/v1/reports/projects/${encodeURIComponent(String(projectId))}/core-parity-figure`;
	const res = await trackedFetch(
		url,
		{
			method: 'POST',
			credentials: 'include',
			headers: { ...authHeaders(), 'Content-Type': 'application/json' },
			body: JSON.stringify(payload)
		},
		'Failed to export publication SVG figure'
	);
	const blob = await res.blob();
	const cd = res.headers.get('Content-Disposition') || '';
	const match = cd.match(/filename="?([^"]+)"?/i);
	const filename = match?.[1] || `project_${projectId}_core_parity.svg`;

	const a = document.createElement('a');
	const objUrl = URL.createObjectURL(blob);
	a.href = objUrl;
	a.download = filename;
	document.body.appendChild(a);
	a.click();
	a.remove();
	URL.revokeObjectURL(objUrl);
}

export interface AdminJobCounts {
	queued: number;
	running: number;
	completed: number;
	failed: number;
	cancelled: number;
	total: number;
}

export interface AdminJobsOverview {
	backend_mode: 'redis' | 'local';
	redis_connected: boolean;
	redis_error?: string | null;
	queue_key: string;
	queue_depth: number;
	local_max_workers: number;
	heartbeat_timeout_seconds: number;
	active_workers: string[];
	counts: AdminJobCounts;
	jobs_dir_bytes: number;
	parquet_cache_bytes: number;
	max_disk_bytes: number;
}

export interface AdminJobItem {
	job_id: string;
	project_id: number;
	project_name?: string | null;
	job_type: string;
	status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
	progress: number;
	stage: string;
	queue_position?: number | null;
	worker_id?: string | null;
	heartbeat_at?: number | null;
	elapsed_seconds?: number | null;
	cancel_requested: boolean;
	download_ready: boolean;
	artifact_filename?: string | null;
	artifact_size_bytes?: number | null;
	error?: string | null;
	error_code?: string | null;
	created_at?: number | null;
	updated_at?: number | null;
	expires_at?: number | null;
	submitted_by_user_id?: number | null;
	submitted_by_username?: string | null;
}

export interface AdminJobsMonitorResponse {
	overview: AdminJobsOverview;
	jobs: AdminJobItem[];
	generated_at: number;
}

export interface AdminStorageCleanupResponse {
	summary: Record<string, number>;
	total_removed: number;
	overview: AdminJobsOverview;
}

async function parseAdminFetchError(res: Response, fallback: string): Promise<string> {
	try {
		const data = await res.json();
		if (typeof data?.detail === 'string' && data.detail.trim()) return data.detail;
		if (typeof data?.title === 'string' && data.title.trim()) return data.title;
	} catch {
		// fall through to status text
	}
	return `${fallback} (HTTP ${res.status})`;
}

export async function fetchAdminJobsMonitor(opts?: {
	limit?: number;
	status?: string;
}): Promise<AdminJobsMonitorResponse> {
	const params = new URLSearchParams();
	if (opts?.limit != null) params.set('limit', String(opts.limit));
	if (opts?.status && opts.status !== 'all') params.set('status', opts.status);
	const qs = params.toString() ? `?${params.toString()}` : '';
	const res = await fetch(`${API_BASE}/api/v1/admin/jobs${qs}`, {
		method: 'GET',
		credentials: 'include',
		headers: authHeaders()
	});
	if (!res.ok) {
		throw new Error(await parseAdminFetchError(res, 'Failed to load job queue status'));
	}
	return res.json();
}

export async function adminCancelJob(
	projectId: number,
	jobId: string
): Promise<Record<string, any>> {
	const res = await fetch(
		`${API_BASE}/api/v1/admin/jobs/${encodeURIComponent(String(projectId))}/${encodeURIComponent(jobId)}/cancel`,
		{
			method: 'POST',
			credentials: 'include',
			headers: authHeaders()
		}
	);
	if (!res.ok) {
		throw new Error(await parseAdminFetchError(res, 'Failed to cancel job'));
	}
	return res.json();
}

export async function adminRunStorageCleanup(): Promise<AdminStorageCleanupResponse> {
	const res = await fetch(`${API_BASE}/api/v1/admin/jobs/cleanup`, {
		method: 'POST',
		credentials: 'include',
		headers: authHeaders()
	});
	if (!res.ok) {
		throw new Error(await parseAdminFetchError(res, 'Failed to run storage cleanup'));
	}
	return res.json();
}
