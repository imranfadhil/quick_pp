import { API_BASE, authHeaders } from '$lib/api/client';

export interface ProjectMemberItem {
	user_id: number;
	username: string;
	email: string;
	full_name: string;
	global_role: string;
	project_role: 'viewer' | 'editor' | 'admin';
	is_owner: boolean;
	is_active: boolean;
}

export interface AdminProjectSummary {
	project_id: number;
	name: string;
	description: string;
	poro_sat_basis: string;
	owner_user_id: number | null;
	owner_username: string | null;
	well_count: number;
	member_count: number;
	is_template: boolean;
	is_locked: boolean;
	locked_at: string | null;
	locked_by: number | null;
	template_source_id: number | null;
	cohort_id: number | null;
	cohort_code: string | null;
	parquet_bytes: number;
	created_at: string;
	updated_at: string;
	members: ProjectMemberItem[];
}

export interface AvailableUserSummary {
	user_id: number;
	username: string;
	email: string;
	full_name: string;
	global_role: string;
	is_active: boolean;
}

export interface ProjectMembersResponse {
	project_id: number;
	project_name: string;
	is_locked: boolean;
	owner_user_id: number | null;
	members: ProjectMemberItem[];
	available_users: AvailableUserSummary[];
}

export interface AnnouncementBannerConfig {
	message: string;
	level: 'info' | 'warning' | 'critical';
}

export interface WorkspaceSettings {
	project_creation_policy: 'all_users' | 'admins_and_instructors' | 'admins_only';
	default_mfa_policy: 'required' | 'optional';
	ai_assistant_policy: 'enabled' | 'native_only' | 'disabled';
	openrouter_daily_user_limit: number;
	openrouter_allowed_models: string[];
	max_active_jobs_per_user: number;
	max_projects_per_user: number;
	invite_ttl_hours: number;
	announcement_banner: AnnouncementBannerConfig | null;
}

export interface CohortSummary {
	cohort_id: number;
	code: string;
	name: string;
	description: string;
	mfa_policy: 'inherit' | 'required' | 'optional';
	ai_policy: 'inherit' | 'enabled' | 'native_only' | 'disabled';
	default_lock_at: string | null;
	expires_at: string | null;
	is_archived: boolean;
	student_count: number;
	staff_count: number;
	project_count: number;
	locked_project_count: number;
	created_at: string;
}

export interface CohortMemberItem {
	user_id: number;
	username: string;
	email: string;
	full_name: string;
	global_role: string;
	cohort_role: 'student' | 'ta' | 'instructor';
	group_label: string | null;
	status: string;
	is_active: boolean;
	mfa_enabled: boolean;
	is_locked_out: boolean;
}

export interface BulkInviteResultRow {
	username: string;
	email: string;
	full_name: string;
	cohort_role: string;
	group_label: string | null;
	outcome: 'created' | 'enrolled_existing' | 'error';
	detail: string;
	temp_password?: string | null;
	invite_url?: string | null;
}

export interface BulkInviteResponse {
	cohort_id: number;
	cohort_code: string;
	dry_run: boolean;
	created_count: number;
	enrolled_existing_count: number;
	error_count: number;
	results: BulkInviteResultRow[];
	credentials_csv: string;
}

export interface CohortProgressItem {
	project_id: number;
	project_name: string;
	student_usernames: string[];
	group_label: string | null;
	well_count: number;
	calc_runs_count: number;
	completed_modules: string[];
	last_calc_at: string | null;
	is_locked: boolean;
	template_source_id: number | null;
	updated_at: string;
}

export interface AdminAuditLogEntry {
	log_id: number;
	user_id: number | null;
	username: string;
	action: string;
	table_name: string;
	record_id: string | null;
	timestamp: string;
	changes: Record<string, any>;
}

export interface AdminAuditLogsResponse {
	total: number;
	limit: number;
	offset: number;
	logs: AdminAuditLogEntry[];
}

export interface AdminLabHealth {
	active_users_15m: number;
	total_users: number;
	locked_out_users: number;
	total_projects: number;
	locked_projects: number;
	template_projects: number;
	active_cohorts: number;
	db_dialect: string;
	db_pool_size: number | null;
	db_pool_checked_out: number | null;
	db_pool_overflow: number | null;
	jobs_queue_depth: number;
	jobs_running: number;
	active_workers: string[];
	jobs_dir_bytes: number;
	parquet_cache_bytes: number;
	uploads_dir_bytes: number;
	generated_at: string;
}

async function adminRequest<T>(
	path: string,
	init: RequestInit = {},
	fallbackError = 'Admin API request failed'
): Promise<T> {
	const headers: Record<string, string> = {
		...authHeaders(),
		...((init.headers as Record<string, string>) || {})
	};
	if (init.body && !headers['Content-Type']) {
		headers['Content-Type'] = 'application/json';
	}
	const res = await fetch(`${API_BASE}${path}`, {
		credentials: 'include',
		...init,
		headers
	});
	if (!res.ok) {
		let msg = `${fallbackError} (HTTP ${res.status})`;
		try {
			const data = await res.json();
			if (typeof data?.detail === 'string' && data.detail.trim()) {
				msg = data.detail;
			} else if (typeof data?.title === 'string' && data.title.trim()) {
				msg = data.title;
			}
		} catch {
			// keep fallback
		}
		throw new Error(msg);
	}
	return res.json();
}

// --- Projects & Governance ---

export async function fetchAdminProjects(): Promise<AdminProjectSummary[]> {
	const res = await adminRequest<{ projects: AdminProjectSummary[] }>(
		'/api/v1/admin/projects',
		{ method: 'GET' },
		'Failed to load project governance inventory'
	);
	return res.projects || [];
}

export async function updateProjectGovernance(
	projectId: number,
	payload: {
		is_locked?: boolean;
		is_template?: boolean;
		owner_user_id?: number;
		clear_owner?: boolean;
		cohort_id?: number;
		clear_cohort?: boolean;
	}
): Promise<Record<string, any>> {
	return adminRequest(
		`/api/v1/admin/projects/${projectId}/governance`,
		{ method: 'PATCH', body: JSON.stringify(payload) },
		'Failed to update project governance'
	);
}

export async function resetProjectFromTemplate(
	projectId: number,
	templateProjectId?: number
): Promise<{ project_id: number; name: string; well_count: number; template_name: string }> {
	return adminRequest(
		`/api/v1/admin/projects/${projectId}/reset-from-template`,
		{
			method: 'POST',
			body: JSON.stringify(
				templateProjectId != null ? { template_project_id: templateProjectId } : {}
			)
		},
		'Failed to reset project from template'
	);
}

export async function fetchProjectMembers(projectId: number): Promise<ProjectMembersResponse> {
	return adminRequest(
		`/api/v1/projects/${projectId}/members`,
		{ method: 'GET' },
		'Failed to load project members'
	);
}

export async function bulkUpdateProjectMembers(
	projectId: number,
	assignments: Array<{ user_id: number; role: '' | 'viewer' | 'editor' | 'admin' }>
): Promise<{
	project_id: number;
	updated_count: number;
	removed_count: number;
	members: ProjectMemberItem[];
}> {
	return adminRequest(
		`/api/v1/projects/${projectId}/members/bulk`,
		{ method: 'POST', body: JSON.stringify({ assignments }) },
		'Failed to update project members'
	);
}

// --- User Security Actions ---

export async function adminRevokeUserSessions(userId: number): Promise<{ message: string }> {
	return adminRequest(
		`/api/v1/admin/users/${userId}/revoke-sessions`,
		{ method: 'POST' },
		'Failed to revoke user sessions'
	);
}

export async function adminRevokeUserInvite(userId: number): Promise<{ message: string }> {
	return adminRequest(
		`/api/v1/admin/users/${userId}/revoke-invite`,
		{ method: 'POST' },
		'Failed to revoke invitation'
	);
}

export async function adminUnlockUser(userId: number): Promise<{ message: string }> {
	return adminRequest(
		`/api/v1/admin/users/${userId}/unlock`,
		{ method: 'POST' },
		'Failed to unlock account'
	);
}

export async function adminCancelUserJobs(
	userId: number
): Promise<{ user_id: number; cancelled_count: number }> {
	return adminRequest(
		`/api/v1/admin/jobs/cancel-by-user/${userId}`,
		{ method: 'POST' },
		'Failed to cancel user jobs'
	);
}

// --- Workspace Settings & Banner ---

export async function fetchWorkspaceSettings(): Promise<WorkspaceSettings> {
	return adminRequest(
		'/api/v1/admin/settings',
		{ method: 'GET' },
		'Failed to load workspace settings'
	);
}

export async function updateWorkspaceSettings(
	payload: Partial<WorkspaceSettings> & { clear_announcement_banner?: boolean }
): Promise<WorkspaceSettings> {
	return adminRequest(
		'/api/v1/admin/settings',
		{ method: 'PATCH', body: JSON.stringify(payload) },
		'Failed to update workspace settings'
	);
}

export async function fetchWorkspaceBanner(): Promise<{
	announcement_banner: AnnouncementBannerConfig | null;
	ai_assistant_policy: 'enabled' | 'native_only' | 'disabled';
}> {
	return adminRequest(
		'/api/v1/workspace/banner',
		{ method: 'GET' },
		'Failed to load workspace banner'
	);
}

// --- Cohorts & University Lab Operations ---

export async function fetchCohorts(includeArchived = true): Promise<CohortSummary[]> {
	const res = await adminRequest<{ cohorts: CohortSummary[] }>(
		`/api/v1/admin/cohorts?include_archived=${includeArchived}`,
		{ method: 'GET' },
		'Failed to load cohorts'
	);
	return res.cohorts || [];
}

export async function createCohort(payload: {
	code: string;
	name: string;
	description?: string;
	mfa_policy?: 'inherit' | 'required' | 'optional';
	ai_policy?: 'inherit' | 'enabled' | 'native_only' | 'disabled';
	default_lock_at?: string | null;
	expires_at?: string | null;
}): Promise<CohortSummary> {
	return adminRequest(
		'/api/v1/admin/cohorts',
		{ method: 'POST', body: JSON.stringify(payload) },
		'Failed to create cohort'
	);
}

export async function updateCohort(
	cohortId: number,
	payload: Partial<{
		name: string;
		description: string;
		mfa_policy: 'inherit' | 'required' | 'optional';
		ai_policy: 'inherit' | 'enabled' | 'native_only' | 'disabled';
		default_lock_at: string | null;
		clear_default_lock_at: boolean;
		expires_at: string | null;
		clear_expires_at: boolean;
		is_archived: boolean;
	}>
): Promise<CohortSummary> {
	return adminRequest(
		`/api/v1/admin/cohorts/${cohortId}`,
		{ method: 'PATCH', body: JSON.stringify(payload) },
		'Failed to update cohort'
	);
}

export async function deleteCohort(cohortId: number): Promise<{ deleted: boolean }> {
	return adminRequest(
		`/api/v1/admin/cohorts/${cohortId}`,
		{ method: 'DELETE' },
		'Failed to delete cohort'
	);
}

export async function fetchCohortMembers(
	cohortId: number
): Promise<{ cohort: CohortSummary; members: CohortMemberItem[] }> {
	return adminRequest(
		`/api/v1/admin/cohorts/${cohortId}/members`,
		{ method: 'GET' },
		'Failed to load cohort members'
	);
}

export async function upsertCohortMembers(
	cohortId: number,
	members: Array<{ user_id: number; role: 'student' | 'ta' | 'instructor'; group_label?: string | null }>
): Promise<{ cohort: CohortSummary; members: CohortMemberItem[] }> {
	return adminRequest(
		`/api/v1/admin/cohorts/${cohortId}/members`,
		{ method: 'POST', body: JSON.stringify({ members }) },
		'Failed to enroll cohort members'
	);
}

export async function removeCohortMember(cohortId: number, userId: number): Promise<void> {
	await adminRequest(
		`/api/v1/admin/cohorts/${cohortId}/members/${userId}`,
		{ method: 'DELETE' },
		'Failed to remove cohort member'
	);
}

export async function bulkInviteCohort(
	cohortId: number,
	payload: { csv_text?: string; dry_run?: boolean; base_url?: string }
): Promise<BulkInviteResponse> {
	const baseUrl =
		payload.base_url ?? (typeof window !== 'undefined' ? window.location.origin : undefined);
	return adminRequest(
		`/api/v1/admin/cohorts/${cohortId}/bulk-invite`,
		{ method: 'POST', body: JSON.stringify({ ...payload, base_url: baseUrl }) },
		'Failed to bulk onboard cohort roster'
	);
}

export async function provisionCohortProjects(
	cohortId: number,
	payload: {
		template_project_id: number;
		mode: 'per_student' | 'per_group';
		name_prefix?: string;
		skip_existing?: boolean;
		async_mode?: boolean;
	}
): Promise<{
	cohort_id: number;
	mode: string;
	async_job?: Record<string, any> | null;
	created_count: number;
	skipped_count: number;
}> {
	return adminRequest(
		`/api/v1/admin/cohorts/${cohortId}/provision-projects`,
		{ method: 'POST', body: JSON.stringify(payload) },
		'Failed to provision cohort workspaces'
	);
}

export async function freezeCohortProjects(
	cohortId: number,
	freeze: boolean
): Promise<{ cohort_id: number; is_locked: boolean; affected_projects: number }> {
	return adminRequest(
		`/api/v1/admin/cohorts/${cohortId}/${freeze ? 'freeze' : 'unfreeze'}`,
		{ method: 'POST' },
		freeze ? 'Failed to freeze cohort projects' : 'Failed to unfreeze cohort projects'
	);
}

export async function archiveCohort(
	cohortId: number,
	opts: { freeze_projects: boolean; disable_students: boolean }
): Promise<{ frozen_projects: number; disabled_students: number }> {
	return adminRequest(
		`/api/v1/admin/cohorts/${cohortId}/archive`,
		{ method: 'POST', body: JSON.stringify(opts) },
		'Failed to archive cohort'
	);
}

export async function fetchCohortProgress(
	cohortId: number
): Promise<{ cohort: CohortSummary; items: CohortProgressItem[] }> {
	return adminRequest(
		`/api/v1/admin/cohorts/${cohortId}/progress`,
		{ method: 'GET' },
		'Failed to load cohort progress'
	);
}

export async function startCohortBatchExport(cohortId: number): Promise<Record<string, any>> {
	return adminRequest(
		`/api/v1/admin/cohorts/${cohortId}/batch-export`,
		{ method: 'POST' },
		'Failed to start cohort grading export'
	);
}

export async function triageCohortStudent(
	cohortId: number,
	userId: number,
	action: 'reset_mfa' | 'unlock' | 'reinvite'
): Promise<{ message: string; invitation?: Record<string, any> | null }> {
	const baseUrl = typeof window !== 'undefined' ? window.location.origin : undefined;
	return adminRequest(
		`/api/v1/admin/cohorts/${cohortId}/students/${userId}/triage`,
		{ method: 'POST', body: JSON.stringify({ action, base_url: baseUrl }) },
		'Failed to run student triage action'
	);
}

// --- Audit Log & Live Lab Health ---

export async function fetchFilteredAuditLogs(params: {
	actor?: string;
	project_id?: number | null;
	action?: string;
	outcome?: string;
	request_id?: string;
	limit?: number;
	offset?: number;
}): Promise<AdminAuditLogsResponse> {
	const qs = new URLSearchParams();
	if (params.actor?.trim()) qs.set('actor', params.actor.trim());
	if (params.project_id != null) qs.set('project_id', String(params.project_id));
	if (params.action?.trim()) qs.set('action', params.action.trim());
	if (params.outcome?.trim()) qs.set('outcome', params.outcome.trim());
	if (params.request_id?.trim()) qs.set('request_id', params.request_id.trim());
	if (params.limit != null) qs.set('limit', String(params.limit));
	if (params.offset != null) qs.set('offset', String(params.offset));
	const query = qs.toString() ? `?${qs.toString()}` : '';
	return adminRequest(
		`/api/v1/admin/audit-logs${query}`,
		{ method: 'GET' },
		'Failed to load audit logs'
	);
}

export async function downloadAuditLogsExport(
	fmt: 'csv' | 'json',
	params: {
		actor?: string;
		project_id?: number | null;
		action?: string;
		outcome?: string;
		request_id?: string;
	}
): Promise<void> {
	const qs = new URLSearchParams({ fmt });
	if (params.actor?.trim()) qs.set('actor', params.actor.trim());
	if (params.project_id != null) qs.set('project_id', String(params.project_id));
	if (params.action?.trim()) qs.set('action', params.action.trim());
	if (params.outcome?.trim()) qs.set('outcome', params.outcome.trim());
	if (params.request_id?.trim()) qs.set('request_id', params.request_id.trim());

	const res = await fetch(`${API_BASE}/api/v1/admin/audit-logs/export?${qs.toString()}`, {
		method: 'GET',
		credentials: 'include',
		headers: authHeaders()
	});
	if (!res.ok) {
		throw new Error(`Failed to export audit logs (HTTP ${res.status})`);
	}
	const blob = await res.blob();
	const url = URL.createObjectURL(blob);
	const a = document.createElement('a');
	a.href = url;
	a.download = `quick_pp_audit_logs.${fmt}`;
	document.body.appendChild(a);
	a.click();
	a.remove();
	URL.revokeObjectURL(url);
}

export async function fetchAdminLabHealth(): Promise<AdminLabHealth> {
	return adminRequest(
		'/api/v1/admin/health-summary',
		{ method: 'GET' },
		'Failed to load lab health summary'
	);
}
