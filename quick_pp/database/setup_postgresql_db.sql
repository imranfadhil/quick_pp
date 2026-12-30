-- =============================================================================
-- POSTGRESQL DATABASE SCHEMA FOR QUICK_PP APPLICATION
--
-- This script creates all the necessary tables and relationships
-- for a multi-project, multi-well application.
-- =============================================================================

-- Use a transaction to ensure atomicity and serialize concurrent Gunicorn worker init
BEGIN;
SELECT pg_advisory_xact_lock(718293);

-- -----------------------------------------------------------------------------
-- TABLE: users
-- Stores user authentication and identity info.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "users" (
    "user_id" SERIAL PRIMARY KEY,
    "username" VARCHAR(50) UNIQUE NOT NULL,
    "email" VARCHAR(255) UNIQUE NOT NULL,
    "hashed_password" VARCHAR(255) NOT NULL,
    "full_name" VARCHAR(255) DEFAULT '',
    "role" VARCHAR(50) NOT NULL DEFAULT 'user',
    "status" VARCHAR(50) NOT NULL DEFAULT 'FORCE_CHANGE_PASSWORD',
    "is_active" INTEGER NOT NULL DEFAULT 1,
    "mfa_enabled" INTEGER NOT NULL DEFAULT 0,
    "mfa_secret" VARCHAR(255),
    "invite_token" VARCHAR(255),
    "invite_expires_at" TEXT,
    "invited_by" INTEGER,
    "token_version" INTEGER NOT NULL DEFAULT 1,
    "expires_at" TEXT,
    "mfa_required" INTEGER,
    "failed_login_attempts" INTEGER NOT NULL DEFAULT 0,
    "locked_until" TEXT,
    "last_login_at" TEXT,
    "created_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- -----------------------------------------------------------------------------
-- TABLE: cohorts
-- Course sections or team cohorts for university lab governance.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "cohorts" (
    "cohort_id" SERIAL PRIMARY KEY,
    "code" VARCHAR(64) UNIQUE NOT NULL,
    "name" VARCHAR(255) NOT NULL,
    "description" TEXT,
    "mfa_policy" VARCHAR(32) NOT NULL DEFAULT 'inherit' CHECK (mfa_policy IN ('inherit', 'required', 'optional')),
    "ai_policy" VARCHAR(32) NOT NULL DEFAULT 'inherit' CHECK (ai_policy IN ('inherit', 'enabled', 'native_only', 'disabled')),
    "default_lock_at" TEXT,
    "expires_at" TEXT,
    "is_archived" INTEGER NOT NULL DEFAULT 0,
    "created_by" INTEGER REFERENCES "users"("user_id") ON DELETE SET NULL,
    "created_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- -----------------------------------------------------------------------------
-- TABLE: cohort_members
-- Links users to cohorts with student / ta / instructor roles.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "cohort_members" (
    "cohort_id" INTEGER NOT NULL REFERENCES "cohorts"("cohort_id") ON DELETE CASCADE,
    "user_id" INTEGER NOT NULL REFERENCES "users"("user_id") ON DELETE CASCADE,
    "role" VARCHAR(32) NOT NULL DEFAULT 'student' CHECK (role IN ('student', 'ta', 'instructor')),
    "group_label" VARCHAR(64),
    PRIMARY KEY ("cohort_id", "user_id")
);

-- -----------------------------------------------------------------------------
-- TABLE: workspace_settings
-- Multi-worker-safe workspace governance settings.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "workspace_settings" (
    "key" VARCHAR(100) PRIMARY KEY,
    "value" JSONB,
    "updated_by" INTEGER REFERENCES "users"("user_id") ON DELETE SET NULL,
    "updated_at" TEXT
);

-- -----------------------------------------------------------------------------
-- TABLE: projects
-- The main container for a collection of wells.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "projects" (
    "project_id" SERIAL PRIMARY KEY,
    "name" VARCHAR(255) NOT NULL,
    "description" TEXT,
    "created_by" INTEGER REFERENCES "users"("user_id") ON DELETE SET NULL,
    "is_template" INTEGER NOT NULL DEFAULT 0,
    "is_locked" INTEGER NOT NULL DEFAULT 0,
    "locked_at" TEXT,
    "locked_by" INTEGER REFERENCES "users"("user_id") ON DELETE SET NULL,
    "template_source_id" INTEGER REFERENCES "projects"("project_id") ON DELETE SET NULL,
    "cohort_id" INTEGER REFERENCES "cohorts"("cohort_id") ON DELETE SET NULL,
    "created_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "config_data" JSONB, -- Project-level settings (e.g. multi-well module parameters)
    "updated_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- -----------------------------------------------------------------------------
-- TABLE: project_members (Junction Table)
-- Links users to projects (many-to-many relationship) and defines their role.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "project_members" (
    "project_id" INTEGER NOT NULL REFERENCES "projects"("project_id") ON DELETE CASCADE,
    "user_id" INTEGER NOT NULL REFERENCES "users"("user_id") ON DELETE CASCADE,
    "role" VARCHAR(50) NOT NULL DEFAULT 'viewer' CHECK (role IN ('admin', 'editor', 'viewer')),
    PRIMARY KEY ("project_id", "user_id")
);

-- -----------------------------------------------------------------------------
-- TABLE: wells
-- The central well object, linked to one project.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "wells" (
    "well_id" SERIAL PRIMARY KEY,
    "project_id" INTEGER NOT NULL REFERENCES "projects"("project_id") ON DELETE CASCADE,
    "name" VARCHAR(255) NOT NULL,
    "uwi" VARCHAR(100) NOT NULL,
    "header_data" JSONB, -- Flexible JSONB for all messy LAS header info
    "config_data" JSONB, -- Use JSONB to store WellConfig
    "depth_uom" VARCHAR(50),
    "created_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE("project_id", "uwi")
);

-- -----------------------------------------------------------------------------
-- TABLE: curves (Metadata)
-- Stores the *metadata* for each curve, linked to one well.
-- The actual data points are in 'curve_data'.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "curves" (
    "curve_id" SERIAL PRIMARY KEY,
    "well_id" INTEGER NOT NULL REFERENCES "wells"("well_id") ON DELETE CASCADE,
    "mnemonic" VARCHAR(100) NOT NULL,
    "unit" VARCHAR(50),
    "description" TEXT,    
    "data_type" VARCHAR(50) NOT NULL DEFAULT 'numeric' CHECK (data_type IN ('numeric', 'text')),
    UNIQUE("well_id", "mnemonic")
);

-- -----------------------------------------------------------------------------
-- TABLE: curve_data (The "Long" Data Table)
-- Stores the actual data points for every curve.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "curve_data" (
    "curve_data_id" SERIAL PRIMARY KEY,
    "curve_id" INTEGER NOT NULL REFERENCES "curves"("curve_id") ON DELETE CASCADE,
    "depth" REAL NOT NULL,
    "value_numeric" REAL,
    "value_text" TEXT,
    UNIQUE("curve_id", "depth"),
    -- Ensure that for any row, either the numeric or the text value is populated, but not both.
    CHECK ((value_numeric IS NOT NULL AND value_text IS NULL) OR (value_numeric IS NULL AND value_text IS NOT NULL) OR (value_numeric IS NULL AND value_text IS NULL))
);

-- -----------------------------------------------------------------------------
-- TABLE: formation_tops
-- Stores discrete depth markers for formation tops.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "formation_tops" (
    "top_id" SERIAL PRIMARY KEY,
    "well_id" INTEGER NOT NULL REFERENCES "wells"("well_id") ON DELETE CASCADE,
    "name" VARCHAR(255) NOT NULL,
    "depth" REAL NOT NULL,
    "fault_block" VARCHAR(100),
    "pressure_system" VARCHAR(100),
    UNIQUE("well_id", "name", "depth")
);

-- -----------------------------------------------------------------------------
-- TABLE: fluid_systems
-- Project-level fluid properties per pressure system (joined to
-- formation_tops.pressure_system by name). All property columns are optional.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "fluid_systems" (
    "fluid_system_id" SERIAL PRIMARY KEY,
    "project_id" INTEGER NOT NULL REFERENCES "projects"("project_id") ON DELETE CASCADE,
    "name" VARCHAR(100) NOT NULL,
    "formation_water_salinity_ppm" REAL,
    "rw_ref" REAL,
    "rw_ref_temp_c" REAL,
    "salinity_source" VARCHAR(50),
    "oil_api" REAL,
    "gor_scf_stb" REAL,
    "gas_sg" REAL,
    UNIQUE("project_id", "name")
);

-- -----------------------------------------------------------------------------
-- TABLE: electrical_zones
-- Project-level electrical rock parameters (a, m_mode, m, n, provenance) per
-- stratigraphic zone (joined to formation_tops.name / ZONES). All fields optional.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "electrical_zones" (
    "electrical_zone_id" SERIAL PRIMARY KEY,
    "project_id" INTEGER NOT NULL REFERENCES "projects"("project_id") ON DELETE CASCADE,
    "zone_name" VARCHAR(255) NOT NULL,
    "a" REAL,
    "m_mode" VARCHAR(50),
    "m" REAL,
    "m_slope" REAL,
    "m_intercept" REAL,
    "n" REAL,
    "m_source" VARCHAR(50),
    "n_source" VARCHAR(50),
    "exponent_basis" VARCHAR(30),
    "wettability" VARCHAR(30),
    "net_stress_psi" REAL,
    "remarks" TEXT,
    UNIQUE("project_id", "zone_name")
);

-- -----------------------------------------------------------------------------
-- TABLE: fluid_contacts
-- Stores discrete depth markers for fluid contacts (e.g., OWC, GOC).
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "fluid_contacts" (
    "contact_id" SERIAL PRIMARY KEY,
    "well_id" INTEGER NOT NULL REFERENCES "wells"("well_id") ON DELETE CASCADE,
    "name" VARCHAR(100) NOT NULL,
    "depth" REAL NOT NULL,
    "zone" VARCHAR(255),
    "contact_type" VARCHAR(50),
    "fault_block" VARCHAR(100),
    "source" VARCHAR(100),
    "remarks" TEXT,
    UNIQUE("well_id", "name", "depth")
);

-- -----------------------------------------------------------------------------
-- TABLE: pressure_tests
-- Stores point pressure measurements.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "pressure_tests" (
    "test_id" SERIAL PRIMARY KEY,
    "well_id" INTEGER NOT NULL REFERENCES "wells"("well_id") ON DELETE CASCADE,
    "depth" REAL NOT NULL,
    "pressure" REAL NOT NULL,
    "pressure_uom" VARCHAR(50) DEFAULT 'psi',
    "mobility" REAL,
    "permeability" REAL,
    "temperature" REAL,
    "temperature_uom" VARCHAR(50) DEFAULT 'degC',
    "remarks" TEXT,
    "tvdss" REAL,
    "fluid_type" VARCHAR(20) DEFAULT 'UNASSIGNED',
    "test_quality" VARCHAR(20) DEFAULT 'VALID',
    "zone" VARCHAR(255),
    "qc_source" VARCHAR(20),
    "qc_reason" VARCHAR(255),
    UNIQUE("well_id", "depth", "pressure")
);

-- -----------------------------------------------------------------------------
-- TABLE: well_surveys
-- Stores directional survey points (MD, Inc, Azim).
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "well_surveys" (
    "survey_id" SERIAL PRIMARY KEY,
    "well_id" INTEGER NOT NULL REFERENCES "wells"("well_id") ON DELETE CASCADE,
    "md" REAL NOT NULL, -- Measured Depth
    "inc" REAL NOT NULL, -- Inclination
    "azim" REAL NOT NULL, -- Azimuth
    UNIQUE("well_id", "md")
);


-- -----------------------------------------------------------------------------
-- TABLE: perforations
-- Stores perforated intervals (name, top, bottom, description).
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "perforations" (
    "perf_id" SERIAL PRIMARY KEY,
    "well_id" INTEGER NOT NULL REFERENCES "wells"("well_id") ON DELETE CASCADE,
    "name" VARCHAR(255) NOT NULL,
    "top" REAL NOT NULL,
    "bottom" REAL NOT NULL,
    "description" TEXT,
    UNIQUE("well_id", "name", "top", "bottom")
);

-- -----------------------------------------------------------------------------
-- TABLE: mud_gas_peaks
-- Stores discrete mud-gas chromatograph peak or show intervals.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "mud_gas_peaks" (
    "peak_id" SERIAL PRIMARY KEY,
    "well_id" INTEGER NOT NULL REFERENCES "wells"("well_id") ON DELETE CASCADE,
    "name" VARCHAR(255),
    "depth" REAL NOT NULL,
    "depth_bottom" REAL,
    "tgas" REAL,
    "c1" REAL,
    "c2" REAL,
    "c3" REAL,
    "ic4" REAL,
    "nc4" REAL,
    "c4" REAL,
    "ic5" REAL,
    "nc5" REAL,
    "c5" REAL,
    "remarks" TEXT
);

-- -----------------------------------------------------------------------------
-- TABLE: hole_sections
-- Stores wellbore hole sections & mud program intervals.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "hole_sections" (
    "section_id" SERIAL PRIMARY KEY,
    "well_id" INTEGER NOT NULL REFERENCES "wells"("well_id") ON DELETE CASCADE,
    "name" VARCHAR(255) NOT NULL,
    "top" REAL NOT NULL,
    "bottom" REAL NOT NULL,
    "bit_size" REAL,
    "mud_type" VARCHAR(20) DEFAULT 'WBM',
    "mud_weight" REAL,
    "mud_salinity" REAL,
    "rmf" REAL,
    "rmf_temp" REAL,
    "bht" REAL,
    "bht_depth" REAL,
    "rm" REAL,
    "rm_temp" REAL,
    "rmc" REAL,
    "rmc_temp" REAL,
    "filtrate_density" REAL,
    "kcl_pct" REAL,
    "barite" BOOLEAN,
    UNIQUE("well_id", "name", "top", "bottom")
);

-- -----------------------------------------------------------------------------
-- TABLE: core_samples
-- Represents a physical core plug taken from a well.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "core_samples" (
    "sample_id" SERIAL PRIMARY KEY,
    "well_id" INTEGER NOT NULL REFERENCES "wells"("well_id") ON DELETE CASCADE,
    "sample_name" VARCHAR(100) NOT NULL,
    "depth" REAL NOT NULL,
    "facies" TEXT,
    "description" TEXT,
    "remark" TEXT,
    UNIQUE("well_id", "sample_name", "depth")
);

-- -----------------------------------------------------------------------------
-- TABLE: core_measurements
-- Stores single-value measurements for a core sample (e.g., porosity).
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "core_measurements" (
    "measurement_id" SERIAL PRIMARY KEY,
    "sample_id" INTEGER NOT NULL REFERENCES "core_samples"("sample_id") ON DELETE CASCADE,
    "property_name" VARCHAR(100) NOT NULL,
    "value" REAL NOT NULL,
    "unit" VARCHAR(50),
    UNIQUE("sample_id", "property_name")
);

-- -----------------------------------------------------------------------------
-- TABLE: relative_permeability
-- Stores relative permeability data series for a core sample.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "relative_permeability" (
    "relperm_id" SERIAL PRIMARY KEY,
    "sample_id" INTEGER NOT NULL REFERENCES "core_samples"("sample_id") ON DELETE CASCADE,
    "fluid_system" VARCHAR(30) NOT NULL DEFAULT 'water_oil',
    "saturation" REAL NOT NULL,
    "kr" REAL NOT NULL,
    "phase" VARCHAR(50) NOT NULL,
    "process" VARCHAR(50) NOT NULL DEFAULT 'drainage',
    "method" VARCHAR(50),
    UNIQUE("sample_id", "fluid_system", "phase", "saturation", "process")
);

-- -----------------------------------------------------------------------------
-- TABLE: relperm_conditions
-- Per-plug test conditions and wettability for measured relative permeability.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "relperm_conditions" (
    "condition_id" SERIAL PRIMARY KEY,
    "sample_id" INTEGER NOT NULL REFERENCES "core_samples"("sample_id") ON DELETE CASCADE,
    "fluid_system" VARCHAR(30) NOT NULL DEFAULT 'water_oil',
    "base_perm_md" REAL,
    "base_perm_type" VARCHAR(50),
    "mu_w_cp" REAL,
    "mu_o_cp" REAL,
    "mu_g_cp" REAL,
    "swc_test" REAL,
    "temperature_c" REAL,
    "net_stress_psi" REAL,
    "amott_index" REAL,
    "usbm_index" REAL,
    "wettability" VARCHAR(50),
    "remarks" TEXT,
    UNIQUE("sample_id", "fluid_system")
);

-- -----------------------------------------------------------------------------
-- TABLE: capillary_pressure
-- Stores capillary pressure data series for a core sample.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "capillary_pressure" (
    "pc_id" SERIAL PRIMARY KEY,
    "sample_id" INTEGER NOT NULL REFERENCES "core_samples"("sample_id") ON DELETE CASCADE,
    "saturation" REAL NOT NULL,
    "pressure" REAL NOT NULL,
    "experiment_type" VARCHAR(50),
    "cycle" VARCHAR(50) NOT NULL DEFAULT 'drainage' CHECK (cycle IN ('drainage', 'imbibition')),
    UNIQUE("sample_id", "pressure", "saturation", "experiment_type", "cycle")
);

-- -----------------------------------------------------------------------------
-- TABLE: audit_log
-- Records all changes.
-- !! IMPORTANT: Your application MUST write to this table manually.
-- !! Triggers were removed as SQLite cannot get the 'user_id'.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS "audit_log" (
    "log_id" SERIAL PRIMARY KEY,
    "user_id" INTEGER REFERENCES "users"("user_id") ON DELETE SET NULL,
    "action" VARCHAR(10) NOT NULL, -- 'INSERT', 'UPDATE', 'DELETE'
    "table_name" VARCHAR(100) NOT NULL,
    "record_id" TEXT,
    "timestamp" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "changes" JSONB -- Stores old and new values: {"old": {...}, "new": {...}}
);

-- -----------------------------------------------------------------------------
-- INDEXES
-- Speed up common queries.
-- -----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS "idx_wells_project_id" ON "wells" ("project_id");
CREATE INDEX IF NOT EXISTS "idx_wells_project_name" ON "wells" ("project_id", "name");
CREATE INDEX IF NOT EXISTS "idx_projects_created_by" ON "projects" ("created_by");
CREATE INDEX IF NOT EXISTS "idx_users_lower_username" ON "users" (LOWER("username"));
CREATE INDEX IF NOT EXISTS "idx_users_lower_email" ON "users" (LOWER("email"));
CREATE INDEX IF NOT EXISTS "idx_curves_well_id" ON "curves" ("well_id");
CREATE INDEX IF NOT EXISTS "idx_project_members_user_id" ON "project_members" ("user_id");
CREATE INDEX IF NOT EXISTS "idx_formation_tops_well_id" ON "formation_tops" ("well_id");
CREATE INDEX IF NOT EXISTS "idx_fluid_contacts_well_id" ON "fluid_contacts" ("well_id");
CREATE INDEX IF NOT EXISTS "idx_fluid_systems_project_id" ON "fluid_systems" ("project_id");
CREATE INDEX IF NOT EXISTS "idx_electrical_zones_project_id" ON "electrical_zones" ("project_id");
CREATE INDEX IF NOT EXISTS "idx_pressure_tests_well_id" ON "pressure_tests" ("well_id");
CREATE INDEX IF NOT EXISTS "idx_well_surveys_well_id" ON "well_surveys" ("well_id");
CREATE INDEX IF NOT EXISTS "idx_perforations_well_id" ON "perforations" ("well_id");
CREATE INDEX IF NOT EXISTS "idx_mud_gas_peaks_well_id" ON "mud_gas_peaks" ("well_id");
CREATE INDEX IF NOT EXISTS "idx_hole_sections_well_id" ON "hole_sections" ("well_id");
CREATE INDEX IF NOT EXISTS "idx_core_samples_well_id" ON "core_samples" ("well_id");
CREATE INDEX IF NOT EXISTS "idx_core_measurements_sample_id" ON "core_measurements" ("sample_id");
CREATE INDEX IF NOT EXISTS "idx_relative_permeability_sample_id" ON "relative_permeability" ("sample_id");
CREATE INDEX IF NOT EXISTS "idx_capillary_pressure_sample_id" ON "capillary_pressure" ("sample_id");

-- Note: 'curve_data' already has UNIQUE("curve_id", "depth") which covers both
-- ("curve_id") prefix scans and ("curve_id", "depth") range scans; avoid duplicate B-trees.

-- Indexes for the 'audit_log' table
CREATE INDEX IF NOT EXISTS "idx_audit_log_user_table" ON "audit_log" ("user_id", "table_name");
CREATE INDEX IF NOT EXISTS "idx_audit_log_record_id" ON "audit_log" ("record_id");
CREATE INDEX IF NOT EXISTS "idx_audit_log_timestamp" ON "audit_log" ("timestamp");

-- =============================================================================
-- AUTOMATION: TRIGGERS
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FUNCTION: update_updated_at_column
-- This function is called by triggers to set the 'updated_at' field.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
        NEW.updated_at = now();
        RETURN NEW;
END;
$$ language 'plpgsql';

-- -----------------------------------------------------------------------------
-- TRIGGER 1: Auto-update the 'updated_at' timestamp for 'projects'
-- -----------------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_trigger WHERE tgname = 'trg_set_projects_timestamp'
    ) THEN
        EXECUTE 'CREATE TRIGGER trg_set_projects_timestamp
            BEFORE UPDATE ON projects
            FOR EACH ROW
            EXECUTE FUNCTION update_updated_at_column();';
    END IF;
END
$$;

-- -----------------------------------------------------------------------------
-- TRIGGER 2: Auto-update the 'updated_at' timestamp for 'wells'
-- -----------------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_trigger WHERE tgname = 'trg_set_wells_timestamp'
    ) THEN
        EXECUTE 'CREATE TRIGGER trg_set_wells_timestamp
            BEFORE UPDATE ON wells
            FOR EACH ROW
            EXECUTE FUNCTION update_updated_at_column();';
    END IF;
END
$$;

COMMIT;
