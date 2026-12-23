from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    REAL,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, declarative_base, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[Optional[str]] = mapped_column(String(255), default="")
    role: Mapped[str] = mapped_column(String(50), nullable=False, default="user")
    status: Mapped[str] = mapped_column(
        String(50), nullable=False, default="FORCE_CHANGE_PASSWORD"
    )
    is_active: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    mfa_enabled: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    mfa_secret: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    invite_token: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    invite_expires_at: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    invited_by: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    token_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    expires_at: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    mfa_required: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    failed_login_attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    locked_until: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    last_login_at: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        Text, default=datetime.now, nullable=False
    )

    projects: Mapped[List["Project"]] = relationship(
        "Project",
        back_populates="creator",
        foreign_keys="[Project.created_by]",
    )
    project_memberships: Mapped[List["ProjectMember"]] = relationship(
        "ProjectMember",
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    cohort_memberships: Mapped[List["CohortMember"]] = relationship(
        "CohortMember",
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    audit_logs: Mapped[List["AuditLog"]] = relationship(
        "AuditLog", back_populates="user"
    )

    def __repr__(self):
        return f"<User(user_id={self.user_id}, username='{self.username}')>"


class Project(Base):
    __tablename__ = "projects"

    project_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    # Project-level settings, e.g. multi-well module parameters keyed by zone selection.
    # Deferred so regular project queries never touch the column (safe on un-migrated DBs).
    config_data: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        "config_data", JSON, deferred=True
    )
    description: Mapped[Optional[str]] = mapped_column(Text)
    created_by: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.user_id", ondelete="SET NULL")
    )
    is_template: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_locked: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    locked_at: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    locked_by: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True
    )
    template_source_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("projects.project_id", ondelete="SET NULL"), nullable=True
    )
    cohort_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("cohorts.cohort_id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        Text, default=datetime.now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        Text, default=datetime.now, onupdate=datetime.now, nullable=False
    )

    creator: Mapped[Optional["User"]] = relationship(
        "User",
        back_populates="projects",
        foreign_keys=[created_by],
    )
    cohort: Mapped[Optional["Cohort"]] = relationship(
        "Cohort",
        back_populates="projects",
        foreign_keys=[cohort_id],
    )
    members: Mapped[List["ProjectMember"]] = relationship(
        "ProjectMember",
        back_populates="project",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    wells: Mapped[List["Well"]] = relationship(
        "Well",
        back_populates="project",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    fluid_systems: Mapped[List["FluidSystem"]] = relationship(
        "FluidSystem",
        back_populates="project",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    electrical_zones: Mapped[List["ElectricalZone"]] = relationship(
        "ElectricalZone",
        back_populates="project",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self):
        return f"<Project(project_id={self.project_id}, name='{self.name}')>"


class ProjectMember(Base):
    __tablename__ = "project_members"

    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.project_id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.user_id", ondelete="CASCADE"), primary_key=True
    )
    role: Mapped[str] = mapped_column(String(50), nullable=False, default="viewer")

    __table_args__ = (
        CheckConstraint(role.in_(["admin", "editor", "viewer"]), name="role_check"),
    )

    project: Mapped["Project"] = relationship("Project", back_populates="members")
    user: Mapped["User"] = relationship("User", back_populates="project_memberships")

    def __repr__(self):
        return f"<ProjectMember(project_id={self.project_id}, user_id={self.user_id}, role='{self.role}')>"


class Cohort(Base):
    """Course section or team cohort grouping students, TAs, instructors, and lab policies."""

    __tablename__ = "cohorts"

    cohort_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    mfa_policy: Mapped[str] = mapped_column(
        String(32), nullable=False, default="inherit"
    )  # inherit | required | optional
    ai_policy: Mapped[str] = mapped_column(
        String(32), nullable=False, default="inherit"
    )  # inherit | enabled | native_only | disabled
    default_lock_at: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    expires_at: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_archived: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_by: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        Text, default=datetime.now, nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            mfa_policy.in_(["inherit", "required", "optional"]),
            name="cohort_mfa_policy_check",
        ),
        CheckConstraint(
            ai_policy.in_(["inherit", "enabled", "native_only", "disabled"]),
            name="cohort_ai_policy_check",
        ),
    )

    members: Mapped[List["CohortMember"]] = relationship(
        "CohortMember",
        back_populates="cohort",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    projects: Mapped[List["Project"]] = relationship(
        "Project",
        back_populates="cohort",
        foreign_keys="[Project.cohort_id]",
    )

    def __repr__(self):
        return f"<Cohort(cohort_id={self.cohort_id}, code='{self.code}')>"


class CohortMember(Base):
    """Membership linking a user to a cohort with a scoped lab role and optional group label."""

    __tablename__ = "cohort_members"

    cohort_id: Mapped[int] = mapped_column(
        ForeignKey("cohorts.cohort_id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.user_id", ondelete="CASCADE"), primary_key=True
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="student")
    group_label: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    __table_args__ = (
        CheckConstraint(
            role.in_(["student", "ta", "instructor"]),
            name="cohort_member_role_check",
        ),
    )

    cohort: Mapped["Cohort"] = relationship("Cohort", back_populates="members")
    user: Mapped["User"] = relationship("User", back_populates="cohort_memberships")

    def __repr__(self):
        return (
            f"<CohortMember(cohort_id={self.cohort_id}, "
            f"user_id={self.user_id}, role='{self.role}')>"
        )


class WorkspaceSetting(Base):
    """Persisted multi-worker-safe workspace governance & lab configuration key-value store."""

    __tablename__ = "workspace_settings"

    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    updated_by: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True
    )
    updated_at: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    def __repr__(self):
        return f"<WorkspaceSetting(key='{self.key}')>"


class Well(Base):
    __tablename__ = "wells"

    well_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.project_id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    uwi: Mapped[str] = mapped_column(String(100), nullable=False)
    depth_uom: Mapped[Optional[str]] = mapped_column(String(50))

    header_data: Mapped[Optional[Dict[str, Any]]] = mapped_column("header_data", JSON)
    config_data: Mapped[Optional[Dict[str, Any]]] = mapped_column("config_data", JSON)

    created_at: Mapped[datetime] = mapped_column(
        Text, default=datetime.now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        Text, default=datetime.now, onupdate=datetime.now
    )

    project: Mapped["Project"] = relationship("Project", back_populates="wells")
    curves: Mapped[List["Curve"]] = relationship(
        "Curve",
        back_populates="well",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    formation_tops: Mapped[List["FormationTop"]] = relationship(
        "FormationTop",
        back_populates="well",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    fluid_contacts: Mapped[List["FluidContact"]] = relationship(
        "FluidContact",
        back_populates="well",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    pressure_tests: Mapped[List["PressureTest"]] = relationship(
        "PressureTest",
        back_populates="well",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    core_samples: Mapped[List["CoreSample"]] = relationship(
        "CoreSample",
        back_populates="well",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    survey_points: Mapped[List["WellSurvey"]] = relationship(
        "WellSurvey",
        back_populates="well",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self):
        return f"<Well(well_id={self.well_id}, name='{self.name}', uwi='{self.uwi}')>"

    perforations: Mapped[List["Perforation"]] = relationship(
        "Perforation",
        back_populates="well",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    hole_sections: Mapped[List["HoleSection"]] = relationship(
        "HoleSection",
        back_populates="well",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    mud_gas_peaks: Mapped[List["MudGasPeak"]] = relationship(
        "MudGasPeak",
        back_populates="well",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    __table_args__ = (UniqueConstraint("project_id", "uwi", name="uq_project_id_uwi"),)


# Interval and Point Data Models
class FormationTop(Base):
    __tablename__ = "formation_tops"

    top_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    well_id: Mapped[int] = mapped_column(
        ForeignKey("wells.well_id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    depth: Mapped[float] = mapped_column(REAL, nullable=False)
    fault_block: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    pressure_system: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    well: Mapped["Well"] = relationship("Well", back_populates="formation_tops")

    __table_args__ = (
        UniqueConstraint("well_id", "name", "depth", name="uq_well_id_top_name_depth"),
    )

    def __repr__(self):
        return (
            f"<FormationTop(top_id={self.top_id}, well_id={self.well_id}, "
            f"name='{self.name}', depth={self.depth}, "
            f"fault_block='{self.fault_block}', pressure_system='{self.pressure_system}')>"
        )


class FluidSystem(Base):
    """Project-level fluid properties for one pressure system (joined to
    ``formation_tops.pressure_system`` by name). All property fields are optional;
    blank means "use defaults"."""

    __tablename__ = "fluid_systems"

    fluid_system_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.project_id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    formation_water_salinity_ppm: Mapped[Optional[float]] = mapped_column(
        REAL, nullable=True
    )
    rw_ref: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    rw_ref_temp_c: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    salinity_source: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    oil_api: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    gor_scf_stb: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    gas_sg: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)

    project: Mapped["Project"] = relationship("Project", back_populates="fluid_systems")

    __table_args__ = (
        UniqueConstraint("project_id", "name", name="uq_project_id_fluid_system_name"),
    )

    def __repr__(self):
        return (
            f"<FluidSystem(id={self.fluid_system_id}, project_id={self.project_id}, "
            f"name='{self.name}')>"
        )


class ElectricalZone(Base):
    """Project-level Archie / shaly-sand electrical parameters per stratigraphic zone
    (joined to ``formation_tops.name`` / ``ZONES`` by case-insensitive name). All property
    fields are optional; blank fields fall back to well/request defaults or correlations."""

    __tablename__ = "electrical_zones"

    electrical_zone_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.project_id", ondelete="CASCADE"), nullable=False
    )
    zone_name: Mapped[str] = mapped_column(String(255), nullable=False)
    a: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    m_mode: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    m: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    m_slope: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    m_intercept: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    n: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    m_source: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    n_source: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    exponent_basis: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    wettability: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    net_stress_psi: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    remarks: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    project: Mapped["Project"] = relationship(
        "Project", back_populates="electrical_zones"
    )

    __table_args__ = (
        UniqueConstraint(
            "project_id", "zone_name", name="uq_project_id_electrical_zone_name"
        ),
    )

    def __repr__(self):
        return (
            f"<ElectricalZone(id={self.electrical_zone_id}, project_id={self.project_id}, "
            f"zone_name='{self.zone_name}', m_mode='{self.m_mode}', m={self.m}, n={self.n})>"
        )


class FluidContact(Base):
    __tablename__ = "fluid_contacts"

    contact_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    well_id: Mapped[int] = mapped_column(
        ForeignKey("wells.well_id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    depth: Mapped[float] = mapped_column(
        REAL, nullable=False
    )  # MDDF (measured depth from datum)
    tvdss: Mapped[Optional[float]] = mapped_column(
        REAL, nullable=True
    )  # True Vertical Depth Sub-Sea (m)
    zone: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    contact_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    fault_block: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    source: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    remarks: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    well: Mapped["Well"] = relationship("Well", back_populates="fluid_contacts")

    __table_args__ = (
        UniqueConstraint(
            "well_id", "name", "depth", name="uq_well_id_contact_name_depth"
        ),
    )

    def __repr__(self):
        return (
            f"<FluidContact(contact_id={self.contact_id}, name='{self.name}', "
            f"depth={self.depth}, zone='{self.zone}', contact_type='{self.contact_type}')>"
        )


class PressureTest(Base):
    __tablename__ = "pressure_tests"

    test_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    well_id: Mapped[int] = mapped_column(
        ForeignKey("wells.well_id", ondelete="CASCADE"), nullable=False
    )
    depth: Mapped[float] = mapped_column(REAL, nullable=False)
    pressure: Mapped[float] = mapped_column(REAL, nullable=False)
    pressure_uom: Mapped[str] = mapped_column(String(50), default="psi")
    # Formation pressure testing (MDT/RFT/RCI) attributes
    mobility: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)  # mD/cP
    permeability: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)  # mD
    temperature: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    temperature_uom: Mapped[Optional[str]] = mapped_column(
        String(50), default="degC", nullable=True
    )
    remarks: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # FPT interpretation attributes (fluid gradient & contact analysis)
    tvdss: Mapped[Optional[float]] = mapped_column(
        REAL, nullable=True
    )  # Optional user-supplied TVDSS override (m); computed from survey/TVD when null
    fluid_type: Mapped[Optional[str]] = mapped_column(
        String(20), default="UNASSIGNED", nullable=True
    )  # GAS | OIL | WATER | UNASSIGNED
    test_quality: Mapped[Optional[str]] = mapped_column(
        String(20), default="VALID", nullable=True
    )  # VALID | TIGHT | SUPERCHARGED | LOST_SEAL | EXCLUDED
    zone: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    # QC provenance: 'remark' / 'rule' = auto-applied and awaiting review, 'manual' = user decision
    qc_source: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    qc_reason: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    well: Mapped["Well"] = relationship("Well", back_populates="pressure_tests")

    __table_args__ = (
        UniqueConstraint(
            "well_id", "depth", "pressure", name="uq_well_id_pressure_depth_pressure"
        ),
    )

    def __repr__(self):
        return f"<PressureTest(test_id={self.test_id}, depth={self.depth}, pressure={self.pressure} {self.pressure_uom})>"


# Optional DST / well-test columns on `perforations` (name, SQL type, is_text).
PERFORATION_TEST_COLUMNS = [
    ("test_type", "VARCHAR(30)", True),
    ("test_date", "VARCHAR(20)", True),
    ("test_quality", "VARCHAR(20)", True),
    ("fluid_type", "VARCHAR(20)", True),
    ("q_oil", "REAL", False),
    ("q_gas", "REAL", False),
    ("q_water", "REAL", False),
    ("pwf", "REAL", False),
    ("p_avg", "REAL", False),
    ("viscosity", "REAL", False),
    ("fvf", "REAL", False),
    ("rw", "REAL", False),
    ("re", "REAL", False),
    ("skin", "REAL", False),
    ("kh_reported", "REAL", False),
    ("k_reported", "REAL", False),
    ("h_reported", "REAL", False),
]


class Perforation(Base):
    __tablename__ = "perforations"

    perf_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    well_id: Mapped[int] = mapped_column(
        ForeignKey("wells.well_id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    top: Mapped[float] = mapped_column(REAL, nullable=False)
    bottom: Mapped[float] = mapped_column(REAL, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)

    # Optional well-test (DST / production test) attributes. Fixed units:
    # rates stb/d (oil, water) and Mscf/d (gas); pressures psi; viscosity cP;
    # fvf rb/stb; rw, re, h in m; kh in mD.m; k in mD.
    test_type: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    test_date: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    test_quality: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    fluid_type: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    q_oil: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    q_gas: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    q_water: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    pwf: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    p_avg: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    viscosity: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    fvf: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    rw: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    re: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    skin: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    kh_reported: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    k_reported: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    h_reported: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)

    well: Mapped["Well"] = relationship("Well", back_populates="perforations")

    __table_args__ = (
        UniqueConstraint("well_id", "name", "top", "bottom", name="uq_well_id_perf"),
    )

    def __repr__(self):
        return f"<Perforation(perf_id={self.perf_id}, well_id={self.well_id}, name='{self.name}', top={self.top}, bottom={self.bottom})>"


class MudGasPeak(Base):
    """Discrete mud-gas chromatograph peak or show interval (e.g. transcribed from PDF mud logs)."""

    __tablename__ = "mud_gas_peaks"

    peak_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    well_id: Mapped[int] = mapped_column(
        ForeignKey("wells.well_id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    depth: Mapped[float] = mapped_column(REAL, nullable=False)
    depth_bottom: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    tgas: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    c1: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    c2: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    c3: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    ic4: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    nc4: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    c4: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    ic5: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    nc5: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    c5: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)
    remarks: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    well: Mapped["Well"] = relationship("Well", back_populates="mud_gas_peaks")

    def __repr__(self):
        return (
            f"<MudGasPeak(peak_id={self.peak_id}, well_id={self.well_id}, "
            f"name='{self.name}', depth={self.depth}, c1={self.c1})>"
        )


class HoleSection(Base):
    __tablename__ = "hole_sections"

    section_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    well_id: Mapped[int] = mapped_column(
        ForeignKey("wells.well_id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    top: Mapped[float] = mapped_column(REAL, nullable=False)
    bottom: Mapped[float] = mapped_column(REAL, nullable=False)
    bit_size: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)  # inches
    mud_type: Mapped[Optional[str]] = mapped_column(
        String(20), default="WBM", nullable=True
    )  # WBM | OBM | SBM
    mud_weight: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)  # ppg
    mud_salinity: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)  # ppm
    rmf: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)  # ohm.m
    rmf_temp: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)  # degC
    bht: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)  # degC
    bht_depth: Mapped[Optional[float]] = mapped_column(
        REAL, nullable=True
    )  # MD (log depth unit)
    rm: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)  # ohm.m
    rm_temp: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)  # degC
    rmc: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)  # ohm.m
    rmc_temp: Mapped[Optional[float]] = mapped_column(REAL, nullable=True)  # degC
    filtrate_density: Mapped[Optional[float]] = mapped_column(
        REAL, nullable=True
    )  # g/cc (OBM/SBM base oil or WBM override)
    kcl_pct: Mapped[Optional[float]] = mapped_column(
        REAL, nullable=True
    )  # % KCl / potassium in mud
    barite: Mapped[Optional[bool]] = mapped_column(
        Boolean, nullable=True
    )  # barite-weighted mud flag

    well: Mapped["Well"] = relationship("Well", back_populates="hole_sections")

    __table_args__ = (
        UniqueConstraint(
            "well_id", "name", "top", "bottom", name="uq_well_id_hole_section"
        ),
    )

    def __repr__(self):
        return (
            f"<HoleSection(section_id={self.section_id}, well_id={self.well_id}, "
            f"name='{self.name}', top={self.top}, bottom={self.bottom}, bit_size={self.bit_size})>"
        )


class Curve(Base):
    __tablename__ = "curves"

    curve_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    well_id: Mapped[int] = mapped_column(
        ForeignKey("wells.well_id", ondelete="CASCADE"), nullable=False
    )
    mnemonic: Mapped[str] = mapped_column(String(100), nullable=False)
    unit: Mapped[Optional[str]] = mapped_column(String(50))
    description: Mapped[Optional[str]] = mapped_column(Text)
    data_type: Mapped[str] = mapped_column(
        String(50), nullable=False, default="numeric"
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    last_calc_run_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    content_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    is_stale: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    updated_at_utc: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, default=_utcnow
    )

    __table_args__ = (
        UniqueConstraint("well_id", "mnemonic", name="uq_well_id_mnemonic"),
        CheckConstraint(data_type.in_(["numeric", "text"]), name="data_type_check"),
    )

    well: Mapped["Well"] = relationship("Well", back_populates="curves")
    data: Mapped[List["CurveData"]] = relationship(
        "CurveData",
        back_populates="curve",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self):
        return f"<Curve(curve_id={self.curve_id}, well_id={self.well_id}, mnemonic='{self.mnemonic}')>"


class CurveData(Base):
    __tablename__ = "curve_data"

    curve_data_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    curve_id: Mapped[int] = mapped_column(
        ForeignKey("curves.curve_id", ondelete="CASCADE"), nullable=False
    )
    depth: Mapped[float] = mapped_column(REAL, nullable=False)
    value_numeric: Mapped[Optional[float]] = mapped_column(REAL)
    value_text: Mapped[Optional[str]] = mapped_column(Text)

    __table_args__ = (
        UniqueConstraint("curve_id", "depth", name="uq_curve_id_depth"),
        CheckConstraint(
            "(value_numeric IS NOT NULL AND value_text IS NULL) OR "
            "(value_numeric IS NULL AND value_text IS NOT NULL) OR "
            "(value_numeric IS NULL AND value_text IS NULL)",
            name="check_one_value_is_null",
        ),
    )

    curve: Mapped["Curve"] = relationship("Curve", back_populates="data")

    def __repr__(self):
        return (
            f"<CurveData(curve_id={self.curve_id}, depth={self.depth}, "
            f"num={self.value_numeric}, txt='{self.value_text}')>"
        )


class CoreSample(Base):
    __tablename__ = "core_samples"

    sample_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    well_id: Mapped[int] = mapped_column(
        ForeignKey("wells.well_id", ondelete="CASCADE"), nullable=False
    )
    sample_name: Mapped[str] = mapped_column(String(100), nullable=False)
    depth: Mapped[float] = mapped_column(REAL, nullable=False)
    facies: Mapped[Optional[str]] = mapped_column(Text)
    drying_method: Mapped[Optional[str]] = mapped_column(Text)
    description: Mapped[Optional[str]] = mapped_column(Text)
    remark: Mapped[Optional[str]] = mapped_column(Text)

    well: Mapped["Well"] = relationship("Well", back_populates="core_samples")
    measurements: Mapped[List["CoreMeasurement"]] = relationship(
        "CoreMeasurement",
        back_populates="sample",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    relperm_data: Mapped[List["RelativePermeability"]] = relationship(
        "RelativePermeability",
        back_populates="sample",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    capillary_pressure_data: Mapped[List["CapillaryPressure"]] = relationship(
        "CapillaryPressure",
        back_populates="sample",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    relperm_conditions: Mapped[List["RelpermConditions"]] = relationship(
        "RelpermConditions",
        back_populates="sample",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    __table_args__ = (
        UniqueConstraint(
            "well_id", "sample_name", "depth", name="uq_well_id_sample_name_depth"
        ),
    )

    def __repr__(self):
        return f"<CoreSample(sample_id={self.sample_id}, name='{self.sample_name}', depth={self.depth})>"


class CoreMeasurement(Base):
    __tablename__ = "core_measurements"

    measurement_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    sample_id: Mapped[int] = mapped_column(
        ForeignKey("core_samples.sample_id", ondelete="CASCADE"), nullable=False
    )
    property_name: Mapped[str] = mapped_column(String(100), nullable=False)
    value: Mapped[float] = mapped_column(REAL, nullable=False)
    unit: Mapped[Optional[str]] = mapped_column(String(50))

    sample: Mapped["CoreSample"] = relationship(
        "CoreSample", back_populates="measurements"
    )

    __table_args__ = (
        UniqueConstraint(
            "sample_id", "property_name", name="uq_sample_id_property_name"
        ),
    )

    def __repr__(self):
        return f"<CoreMeasurement(property='{self.property_name}', value={self.value})>"


class RelativePermeability(Base):
    __tablename__ = "relative_permeability"

    relperm_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    sample_id: Mapped[int] = mapped_column(
        ForeignKey("core_samples.sample_id", ondelete="CASCADE"), nullable=False
    )
    fluid_system: Mapped[str] = mapped_column(
        String(30), nullable=False, default="water_oil"
    )  # 'water_oil', 'gas_oil', 'gas_water'
    saturation: Mapped[float] = mapped_column(REAL, nullable=False)
    kr: Mapped[float] = mapped_column(REAL, nullable=False)  # Relative Permeability
    phase: Mapped[str] = mapped_column(
        String(50), nullable=False
    )  # e.g., 'oil', 'water', 'gas'
    process: Mapped[Optional[str]] = mapped_column(
        String(50), default="drainage"
    )  # 'drainage' or 'imbibition'
    method: Mapped[Optional[str]] = mapped_column(
        String(50)
    )  # e.g., 'steady_state', 'unsteady_state', 'centrifuge'

    sample: Mapped["CoreSample"] = relationship(
        "CoreSample", back_populates="relperm_data"
    )

    __table_args__ = (
        UniqueConstraint(
            "sample_id",
            "fluid_system",
            "phase",
            "saturation",
            "process",
            name="uq_relperm_point",
        ),
    )

    def __repr__(self):
        return f"<RelativePermeability(sample_id={self.sample_id}, fs='{self.fluid_system}', sat={self.saturation}, kr_{self.phase}={self.kr})>"


class RelpermConditions(Base):
    """Per-plug test conditions and wettability for measured relative permeability."""

    __tablename__ = "relperm_conditions"

    condition_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    sample_id: Mapped[int] = mapped_column(
        ForeignKey("core_samples.sample_id", ondelete="CASCADE"),
        nullable=False,
    )
    fluid_system: Mapped[str] = mapped_column(
        String(30), nullable=False, default="water_oil"
    )  # 'water_oil', 'gas_oil', 'gas_water'
    base_perm_md: Mapped[Optional[float]] = mapped_column(REAL)
    base_perm_type: Mapped[Optional[str]] = mapped_column(
        String(50)
    )  # 'ko_swc', 'kw_sor', 'kair', 'klinkenberg', 'kw', 'k_abs'
    mu_w_cp: Mapped[Optional[float]] = mapped_column(REAL)
    mu_o_cp: Mapped[Optional[float]] = mapped_column(REAL)
    mu_g_cp: Mapped[Optional[float]] = mapped_column(REAL)
    swc_test: Mapped[Optional[float]] = mapped_column(REAL)
    temperature_c: Mapped[Optional[float]] = mapped_column(REAL)
    net_stress_psi: Mapped[Optional[float]] = mapped_column(REAL)
    amott_index: Mapped[Optional[float]] = mapped_column(REAL)  # Amott-Harvey, -1..1
    usbm_index: Mapped[Optional[float]] = mapped_column(REAL)
    wettability: Mapped[Optional[str]] = mapped_column(
        String(50)
    )  # 'water_wet', 'mixed_wet', 'oil_wet', 'neutral'
    remarks: Mapped[Optional[str]] = mapped_column(Text)

    sample: Mapped["CoreSample"] = relationship(
        "CoreSample", back_populates="relperm_conditions"
    )

    __table_args__ = (
        UniqueConstraint(
            "sample_id",
            "fluid_system",
            name="uq_relperm_conditions_sample_fs",
        ),
    )

    def __repr__(self):
        return (
            f"<RelpermConditions(sample_id={self.sample_id}, fs='{self.fluid_system}')>"
        )


class CapillaryPressure(Base):
    __tablename__ = "capillary_pressure"

    pc_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sample_id: Mapped[int] = mapped_column(
        ForeignKey("core_samples.sample_id", ondelete="CASCADE"), nullable=False
    )
    saturation: Mapped[float] = mapped_column(REAL, nullable=False)
    pressure: Mapped[float] = mapped_column(REAL, nullable=False)
    experiment_type: Mapped[Optional[str]] = mapped_column(
        String(50)
    )  # e.g., 'micp', 'porous-plate'
    cycle: Mapped[str] = mapped_column(
        String(50), nullable=False, default="drainage"
    )  # 'drainage' or 'imbibition'

    sample: Mapped["CoreSample"] = relationship(
        "CoreSample", back_populates="capillary_pressure_data"
    )

    __table_args__ = (
        UniqueConstraint(
            "sample_id",
            "pressure",
            "saturation",
            "experiment_type",
            "cycle",
            name="uq_pc_point",
        ),
        CheckConstraint(cycle.in_(["drainage", "imbibition"]), name="pc_cycle_check"),
    )

    def __repr__(self):
        return (
            f"<CapillaryPressure(sample_id={self.sample_id}, "
            f"sat={self.saturation}, pc={self.pressure})>"
        )


class AuditLog(Base):
    __tablename__ = "audit_log"

    log_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.user_id", ondelete="SET NULL")
    )
    action: Mapped[str] = mapped_column(String(10), nullable=False)
    table_name: Mapped[str] = mapped_column(String(100), nullable=False)
    record_id: Mapped[Optional[str]] = mapped_column(Text)
    timestamp: Mapped[datetime] = mapped_column(
        Text, default=datetime.now, nullable=False
    )
    changes: Mapped[Optional[Dict[str, Any]]] = mapped_column("changes", JSON)

    user: Mapped[Optional["User"]] = relationship("User", back_populates="audit_logs")

    def __repr__(self):
        return f"<AuditLog(log_id={self.log_id}, table='{self.table_name}', action='{self.action}')>"


class WellSurvey(Base):
    __tablename__ = "well_surveys"

    survey_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    well_id: Mapped[int] = mapped_column(
        ForeignKey("wells.well_id", ondelete="CASCADE"), nullable=False
    )
    md: Mapped[float] = mapped_column(REAL, nullable=False)  # Measured Depth
    inc: Mapped[float] = mapped_column(REAL, nullable=False)  # Inclination
    azim: Mapped[float] = mapped_column(REAL, nullable=False)  # Azimuth

    well: Mapped["Well"] = relationship("Well", back_populates="survey_points")

    __table_args__ = (UniqueConstraint("well_id", "md", name="uq_well_id_survey_md"),)

    def __repr__(self):
        return f"<WellSurvey(well_id={self.well_id}, md={self.md}, inc={self.inc}, azim={self.azim})>"


class CalcRun(Base):
    """Immutable calculation & override provenance ledger (SPE-PRMS / OSDU auditability)."""

    __tablename__ = "calc_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("projects.project_id", ondelete="CASCADE"), nullable=True
    )
    well_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("wells.well_id", ondelete="CASCADE"), nullable=True
    )
    user_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True
    )
    triggered_by: Mapped[str] = mapped_column(
        String(20), nullable=False, default="api"
    )  # ui | api | cli | mcp_agent
    agent_tool_call_id: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True
    )
    ts_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    module: Mapped[str] = mapped_column(String(64), nullable=False)
    method: Mapped[str] = mapped_column(String(128), nullable=False)
    ssot_anchor: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    params_resolved: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON, nullable=True
    )
    input_curve_hashes: Mapped[Optional[Dict[str, str]]] = mapped_column(
        JSON, nullable=True
    )
    output_curve_names: Mapped[Optional[List[str]]] = mapped_column(JSON, nullable=True)
    output_curve_ids: Mapped[Optional[List[int]]] = mapped_column(JSON, nullable=True)
    seed: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    code_version: Mapped[str] = mapped_column(
        String(32), nullable=False, default="0.0.0"
    )
    git_sha: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    qc_summary: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    warnings: Mapped[Optional[List[str]]] = mapped_column(JSON, nullable=True)
    override_metadata: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON, nullable=True
    )

    __table_args__ = (
        CheckConstraint(
            triggered_by.in_(["ui", "api", "cli", "mcp_agent"]),
            name="calc_runs_triggered_by_check",
        ),
    )

    def __repr__(self):
        return (
            f"<CalcRun(run_id='{self.run_id}', module='{self.module}', "
            f"method='{self.method}', triggered_by='{self.triggered_by}')>"
        )


class ParameterSet(Base):
    """Append-only versioned parameter history per well/module (never overwrites history)."""

    __tablename__ = "parameter_sets"

    param_set_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    project_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("projects.project_id", ondelete="CASCADE"), nullable=True
    )
    well_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("wells.well_id", ondelete="CASCADE"), nullable=True
    )
    module: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    params_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    origin: Mapped[str] = mapped_column(
        String(32), nullable=False, default="user"
    )  # user | zone | calibrated | project | default | mcp_agent
    user_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True
    )
    triggered_by: Mapped[str] = mapped_column(String(20), nullable=False, default="api")
    calc_run_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("calc_runs.run_id", ondelete="SET NULL"), nullable=True
    )
    ts_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    def __repr__(self):
        return (
            f"<ParameterSet(id={self.param_set_id}, well_id={self.well_id}, "
            f"module='{self.module}', v={self.version})>"
        )
