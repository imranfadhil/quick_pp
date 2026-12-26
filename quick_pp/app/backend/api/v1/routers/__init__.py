"""Modular v1 Domain Router Registry."""

from fastapi import APIRouter

from quick_pp.app.backend.api.v1.routers.admin_cohorts import (
    router as admin_cohorts_v1_router,
)
from quick_pp.app.backend.api.v1.routers.admin_projects import (
    router as admin_projects_v1_router,
)
from quick_pp.app.backend.api.v1.routers.batch_evaluation import (
    router as batch_evaluation_v1_router,
)
from quick_pp.app.backend.api.v1.routers.choo_shf import (
    router as choo_shf_v1_router,
)
from quick_pp.app.backend.api.v1.routers.conditioning_audit import (
    router as conditioning_audit_v1_router,
)
from quick_pp.app.backend.api.v1.routers.fpt_shf_scal import router as scal_v1_router
from quick_pp.app.backend.api.v1.routers.jobs import (
    admin_router as admin_jobs_v1_router,
)
from quick_pp.app.backend.api.v1.routers.jobs import router as jobs_v1_router
from quick_pp.app.backend.api.v1.routers.kh_parity import (
    router as kh_parity_v1_router,
)
from quick_pp.app.backend.api.v1.routers.reports import router as reports_v1_router
from quick_pp.app.backend.api.v1.routers.ressum_volumetrics import (
    router as ressum_volumetrics_v1_router,
)
from quick_pp.app.backend.api.v1.routers.wells import router as wells_v1_router
from quick_pp.app.backend.api.v1.routers.workflow_basis import (
    router as workflow_basis_v1_router,
)

api_v1_router = APIRouter()
api_v1_router.include_router(batch_evaluation_v1_router)
api_v1_router.include_router(choo_shf_v1_router)
api_v1_router.include_router(wells_v1_router)
api_v1_router.include_router(scal_v1_router)
api_v1_router.include_router(ressum_volumetrics_v1_router)
api_v1_router.include_router(reports_v1_router)
api_v1_router.include_router(workflow_basis_v1_router)
api_v1_router.include_router(kh_parity_v1_router)
api_v1_router.include_router(conditioning_audit_v1_router)
api_v1_router.include_router(jobs_v1_router)
api_v1_router.include_router(admin_jobs_v1_router)
api_v1_router.include_router(admin_projects_v1_router)
api_v1_router.include_router(admin_cohorts_v1_router)

__all__ = ["api_v1_router"]
