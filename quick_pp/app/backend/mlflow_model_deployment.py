from datetime import datetime
from importlib import resources

import mlflow
import mlflow.tracking as mlflow_tracking
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import Message

try:
    from fastapi_mcp import FastApiMCP
except Exception:
    FastApiMCP = None

from quick_pp import logger
from quick_pp.app.backend.fastapi_mlflow.applications import build_app
from quick_pp.app.backend.fastapi_mlflow.safe_loader import safe_load_mlflow_model
from quick_pp.machine_learning.utils import get_model_info, run_mlflow_server

app = FastAPI(
    title="quick_pp - ML Models",
    description="API for quick_pp library.",
    contact={
        "name": "Imran M. Fadhil",
        "url": "https://github.com/imranfadhil/quick_pp",
        "email": "imranfadhil@gmail.com",
    },
    swagger_ui_parameters={"defaultModelsExpandDepth": -1},
    debug=True,
)
api_folder = resources.files("quick_pp.app.backend")
static_folder = api_folder / "static"
app.mount("/static", StaticFiles(directory=str(static_folder)), name="static")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse(str(static_folder / "favicon.ico"))


# set_body and get_body required to extract request body in middleware
async def set_body(request: Request, body: bytes):
    async def receive() -> Message:
        return {"type": "http.request", "body": body}

    request._receive = receive


async def get_body(request: Request) -> bytes:
    body = await request.body()
    await set_body(request, body)
    return body


# Run MLflow server
run_mlflow_server("local")

client = mlflow_tracking.MlflowClient()

start_time = datetime.now()
model_count = 0
logger.info(f"Tracking uri {mlflow.get_tracking_uri()}")

try:
    # Get latest registered models
    for rm in client.search_registered_models():
        model_info = get_model_info(rm.latest_versions)
        if "reg_model_name" in model_info.keys():
            model_uri = (
                f"models:/{model_info['reg_model_name']}/{model_info['version']}"
            )
            logger.info(f"Loading model: {model_uri}")
            model = safe_load_mlflow_model(model_uri)

            model_count += 1
            # Build API for the loaded model
            route = rf"/{model_info['reg_model_name']}"
            app = build_app(app, model, route)
            logger.info(f"Mounted model #{model_count} at route: {route}")

    # Set up CORS middleware
    origins = ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=origins,
        allow_headers=origins,
    )

    if FastApiMCP is not None:
        # Mount the model using FastApiMCP
        mcp = FastApiMCP(app)
        mcp.mount()
        logger.info("FastApiMCP mounted successfully.")

except Exception as e:
    logger.error(
        f"Mounting #{model_count} | {model_info.get('reg_model_name', 'unknown')}/"
        f"{model_info.get('version', 'unknown')} - Error: {e}"
    )

duration = round((datetime.now() - start_time).total_seconds() / 60, 3)
logger.info(f"Completed mounting {model_count} models in {duration} minutes")
