"""API routers. Each endpoint has its own module and joins ROUTERS."""

from api.routes.chat import router as chat_router
from api.routes.demo import router as demo_router
from api.routes.feedback import router as feedback_router
from api.routes.health import router as health_router
from api.routes.metrics import router as metrics_router
from api.routes.review import router as review_router
from api.routes.triage import router as triage_router

ROUTERS = [health_router, metrics_router, triage_router, chat_router, feedback_router, demo_router, review_router]
