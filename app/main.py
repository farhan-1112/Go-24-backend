from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.config import settings
from app.core.errors import (
    AppException,
    app_exception_handler,
    generic_exception_handler,
    starlette_http_exception_handler,
    validation_exception_handler,
)
from app.core.logging import setup_logging
from app.db.indexes import init_indexes
from app.db.mongo import close_mongo_connection, get_auth_db, get_complaints_db
from app.routers import (
    admin,
    admin_ai,
    assistant,
    auth,
    clusters,
    complaints,
    health,
    me,
    meta,
    officer,
    priority,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manages application startup and shutdown lifecycle events."""
    setup_logging()
    # Initialize indexes idempotently on startup
    try:
        auth_db = get_auth_db()
        complaints_db = get_complaints_db()
        await init_indexes(auth_db, complaints_db)
    except Exception as exc:
        # Don't crash immediately in test environments where Mongo might be mocked on demand
        import logging

        logging.getLogger("go24.startup").warning("Database index initialization deferred: %s", exc)

    yield

    # Teardown database connections
    await close_mongo_connection()


def create_app() -> FastAPI:
    """FastAPI application factory."""
    app = FastAPI(
        title="Go-24 Civic Complaints API",
        description="Backend API for Go-24, the civic complaint management platform for Mysuru.",
        version="0.2.0",
        lifespan=lifespan,
    )

    # CORS configuration (supports comma-separated FRONTEND_ORIGIN and strips trailing slashes)
    origins = [
        o.strip().rstrip("/")
        for o in str(settings.FRONTEND_ORIGIN or "").split(",")
        if o.strip()
    ]
    if settings.is_dev:
        origins.extend(["http://localhost:3000", "http://127.0.0.1:5173", "http://127.0.0.1:3000"])

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_origin_regex=r"^https://go-24-frontend[a-z0-9-]*\.vercel\.app$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_security_headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "geolocation=(self), camera=(self)"
        if not settings.is_dev:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response

    # Register standardized error handlers
    app.add_exception_handler(AppException, app_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(StarletteHTTPException, starlette_http_exception_handler)
    app.add_exception_handler(Exception, generic_exception_handler)

    # Register core routers
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(me.router)
    app.include_router(admin.router)
    app.include_router(admin_ai.router)
    app.include_router(clusters.router)
    app.include_router(priority.router)
    app.include_router(assistant.router)
    app.include_router(meta.router)
    app.include_router(complaints.router)
    app.include_router(officer.router)

    # Root endpoint so opening the API base URL directly does not return 404
    @app.get("/", include_in_schema=False)
    async def root_status() -> dict:
        """Returns friendly API status metadata for root requests."""
        return {
            "status": "ok",
            "app": "go24-backend",
            "version": "0.2.0",
            "message": "Go-24 Civic Complaints API is running",
            "docs": "/docs",
            "health": "/healthz",
            "frontend_url": settings.FRONTEND_ORIGIN,
        }

    # Convenience redirect for email verification links opening on the API origin
    @app.get("/verify-email", include_in_schema=False)
    async def redirect_verify_email(token: str):
        from fastapi.responses import RedirectResponse

        return RedirectResponse(url=f"{settings.FRONTEND_ORIGIN}/verify-email?token={token}")

    return app


app = create_app()
