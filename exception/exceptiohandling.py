from fastapi import Request
from fastapi.responses import JSONResponse

from logger.logging import logger, request_id_var


class TravelPlannerException(Exception):
    """Application-level error with a client-safe message and HTTP status code.

    The original cause (if any) is logged in full server-side but never sent
    to the client, so internal details never leak through API responses.
    """

    def __init__(self, message: str, status_code: int = 500, *, cause: Exception | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.cause = cause


async def travel_planner_exception_handler(
    request: Request, exc: TravelPlannerException
) -> JSONResponse:
    request_id = request_id_var.get()
    if exc.cause is not None:
        logger.error("%s (request_id=%s)", exc.message, request_id, exc_info=exc.cause)
    else:
        logger.warning("%s (request_id=%s)", exc.message, request_id)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.message, "request_id": request_id},
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = request_id_var.get()
    logger.exception("Unhandled error (request_id=%s)", request_id)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error. Please try again later.",
            "request_id": request_id,
        },
    )
