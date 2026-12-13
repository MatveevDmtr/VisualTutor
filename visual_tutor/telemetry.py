import asyncio
import logging
from contextlib import contextmanager, nullcontext

from .config import Settings

LOG = logging.getLogger(__name__)


class Telemetry:
    def __init__(self, settings: Settings):
        self.client = None
        self.capture_text = settings.langfuse_capture_text
        public = settings.langfuse_public_key.get_secret_value()
        secret = settings.langfuse_secret_key.get_secret_value()
        if not (public and secret):
            if public or secret:
                LOG.warning("Langfuse needs both project keys")
            return

        from langfuse import Langfuse
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider

        self.client = Langfuse(
            public_key=public,
            secret_key=secret,
            base_url=settings.langfuse_base_url,
            environment=settings.langfuse_environment,
            timeout=5,
            tracer_provider=TracerProvider(
                resource=Resource({"service.name": "visual-tutor"}), shutdown_on_exit=False,
            ),
        )

    @contextmanager
    def span(self, name: str, *, session: str | None = None, **fields):
        if self.client is None:
            yield None
            return

        from langfuse import propagate_attributes

        failure = None
        with self.client.start_as_current_observation(name=name, **fields) as span:
            attributes = propagate_attributes(session_id=session, trace_name=name) if session else nullcontext()
            with attributes:
                try:
                    yield span
                except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
                    failure = exc
                    level = "WARNING" if isinstance(exc, asyncio.CancelledError) else "ERROR"
                    span.update(level=level, status_message=type(exc).__name__)
        # Export the error type without recording exception messages or stack traces.
        if failure is not None:
            raise failure

    async def close(self):
        if self.client is not None:
            await asyncio.to_thread(self.client.shutdown)
