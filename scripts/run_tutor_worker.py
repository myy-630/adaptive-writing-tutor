"""Run an independent durable-queue worker; safe to run alongside the HTTP process."""

import asyncio

from app.api.main import create_app
from app.core.config import Settings
from app.tutor.jobs import worker_loop
from app.tutor.operations import maintenance_loop


async def main():
    app = create_app(Settings(background_worker_enabled=False))
    async with app.router.lifespan_context(app):
        async with asyncio.TaskGroup() as group:
            group.create_task(worker_loop(app))
            group.create_task(maintenance_loop(app))


if __name__ == "__main__":
    asyncio.run(main())
