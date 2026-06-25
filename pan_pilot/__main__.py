"""Entry point: `python -m pan_pilot`."""

from __future__ import annotations

import logging

import uvicorn

from pan_pilot import config


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    uvicorn.run(
        "pan_pilot.server:app",
        host=config.HTTP_HOST,
        port=config.HTTP_PORT,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
