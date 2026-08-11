import os

from loguru import logger

from config.APP import LOG_PATH

LOG_FORMAT = (
    "[{time:YYYY-MM-DD HH:mm:ss}] "
    "[{level}/{process}/{thread}] "
    "{name} {file}:{function}:{line} | {message}"
)


def configure_logger():
    log_config = dict(
        format=LOG_FORMAT,
        rotation="00:00",
        retention="1 years",
        enqueue=True,
        encoding="utf-8"
    )

    logger.add(
        os.path.join(LOG_PATH, "info-{time:YYYY-MM-DD}.log"),
        level="INFO",
        **log_config,
    )

    logger.add(
        os.path.join(LOG_PATH, "error-{time:YYYY-MM-DD}.log"),
        level="ERROR",
        **log_config,
    )


if __name__ == '__main__':
    print(LOG_PATH)