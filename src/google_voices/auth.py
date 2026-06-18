import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def load_credentials(credentials_path: Optional[str] = None):
    """Load Google service account credentials.

    Resolution order:
    1. ``credentials_path`` argument (from --credentials flag)
    2. ``GOOGLE_APPLICATION_CREDENTIALS`` environment variable
    3. ``None`` — client falls back to Application Default Credentials
    """
    from google.oauth2 import service_account

    path = credentials_path or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if path:
        logger.debug("Loading service account credentials from %s", path)
        return service_account.Credentials.from_service_account_file(path)

    logger.debug("No credentials path provided; using Application Default Credentials")
    return None
