# built-in dependencies
import os
import secrets

# project dependencies
from deepface.commons.logger import Logger
from deepface.modules.database.inventory import database_inventory
from deepface.modules.liveness import DEFAULT_CHALLENGE_TTL

logger = Logger()


# pylint: disable=too-few-public-methods
class Variables:
    def __init__(self) -> None:
        self.database_type = os.getenv("DEEPFACE_DATABASE_TYPE", "postgres").lower()

        if database_inventory.get(self.database_type) is None:
            raise ValueError(f"Unsupported database type: {self.database_type}")

        connection_string = database_inventory[self.database_type]["connection_string"]
        conection_details = os.getenv(connection_string)
        self.conection_details = os.getenv("DEEPFACE_CONNECTION_DETAILS") or conection_details

        self.face_recognition_models = os.getenv("DEEPFACE_FACE_RECOGNITION_MODELS")
        self.face_detection_models = os.getenv("DEEPFACE_FACE_DETECTION_MODELS")

        self.auth_token = os.getenv("DEEPFACE_AUTH_TOKEN")

        # liveness challenges are signed rather than stored, so every worker must share the
        # same secret or a challenge issued by one worker will not verify on another
        liveness_secret = os.getenv("DEEPFACE_LIVENESS_SECRET")
        if liveness_secret is None:
            logger.warn(
                "DEEPFACE_LIVENESS_SECRET is not set. A random one is generated for this "
                "process, so liveness challenges will be rejected after a restart and will "
                "not verify across gunicorn workers. Set it to a stable secret to deploy."
            )
            liveness_secret = secrets.token_urlsafe(32)
        self.liveness_secret: str = liveness_secret

        self.liveness_challenge_ttl = int(
            os.getenv("DEEPFACE_LIVENESS_CHALLENGE_TTL", str(DEFAULT_CHALLENGE_TTL))
        )
