# built-in dependencies
import base64
import hashlib
import hmac
import json
import time
from typing import Any, Dict

# Liveness challenges are handed to a client, performed, and handed back. Nothing about them
# is stored server side: the payload is signed, so any worker holding the secret can verify a
# token without sharing session state. That is what lets the api run behind gunicorn.


def sign_challenge(secret: str, payload: Dict[str, Any]) -> str:
    """
    Serialize a payload and sign it into a token.

    Args:
        secret (str): hmac key. Every worker that verifies tokens must hold the same one.
        payload (Dict[str, Any]): json serializable challenge state.

    Returns:
        token (str): base64url encoded payload, a dot, then the hex signature.
    """
    body = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True))
    signature = _sign(secret, body)
    return f"{body}.{signature}"


def read_challenge_token(secret: str, token: str) -> Dict[str, Any]:
    """
    Verify a token's signature and its expiry, then return the payload it carries.

    Args:
        secret (str): hmac key used when the token was issued.
        token (str): token as returned by sign_challenge.

    Returns:
        payload (Dict[str, Any]): the signed payload.

    Raises:
        ValueError: when the token is malformed, not signed by this secret, expired, or its
            payload is unreadable.
    """
    if not isinstance(token, str) or "." not in token:
        raise ValueError("Malformed liveness challenge.")

    body, _, signature = token.rpartition(".")
    if not hmac.compare_digest(signature, _sign(secret, body)):
        raise ValueError("Liveness challenge signature is invalid.")

    try:
        payload: Dict[str, Any] = json.loads(_b64url_decode(body))
        expires_at = float(payload["exp"])
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as err:
        raise ValueError(f"Liveness challenge payload is unreadable: {err}") from err

    if time.time() > expires_at:
        raise ValueError("Liveness challenge has expired.")

    return payload


def read_challenge_kind(secret: str, token: str) -> str:
    """
    Verify a token and report which kind of challenge it was issued for.

    The api has one verify endpoint for every liveness kind, so it has to know which analyzer
    to dispatch to before it can read the payload. This verifies the signature first: the kind
    is only trustworthy because it is signed.

    Args:
        secret (str): hmac key used when the token was issued.
        token (str): token as returned by sign_challenge.

    Returns:
        kind (str): the payload's 'k' field.

    Raises:
        ValueError: when the token is not valid, or carries no kind.
    """
    kind = read_challenge_token(secret, token).get("k")
    if not isinstance(kind, str) or not kind:
        raise ValueError("Liveness challenge does not say which kind it is.")
    return kind


def _sign(secret: str, body: str) -> str:
    return hmac.new(secret.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).hexdigest()


def _b64url_encode(raw: str) -> str:
    return base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii").rstrip("=")


def _b64url_decode(body: str) -> str:
    padded = body + "=" * (-len(body) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
