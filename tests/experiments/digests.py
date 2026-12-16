# Pinned digests prevent drift in identities that saved results and captures check against.
import hashlib
import json


def digest(settings: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
