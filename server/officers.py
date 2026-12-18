"""Officer login and roles for the control-room API.

$WTW_OFFICERS lists who may use the officer endpoints, as comma-separated name:role:token entries:
    WTW_OFFICERS="SI Rao:officer:7f3c9e...,Front desk:viewer:91ab04..."
role is "viewer" (may read the registry, the alerts and the audit log, may change nothing) or "officer"
(may also act: approve / reject plans, open and close cases, set severity, register and close vehicles,
switch cameras, drive the demo). A request names its officer with the header
    Authorization: Bearer <token>
and every audit entry made while serving it carries that officer's name (server/db.py ACTOR).
With $WTW_OFFICERS unset nobody is refused, so the tabletop demo runs without tokens. Edge nodes are not
affected: they sign their reads with WTW_EDGE_KEY (server/messages.py).
Only the standard library is used.
"""
from __future__ import annotations

import hmac
import os
from dataclasses import dataclass

ENV = "WTW_OFFICERS"
ROLES = ("viewer", "officer")  # each role may do everything the roles before it may


@dataclass(frozen=True)
class Officer:
    name: str
    role: str


ANONYMOUS = Officer("officer", "officer")  # every caller when no officers are configured


def parse(spec: str) -> dict[str, Officer]:
    """token -> Officer from a WTW_OFFICERS string. Raises ValueError on a malformed entry
    (the message names the entry but never shows its token)."""
    out: dict[str, Officer] = {}
    for entry in filter(None, (e.strip() for e in spec.split(","))):
        parts = [p.strip() for p in entry.rsplit(":", 2)]  # the name may hold spaces, role and token may not hold ':'
        if len(parts) != 3 or not all(parts) or parts[1] not in ROLES:
            raise ValueError(f"{ENV}: entry for {parts[0]!r} is not name:role:token with role one of {ROLES}")
        name, role, token = parts
        if token in out:
            raise ValueError(f"{ENV}: {name!r} and {out[token].name!r} share a token")
        out[token] = Officer(name, role)
    return out


class Officers:
    """The configured officers; empty (everybody allowed) when $WTW_OFFICERS is unset."""

    def __init__(self, spec: str | None = None):
        self.by_token = parse(os.environ.get(ENV, "") if spec is None else spec)

    @property
    def enabled(self) -> bool:
        return bool(self.by_token)

    def identify(self, authorization: str | None) -> Officer | None:
        """The officer an Authorization header names; ANONYMOUS when login is off, None when unknown."""
        if not self.enabled:
            return ANONYMOUS
        scheme, _, token = (authorization or "").partition(" ")
        token = token.strip().encode()
        if scheme.lower() != "bearer" or not token:
            return None
        found = None
        for t, o in self.by_token.items():  # compare against every token, in constant time
            if hmac.compare_digest(t.encode(), token):
                found = o
        return found

    @staticmethod
    def allows(officer: Officer, role: str) -> bool:
        return ROLES.index(officer.role) >= ROLES.index(role)
