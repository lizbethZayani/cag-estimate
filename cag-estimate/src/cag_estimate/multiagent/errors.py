"""Errors raised by the multi-agent layer."""


class PrivilegeError(PermissionError):
    """An agent tried to use a tool outside its declared set (or is unknown)."""
