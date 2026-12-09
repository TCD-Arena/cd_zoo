"""Resolve weight / cache paths from method configs."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve_repo_path(path: str) -> str:
    """Absolute paths are kept; relative ones are taken relative to the cd_zoo root,
    so methods find their weights from any working directory. A leading ``cd_zoo/``
    (the old convention of running from the parent folder) is dropped."""
    if os.path.isabs(path):
        return path
    if path.startswith("cd_zoo/"):
        path = path[len("cd_zoo/"):]
    resolved = os.path.join(ROOT, path)
    return resolved + os.sep if path.endswith(("/", os.sep)) else resolved
