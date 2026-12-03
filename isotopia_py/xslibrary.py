"""User cross sections, read before the default library (new; not in ISOTOPIA 2.23).

The user's own cross sections go in ``user.libs/`` in this repository, laid out exactly like
the default library ``isotopia.libs/`` (same folders, same file names)::

    user.libs/p/Mo100/iaea.2026/tables/xs/p-Mo100-MT005.iaea.2026              non-elastic
    user.libs/p/Mo100/iaea.2026/tables/residual/p-Mo100-rp043099m.iaea.2026     Mo100(p,x)Tc99m

The folder may hold any subset of the tables. With the input line ``crosspath y`` each table
is read from ``user.libs/`` when it is there and from the default library otherwise, file by
file, and the products of a target are those found in either folder. Without it (or with
``crosspath n``) the default library alone is used, as before. Neither folder is ever written
to. (In ISOTOPIA 2.23, crosspath names the library folder instead: manual Sec. 6.1, p. 35.)

Every table taken from the user folder is recorded in ``st.user_tables`` and reported
(``output.user_library_out``), because tables from two sources need not agree: user
residual-production cross sections, for example, need not add up to the default non-elastic
cross section that sets the target burnup.
"""
from __future__ import annotations

import os

from .state import State


def resolve(st: State, path: str) -> str:
    """File to read for a table of the default library: the user's copy when there is one.

    Parameters
    ----------
    st : State
        Run state: ``st.crosspath`` is the default library folder and ``st.userpath`` the
        user folder (``user.libs/`` with ``crosspath y``; '' without). A user copy that is returned is recorded in
        ``st.user_tables`` (path relative to the library -> path read).
    path : str
        Path of the table in the default library; it need not exist there.

    Returns
    -------
    str
        The user's copy if it exists, else ``path`` unchanged.
    """
    rel = _relative(st, path)
    if rel is not None:
        user = st.userpath + rel
        if os.path.isfile(user):
            st.user_tables[rel] = user
            return user
    return path


def names(st: State, folder: str) -> set[str] | None:
    """File names in a default-library folder and in the user's copy of it, combined.

    Parameters
    ----------
    st : State
        Run state (see ``resolve``).
    folder : str
        Folder of the default library, e.g. ``.../isotopia.libs/p/Mo100/iaea.2026/tables/residual``.

    Returns
    -------
    set of str or None
        File names found in either folder; None if neither folder exists.
    """
    found = None
    rel = _relative(st, folder)
    for d in (folder, st.userpath + rel if rel is not None else None):
        if d and os.path.isdir(d):
            found = (found or set()) | set(os.listdir(d))
    return found


def _relative(st: State, path: str) -> str | None:
    """Path relative to the default library, or None (no user folder, or not in the library)."""
    if st.userpath and path.startswith(st.crosspath):
        return path[len(st.crosspath):]
    return None


__all__ = ["names", "resolve"]
