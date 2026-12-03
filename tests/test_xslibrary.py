"""User cross sections (crosspath y), read before the default library (xslibrary.py).

1. The keyword: 'crosspath y' uses user.libs/ in this repository and leaves the default
   library alone; 'n' or no keyword uses the default only; any other value is an error, so no
   folder outside the repository can be named; user.libs/ must exist.
2. The lookup on its own: the user's copy of a table first, the default otherwise, and the
   two folders' listings combined.
3. Whole runs on a small made-up library (no isotopia.libs needed): a user table replaces the
   default one, a user-only product is added, everything else is unchanged, the tables used
   are reported, and neither folder is written to.
4. The same with the real library (skipped without isotopia.libs).

The made-up cross sections are test values, not nuclear data.
"""
from __future__ import annotations

import io
from pathlib import Path

import pytest

from isotopia_py import inputdeck, xslibrary
from isotopia_py.inputdeck import data_directories, read_keywords, readinput
from isotopia_py.output import USER_XS_FILE
from isotopia_py.run import run
from isotopia_py.state import IsotopiaError, State

REPO, LIBS = (Path(d) for d in data_directories())
TABLES = "p/Mo100/iaea.2026/tables"


def _table(path: Path, points):
    """Write a two-column library table, E [MeV] and cross section [mb]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# E [MeV]  xs [mb]\n" + "".join(f"  {e:.6e}  {x:.6e}\n" for e, x in points))


def _flat(xs):
    """Made-up table: the same cross section [mb] from 1 to 30 MeV."""
    return [(e, xs) for e in (1.0, 5.0, 10.0, 15.0, 20.0, 30.0)]


def _residual(lib: Path, za: str) -> Path:
    return lib / TABLES / "residual" / f"p-Mo100-rp{za}.iaea.2026"


@pytest.fixture
def libraries(tmp_path, monkeypatch):
    """A made-up default library for p + Mo100 and an empty user library in its place.

    Default: non-elastic 1000 mb, Mo99 100 mb, Tc100 200 mb.
    """
    default, user = tmp_path / "default", tmp_path / "user"
    _table(default / TABLES / "xs" / "p-Mo100-MT005.iaea.2026", _flat(1000.0))
    _table(_residual(default, "042099"), _flat(100.0))
    _table(_residual(default, "043100"), _flat(200.0))
    user.mkdir()
    monkeypatch.setattr(inputdeck, "data_directories", lambda: (str(REPO), str(default)))
    monkeypatch.setattr(inputdeck, "user_directory", lambda: str(user))
    return default, user


def _run(tmp_path, name, *extra):
    """Run p + Mo100 at 16 -> 12 MeV; returns the state and the main output text."""
    outdir = tmp_path / "runs" / name
    outdir.mkdir(parents=True)
    out = io.StringIO()
    st = run(["projectile p", "element Mo", "mass 100", "Ebeam 16.", "Eback 12.", *extra],
             out=out, outdir=str(outdir))
    return st, out.getvalue()


def _snapshot(folder: Path) -> dict[str, bytes]:
    """Every file under ``folder`` by its path relative to it, with '/' on every system."""
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


# ---------------------------------------------------------------- the keyword

def _keywords(*lines):
    st = State(out=io.StringIO())
    inputdeck.machine(st)
    readinput(st, ["projectile p", "element Mo", "mass 100", "Ebeam 16.", *lines])
    read_keywords(st)
    return st


def test_user_libs_is_in_this_repository():
    folder = Path(inputdeck.user_directory())
    assert folder.parent == REPO and (folder / "README.md").is_file()


@pytest.mark.parametrize(("line", "used"), [("crosspath y", True), ("crosspath Y", True),
                                            ("crosspath n", False), (None, False)])
def test_crosspath_switches_user_libs(line, used):
    """A switch now: the default library path is never changed (no path typed over it)."""
    default = _keywords().crosspath
    st = _keywords(*([line] if line else []))
    assert st.crosspath == default
    assert st.userpath == (inputdeck.user_directory() + "/" if used else "")


@pytest.mark.parametrize("value", ["D:/MyXS", "user.libs", ""])
def test_crosspath_takes_no_folder(value):
    with pytest.raises(IsotopiaError, match="crosspath takes y or n"):
        _keywords(f"crosspath {value}")


def test_user_libs_must_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(inputdeck, "user_directory", lambda: str(tmp_path / "nowhere"))
    with pytest.raises(IsotopiaError, match="user.libs is missing"):
        run(["projectile p", "element Mo", "mass 100", "Ebeam 16.", "crosspath y"],
            out=io.StringIO(), outdir=str(tmp_path))


# ---------------------------------------------------------------- the lookup

def test_user_copy_first_default_otherwise(tmp_path):
    default, user = tmp_path / "default", tmp_path / "user"
    for f in ("a", "b"):
        _table(default / "p" / f, _flat(1.0))
    for f in ("b", "c"):
        _table(user / "p" / f, _flat(2.0))
    st = State(out=io.StringIO())
    st.crosspath, st.userpath = f"{default}/", f"{user}/"
    assert xslibrary.resolve(st, f"{default}/p/a") == f"{default}/p/a"
    assert xslibrary.resolve(st, f"{default}/p/b") == f"{user}/p/b"
    assert xslibrary.resolve(st, f"{default}/p/c") == f"{user}/p/c"
    assert st.user_tables == {"p/b": f"{user}/p/b", "p/c": f"{user}/p/c"}
    assert xslibrary.names(st, f"{default}/p") == {"a", "b", "c"}
    assert xslibrary.names(st, f"{default}/q") is None
    st.userpath = ""                                    # no crosspath: default only
    assert xslibrary.resolve(st, f"{default}/p/c") == f"{default}/p/c"
    assert xslibrary.names(st, f"{default}/p") == {"a", "b"}


def _residual_state(default: Path, user: Path | None) -> State:
    """p + Mo-100 state scanning Z 44..42, A 101..99, with the user library on or off."""
    st = State(out=io.StringIO())
    st.k0, st.nuclide, st.libname = 2, "Mo100", "iaea.2026"
    st.Zcomp, st.Acomp, st.Zdepth, st.Adepth = 43, 101, 1, 2
    st.crosspath = default.as_posix() + "/"
    st.xspath = st.crosspath + "p/Mo100/iaea.2026/tables/"
    st.userpath = user.as_posix() + "/" if user else ""
    return st


def _residual_files(folder: Path, names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / f"p-Mo100-rp{name}.iaea.2026").write_text("")


def test_missing_cross_section_warning_looks_in_both_libraries(tmp_path):
    """data.missing_xs warns about an incomplete library. With crosspath y a residual
    directory or file in user.libs/ counts as present, as it does for the run itself."""
    from isotopia_py.data import missing_xs
    default, user = tmp_path / "default", tmp_path / "user"
    rel = "p/Mo100/iaea.2026/tables/residual"
    _residual_files(user / rel, ["043099", "043099g", "043099m"])
    # the default library has no residual directory; the user library has a full Tc-99 set
    assert missing_xs(_residual_state(default, user)) == []
    found = missing_xs(_residual_state(default, None))
    assert found and found[0].startswith("all residual products: directory not found: ")
    # an isomer set split over the two libraries is complete; the default half alone is not
    _residual_files(default / rel, ["043099", "043099g"])
    _residual_files(user / rel, [])
    (user / rel / "p-Mo100-rp043099.iaea.2026").unlink()
    (user / rel / "p-Mo100-rp043099g.iaea.2026").unlink()
    assert missing_xs(_residual_state(default, user)) == []
    found = missing_xs(_residual_state(default, None))
    assert len(found) == 1 and found[0].startswith("Tc-99m: ")


# ---------------------------------------------------------------- whole runs

def test_user_tables_replace_and_add_to_the_default(libraries, tmp_path):
    default, user = libraries
    before = _snapshot(default)
    base, _ = _run(tmp_path, "default")
    _table(_residual(user, "042099"), _flat(200.0))     # replaces the default Mo99 table
    _table(_residual(user, "041097"), _flat(10.0))      # a product the default lacks
    mo99_burnup = "p/Mo099/iaea.2026/tables/xs/p-Mo099-MT005.iaea.2026"
    _table(user / mo99_burnup, _flat(500.0))            # Mo99 as a target: double hitting
    st, text = _run(tmp_path, "user", "crosspath y")

    mo99, tc100, nb97 = (42, 99, -1), (43, 100, -1), (41, 97, -1)
    assert st.reaction_rate[mo99] == pytest.approx(2 * base.reaction_rate[mo99], rel=1e-5)
    assert st.reaction_rate[tc100] == base.reaction_rate[tc100]
    assert st.reaction_rate[(0, 0, -1)] == base.reaction_rate[(0, 0, -1)]
    assert base.reaction_rate.get(nb97, 0) == 0 and st.reaction_rate[nb97] > 0
    # Double hitting: Mo99 is hit by the beam only with the user's table for it
    assert (base.hits_report["hit"], st.hits_report["hit"]) == (1, 2)
    assert (42, 99, 0) in {n for n, _ in base.hits_report["missing"]}
    assert (42, 99, 0) not in {n for n, _ in st.hits_report["missing"]}

    # Reported, in the main output and in user_cross_sections.txt
    assert "3 cross-section table(s) taken from the user library" in text
    listed = (tmp_path / "runs" / "user" / USER_XS_FILE).read_text().splitlines()
    assert [ln.split()[0] for ln in listed if not ln.startswith("#")] == [
        mo99_burnup,
        f"{TABLES}/residual/p-Mo100-rp041097.iaea.2026",
        f"{TABLES}/residual/p-Mo100-rp042099.iaea.2026"]
    assert not (tmp_path / "runs" / "default" / USER_XS_FILE).exists()
    assert "User cross sections" not in _run(tmp_path, "again")[1]
    # Neither library folder is written to
    assert _snapshot(default) == before
    assert set(_snapshot(user)) == {f"{TABLES}/residual/p-Mo100-rp042099.iaea.2026",
                                   f"{TABLES}/residual/p-Mo100-rp041097.iaea.2026", mo99_burnup}


def test_unused_user_folder_is_flagged(libraries, tmp_path):
    _, user = libraries
    (user / "p" / "Mo100").mkdir(parents=True)        # wrong layout: no tables inside
    st, text = _run(tmp_path, "empty", "crosspath y")
    assert st.user_tables == {}
    assert "no table in the user library was used" in text


# ---------------------------------------------------------------- the real library

TC99M = LIBS / "p" / "Mo100" / "iaea.2026" / "tables" / "residual" / "p-Mo100-rp043099m.iaea.2026"


@pytest.mark.skipif(not TC99M.is_file(), reason="needs isotopia.libs/p/Mo100 in this repository")
def test_user_copy_of_a_real_table(tmp_path, monkeypatch):
    """Mo100(p,x)Tc99m from a user copy with every cross section doubled: that rate doubles.

    The copy goes in a temporary user library, never in this repository's user.libs/.
    """
    monkeypatch.setattr(inputdeck, "user_directory", lambda: str(tmp_path / "user"))
    user = tmp_path / "user" / TC99M.relative_to(LIBS)
    user.parent.mkdir(parents=True)
    lines = []
    for raw in TC99M.read_text(encoding="utf-8").splitlines():
        if raw.startswith("#") or not raw.strip():
            lines.append(raw)
        else:
            e, x = (float(v) for v in raw.split()[:2])
            lines.append(f"  {e:.6e}  {2 * x:.6e}")
    user.write_text("\n".join(lines) + "\n", encoding="utf-8")
    inp = ["projectile p", "element Mo", "mass 100", "Ebeam 16.", "Eback 12.", "hits n"]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    base = run(inp, out=io.StringIO(), outdir=str(tmp_path / "a"))
    st = run([*inp, "crosspath y"], out=io.StringIO(), outdir=str(tmp_path / "b"))
    tc99m = (43, 99, 1)
    assert st.reaction_rate[tc99m] == pytest.approx(2 * base.reaction_rate[tc99m], rel=1e-5)
    for key, rate in base.reaction_rate.items():
        if key != tc99m:
            assert st.reaction_rate[key] == rate, key
    assert list(st.user_tables) == [str(TC99M.relative_to(LIBS)).replace("\\", "/")]
