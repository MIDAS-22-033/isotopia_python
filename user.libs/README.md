# user.libs: your own cross sections

Put your own cross-section tables here. They are used only in runs whose input has the line

```text
crosspath y
```

(`--crosspath` for `scripts/optimal_route_v4_step_beam.py`). Each table is then read from
this folder when it is here and from the default library `isotopia.libs/` otherwise, file by
file. Without that line (or with `crosspath n`) only the default library is used. Neither
folder is ever changed by a run.

## Layout

The same folders and file names as `isotopia.libs/`; copy a file from there and edit it, or
write a new one in the same format (comment lines start with `#`, then two columns: incident
energy in MeV and cross section in mb, energies increasing). Any subset of tables is fine:

```text
user.libs/
└── p/                                   projectile: n g p d t h a
    └── Mo100/                           target: symbol + 3-digit mass number
        └── iaea.2026/tables/
            ├── xs/
            │   └── p-Mo100-MT005.iaea.2026            non-elastic (MT003 for neutrons)
            └── residual/
                ├── p-Mo100-rp042099.iaea.2026         Mo100(p,x)Mo99, all states
                └── p-Mo100-rp043099m.iaea.2026        Mo100(p,x)Tc99m (g, m, n: states)
```

The library name `iaea.2026` is part of every folder and file name, as in the default library.

## What the output tells you

The main output ends with a warning giving the number of tables taken from this folder, and
`user_cross_sections.txt` lists each of them. A run that uses none of your tables says so,
which usually means a folder or file name does not match the layout above.

Tables from two sources need not agree with each other: for example, your residual-production
cross sections need not add up to the default non-elastic cross section that sets the target
burnup. Check that the tables you add are consistent with the ones they sit next to.

Everything in this folder except this README is left out of git (`.gitignore`), like
`isotopia.libs/`.
