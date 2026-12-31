"""Remove methanol from a four-component state and find its exact ternary match."""

from pathlib import Path

from multithermo import TEMPS, composition_id, molecule_ids, projection, query, system_id


def state(key):
    sid, cid, tid = key
    batches = query(
        Path(__file__).parent / "data",
        molecules=molecule_ids(sid),
        composition_id=cid,
        temperature_id=tid,
    )
    (row,) = [r for batch in batches for r in batch.to_pylist()]
    return row


if __name__ == "__main__":
    parent = system_id((1, 2, 3, 4)), composition_id((2, 4, 2, 2)), 0
    matches = projection(*parent, include_parent=False)
    positions, child, mass = next(item for item in matches if item[0] == (0, 2, 3))
    print(f"{len(matches)} proper subsystems at {TEMPS[parent[2]]} K")
    print(f"Retained mole fraction = {mass}")
    rows = {key: state(key) for key in (parent, child)}
    for key, row in rows.items():
        print(
            f"IDs {molecule_ids(key[0])}, x = {row['mole_fractions']}, gE/RT = {row['gE_RT']:.8f}"
        )
    print("Change in ln(gamma) on adding methanol")
    for i, j in enumerate(positions):
        delta = rows[parent]["ln_gamma"][j] - rows[child]["ln_gamma"][i]
        print(f"Molecule {molecule_ids(child[0])[i]}   {delta:+.6f}")
