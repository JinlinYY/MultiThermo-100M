"""Tabulate the water–ethanol curve at 298.15 K in order of increasing x_water."""

from pathlib import Path

from multithermo import query

if __name__ == "__main__":
    batches = query(
        Path(__file__).parent / "data",
        temperature_id=0,
        molecules=(1, 3),
        columns=["mole_fractions", "ln_gamma", "gE_RT", "is_base"],
    )
    rows = [row for batch in batches for row in batch.to_pylist()]
    print("x_water   ln_gamma_water   ln_gamma_ethanol    gE/RT    grid")
    for row in sorted(rows, key=lambda r: r["mole_fractions"][0]):
        x = row["mole_fractions"][0]
        water, ethanol = row["ln_gamma"]
        grid = "base" if row["is_base"] else "added"
        print(f"{x:7.4f}   {water:14.6f}   {ethanol:16.6f}  {row['gE_RT']:8.5f}  {grid}")
