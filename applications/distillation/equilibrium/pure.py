import numpy as np
import pandas as pd
from numpy.polynomial import polynomial as pol
from thermo import Chemical

from applications.distillation.model.states import mol
from applications.distillation.paths import out

rows = []
# Export the correlations on a common reduced temperature scale, plus test residuals.
for i, m in mol.iterrows():
    c = Chemical(m.cas_number, T=338.15)
    r = dict(id=i, name=m["name"], cas=m.cas_number, Tb=c.Tb, Tm=c.Tm, MW=c.MW, p338=c.Psat / 1000)
    for name, f in [
        ("lnp", c.VaporPressure),
        ("cp", c.HeatCapacityLiquid),
        ("hv", c.EnthalpyVaporization),
    ]:
        r[name + "_method"] = f.method
        r[name + "_lo"], r[name + "_hi"] = f.T_limits.get(f.method, (None, None))
        z = np.linspace(-1, 1, 161)
        y = np.array([f(318.15 + 40 * zz) for zz in z])
        if name == "lnp":
            y = np.log(y / 1000.0)
        if name == "hv":
            y = y / 1000.0
        co = pol.polyfit(z, y, 8)
        r[name + "_err"] = max(abs(pol.polyval(z, co) - y))
        for j, v in enumerate(co):
            r[name + str(j)] = v
    rows.append(r)
p = pd.DataFrame(rows)
p.to_csv(out / "props.csv", index=False)
print(p[p.id.isin([6, 7, 48, 49, 50])].iloc[:, :7].to_string(index=False))
print(p[p.id.isin([6, 7, 48, 49, 50])].filter(regex="err|_lo|_hi").to_string(index=False))
