# COSMO surface provenance

The [50 starting structures](structures.csv) are indexed by `molecule_id`. Their canonical identifiers, molecular properties and final surfaces appear in the [molecular catalogue](../../data/metadata/molecules.csv). The [surface inventory](../../data/metadata/cosmo_inventory.json) includes area in Å², volume in Å³ and screening charge density in elementary charges per Å².

The surface calculations use the [TUHH-TVT openCOSMO-RS conformer pipeline](https://github.com/TUHH-TVT/openCOSMO-RS_conformer_pipeline). The adapted [conformer generator](conformer/ConformerGenerator.py), [surface parser](conformer/input_parsers.py) and [CPCM radii](conformer/cpcm_radii.inp) retain the accompanying [GNU Lesser General Public License, version 3](conformer/LICENSE). The adaptations address executable discovery, ORCA output capture, Python imports and the completion message. This notice applies to the conformer materials in `conformer/`.

ORCA and xTB are separate programs. To repeat the calculations, provide an ORCA installation with its associated utilities and make [xTB](https://github.com/grimme-lab/xtb) available as `otool_xtb` or `otool_xtb.exe`, as described in the upstream instructions. Both programs must be discoverable in the shell used for the calculation.

The [surface protocol](../README.md#optional-surface-calculations) shows a two-molecule calculation. Each molecule has a separate calculation directory under `results/surfaces/`. The completed surface files are named `mol01.orcacosmo` through `mol50.orcacosmo` according to molecular identity.
