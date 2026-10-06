'''
ColabDesign (AlphaFold2) helper: writing the best ranked prediction as a pdb.
'''

import jax
import numpy as np

from colabdesign.af.alphafold.common import protein
from colabdesign.shared.protein import renum_pdb_str


def rank_and_write_pdb(af_model, name, renum_pdb=True):
    '''
    Write the best model of a ColabDesign prediction (highest mean pLDDT) as a pdb.

    af_model - ColabDesign model after predict()
    name - output prefix; the model is written to <name>_model_<n>_rank_1.pdb
    renum_pdb - renumber residues per chain

    returns ([path of the written pdb], index of the best model)
    '''
    aux = af_model.aux["all"]

    # np.argsort sorts low to high, but we need the highest pLDDT
    best = int(np.argsort(np.mean(aux['plddt'], -1))[-1])

    p = {k: aux[k] for k in ["aatype", "residue_index", "atom_positions", "atom_mask"]}
    p["b_factors"] = 100 * p["atom_mask"] * aux["plddt"][..., None]

    p_str = protein.to_pdb(protein.Protein(**jax.tree_util.tree_map(lambda x: x[best], p)))
    p_str = "\n".join(p_str.splitlines()[1:-2])
    if renum_pdb:
        p_str = renum_pdb_str(p_str, af_model._lengths)
    p_str += "END\n"

    out_file = f'{name}_model_{best}_rank_1.pdb'
    print(f'...writing prediction {out_file}')

    with open(out_file, 'w') as f:
        f.write(p_str)

    return [out_file], best
