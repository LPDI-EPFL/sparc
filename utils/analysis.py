'''
Common analysis functions for protein design.

Not associated with any particular software. Everything here works on plain
numpy coordinate arrays (shape (N, 3)) so it can be used with coordinates
extracted from Biopython, RDKit, PyRosetta, etc.

- rmsd, lddt                - structural similarity
- n_clashes, n_contacts     - smooth (differentiable style) counts of atom pairs
                              that clash / are in contact, from CA-only models
- compute_rog               - radius of gyration
- get_protein_len           - number of protein residues in a pdb file
'''

import numpy as np
from rdkit import Chem


def get_protein_len(pdb_file: str) -> int:
    """
    Return the number of non heteroatom residues in a pdb file.

    Works reliably only for single chain pdb files (residues are identified by
    residue number only).
    """

    m = Chem.MolFromPDBFile(pdb_file, sanitize=False)

    if m is None:
        raise ValueError(f'RDKit could not read {pdb_file}')

    residues = set()

    for atom in m.GetAtoms():
        atom_info = atom.GetPDBResidueInfo()
        if not atom_info.GetIsHeteroAtom():
            residues.add(atom_info.GetResidueNumber())

    return len(residues)


def _pairwise_distances(xyz_a: np.ndarray, xyz_b: np.ndarray) -> np.ndarray:
    '''Pairwise Euclidean distances (distogram) between two coordinate sets, shape (M, N).'''
    return np.sqrt(np.sum((xyz_a[:, None, :] - xyz_b[None, :, :]) ** 2, axis=-1))


def n_clashes(xyz_binder, xyz_receptor, d_0=6, r_0=8):
    """
    Estimate the number of clashes between two sets of atoms.

    xyz_binder: xyz coordinates of binder (NumPy array of shape (M, 3))
    xyz_receptor: xyz coordinates of receptor (NumPy array of shape (N, 3))
    d_0, r_0: offset and width of the switching function

    Each pair contributes (1 - x^15) / (1 - x^20) with x = (d - d_0) / r_0,
    i.e. ~1 for pairs closer than d_0 + r_0 and ~0 for pairs further away. This
    enables estimation of the number of clashes without explicit side chains.
    """

    dgram = _pairwise_distances(xyz_binder, xyz_receptor)

    divide_by_r_0 = (dgram - d_0) / r_0
    numerator = np.power(divide_by_r_0, 15)
    denominator = np.power(divide_by_r_0, 20)
    nclashes = (1 - numerator) / (1 - denominator)

    return nclashes.sum()


def n_contacts(xyz_binder, xyz_receptor, d_0=6, r_0=8):
    """
    Estimate the number of contacts between two sets of atoms.

    xyz_binder: xyz coordinates of binder (NumPy array of shape (M, 3))
    xyz_receptor: xyz coordinates of receptor (NumPy array of shape (N, 3))
    d_0, r_0: offset and width of the switching function

    Each pair contributes (1 - x^6) / (1 - x^12) with x = (d - d_0) / r_0, a
    smooth estimate of the probability that the two atoms are in contact. This
    enables estimation of the number of contacts without explicit side chains.
    """

    dgram = _pairwise_distances(xyz_binder, xyz_receptor)

    divide_by_r_0 = (dgram - d_0) / r_0
    numerator = np.power(divide_by_r_0, 6)
    denominator = np.power(divide_by_r_0, 12)
    ncontacts = (1 - numerator) / (1 - denominator)

    return ncontacts.sum()


def rmsd(coords1, coords2):
    """
    Simple RMSD calculation from raw atom coordinates (no superposition).

    Coordinates should be np.array of shape (L, 3), in matching order.
    """
    if coords1.shape != coords2.shape:
        raise ValueError(f'Coordinate shapes do not match: {coords1.shape} != {coords2.shape}')
    diff = coords1 - coords2
    return np.sqrt(np.mean(np.sum(diff * diff, axis=-1)))


def compute_rog(xyz, min_dist: float = 0):
    """
    Estimate the radius of gyration.

    xyz: np.array, xyz coordinates - shape (N, 3)
    min_dist: float, minimal distance to consider

    Approximations:
        - geometric mean instead of center of mass
    """

    centroid = np.mean(xyz, axis=0, keepdims=True)  # [1, 3]
    dgram = _pairwise_distances(xyz, centroid)  # [N, 1]
    dgram = np.maximum(min_dist * np.ones_like(dgram), dgram)  # [N, 1]
    rad_of_gyration = np.sqrt(np.sum(np.square(dgram)) / xyz.shape[0])

    return rad_of_gyration


# this function is from the alphafold2 code:
# https://github.com/google-deepmind/alphafold/blob/main/alphafold/model/lddt.py
def lddt(predicted_points,
         true_points,
         true_points_mask,
         cutoff=15.,
         per_residue=False):
    """
    Measure (approximate) lDDT for a batch of coordinates.

    lDDT reference:
    Mariani, V., Biasini, M., Barbato, A. & Schwede, T. lDDT: A local
    superposition-free score for comparing protein structures and models using
    distance difference tests. Bioinformatics 29, 2722-2728 (2013).

    lDDT is a measure of the difference between the true distance matrix and the
    distance matrix of the predicted points. The difference is computed only on
    points closer than cutoff *in the true structure*.

    This function does not compute the exact lDDT value that the original paper
    describes because it does not include terms for physical feasibility
    (e.g. bond length violations). Therefore this is only an approximate
    lDDT score.

    Args:
        predicted_points: (batch, length, 3) array of predicted 3D points
        true_points: (batch, length, 3) array of true 3D points
        true_points_mask: (batch, length, 1) binary-valued float array. This mask
            should be 1 for points that exist in the true points.
        cutoff: Maximum distance for a pair of points to be included
        per_residue: If true, return score for each residue. Note that the overall
            lDDT is not exactly the mean of the per_residue lDDT's because some
            residues have more contacts than others.

    Returns:
        An (approximate, see above) lDDT score in the range 0-1.
    """

    assert len(predicted_points.shape) == 3
    assert predicted_points.shape[-1] == 3
    assert true_points_mask.shape[-1] == 1
    assert len(true_points_mask.shape) == 3

    # Compute true and predicted distance matrices.
    dmat_true = np.sqrt(1e-10 + np.sum(
        (true_points[:, :, None] - true_points[:, None, :]) ** 2, axis=-1))

    dmat_predicted = np.sqrt(1e-10 + np.sum(
        (predicted_points[:, :, None] -
         predicted_points[:, None, :]) ** 2, axis=-1))

    dists_to_score = (
        (dmat_true < cutoff).astype(np.float32) * true_points_mask *
        np.transpose(true_points_mask, [0, 2, 1]) *
        (1. - np.eye(dmat_true.shape[1]))  # Exclude self-interaction.
    )

    # Shift unscored distances to be far away.
    dist_l1 = np.abs(dmat_true - dmat_predicted)

    # True lDDT uses a number of fixed bins.
    # We ignore the physical plausibility correction to lDDT, though.
    score = 0.25 * ((dist_l1 < 0.5).astype(np.float32) +
                    (dist_l1 < 1.0).astype(np.float32) +
                    (dist_l1 < 2.0).astype(np.float32) +
                    (dist_l1 < 4.0).astype(np.float32))

    # Normalize over the appropriate axes.
    reduce_axes = (-1,) if per_residue else (-2, -1)
    norm = 1. / (1e-10 + np.sum(dists_to_score, axis=reduce_axes))
    score = norm * (1e-10 + np.sum(dists_to_score * score, axis=reduce_axes))

    return score


def per_residue_ca_lddt(reference_points, sample_points, cutoff: float = 15.) -> np.ndarray:
    '''
    Convenience wrapper around lddt for a single pair of CA traces.

    reference_points, sample_points - (L, 3) arrays of matching CA coordinates
    cutoff - inclusion radius in the reference structure

    returns a (L,) array of per residue lDDT values
    '''
    ref_arr = np.array([reference_points])
    smpl_arr = np.array([sample_points])

    return lddt(
        predicted_points=smpl_arr,
        true_points=ref_arr,
        true_points_mask=np.ones((ref_arr.shape[0], ref_arr.shape[1], 1)),
        per_residue=True,
        cutoff=cutoff,
    )[0]


def vector_to_x(origin: list, destination: list):
    """
    origin: [x, y, z] of current position
    destination: [x, y, z] of destination

    Returns the translation vector to move a point in 3D space to a specified point
    """

    return np.subtract(destination, origin)
