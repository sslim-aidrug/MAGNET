"""Molecular fragmentation using three complementary schemes:

- BRICS (Degen et al., 2008)
- Junction Tree (Jin et al., 2018)
- Murcko scaffold (Bemis and Murcko, 1996)

The fused-ring decomposition follows HiMol (Zang et al., 2023).

All fragmentation methods preserve atom indices from the same parent molecule.

The Junction Tree helpers are derived from the MIT-licensed JT-VAE implementation.
See NOTICE for third-party notices.
"""
import numbers
import re
from collections import defaultdict
from itertools import chain

from rdkit import Chem
from rdkit.Chem import BRICS
from rdkit.Chem.rdchem import RWMol
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree

MST_MAX_WEIGHT = 100      # Junction Tree edge weight cap used by tree_decomp

SCHEMES = ('brics', 'jt', 'murcko')


class FragmentationError(RuntimeError):
    pass


class MissingSchemeFragments(FragmentationError):
    """Raised when a required fragmentation scheme produces no fragments."""

    def __init__(self, empty_schemes, row_id):
        self.empty_schemes = tuple(empty_schemes)
        self.row_id = row_id
        super().__init__(f"Missing fragment schemes {self.empty_schemes} (source_row_id={row_id})")


def _with_atom_map_numbers(parent_mol):
    mol = Chem.Mol(parent_mol)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx())
    return mol

def murcko_fragments(parent_mol):
    """Scaffold + side chains; bonds between scaffold and non-scaffold atoms are cut."""
    mol = _with_atom_map_numbers(parent_mol)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None:
        return [[atom.GetAtomMapNum() for atom in mol.GetAtoms()]]
    scaffold_indices = {atom.GetAtomMapNum() for atom in scaffold.GetAtoms()}

    bonds_to_break = []
    for bond in mol.GetBonds():
        a1, a2 = bond.GetBeginAtom().GetAtomMapNum(), bond.GetEndAtom().GetAtomMapNum()
        if (a1 in scaffold_indices) != (a2 in scaffold_indices):
            bonds_to_break.append((a1, a2))
    rw_mol = Chem.RWMol(mol)
    for a1, a2 in bonds_to_break:
        rw_mol.RemoveBond(a1, a2)
    return [[atom.GetAtomMapNum() for atom in frag.GetAtoms()]
            for frag in Chem.GetMolFrags(rw_mol, asMols=True, sanitizeFrags=False)]

def jt_fragments(parent_mol):
    """Junction Tree cliques: non-ring bonds, SSSR rings (merged when sharing >2 atoms), singleton junction atoms.
    This function returns the cliques as lists of atom indices without constructing tree edges."""
    mol = Chem.Mol(parent_mol)
    n_atoms = mol.GetNumAtoms()
    if n_atoms == 1:
        return [[0]]

    cliques = []
    for bond in mol.GetBonds():
        if not bond.IsInRing():
            cliques.append([bond.GetBeginAtom().GetIdx(), bond.GetEndAtom().GetIdx()])
    cliques.extend([list(x) for x in Chem.GetSymmSSSR(mol)])

    nei_list = [[] for _ in range(n_atoms)]
    for i in range(len(cliques)):
        for atom in cliques[i]:
            nei_list[atom].append(i)

    for i in range(len(cliques)):
        if len(cliques[i]) <= 2:
            continue
        for atom in cliques[i]:
            for j in nei_list[atom]:
                if i >= j or len(cliques[j]) <= 2:
                    continue
                if len(set(cliques[i]) & set(cliques[j])) > 2:
                    cliques[i].extend(cliques[j])
                    cliques[i] = list(set(cliques[i]))
                    cliques[j] = []

    cliques = [c for c in cliques if len(c) > 0]
    nei_list = [[] for _ in range(n_atoms)]
    for i in range(len(cliques)):
        for atom in cliques[i]:
            nei_list[atom].append(i)

    for atom in range(n_atoms):
        if len(nei_list[atom]) <= 1:
            continue
        cnei = nei_list[atom]
        bonds = [c for c in cnei if len(cliques[c]) == 2]
        rings = [c for c in cnei if len(cliques[c]) > 4]
        if len(bonds) > 2 or (len(bonds) == 2 and len(cnei) > 2) or len(rings) > 2:
            cliques.append([atom])
    return cliques

def _is_fused_ring_fragment(frag):
    rings = frag.GetRingInfo().AtomRings()
    if len(rings) <= 1:
        return False
    for i, ring1 in enumerate(rings):
        for j, ring2 in enumerate(rings):
            if i < j and len(set(ring1) & set(ring2)) >= 2:
                return True
    return False


def _split_fused_rings(frag, atom_map):
    """Fused-ring split: each minimum ring becomes a fragment, the remaining non-ring atoms form one more."""
    rings = frag.GetRingInfo().AtomRings()
    if len(rings) <= 1:
        return [[atom_map[a.GetIdx()] for a in frag.GetAtoms()]]
    out, ring_atoms = [], set()
    for ring in rings:
        ring_atoms.update(ring)
        out.append([atom_map[idx] for idx in ring])
    non_ring = set(range(frag.GetNumAtoms())) - ring_atoms
    if non_ring:
        out.append([atom_map[idx] for idx in non_ring])
    return out


def brics_fragments(parent_mol):
    mol = _with_atom_map_numbers(parent_mol)
    rw_mol = RWMol(mol)
    for bond in BRICS.FindBRICSBonds(mol):
        a1, a2 = bond[0]
        rw_mol.RemoveBond(a1, a2)
    out = []
    for frag in Chem.GetMolFrags(rw_mol, asMols=True, sanitizeFrags=False):
        atom_map = {atom.GetIdx(): atom.GetAtomMapNum() for atom in frag.GetAtoms()}
        if _is_fused_ring_fragment(frag):
            out.extend(_split_fused_rings(frag, atom_map))
        else:
            out.append([atom.GetAtomMapNum() for atom in frag.GetAtoms()])
    return out


FRAGMENTERS = {'brics': brics_fragments, 'jt': jt_fragments, 'murcko': murcko_fragments}


def _validated_fragment(raw, n_atoms, scheme, row_id):
    atoms = []
    for a in raw:
        if isinstance(a, bool) or not isinstance(a, numbers.Integral):
            raise FragmentationError(f"{scheme}: non-integer atom index {a!r} (source_row_id={row_id})")
        atoms.append(int(a))
    if not atoms:
        raise FragmentationError(f"{scheme}: empty fragment (source_row_id={row_id})")
    if len(set(atoms)) != len(atoms):
        raise FragmentationError(f"{scheme}: duplicate atom index in fragment {atoms} (source_row_id={row_id})")
    if min(atoms) < 0 or max(atoms) >= n_atoms:
        raise FragmentationError(f"{scheme}: atom index out of range 0..{n_atoms - 1}: {atoms} (source_row_id={row_id})")
    return tuple(sorted(atoms))


def fragment_molecule(record, strict_coverage=False, diagnostics=None, require_three_schemes=False):
    """Atom-index sets per scheme for one record: {'brics': [...], 'jt': [...], 'murcko': [...]}.

    Each fragment is a sorted tuple of parent atom indices.  Nothing is repaired or extended, and a partial
    result is never returned: invalid indices, empty fragments, BRICS/Murcko not covering every atom, and JT
    dropping a bonded atom all raise FragmentationError.  JT may legitimately omit isolated atoms
    (counter-ions, water) and be empty for a bond-free molecule; strict_coverage=True rejects any JT omission.
    require_three_schemes=True raises MissingSchemeFragments for an empty scheme before the coverage checks.
    """
    row_id = record.get('source_row_id')
    try:
        parent = record['parent_mol']
        n_atoms = parent.GetNumAtoms()
        if n_atoms == 0:
            raise FragmentationError(f"empty parent mol (source_row_id={row_id})")
        raw = {}
        for scheme in SCHEMES:
            raw[scheme] = [_validated_fragment(f, n_atoms, scheme, row_id) for f in FRAGMENTERS[scheme](parent)]
        if not raw['jt'] and parent.GetNumBonds() > 0:
            raise FragmentationError(f"jt: unexpectedly empty for bonded molecule (source_row_id={row_id})")
        empty = [s for s in SCHEMES if not raw[s]]
        if require_three_schemes and empty:
            raise MissingSchemeFragments(empty, row_id)

        out, missing = {}, {}
        for scheme in SCHEMES:
            frags = raw[scheme]
            uncovered = sorted(set(range(n_atoms)) - set().union(*map(set, frags)))
            if uncovered:
                if scheme != 'jt':
                    raise FragmentationError(f"{scheme}: uncovered atoms {uncovered} (source_row_id={row_id})")
                bonded = [i for i in uncovered if parent.GetAtomWithIdx(i).GetDegree() != 0]
                if bonded:
                    raise FragmentationError(f"jt: missed bonded atoms {bonded} (source_row_id={row_id})")
                missing[scheme] = uncovered
            out[scheme] = frags
    except FragmentationError:
        raise
    except Exception as e:
        raise FragmentationError(f"fragmentation failed (source_row_id={row_id}): {type(e).__name__}: {e}") from e
    if missing and strict_coverage:
        raise FragmentationError(f"uncovered atoms {missing} (source_row_id={row_id})")
    if diagnostics is not None:
        diagnostics['coverage'] = missing
        diagnostics['jt_empty'] = len(out['jt']) == 0
    return out



def merge_groups(fragments):
    """Identical atom-index sets across schemes -> one node. Returns {atom_set: [(scheme, k), ...]}.
    A scheme appearing twice in one node (identical fragments within a scheme) raises FragmentationError."""
    groups = defaultdict(list)
    for scheme in SCHEMES:
        for k, atoms in enumerate(fragments[scheme]):
            groups[tuple(atoms)].append((scheme, k))
    for atoms, members in groups.items():
        schemes = [s for s, _ in members]
        if len(schemes) != len(set(schemes)):
            raise FragmentationError(f"same-scheme duplicate in merged node {atoms}: {members}")
    return dict(groups)


def convert_smiles_to_mol_objects(smiles_list):
    mol_objects = []
    for smiles in smiles_list:
        cleaned_smiles = remove_atom_mapping(smiles)
        try:
            mol = Chem.MolFromSmiles(cleaned_smiles, sanitize=False)
            if mol is not None:
                smiles_with_aromaticity = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
                mol_objects.append(smiles_with_aromaticity)
        except Exception as e:
            print(f"Failed to create Mol object from: {cleaned_smiles}, error: {e}")
    return mol_objects


def remove_atom_mapping(smiles):
    return re.sub(r'\:\d+\]', ']', smiles)


def set_atom_map_numbers(mol):
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx())
    return mol


def murcko_decompose(mol):
    murcko_indices = []
    murcko_mols = []
    bonds_to_break_murcko = []

    try:
        set_atom_map_numbers(mol)
    except Exception as e:
        print(f"Error in set_atom_map_numbers: {e}")

    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if scaffold is None:
            print("Scaffold is None, returning full molecule as a fragment.")
            indices = [atom.GetAtomMapNum() for atom in mol.GetAtoms()]
            murcko_indices.append(indices)
            murcko_mols.append(mol)
            return murcko_indices, murcko_mols, bonds_to_break_murcko
    except Exception as e:
        print(f"Error in MurckoScaffold.GetScaffoldForMol: {e}")

    try:
        scaffold_indices = list(atom.GetAtomMapNum() for atom in scaffold.GetAtoms())
    except Exception as e:
        print(f"Error extracting scaffold indices: {e}")

    try:
        rw_mol = Chem.RWMol(mol)
        for bond in mol.GetBonds():
            atom1 = bond.GetBeginAtom()
            atom2 = bond.GetEndAtom()

            if (atom1.GetAtomMapNum() in scaffold_indices and atom2.GetAtomMapNum() not in scaffold_indices) or \
               (atom2.GetAtomMapNum() in scaffold_indices and atom1.GetAtomMapNum() not in scaffold_indices):
                bonds_to_break_murcko.append([atom1.GetAtomMapNum(), atom2.GetAtomMapNum()])
    except Exception as e:
        print(f"Error in bond analysis: {e}")

    try:
        for atom1_idx, atom2_idx in bonds_to_break_murcko:
            rw_mol.RemoveBond(atom1_idx, atom2_idx)
    except Exception as e:
        print(f"Error removing bonds: {e}")

    try:
        fragment_mols = Chem.GetMolFrags(rw_mol, asMols=True, sanitizeFrags=False)
        for frag in fragment_mols:
            murcko_indices.append([atom.GetAtomMapNum() for atom in frag.GetAtoms()])
            murcko_mols.append(frag)
    except Exception as e:
        print(f"Error extracting fragments: {e}")

    return murcko_indices, murcko_mols, bonds_to_break_murcko


def tree_decomp(mol):
    n_atoms = mol.GetNumAtoms()
    if n_atoms == 1:
        return [[0]], []

    cliques = []
    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtom().GetIdx()
        a2 = bond.GetEndAtom().GetIdx()
        if not bond.IsInRing():  # non-ring
            cliques.append([a1,a2])

    ssr = [list(x) for x in Chem.GetSymmSSSR(mol)]  # ring
    cliques.extend(ssr)

    nei_list = [[] for i in range(n_atoms)]
    for i in range(len(cliques)):
        for atom in cliques[i]:
            nei_list[atom].append(i)

    for i in range(len(cliques)):
        if len(cliques[i]) <= 2: continue
        for atom in cliques[i]:
            for j in nei_list[atom]:
                if i >= j or len(cliques[j]) <= 2: continue
                inter = set(cliques[i]) & set(cliques[j])
                if len(inter) > 2:
                    cliques[i].extend(cliques[j])
                    cliques[i] = list(set(cliques[i]))
                    cliques[j] = []

    cliques = [c for c in cliques if len(c) > 0]
    nei_list = [[] for i in range(n_atoms)]
    for i in range(len(cliques)):
        for atom in cliques[i]:
            nei_list[atom].append(i)

    edges = defaultdict(int)
    for atom in range(n_atoms):
        if len(nei_list[atom]) <= 1:
            continue
        cnei = nei_list[atom]
        bonds = [c for c in cnei if len(cliques[c]) == 2]
        rings = [c for c in cnei if len(cliques[c]) > 4]
        if len(bonds) > 2 or (len(bonds) == 2 and len(cnei) > 2): # One bond clique and two ring cliques do not trigger a singleton junction.
            cliques.append([atom])
            c2 = len(cliques) - 1
            for c1 in cnei:
                edges[(c1,c2)] = 1
        elif len(rings) > 2: # Add a singleton when the atom belongs to at least three ring cliques of size five or more.
            cliques.append([atom])
            c2 = len(cliques) - 1
            for c1 in cnei:
                edges[(c1,c2)] = MST_MAX_WEIGHT - 1
        else:
            for i in range(len(cnei)):
                for j in range(i + 1, len(cnei)):
                    c1,c2 = cnei[i],cnei[j]
                    inter = set(cliques[c1]) & set(cliques[c2])
                    if edges[(c1,c2)] < len(inter):
                        edges[(c1,c2)] = len(inter)  # Store each clique pair with the smaller index first.

    edges = [u + (MST_MAX_WEIGHT-v,) for u,v in edges.items()]
    if len(edges) == 0:
        return cliques, edges

    row,col,data = zip(*edges)
    n_clique = len(cliques)
    clique_graph = csr_matrix( (data,(row,col)), shape=(n_clique,n_clique) )
    junc_tree = minimum_spanning_tree(clique_graph)
    row,col = junc_tree.nonzero()
    edges = [(row[i],col[i]) for i in range(len(row))]
    return (cliques, edges)


def cliques_to_smiles(mol, cliques):
    smiles_list = []
    for clique in cliques:
        atom_indices = list(clique)
        atom_indices.sort()
        emol = Chem.EditableMol(Chem.Mol())

        idx_map = {}
        for idx in atom_indices:
            atom = mol.GetAtomWithIdx(idx)
            new_idx = emol.AddAtom(atom)
            idx_map[idx] = new_idx

        for bond in mol.GetBonds():
            a1 = bond.GetBeginAtomIdx()
            a2 = bond.GetEndAtomIdx()
            if a1 in atom_indices and a2 in atom_indices:
                emol.AddBond(idx_map[a1], idx_map[a2], bond.GetBondType())

        submol = emol.GetMol()
        smiles = Chem.MolToSmiles(submol)
        smiles_list.append(smiles)
    return smiles_list


def is_fused_ring_fragment(mol):
    """
    Check whether any two rings in the fragment share at least two atoms.
    """
    ring_info = mol.GetRingInfo()
    rings = ring_info.AtomRings()

    if len(rings) <= 1:
        return False

    for i, ring1 in enumerate(rings):
        for j, ring2 in enumerate(rings):
            if i < j:
                shared = set(ring1) & set(ring2)
                if len(shared) >= 2:  # Fused rings share at least 2 atoms
                    return True
    return False


def decompose_fused_rings_himol(frag_mol, original_atom_map):
    """
    HiMol Rule: Decompose fused ring fragments into minimum rings.

    Args:
        frag_mol: Fragment molecule (may contain fused rings)
        original_atom_map: Mapping from fragment atom idx to original atom map number

    Returns:
        List of (atom_indices, mol) tuples for each minimum ring + non-ring parts
    """
    ring_info = frag_mol.GetRingInfo()
    rings = ring_info.AtomRings()

    if len(rings) <= 1:
        indices = [original_atom_map[atom.GetIdx()] for atom in frag_mol.GetAtoms()]
        return [(indices, frag_mol)]

    results = []
    ring_atoms_all = set()

    for ring in rings:
        ring_set = set(ring)
        ring_atoms_all.update(ring_set)

        ring_indices = [original_atom_map[idx] for idx in ring]

        try:
            atom_map = {idx: i for i, idx in enumerate(ring)}
            edit_mol = RWMol(Chem.MolFromSmiles(''))

            atom_to_new = {}
            for idx in ring:
                atom = frag_mol.GetAtomWithIdx(idx)
                new_idx = edit_mol.AddAtom(Chem.Atom(atom.GetAtomicNum()))
                edit_mol.GetAtomWithIdx(new_idx).SetAtomMapNum(original_atom_map[idx])
                atom_to_new[idx] = new_idx

            for bond in frag_mol.GetBonds():
                begin_idx = bond.GetBeginAtomIdx()
                end_idx = bond.GetEndAtomIdx()
                if begin_idx in ring_set and end_idx in ring_set:
                    edit_mol.AddBond(atom_to_new[begin_idx], atom_to_new[end_idx], bond.GetBondType())

            ring_mol = edit_mol.GetMol()
            results.append((ring_indices, ring_mol))
        except:
            results.append((ring_indices, None))

    all_atoms = set(range(frag_mol.GetNumAtoms()))
    non_ring_atoms = all_atoms - ring_atoms_all

    if non_ring_atoms:
        non_ring_indices = [original_atom_map[idx] for idx in non_ring_atoms]
        if len(non_ring_indices) > 0:
            results.append((non_ring_indices, None))

    return results


def brics_decompose(mol):
    """
    BRICS + HiMol decomposition.
    Standard BRICS + HiMol rule (decompose fused rings into minimum rings).
    """
    set_atom_map_numbers(mol)
    rw_mol_brics = RWMol(mol)

    bonds_to_break_brics = list(BRICS.FindBRICSBonds(mol))
    for bond in bonds_to_break_brics:
        atom1, atom2 = bond[0]
        rw_mol_brics.RemoveBond(atom1, atom2)

    brics_fragments = Chem.GetMolFrags(rw_mol_brics, asMols=True, sanitizeFrags=False)

    brics_fragment_indices = []
    brics_mols = []

    for frag in brics_fragments:
        original_atom_map = {atom.GetIdx(): atom.GetAtomMapNum() for atom in frag.GetAtoms()}

        if is_fused_ring_fragment(frag):
            himol_results = decompose_fused_rings_himol(frag, original_atom_map)
            for indices, ring_mol in himol_results:
                brics_fragment_indices.append(indices)
                if ring_mol is not None:
                    brics_mols.append(ring_mol)
                else:
                    brics_mols.append(frag)  # Fallback to original fragment
        else:
            indices = [atom.GetAtomMapNum() for atom in frag.GetAtoms()]
            brics_fragment_indices.append(indices)
            brics_mols.append(frag)

    return brics_fragment_indices, brics_mols, bonds_to_break_brics
