"""Generate and validate fragment SMILES candidates."""
import re
from dataclasses import dataclass
from typing import Optional

from rdkit import Chem

from .fragmentation import SCHEMES


PARSE = Chem.SmilesParserParams()
PARSE.sanitize = False
PARSE.removeHs = False


class SchemeCandidateError(RuntimeError):
    pass


@dataclass(frozen=True)
class SchemeSmilesCandidate:
    scheme: str
    fragment_idx: int
    atom_indices: tuple
    raw_smiles: Optional[str]           # original string (maps removed, sanitize=False canonical)
    mapped_smiles: Optional[str] = None  # fragment SMILES with parent atom maps (BRICS / Murcko / parent recovery)
    extraction_error: Optional[str] = None
    map_offset: int = 0                  # atom map = parent index + map_offset (offset 0: map 0 = parent atom 0)
    raw_to_parent: Optional[tuple] = None  # raw_smiles atom i -> parent atom (known for parent re-extractions)


@dataclass(frozen=True)
class CandidateCheck:
    candidate: SchemeSmilesCandidate
    valid: bool
    reason: str                          # 'OK' or failure category
    normalized: Optional[str] = None     # canonical, isomeric, aromatic SMILES of the valid candidate
    normalized_nostereo: Optional[str] = None
    detail: Optional[str] = None         # underlying reason for RAW_MAPPED_MISMATCH / NORMALIZED_STRUCTURE_MISMATCH
    stereo: Optional[tuple] = None       # ((STEREO_*, count), ...) of the normalized string, valid candidates only


def _decomposition():
    """Return the fragmentation module used to generate candidate SMILES."""
    from . import fragmentation as gc
    return gc


def _convert_fragment_smiles(smiles):
    """Convert a fragment SMILES string, returning None if parsing fails."""
    out = _decomposition().convert_smiles_to_mol_objects([smiles])
    return out[0] if out else None


def _scheme_outputs(parent):
    """{scheme: [(atom_set, mapped_smiles_or_None, plain_smiles)]} from the decomposition functions."""
    gc = _decomposition()
    out = {}
    idx, mols, _ = gc.brics_decompose(Chem.Mol(parent))
    out['brics'] = [(tuple(sorted(i)), Chem.MolToSmiles(m), Chem.MolToSmiles(m)) for i, m in zip(idx, mols)]
    idx, mols, _ = gc.murcko_decompose(Chem.Mol(parent))
    out['murcko'] = [(tuple(sorted(i)), Chem.MolToSmiles(m, kekuleSmiles=False), Chem.MolToSmiles(m, kekuleSmiles=False))
                     for i, m in zip(idx, mols)]
    mol = Chem.Mol(parent)
    cliques, _ = gc.tree_decomp(mol)
    out['jt'] = [(tuple(sorted(c)), None, s) for c, s in zip(cliques, gc.cliques_to_smiles(mol, cliques))]
    return out


def collect_scheme_candidates(record, fragments):
    """{scheme: [SchemeSmilesCandidate per fragment_idx of fragments[scheme]]}."""
    row_id = record.get('source_row_id')
    scheme_outputs = _scheme_outputs(record['parent_mol'])
    result = {}
    for scheme in SCHEMES:
        by_atoms = {}
        for atoms, mapped, plain in scheme_outputs[scheme]:
            if atoms in by_atoms:
                raise SchemeCandidateError(f"{scheme}: duplicate atom set {atoms} (source_row_id={row_id})")
            by_atoms[atoms] = (mapped, plain)
        frag_sets = [tuple(f) for f in fragments[scheme]]
        if sorted(frag_sets) != sorted(by_atoms):
            raise SchemeCandidateError(f"{scheme}: decomposition atom sets differ from the fragmentation output (source_row_id={row_id})")
        cands = []
        for k, atoms in enumerate(frag_sets):
            mapped, plain = by_atoms[atoms]
            try:
                raw = _convert_fragment_smiles(plain)
                err = None if raw is not None else 'fragment SMILES could not be parsed'
            except Exception as e:
                raw, err = None, f"{type(e).__name__}: {e}"
            cands.append(SchemeSmilesCandidate(scheme, k, atoms, raw, mapped, err))
        result[scheme] = cands
    return result

def _parse(smiles):
    m = Chem.MolFromSmiles(smiles, PARSE)
    if m is not None:
        m.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(m)
    return m


def _strip(m, stereo=False):
    m = Chem.Mol(m)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
        if stereo:
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    if stereo:
        for b in m.GetBonds():
            b.SetStereo(Chem.BondStereo.STEREONONE)
            b.SetBondDir(Chem.BondDir.NONE)
    return m


def _topology(m):
    """Same graph with every atom an aliphatic carbon and every bond single (connectivity only)."""
    rw = Chem.RWMol(m)
    for a in rw.GetAtoms():
        a.SetAtomicNum(6); a.SetIsAromatic(False); a.SetFormalCharge(0); a.SetIsotope(0)
        a.SetNumExplicitHs(0); a.SetNoImplicit(True); a.SetAtomMapNum(0)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE); b.SetIsAromatic(False)
        b.SetStereo(Chem.BondStereo.STEREONONE); b.SetBondDir(Chem.BondDir.NONE)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(out)
    return out


def _reference(parent, atom_ids):
    """Parent node written like a node string (no atom maps, so cut atoms get re-derived H as in the candidates;
    stereo stripped, isotopes kept) and its atom -> parent index list (from the writer's atom output order)."""
    m = _strip(parent, stereo=True)
    smi = Chem.MolFragmentToSmiles(m, atomsToUse=list(atom_ids), kekuleSmiles=False, isomericSmiles=True,
                                   canonical=False)
    order = list(m.GetPropsAsDict(True, True)['_smilesAtomOutputOrder'])
    ref = _parse(smi)
    assert ref.GetNumAtoms() == len(order) == len(atom_ids)
    return ref, order


def _important_h(a):
    """Parent atoms whose hydrogen count is part of the structure: charged atoms, aromatic heteroatoms ([nH]) and
    atoms written with explicit H in the parent ([SiH2], [AsH], [C@@H])."""
    return a.GetFormalCharge() != 0 or (a.GetIsAromatic() and a.GetSymbol() != 'C') or a.GetNumExplicitHs() > 0


_REASON_RANK = {'BOND_TYPE_MISMATCH': 0, 'BOND_CONNECTIVITY_MISMATCH': 1, 'BOND_COUNT_MISMATCH': 2,
                'HYDROGEN_MISMATCH': 3, 'AROMATICITY_MISMATCH': 4, 'ATOM_IDENTITY_MISMATCH': 5}


def _check_mapping(cand, parent, to_parent, internal, sel, skip_aromatic_h=False):
    """First failure category for a candidate-atom -> parent-atom mapping, or None if it is consistent.
    H: total H count compared on important atoms (_important_h) with no bond cut by the node; cut atoms get their
    hydrogens re-derived by the SMILES writer (e.g. a nitro N in a 2-atom JT clique is written [NH3+]). The total
    (not explicit) count is compared so that [C@@H] vs C (same H, bracket only for stereo) is not a mismatch."""
    for a in cand.GetAtoms():
        p = parent.GetAtomWithIdx(to_parent[a.GetIdx()])
        if (a.GetSymbol(), a.GetIsotope(), a.GetFormalCharge()) != (p.GetSymbol(), p.GetIsotope(), p.GetFormalCharge()):
            return 'ATOM_IDENTITY_MISMATCH'
        if a.GetIsAromatic() != p.GetIsAromatic():
            return 'AROMATICITY_MISMATCH'
        uncut = all(n.GetIdx() in sel for n in p.GetNeighbors())
        if uncut and _important_h(p) and a.GetTotalNumHs() != p.GetTotalNumHs():
            if not (skip_aromatic_h and p.GetIsAromatic() and p.GetSymbol() != 'C' and p.GetFormalCharge() == 0):
                return 'HYDROGEN_MISMATCH'
    if cand.GetNumBonds() != len(internal):
        return 'BOND_COUNT_MISMATCH'
    for b in cand.GetBonds():
        key = tuple(sorted((to_parent[b.GetBeginAtomIdx()], to_parent[b.GetEndAtomIdx()])))
        if key not in internal:
            return 'BOND_CONNECTIVITY_MISMATCH'
        if internal[key] != b.GetBondType():
            return 'BOND_TYPE_MISMATCH'
    return None

STEREO_PRESERVED = 'STEREO_PRESERVED'
STEREO_CUT_LOSS = 'STEREO_CUT_LOSS'
STEREO_MISMATCH = 'STEREO_MISMATCH'
STEREO_UNEXPECTED_LOSS = 'STEREO_UNEXPECTED_LOSS'
STEREO_REFERENCE_UNRESOLVED = 'STEREO_REFERENCE_UNRESOLVED'
_STEREO_KEYS = (STEREO_PRESERVED, STEREO_CUT_LOSS, STEREO_MISMATCH, STEREO_UNEXPECTED_LOSS, STEREO_REFERENCE_UNRESOLVED)
_CHIRAL = (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
_DB_STEREO = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS)
_TRANS = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS)

_WRITER = Chem.SmilesWriteParams()
_WRITER.canonical = True
_WRITER.doIsomericSmiles = True
_WRITER.doKekule = False
_WRITER.cleanStereo = False      # the canonical stereo clean-up can invert centres whose ligands differ only in charge


def _write(m):
    """Canonical isomeric SMILES of a sanitize=False molecule.  Hybridization is set first so that the
    canonical writer resolves the tag of 3-coordinate (lone-pair) centres.
    Returns (smiles, atom output order)."""
    m = Chem.Mol(m)
    m.UpdatePropertyCache(strict=False)
    Chem.SetHybridization(m)
    smi = Chem.MolToSmiles(m, _WRITER)
    return smi, tuple(m.GetPropsAsDict(True, True)['_smilesAtomOutputOrder'])


def _potential(m):
    """(atoms, bond atom pairs) that are stereo elements of the graph of m (own indices).
    Atoms: tagged centres accepted both by RDKit's graph-based FindPotentialStereo (flagPossible) and by the
    older perception (AssignStereochemistry cleanIt) on the same molecule with hybridization set.
    Bonds: FindPotentialStereo."""
    m = Chem.Mol(m)
    m.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(m)
    Chem.SetHybridization(m)
    atoms, bonds = set(), set()
    for si in Chem.FindPotentialStereo(Chem.Mol(m), cleanIt=False, flagPossible=True):
        if si.type == Chem.StereoType.Atom_Tetrahedral:
            atoms.add(si.centeredOn)
        elif si.type == Chem.StereoType.Bond_Double:
            b = m.GetBondWithIdx(si.centeredOn)
            bonds.add(tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))))
    tagged = {a.GetIdx() for a in m.GetAtoms() if a.GetChiralTag() in _CHIRAL}
    if tagged & atoms:
        ref_mol = Chem.Mol(m)
        Chem.AssignStereochemistry(ref_mol, cleanIt=True, force=True)
        kept = {a.GetIdx() for a in ref_mol.GetAtoms() if a.GetChiralTag() in _CHIRAL}
        atoms = (atoms - tagged) | (atoms & kept)
    return atoms, bonds


def _declared(m):
    """Copy with E/Z set from the written bond directions (STEREOCIS / STEREOTRANS); chiral tags as written."""
    m = Chem.Mol(m)
    m.UpdatePropertyCache(strict=False)
    Chem.SetBondStereoFromDirections(m)
    return m


def normalize_with_order(smiles):
    """(isomeric, non-isomeric, atom order) canonical SMILES of a candidate string, aromaticity as written
    (sanitize=False). Stereo tags / E/Z on atoms and bonds that are not potential stereo elements of the string's own
    graph are removed; written with cleanStereo=False so that no remaining configuration is changed.
    order[j] = index in the input string of atom j of the isomeric output."""
    m = _declared(_parse(smiles))
    pa, pb = _potential(m)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
        if a.GetIdx() not in pa:
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in m.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) not in pb:
            b.SetStereo(Chem.BondStereo.STEREONONE)
        if b.GetBondType() != Chem.BondType.DOUBLE:
            b.SetBondDir(Chem.BondDir.NONE)   # directions are re-derived from the double-bond stereo by the writer
    iso, order = _write(m)
    flat, _ = _write(_strip(m, stereo=True))   # stereo removed, isotopes kept
    return iso, flat, order


def normalize(smiles):
    iso, flat, _ = normalize_with_order(smiles)
    return iso, flat


def _parity(a, b):
    """+1 if list b is an even permutation of list a, else -1 (elements unique)."""
    pos = {x: i for i, x in enumerate(a)}
    perm = [pos[x] for x in b]
    sign, seen = 1, [False] * len(perm)
    for i in range(len(perm)):
        if seen[i]:
            continue
        j, n = i, 0
        while not seen[j]:
            seen[j] = True; j = perm[j]; n += 1
        if n % 2 == 0:
            sign = -sign
    return sign


def _local_stereo(m):
    """Declared stereo elements of m in its own atom indices (translated per mapping):
    centres {atom: (tag sign, neighbour atoms in bond order, 'H' for hydrogens)} with H explicit;
    double bonds [(begin, end, stereo atom on begin side, on end side, trans, begin neighbours, end neighbours)]."""
    centres = {}
    if any(a.GetChiralTag() in _CHIRAL for a in m.GetAtoms()):
        n = m.GetNumAtoms()
        h = Chem.AddHs(m)
        for a in h.GetAtoms():
            if a.GetIdx() >= n or a.GetChiralTag() not in _CHIRAL:
                continue
            nb = [o if o < n else 'H' for o in (bd.GetOtherAtomIdx(a.GetIdx()) for bd in a.GetBonds())]
            if len(nb) not in (3, 4) or nb.count('H') > 1:
                continue   # not a centre in this representation (3 = lone-pair centre, e.g. sulfoxide)
            centres[a.GetIdx()] = (1 if a.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CCW else -1, nb)
    bonds = []
    for bd in m.GetBonds():
        if bd.GetBondType() != Chem.BondType.DOUBLE or bd.GetStereo() not in _DB_STEREO:
            continue
        st = list(bd.GetStereoAtoms())
        if len(st) != 2:
            continue
        bi, ei = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        nbi = [x.GetIdx() for x in m.GetAtomWithIdx(bi).GetNeighbors() if x.GetIdx() != ei]
        nbe = [x.GetIdx() for x in m.GetAtomWithIdx(ei).GetNeighbors() if x.GetIdx() != bi]
        if not nbi or not nbe:
            continue
        bonds.append((bi, ei, st[0], st[1], bd.GetStereo() in _TRANS, nbi, nbe))
    return centres, bonds


def _translate(local, to_parent):
    """Local stereo elements keyed by parent indices: centres {parent atom: (sign, neighbour labels)},
    bonds {(parent i, parent j) sorted: trans of the lowest-parent-index heavy neighbour on each side}."""
    centres, bonds = local
    cc = {to_parent[k]: (sg, [x if x == 'H' else to_parent[x] for x in nb]) for k, (sg, nb) in centres.items()}
    cb = {}
    for bi, ei, s1, s2, trans, nbi, nbe in bonds:
        if to_parent[bi] > to_parent[ei]:
            bi, ei, s1, s2, nbi, nbe = ei, bi, s2, s1, nbe, nbi
        if min(nbi, key=lambda x: to_parent[x]) != s1:
            trans = not trans
        if min(nbe, key=lambda x: to_parent[x]) != s2:
            trans = not trans
        cb[(to_parent[bi], to_parent[ei])] = trans
    return cc, cb



def _node_source(parent, atom_ids):
    """Parent copy for MolFragmentToSmiles: atom maps cleared, E/Z of bonds not inside the node cleared,
    which cannot be written for a fragment."""
    m = Chem.Mol(parent)
    sel = set(atom_ids)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    for b in m.GetBonds():
        if not (b.GetBeginAtomIdx() in sel and b.GetEndAtomIdx() in sel) and b.GetStereo() != Chem.BondStereo.STEREONONE:
            b.SetStereo(Chem.BondStereo.STEREONONE)
    return m


def capped_node(parent, atom_ids):
    """The parent node as a molecule (no SMILES round trip): atoms outside the node removed, every cut single bond
    capped by a hydrogen in the cut neighbour's place (folded into the H count), chiral tags corrected for the new
    neighbour order (parity); the final H count of each cut atom is the one the SMILES writer gives (_writer_h); E/Z of in-node double bonds re-expressed on in-node / cap neighbours, bonds outside the
    node without stereo. Returns (mol, to_parent) with to_parent[i] = parent index of atom i. Writing this molecule
    keeps definable stereo that MolFragmentToSmiles drops (it clears the tag of a centre whose neighbour is cut)."""
    sel = set(atom_ids)
    rw = Chem.RWMol(parent)
    for a in rw.GetAtoms():
        a.SetAtomMapNum(0)
        a.SetIntProp('_pidx', a.GetIdx())
    old_nb = {a.GetIdx(): [b.GetOtherAtomIdx(a.GetIdx()) for b in a.GetBonds()]
              for a in rw.GetAtoms() if a.GetIdx() in sel and a.GetChiralTag() in _CHIRAL}
    cap_of = {}                                   # (node atom, cut neighbour) -> cap H atom index
    for b in list(parent.GetBonds()):
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if (i in sel) == (j in sel) or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        a, o = (i, j) if i in sel else (j, i)
        h = rw.AddAtom(Chem.Atom(1))
        rw.AddBond(a, h, Chem.BondType.SINGLE)
        cap_of[(a, o)] = h
    for (a, o) in cap_of:
        rw.RemoveBond(a, o)
    for a, old in old_nb.items():
        atom = rw.GetAtomWithIdx(a)
        expected = [cap_of.get((a, o), o) for o in old if o in sel or (a, o) in cap_of]
        now = [bd.GetOtherAtomIdx(a) for bd in atom.GetBonds()]
        if sorted(expected) != sorted(now):
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)      # a non-single cut bond: not expressible
        elif _parity(expected, now) < 0:
            atom.InvertChirality()
    for b in parent.GetBonds():
        bi, ei = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        nb = rw.GetBondBetweenAtoms(bi, ei)
        if not (bi in sel and ei in sel) or b.GetBondType() != Chem.BondType.DOUBLE:
            continue
        nb.SetStereo(Chem.BondStereo.STEREONONE)
        st = list(b.GetStereoAtoms())
        if b.GetStereo() not in _DB_STEREO or len(st) != 2:
            continue
        sides = []
        for end, other, s in ((bi, ei, st[0]), (ei, bi, st[1])):
            ins = sorted(x.GetIdx() for x in parent.GetAtomWithIdx(end).GetNeighbors() if x.GetIdx() != other
                         and x.GetIdx() in sel)
            caps = sorted(cap_of[(end, x.GetIdx())] for x in parent.GetAtomWithIdx(end).GetNeighbors()
                          if (end, x.GetIdx()) in cap_of)
            ref = ins[0] if ins else (caps[0] if caps else None)
            if ref is None:
                break
            ref_parent = ref if ref in sel else next(o for (e, o), h in cap_of.items() if h == ref and e == end)
            sides.append((ref, ref_parent == s))
        if len(sides) != 2:
            continue
        trans = b.GetStereo() in _TRANS
        trans ^= (not sides[0][1]) ^ (not sides[1][1])
        nb.SetStereoAtoms(sides[0][0], sides[1][0])
        nb.SetStereo(Chem.BondStereo.STEREOTRANS if trans else Chem.BondStereo.STEREOCIS)
    for b in rw.GetBonds():
        if not (b.GetBeginAtomIdx() in sel and b.GetEndAtomIdx() in sel) and b.GetBondType() == Chem.BondType.DOUBLE:
            b.SetStereo(Chem.BondStereo.STEREONONE)
        b.SetBondDir(Chem.BondDir.NONE)
    for i in sorted((a.GetIdx() for a in parent.GetAtoms() if a.GetIdx() not in sel), reverse=True):
        rw.RemoveAtom(i)
    for a in rw.GetAtoms():
        if a.GetAtomicNum() == 1 and a.HasProp('_pidx'):
            a.SetIntProp('_iso', a.GetIsotope())
            a.SetIsotope(999)
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    ps = Chem.RemoveHsParameters()
    ps.removeDefiningBondStereo = True
    ps.removeDegreeZero = False
    ps.removeIsotopes = False
    m = Chem.RemoveHs(m, ps, sanitize=False)
    for a in m.GetAtoms():
        if a.HasProp('_iso'):
            a.SetIsotope(a.GetIntProp('_iso'))
    to_parent = [a.GetIntProp('_pidx') for a in m.GetAtoms()]
    if sorted(to_parent) != sorted(atom_ids):
        raise ValueError('capped node does not cover the node atoms')
    wh = _writer_h(parent, atom_ids)
    cut = {a for b in parent.GetBonds() for a in (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
           if (b.GetBeginAtomIdx() in sel) != (b.GetEndAtomIdx() in sel) and a in sel}
    for a in m.GetAtoms():
        if to_parent[a.GetIdx()] in cut:
            a.SetNoImplicit(True)
            a.SetNumExplicitHs(wh[to_parent[a.GetIdx()]])
    m.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(m)
    return m, to_parent


def _writer_h(parent, atom_ids):
    """{parent atom: total H} of the node atoms as written by MolFragmentToSmiles and parsed back (sanitize=False)."""
    m = _strip(_node_source(parent, atom_ids), stereo=True)
    smi = Chem.MolFragmentToSmiles(m, atomsToUse=list(atom_ids), kekuleSmiles=False, isomericSmiles=True,
                                   canonical=False)
    order = list(m.GetPropsAsDict(True, True)['_smilesAtomOutputOrder'])
    back = _parse(smi)
    return {order[i]: a.GetTotalNumHs() for i, a in enumerate(back.GetAtoms())}


def write_capped_node(parent, atom_ids, mapped=False):
    """(SMILES, string atom -> parent index) of capped_node, canonical isomeric aromatic, cleanStereo=False;
    mapped=True writes atom maps = parent index + 1."""
    m, to_parent = capped_node(parent, atom_ids)
    m = Chem.Mol(m)
    pa, pb = _potential(m)        # tags left on atoms / bonds that are no stereo element of the node are not written
    for a in m.GetAtoms():
        a.SetAtomMapNum(to_parent[a.GetIdx()] + 1 if mapped else 0)
        if a.GetIdx() not in pa:
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in m.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) not in pb:
            b.SetStereo(Chem.BondStereo.STEREONONE)
    smi, order = _write(m)
    return smi, tuple(to_parent[i] for i in order)


def node_stereo_reference(parent, atom_ids):
    """(parent_centres, parent_bonds, definable_centres, definable_bonds, unresolved) keyed by parent indices.
    definable_* hold the parent configuration expressed on node atoms (cut neighbours -> 'H'): centres
    {atom: (sign, labels)}, bonds {(i, j): trans of the lowest-index in-node neighbours}. unresolved: definable
    elements whose parent configuration cannot be expressed on the node atoms."""
    sel = set(atom_ids)
    pc = {a.GetIdx() for a in parent.GetAtoms() if a.GetIdx() in sel and a.GetChiralTag() in _CHIRAL}
    pb = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in parent.GetBonds()
          if b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() in _DB_STEREO
          and b.GetBeginAtomIdx() in sel and b.GetEndAtomIdx() in sel}
    if not pc and not pb:
        return pc, pb, {}, {}, set()
    node, order = capped_node(parent, atom_ids)
    ra, rb = _potential(node)
    ra &= {a.GetIdx() for a in node.GetAtoms() if a.GetChiralTag() in _CHIRAL}
    pot_atoms = {order[i] for i in ra}
    pot_bonds = {tuple(sorted((order[i], order[j]))) for i, j in rb}
    dc, db, unresolved = {}, {}, set()
    if pc & pot_atoms:
        n = parent.GetNumAtoms()
        h = Chem.AddHs(parent)
        for k in pc & pot_atoms:
            a = h.GetAtomWithIdx(k)
            labels = [o if (o < n and o in sel) else 'H' for o in (b.GetOtherAtomIdx(k) for b in a.GetBonds())]
            if len(labels) not in (3, 4) or labels.count('H') > 1:
                unresolved.add(k)
                continue
            dc[k] = (1 if a.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CCW else -1, labels)
    for b in parent.GetBonds():
        key = tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
        if key not in pb or key not in pot_bonds:
            continue
        st = list(b.GetStereoAtoms())
        bi, ei = key
        if len(st) != 2:
            s1 = s2 = None
        elif b.GetBeginAtomIdx() == bi:
            s1, s2 = st
        else:
            s2, s1 = st
        nbi = [x.GetIdx() for x in parent.GetAtomWithIdx(bi).GetNeighbors() if x.GetIdx() != ei and x.GetIdx() in sel]
        nbe = [x.GetIdx() for x in parent.GetAtomWithIdx(ei).GetNeighbors() if x.GetIdx() != bi and x.GetIdx() in sel]
        if not nbi or not nbe:
            continue          # a side has no in-node neighbour: E/Z not expressible in the node string (cut loss)
        if s1 is None:
            unresolved.add(key)
            continue
        trans = b.GetStereo() in _TRANS
        if min(nbi) != s1:
            trans = not trans
        if min(nbe) != s2:
            trans = not trans
        db[key] = trans
    return pc, pb, dc, db, unresolved


def compare_stereo(cand_local, to_parent, reference, mode='stored'):
    """{STEREO_*: count} for a candidate's declared stereo under a parent correspondence.
    Stereo the candidate declares on an element the node does not define:
      mode 'stored' (normalized string): STEREO_MISMATCH
      mode 'raw'    (the raw original string): STEREO_MISMATCH only where the parent has no stereo element (a residual tag
                    on a parent element that the cut made undefinable is dropped by normalization)
      mode 'mapped' (atom-mapped string, whose bracket atoms keep the parent H of cut atoms): ignored."""
    pc, pb, dc, db, unresolved = reference
    cc, cb = _translate(cand_local, to_parent)
    out = dict.fromkeys(_STEREO_KEYS, 0)
    if mode != 'mapped':
        for k in set(cc) - set(dc) - unresolved:
            out[STEREO_MISMATCH] += mode == 'stored' or k not in pc
        for k in set(cb) - set(db) - unresolved:
            out[STEREO_MISMATCH] += mode == 'stored' or k not in pb
    for k in pc:
        if k in unresolved:
            out[STEREO_REFERENCE_UNRESOLVED] += 1
        elif k not in dc:
            out[STEREO_CUT_LOSS] += 1
        elif k not in cc:
            out[STEREO_UNEXPECTED_LOSS] += 1
        else:
            (ts, tl), (cs, cl) = dc[k], cc[k]
            out[STEREO_PRESERVED if sorted(map(str, tl)) == sorted(map(str, cl)) and ts * cs == _parity(tl, cl)
                else STEREO_MISMATCH] += 1
    for k in pb:
        if k in unresolved:
            out[STEREO_REFERENCE_UNRESOLVED] += 1
        elif k not in db:
            out[STEREO_CUT_LOSS] += 1
        elif k not in cb:
            out[STEREO_UNEXPECTED_LOSS] += 1
        else:
            out[STEREO_PRESERVED if db[k] == cb[k] else STEREO_MISMATCH] += 1
    return out


def _stereo_reason(st):
    for r in (STEREO_MISMATCH, STEREO_UNEXPECTED_LOSS, STEREO_REFERENCE_UNRESOLVED):
        if st[r]:
            return r
    return None

def _labelled(m, full=False):
    """Topology copy whose isotope encodes (element, charge, isotope, aromatic[, total H]); full=True also keeps the
    bond types. Attribute-aware matching without enumerating automorphisms that cannot be valid."""
    rw = Chem.RWMol(_topology(m))
    for a, src in zip(rw.GetAtoms(), m.GetAtoms()):
        h = src.GetTotalNumHs() + 1 if full else 0
        a.SetIsotope(1 + src.GetAtomicNum() + 200 * (src.GetFormalCharge() + 10) + 10000 * int(src.GetIsAromatic())
                     + 100000 * h + 1000000 * src.GetIsotope())
    if full:
        for b, src in zip(rw.GetBonds(), m.GetBonds()):
            b.SetBondType(src.GetBondType())
    return rw.GetMol()


def _label(a):
    return (a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge(), int(a.GetIsAromatic()))


def _rank_mapping(query, target):
    """Isomorphism query -> target from canonical ranks of the labelled topologies (one search-free correspondence),
    or None when the rank correspondence does not preserve every edge."""
    rq = list(Chem.CanonicalRankAtoms(query, breakTies=True, includeChirality=False))
    rt = list(Chem.CanonicalRankAtoms(target, breakTies=True, includeChirality=False))
    by_rank = {r: i for i, r in enumerate(rt)}
    mp = {i: by_rank[r] for i, r in enumerate(rq)}
    tb = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in target.GetBonds()}
    if any(tuple(sorted((mp[b.GetBeginAtomIdx()], mp[b.GetEndAtomIdx()]))) not in tb for b in query.GetBonds()):
        return None
    if any(query.GetAtomWithIdx(i).GetIsotope() != target.GetAtomWithIdx(j).GetIsotope() for i, j in mp.items()):
        return None
    return mp


MAPPING_SEARCH_LIMIT = 'MAPPING_SEARCH_LIMIT'
MAP_METADATA_INVALID = 'MAP_METADATA_INVALID'
_MAX_MATCHES = 1000


def _mappings(parent, atom_ids, cand, maps_offset, more=False):
    """Candidate-atom -> parent-atom correspondences to try.
      maps_offset 1 (parent re-extraction): the atom maps (parent index + 1) must cover the node exactly, else
                    MAP_METADATA_INVALID;
      maps_offset 0 (original maps, map 0 = parent atom 0): used when they cover the node exactly, else search;
      search      : atom labels (element, isotope, charge, aromatic) must agree as multisets (else
                    ATOM_IDENTITY_MISMATCH / AROMATICITY_MISMATCH); canonical-rank correspondence of the labelled
                    topologies (with bond order + H, then without); when the ranks give none, one labelled
                    substructure match decides between an isomorphism and NO_ISOMORPHISM. more=True adds up to
                    _MAX_MATCHES labelled matches (other automorphisms)."""
    if maps_offset is not None:
        maps = [a.GetAtomMapNum() - maps_offset for a in cand.GetAtoms()]
        if sorted(maps) == sorted(atom_ids):
            return [dict(enumerate(maps))], None
        if maps_offset == 1:
            return [], MAP_METADATA_INVALID
    ref, ref_to_parent = _reference(parent, atom_ids)
    if ref.GetNumBonds() != cand.GetNumBonds():
        return [], 'BOND_COUNT_MISMATCH'
    lc = sorted(_label(a) for a in cand.GetAtoms())
    lr = sorted(_label(a) for a in ref.GetAtoms())
    if lc != lr:
        same_identity = sorted(x[:3] for x in lc) == sorted(x[:3] for x in lr)
        return [], 'AROMATICITY_MISMATCH' if same_identity else 'ATOM_IDENTITY_MISMATCH'
    q, t = _labelled(cand), _labelled(ref)
    mp = _rank_mapping(_labelled(cand, full=True), _labelled(ref, full=True)) or _rank_mapping(q, t)
    if mp is None:
        hit = t.GetSubstructMatch(q, useChirality=False)   # rank failure is not proof of non-isomorphism
        if not hit:
            return [], 'NO_ISOMORPHISM'
        mp = dict(enumerate(hit))
    out = [{qi: ref_to_parent[ri] for qi, ri in mp.items()}]
    if more:
        out += [{qi: ref_to_parent[ri] for qi, ri in enumerate(mt)}
                for mt in t.GetSubstructMatches(q, uniquify=False, useChirality=False, maxMatches=_MAX_MATCHES)]
    return out, None


def check_structure(parent, atom_ids, smiles, maps_offset=None, stereo_reference=None, skip_aromatic_h=False,
                    mapping_hint=None, mode='stored'):
    """(reason, stereo counts) of one SMILES string against the parent node; reason None = consistent.
    mapping_hint {string atom: parent atom} (a known correspondence, e.g. the writer's output order of a parent
    re-extraction) is used alone: it must be a bijection onto the node and pass every check. Otherwise the
    correspondence comes from _mappings; other automorphisms are tried only for a failure that a different
    correspondence could resolve; reaching the search limit is MAPPING_SEARCH_LIMIT."""
    cand = _parse(smiles)
    if cand is None:
        return 'PARSE_FAILED', None
    if cand.GetNumAtoms() != len(atom_ids):
        return 'ATOM_COUNT_MISMATCH', None
    sel = set(atom_ids)
    internal = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))): b.GetBondType()
                for b in parent.GetBonds() if b.GetBeginAtomIdx() in sel and b.GetEndAtomIdx() in sel}
    if mapping_hint is not None:
        if sorted(mapping_hint) != list(range(cand.GetNumAtoms())) or sorted(mapping_hint.values()) != sorted(atom_ids):
            return MAP_METADATA_INVALID, None
        mappings, reason = [dict(mapping_hint)], None
    else:
        mappings, reason = _mappings(parent, atom_ids, cand, maps_offset)
    if not mappings:
        return reason, None
    local = _local_stereo(_declared(_strip(cand))) if stereo_reference is not None else None

    def evaluate(mp):
        r = _check_mapping(cand, parent, mp, internal, sel, skip_aromatic_h)
        if r is not None or local is None:
            return r, None
        st = compare_stereo(local, mp, stereo_reference, mode)
        return _stereo_reason(st), st

    r, st = evaluate(mappings[0])
    if r is None:
        return None, st
    if mapping_hint is not None or len(mappings) > 1 or maps_offset is not None and reason is None and \
            sorted(a.GetAtomMapNum() - maps_offset for a in cand.GetAtoms()) == sorted(atom_ids):
        return r, st            # exact correspondence: no other automorphism to try
    fixable = not (r == STEREO_UNEXPECTED_LOSS and (len(local[0]) < len(stereo_reference[2])
                                                    or len(local[1]) < len(stereo_reference[3])))
    if fixable:
        found = []
        more = _mappings(parent, atom_ids, cand, None, more=True)[0][1:]
        for mp in more:
            r2, st2 = evaluate(mp)
            if r2 is None:
                return None, st2
            found.append(r2)
        if len(more) >= _MAX_MATCHES:
            return MAPPING_SEARCH_LIMIT, None
        if r not in (STEREO_MISMATCH, STEREO_UNEXPECTED_LOSS, STEREO_REFERENCE_UNRESOLVED) and found:
            return min(found + [r], key=lambda x: _REASON_RANK.get(x, -1)), None
    return r, st


def validate_candidate(parent_mol, atom_indices, candidate, stereo_reference=None, skip_aromatic_h=False):
    """Every representation of the candidate is checked against the parent node (structure + stereo):
      mapped_smiles (atom maps = parent index + candidate.map_offset)  -> its own failure reason
      raw_smiles (mode 'raw'; candidate.raw_to_parent used when given) -> RAW_MAPPED_MISMATCH if only the mapped passed
      normalized, the stored string (mode 'stored'; the raw -> parent correspondence is carried through the
      normalization's atom output order when known)                    -> NORMALIZED_STRUCTURE_MISMATCH
    Only when all pass is the candidate valid; stereo counts are those of the normalized string."""
    if candidate.raw_smiles is None:
        return CandidateCheck(candidate, False, 'EXTRACTION_FAILED')
    ref = stereo_reference if stereo_reference is not None else node_stereo_reference(parent_mol, atom_indices)
    if candidate.mapped_smiles is not None:
        r, _ = check_structure(parent_mol, atom_indices, candidate.mapped_smiles, candidate.map_offset, ref,
                               skip_aromatic_h, mode='mapped')
        if r is not None:
            return CandidateCheck(candidate, False, r)
    raw_hint = dict(enumerate(candidate.raw_to_parent)) if candidate.raw_to_parent is not None else None
    r, _ = check_structure(parent_mol, atom_indices, candidate.raw_smiles, None, ref, skip_aromatic_h,
                           mapping_hint=raw_hint, mode='raw')
    if r is not None:
        return CandidateCheck(candidate, False, 'RAW_MAPPED_MISMATCH' if candidate.mapped_smiles is not None else r,
                              detail=r)
    try:
        norm, norm_ns, order = normalize_with_order(candidate.raw_smiles)
    except Exception:
        return CandidateCheck(candidate, False, 'NORMALIZE_FAILED')
    norm_hint = {j: raw_hint[i] for j, i in enumerate(order)} if raw_hint is not None else None
    r, st = check_structure(parent_mol, atom_indices, norm, None, ref, skip_aromatic_h, mapping_hint=norm_hint)
    if r is not None:
        return CandidateCheck(candidate, False, 'NORMALIZED_STRUCTURE_MISMATCH', detail=r)
    return CandidateCheck(candidate, True, 'OK', norm, norm_ns, stereo=tuple(sorted(st.items())))


def atom_differences(parent, atom_ids, smiles, ignore_charge=False):
    """Atom-level differences of a candidate string from the parent node under a structural correspondence
    (elements, isotopes, aromaticity, connectivity and bond types must agree; charges too unless ignore_charge):
    None if no such correspondence exists, else {parent atom: (cut, (parent charge, parent H), (cand charge,
    cand H))} for every atom whose charge or total H differs. Up to _MAX_MATCHES correspondences are tried and the
    one with the fewest uncut differences is returned."""
    cand = _parse(smiles)
    if cand is None or cand.GetNumAtoms() != len(atom_ids):
        return None
    sel = set(atom_ids)
    par = parent
    if ignore_charge:
        cand, par = _neutralized(cand), _neutralized(parent)
    mappings, _ = _mappings(par, atom_ids, cand, None, more=True)
    internal = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))): b.GetBondType()
                for b in parent.GetBonds() if b.GetBeginAtomIdx() in sel and b.GetEndAtomIdx() in sel}
    orig = _parse(smiles)
    best = None
    for mp in mappings:
        ok = cand.GetNumBonds() == len(internal) and all(
            internal.get(tuple(sorted((mp[b.GetBeginAtomIdx()], mp[b.GetEndAtomIdx()])))) == b.GetBondType()
            for b in cand.GetBonds())
        ok = ok and all((a.GetSymbol(), a.GetIsotope(), a.GetIsAromatic()) ==
                        (parent.GetAtomWithIdx(mp[a.GetIdx()]).GetSymbol(), parent.GetAtomWithIdx(mp[a.GetIdx()]).GetIsotope(),
                         parent.GetAtomWithIdx(mp[a.GetIdx()]).GetIsAromatic()) for a in cand.GetAtoms())
        if not ok:
            continue
        diff = {}
        for a in orig.GetAtoms():
            p = parent.GetAtomWithIdx(mp[a.GetIdx()])
            pv, cv = (p.GetFormalCharge(), p.GetTotalNumHs()), (a.GetFormalCharge(), a.GetTotalNumHs())
            if pv != cv:
                diff[p.GetIdx()] = (any(n.GetIdx() not in sel for n in p.GetNeighbors()), pv, cv)
        n_uncut = sum(1 for v in diff.values() if not v[0])
        if best is None or n_uncut < best[0]:
            best = (n_uncut, diff)
            if n_uncut == 0:
                break
    return None if best is None else best[1]


def _neutralized(m):
    rw = Chem.RWMol(m)
    for a in rw.GetAtoms():
        a.SetFormalCharge(0)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out
