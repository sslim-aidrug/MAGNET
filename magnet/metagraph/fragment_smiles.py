"""Select and validate the SMILES of each MAGNET graph node."""
from dataclasses import dataclass
from typing import Optional

from rdkit import Chem

from .scheme_smiles import (PARSE, validate_candidate, check_structure, atom_differences, SchemeSmilesCandidate,
                            node_stereo_reference,
                            write_capped_node, STEREO_PRESERVED, STEREO_CUT_LOSS, STEREO_MISMATCH, STEREO_UNEXPECTED_LOSS)

OK = 'OK'
NO_VALID_CANDIDATE = 'NO_VALID_CANDIDATE'
REPRESENTATION_AMBIGUITY = 'REPRESENTATION_AMBIGUITY'
VALID_CANDIDATE_CONFLICT = 'VALID_CANDIDATE_CONFLICT'
PARENT_RECOVERY_FAILED = 'PARENT_RECOVERY_FAILED'
SCHEME_CANDIDATE = 'SCHEME_CANDIDATE'
PARENT_RECOVERY = 'PARENT_RECOVERY'
PARENT_RECOVERY_CHARGE = 'PARENT_RECOVERY_CHARGE'
PARENT_RECOVERY_AROMATIC_H = 'PARENT_RECOVERY_AROMATIC_H'
PARENT_RECOVERY_STEREO = 'PARENT_RECOVERY_STEREO'
PARENT_RECOVERY_CHARGE_H = 'PARENT_RECOVERY_CHARGE_H'
PARENT_RECOVERY_H_CONFLICT = 'PARENT_RECOVERY_H_CONFLICT'
PARENT_RECOVERY_REPRESENTATION = 'PARENT_RECOVERY_REPRESENTATION'
_STEREO_REASONS = (STEREO_MISMATCH, STEREO_UNEXPECTED_LOSS)


@dataclass(frozen=True)
class NodeSmilesResult:
    status: str
    smiles: Optional[str]
    checks: tuple                 # CandidateCheck per member, in member order
    n_components: int = 0
    cut_bonds: int = 0
    stereo_preserved: int = 0     # parent stereo elements kept with the parent configuration
    stereo_cut_loss: int = 0      # parent stereo elements not definable in the node string
    source: Optional[str] = None  # Source of the validated SMILES (SCHEME_CANDIDATE or a PARENT_RECOVERY variant).
    recovery: Optional[object] = None   # CandidateCheck of the parent re-extraction, if attempted



def extract_parent_with_order(parent_mol, atom_ids):
    """(SMILES, raw_to_parent): the parent node written from scheme_smiles.capped_node (cut single bonds capped by
    H, definable stereo kept; canonical, isomeric, aromatic, atom maps cleared, cleanStereo=False) and, for each
    atom of that string, its parent atom index."""
    smiles, order = write_capped_node(parent_mol, atom_ids)
    if sorted(order) != sorted(atom_ids):
        raise ValueError('parent atom output order does not cover the node')
    return smiles, order



def _parent_candidate(parent_mol, atom_ids):
    """Re-extraction as a candidate with an exact correspondence: the mapped string (atom map = parent index + 1)
    and raw_to_parent for the raw string, so no isomorphism search is needed."""
    mapped, _ = write_capped_node(parent_mol, atom_ids, mapped=True)
    raw, order = extract_parent_with_order(parent_mol, atom_ids)
    return SchemeSmilesCandidate('parent', -1, tuple(atom_ids), raw, mapped, map_offset=1, raw_to_parent=order)


def _is_brics_fallback(checks):
    return bool(checks) and all(c.candidate.scheme == 'brics' and c.reason == 'ATOM_COUNT_MISMATCH' for c in checks)


def _neutral(m):
    """Copy with every formal charge set to 0 (H counts as stored; sanitize=False)."""
    rw = Chem.RWMol(m)
    for atom in rw.GetAtoms():
        atom.SetFormalCharge(0)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out


def _charges_only_lost(parent, atom_ids, smiles):
    """Under a parent atom correspondence the candidate matches the parent node in elements, isotopes, connectivity,
    bond types, aromaticity and H, and differs only in formal charges: the charge-neutral candidate passes the
    structure check against the charge-neutral parent while the real candidate failed with ATOM_IDENTITY_MISMATCH
    (the fused-ring rebuild drops charges). Connectivity or element differences are not a charge loss."""
    m = Chem.MolFromSmiles(smiles, PARSE) if smiles else None
    if m is None or m.GetNumAtoms() != len(atom_ids):
        return False
    m.UpdatePropertyCache(strict=False)
    neutral_smiles = Chem.MolToSmiles(_neutral(m), canonical=False)
    reason, _ = check_structure(_neutral(parent), atom_ids, neutral_smiles)
    return reason is None


def _is_brics_charge_loss(parent, atom_ids, checks):
    return bool(checks) and all(c.candidate.scheme == 'brics' and c.reason == 'ATOM_IDENTITY_MISMATCH'
                                and _charges_only_lost(parent, atom_ids, c.candidate.raw_smiles) for c in checks)


def _charge_h_lost(parent, atom_ids, smiles):
    """Check for a formal charge difference at one or more mapped atoms.

    Elements, isotopes, aromaticity, connectivity and bond types must match.  At atoms without a cut bond,
    hydrogen counts may differ only if the charge also differs.
    """
    diff = atom_differences(parent, atom_ids, smiles, ignore_charge=True)
    if not diff:
        return False
    charge_changed = any(pv[0] != cv[0] for _, pv, cv in diff.values())
    h_only_uncut = any(not cut and pv[0] == cv[0] for cut, pv, cv in diff.values())
    return charge_changed and not h_only_uncut


def _is_brics_charge_h_loss(parent, atom_ids, checks):
    return bool(checks) and all(c.candidate.scheme == 'brics' and c.reason == 'ATOM_IDENTITY_MISMATCH'
                                and _charge_h_lost(parent, atom_ids, c.candidate.raw_smiles) for c in checks)


def _is_cut_h_only_conflict(parent, atom_ids, valid):
    """Valid candidates (structure and definable stereo already verified against the parent) whose strings differ:
    a cut-boundary H conflict when, for every candidate, every atom without a cut bond has the parent's charge and
    total H -- so the strings can only differ in the H of cut atoms."""
    for c in valid:
        diff = atom_differences(parent, atom_ids, c.normalized)
        if diff is None or any(not cut for cut, _, _ in diff.values()):
            return False
    return True


def _is_brics_aromatic_h_loss(parent, atom_ids, checks, ref):
    """All candidates BRICS, all HYDROGEN_MISMATCH, and each passes every check when only the H count of neutral
    aromatic heteroatoms is ignored (the fused-ring rebuild drops [nH] -> n)."""
    return bool(checks) and all(c.candidate.scheme == 'brics' and c.reason == 'HYDROGEN_MISMATCH'
                                and validate_candidate(parent, atom_ids, c.candidate, ref, skip_aromatic_h=True).valid
                                for c in checks)


def _stereo_only_failure(c):
    """Structure verified (atoms, bonds, charges, isotopes, aromaticity, H) and only the stereo check failed, in the
    mapped, raw or normalized string."""
    return c.reason in _STEREO_REASONS or (c.reason in ('RAW_MAPPED_MISMATCH', 'NORMALIZED_STRUCTURE_MISMATCH')
                                           and c.detail in _STEREO_REASONS)


def _recovery_source(parent, atom_ids, checks, ref):
    """Which parent-recovery rule, if any, applies to a node whose candidates all failed validation.

    Recovery re-extracts the node from the parent instead of taking a scheme candidate, and is allowed only
    for these cases (all re-extractions are then re-validated in full):
      PARENT_RECOVERY            every candidate is BRICS and failed with ATOM_COUNT_MISMATCH -- the BRICS
                                 fallback wrote the whole pre-split fragment instead of the node
      PARENT_RECOVERY_CHARGE     all BRICS, ATOM_IDENTITY_MISMATCH, differing from the parent in formal
                                 charge only (the ring rebuild drops charges, e.g. [S+] -> S)
      PARENT_RECOVERY_CHARGE_H   as above, with H changed only on the atoms whose charge was lost
      PARENT_RECOVERY_AROMATIC_H all BRICS, differing only in the H of neutral aromatic heteroatoms ([nH] -> n)
      PARENT_RECOVERY_STEREO     at least one candidate whose structure was verified and only stereo failed
    Returns None when none applies, which leaves the node NO_VALID_CANDIDATE.
    """
    if _is_brics_fallback(checks):
        return PARENT_RECOVERY
    if _is_brics_charge_loss(parent, atom_ids, checks):
        return PARENT_RECOVERY_CHARGE
    if _is_brics_charge_h_loss(parent, atom_ids, checks):
        return PARENT_RECOVERY_CHARGE_H
    if _is_brics_aromatic_h_loss(parent, atom_ids, checks, ref):
        return PARENT_RECOVERY_AROMATIC_H
    if any(_stereo_only_failure(c) for c in checks):
        return PARENT_RECOVERY_STEREO
    return None


def _ok_result(parent, atom_ids, chk, checks, source, recovery=None):
    frag = Chem.MolFromSmiles(chk.normalized, PARSE)
    sel = set(atom_ids)
    cut = sum(1 for b in parent.GetBonds() if (b.GetBeginAtomIdx() in sel) != (b.GetEndAtomIdx() in sel))
    st = dict(chk.stereo)
    return NodeSmilesResult(OK, chk.normalized, checks, n_components=len(Chem.GetMolFrags(frag)), cut_bonds=cut,
                            stereo_preserved=st[STEREO_PRESERVED], stereo_cut_loss=st[STEREO_CUT_LOSS],
                            source=source, recovery=recovery)


def resolve_node_candidates(parent, atom_ids, candidates):
    """Pick one node SMILES from the candidates of the node's members.  No scheme has priority.

    Each candidate is validated independently against the parent (structure and every stereo element the node
    can define).  Outcome:
      one valid candidate, or several whose normalized strings agree  -> OK, source SCHEME_CANDIDATE
      none valid                                                     -> parent recovery, else NO_VALID_CANDIDATE
                                                                        (PARENT_RECOVERY_FAILED if the
                                                                        re-extraction also fails)
      several valid that differ                                      -> REPRESENTATION_AMBIGUITY when they
                                                                        agree without stereo, otherwise
                                                                        VALID_CANDIDATE_CONFLICT
    A difference confined to the H of cut atoms is resolved by the parent string rather than by choosing a
    scheme (PARENT_RECOVERY_H_CONFLICT / PARENT_RECOVERY_REPRESENTATION).  Only OK nodes get a SMILES -- the
    stored string is the normalized candidate -- and every other state must be resolved before features are
    built.
    """
    ref = node_stereo_reference(parent, atom_ids)
    checks = tuple(validate_candidate(parent, atom_ids, c, ref) for c in candidates)
    valid = [c for c in checks if c.valid]
    if not valid:
        source = _recovery_source(parent, atom_ids, checks, ref)
        if source is None:
            return NodeSmilesResult(NO_VALID_CANDIDATE, None, checks)
        rec = validate_candidate(parent, atom_ids, _parent_candidate(parent, atom_ids), ref)
        if not rec.valid:
            return NodeSmilesResult(PARENT_RECOVERY_FAILED, None, checks, recovery=rec)
        return _ok_result(parent, atom_ids, rec, checks, source, rec)
    if len({c.normalized for c in valid}) > 1:
        status = REPRESENTATION_AMBIGUITY if len({c.normalized_nostereo for c in valid}) == 1 else VALID_CANDIDATE_CONFLICT
        if _is_cut_h_only_conflict(parent, atom_ids, valid):
            rec = validate_candidate(parent, atom_ids, _parent_candidate(parent, atom_ids), ref)
            if rec.valid:
                source = PARENT_RECOVERY_H_CONFLICT if status == VALID_CANDIDATE_CONFLICT else PARENT_RECOVERY_REPRESENTATION
                return _ok_result(parent, atom_ids, rec, checks, source, rec)
            return NodeSmilesResult(status, None, checks, recovery=rec)
        return NodeSmilesResult(status, None, checks)
    return _ok_result(parent, atom_ids, valid[0], checks, SCHEME_CANDIDATE)


def make_node_smiles(record, topology, scheme_candidates):
    """NodeSmilesResult per node, in node order (row i <-> topology.node_atom_sets[i])."""
    results = []
    for node_idx, members in enumerate(topology.node_members):
        atom_ids = topology.node_atom_sets[node_idx]
        candidates = [scheme_candidates[scheme][frag_idx] for scheme, frag_idx in members]
        results.append(resolve_node_candidates(record["parent_mol"], atom_ids, candidates))
    return tuple(results)
