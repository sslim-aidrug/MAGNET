"""Fragment node features combining 548D RDKit-derived features
and 384D ChemBERTa-77M-MTR CLS embeddings.

The 548D RDKit feature vector consists of 36 molecular descriptors
and a 512-bit Morgan fingerprint, resulting in a 932D node feature
vector when combined with the ChemBERTa embedding.
"""
import math
import os

import numpy as np
import torch
from rdkit import Chem, RDConfig
from rdkit.Chem import Descriptors, AllChem, rdMolDescriptors, GraphDescriptors

from ..conf import CHEMBERTA_MODEL, CHEMBERTA_REVISION

MORGAN_DIM = 512
FEATURE_DIM = 4 + 5 + 6 + 7 + 4 + 10 + MORGAN_DIM

fdefName = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
PHARM_FACTORY = AllChem.BuildFeatureFactory(fdefName)
PHARM_TYPES = ['Donor', 'Acceptor', 'Aromatic', 'Hydrophobe',
               'LumpedHydrophobe', 'PosIonizable', 'NegIonizable']


class DescriptorError(RuntimeError):
    pass


class DescriptorSanitizeError(DescriptorError):
    pass


class DescriptorBlockError(DescriptorError):
    def __init__(self, block, smiles, cause):
        self.block = block
        super().__init__(f"{block} failed for {smiles}: {type(cause).__name__}: {cause}")


class DescriptorValueError(DescriptorError):
    pass


def compute_physchem_features(mol):
    """4D: Physicochemical properties (normalized)"""
    mw = Descriptors.MolWt(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)

    mw_norm = min(mw / 500.0, 1.0)
    tpsa_norm = min(tpsa / 140.0, 1.0)
    hbd_norm = min(hbd / 5.0, 1.0)
    hba_norm = min(hba / 10.0, 1.0)

    return [mw_norm, tpsa_norm, hbd_norm, hba_norm]


def compute_ring_features(mol):
    """5D: Ring descriptors"""
    num_rings = rdMolDescriptors.CalcNumRings(mol)
    num_aromatic_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
    num_aliphatic_rings = rdMolDescriptors.CalcNumAliphaticRings(mol)
    num_saturated_rings = rdMolDescriptors.CalcNumSaturatedRings(mol)

    return [
        min(num_rings / 5.0, 1.0),
        min(num_aromatic_rings / 3.0, 1.0),
        min(num_aliphatic_rings / 3.0, 1.0),
        min(num_saturated_rings / 3.0, 1.0),
        1.0 if num_aromatic_rings > 0 else 0.0,
    ]


def compute_topological_features(mol):
    """6D: Topological descriptors"""
    chi0 = GraphDescriptors.Chi0(mol)
    chi1 = GraphDescriptors.Chi1(mol)

    kappa1 = GraphDescriptors.Kappa1(mol)
    kappa2 = GraphDescriptors.Kappa2(mol)

    balaban_j = GraphDescriptors.BalabanJ(mol) if mol.GetNumBonds() > 0 else 0

    n_atoms = mol.GetNumAtoms()
    n_bonds = mol.GetNumBonds()
    density = (2 * n_bonds) / (n_atoms * (n_atoms - 1)) if n_atoms > 1 else 0

    return [
        min(chi0 / 10.0, 1.0),
        min(chi1 / 5.0, 1.0),
        min(kappa1 / 20.0, 1.0),
        min(kappa2 / 10.0, 1.0),
        min(balaban_j / 5.0, 1.0),
        density,
    ]


def compute_pharmacophore_features(mol):
    """7D: Pharmacophore features"""
    features = PHARM_FACTORY.GetFeaturesForMol(mol)
    counts = {t: 0 for t in PHARM_TYPES}

    for feat in features:
        ftype = feat.GetFamily()
        if ftype in counts:
            counts[ftype] += 1

    n_atoms = mol.GetNumAtoms()
    return [min(counts[t] / max(n_atoms, 1), 1.0) for t in PHARM_TYPES]


def compute_electronic_features(mol):
    """4D: Electronic/Polarity features"""
    frac_sp3 = rdMolDescriptors.CalcFractionCSP3(mol)

    tpsa = Descriptors.TPSA(mol)
    total_sa = rdMolDescriptors.CalcLabuteASA(mol)
    polar_ratio = tpsa / total_sa if total_sa > 0 else 0

    n_atoms = mol.GetNumAtoms()
    n_hetero = rdMolDescriptors.CalcNumHeteroatoms(mol)
    hetero_ratio = n_hetero / n_atoms if n_atoms > 0 else 0

    n_rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
    n_bonds = mol.GetNumBonds()
    rot_ratio = n_rot / n_bonds if n_bonds > 0 else 0

    return [frac_sp3, polar_ratio, hetero_ratio, rot_ratio]


def compute_element_features(mol):
    """10D: Element composition features"""
    element_idx = {'C': 0, 'N': 1, 'O': 2, 'S': 3, 'F': 4,
                   'Cl': 5, 'Br': 6, 'I': 7, 'P': 8, 'B': 9}
    features = [0.0] * 10

    total_atoms = mol.GetNumAtoms()
    if total_atoms == 0:
        return features

    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol in element_idx:
            features[element_idx[symbol]] += 1

    return [f / total_atoms for f in features]


def compute_morgan_features(mol, n_bits=MORGAN_DIM, radius=2):
    """512D: Morgan fingerprint (radius 2)"""
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return list(fp)


BLOCKS = (('physchem', compute_physchem_features, 4), ('ring', compute_ring_features, 5),
          ('topological', compute_topological_features, 6), ('pharmacophore', compute_pharmacophore_features, 7),
          ('electronic', compute_electronic_features, 4), ('element', compute_element_features, 10),
          ('morgan', compute_morgan_features, MORGAN_DIM))


FULL_SANITIZE = 'FULL_SANITIZE'
PARTIAL_SANITIZE = 'PARTIAL_SANITIZE'
FEATURE_POLICY = 'selective_sanitize'
_PARSE = Chem.SmilesParserParams()
_PARSE.sanitize = False
_PARSE.removeHs = False
_PARTIAL_OPS = (Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
                ^ Chem.SanitizeFlags.SANITIZE_SETAROMATICITY ^ Chem.SanitizeFlags.SANITIZE_CLEANUP_ORGANOMETALLICS)


def _chem_state(mol):
    """Per-atom (element, isotope, charge, aromatic, total H, chiral tag) and per-bond (atoms, type, aromatic,
    stereo) of a molecule, for the before/after comparison of the partial sanitization."""
    m = Chem.Mol(mol)
    m.UpdatePropertyCache(strict=False)
    atoms = [(a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge(), a.GetIsAromatic(), a.GetTotalNumHs(),
              a.GetChiralTag()) for a in m.GetAtoms()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondType(), b.GetIsAromatic(), b.GetStereo())
             for b in m.GetBonds()]
    return atoms, bonds



def prepare_mol_for_548(smiles):
    """Prepare an RDKit molecule for 548D feature extraction.
    FULL_SANITIZE   : Standard RDKit sanitization succeeds.
    PARTIAL_SANITIZE: only when the default sanitization fails at SANITIZE_KEKULIZE (partial aromatic fragments such
                      as 'cc', 'cO', 'c1cnnc1' that have no Kekule form): every other step except aromaticity
                      perception is run (aromatic flags kept as written), and the
                      molecule must be unchanged by it (elements, isotopes, charges, aromatic flags, total H, chiral
                      tags, bond types / aromaticity / stereo); aromaticity is kept as written.
    Any other failure (valence / properties, parse, ...) raises DescriptorSanitizeError -- never a fallback."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        return mol, FULL_SANITIZE
    raw = Chem.MolFromSmiles(smiles, _PARSE)
    if raw is None:
        raise DescriptorSanitizeError(f"Parse failed: {smiles}")
    failed = Chem.SanitizeMol(Chem.Mol(raw), catchErrors=True)
    if failed != Chem.SanitizeFlags.SANITIZE_KEKULIZE:
        raise DescriptorSanitizeError(f"Unsupported sanitization failure {failed}: {smiles}")
    mol = Chem.Mol(raw)
    res = Chem.SanitizeMol(mol, _PARTIAL_OPS, catchErrors=True)
    if res != Chem.SanitizeFlags.SANITIZE_NONE:
        raise DescriptorSanitizeError(f"Partial sanitization failed at {res}: {smiles}")
    if _chem_state(raw) != _chem_state(mol):
        raise DescriptorSanitizeError(f"Partial sanitization changed the molecule: {smiles}")
    return mol, PARTIAL_SANITIZE


def compute_enhanced_features(smiles):
    """548D features of one fragment SMILES = 4 physchem + 5 ring + 6 topological + 7 pharmacophore
    + 4 electronic + 10 element + 512 Morgan. Raises DescriptorError subclasses instead of returning zeros."""
    return compute_enhanced_features_with_mode(smiles)[0]


def compute_enhanced_features_with_mode(smiles):
    """(548 features, sanitize mode) -- see prepare_mol_for_548."""
    mol, mode = prepare_mol_for_548(smiles)
    features = []
    for name, fn, dim in BLOCKS:
        try:
            block = fn(mol)
        except Exception as e:
            raise DescriptorBlockError(name, smiles, e) from e
        if len(block) != dim:
            raise DescriptorValueError(f"{name}: {len(block)} values, expected {dim} ({smiles})")
        features.extend(block)
    if len(features) != FEATURE_DIM:
        raise DescriptorValueError(f"{len(features)} features, expected {FEATURE_DIM} ({smiles})")
    if not all(math.isfinite(float(v)) for v in features):
        raise DescriptorValueError(f"non-finite feature value ({smiles})")
    return features, mode



CHEMBERTA_DIM = 384
NODE_FEATURE_DIM = FEATURE_DIM + CHEMBERTA_DIM

_chemberta_cache = {}


def _load_chemberta(model_name=CHEMBERTA_MODEL, revision=CHEMBERTA_REVISION, device=None):
    """Tokenizer/model cached per (model_name, revision, device); frozen, eval mode."""
    from transformers import AutoModel, AutoTokenizer
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (model_name, revision, str(device))
    if key not in _chemberta_cache:
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        model = AutoModel.from_pretrained(model_name, revision=revision).to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        _chemberta_cache[key] = (tokenizer, model)
    return _chemberta_cache[key]


def chemberta_cls_embeddings(smiles_list, model_name=CHEMBERTA_MODEL, revision=CHEMBERTA_REVISION, batch_size=256,
                             device=None, max_length=512):
    """ChemBERTa CLS embedding [N, 384] for each fragment SMILES. Returns (embeddings, n_truncated)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model = _load_chemberta(model_name, revision, device)
    embeddings, n_truncated = [], 0
    for i in range(0, len(smiles_list), batch_size):
        batch = smiles_list[i:i + batch_size]
        n_truncated += sum(len(tokenizer(s)['input_ids']) > max_length for s in batch)
        inputs = tokenizer(batch, return_tensors='pt', padding=True, truncation=True, max_length=max_length)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
        emb = outputs.last_hidden_state[:, 0, :].float().cpu()
        if emb.shape != (len(batch), CHEMBERTA_DIM):
            raise DescriptorValueError(f"ChemBERTa output shape {tuple(emb.shape)}")
        if not torch.isfinite(emb).all():
            raise DescriptorValueError("non-finite ChemBERTa embedding")
        embeddings.append(emb)
    return torch.cat(embeddings, dim=0), n_truncated
