"""Streaming wwPDB CCD indexer with graph automorphisms and 2048-bit fingerprints."""

from __future__ import annotations

import gzip
import hashlib
import math
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import TYPE_CHECKING, Any

import gemmi
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tools.fold_data.schemas import CCD_INDEX_SCHEMA, CCDEntry

from oplm.fold.clash import ELEMENT_SYMBOLS

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Sequence
    from concurrent.futures import Future
    from pathlib import Path

_FP_BITS = 2048
_FP_BYTES = _FP_BITS // 8
_MAX_STORED_SYMMETRIES = 256
_WORKER_BATCH_SIZE = 256

_SYMBOL_TO_ATOMIC_NUMBER: dict[str, int] = {
    symbol.upper(): z for z, symbol in enumerate(ELEMENT_SYMBOLS) if z > 0
}
_SYMBOL_TO_ATOMIC_NUMBER["D"] = 1
_SYMBOL_TO_ATOMIC_NUMBER["T"] = 1

_HYDROGEN_SYMBOLS: frozenset[str] = frozenset({"H", "D", "T"})
_MISSING_CIF_TOKENS: frozenset[str] = frozenset({"", "?", "."})
_BOND_ORDER_MAP: dict[str, int] = {
    "SING": 1,
    "DOUB": 2,
    "TRIP": 3,
    "AROM": 4,
    "DELO": 4,
    "PI": 4,
}


def _symbol_to_atomic_number(symbol: str) -> int:
    return _SYMBOL_TO_ATOMIC_NUMBER.get(symbol.strip().upper(), 0)


def _clean_cif_str(raw: str | None) -> str:
    if not raw:
        return ""
    val = gemmi.cif.as_string(raw).strip()
    return "" if val in _MISSING_CIF_TOKENS else val


def _parse_charge(raw: str) -> int:
    val = _clean_cif_str(raw)
    if not val:
        return 0
    try:
        chg = int(val)
    except ValueError:
        try:
            chg = round(float(val))
        except ValueError:
            return 0
    return max(-128, min(127, chg))


def _parse_float(raw: str) -> float | None:
    val = _clean_cif_str(raw)
    if not val:
        return None
    try:
        num = float(val)
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def _extract_coords(
    cols_x: Sequence[str],
    cols_y: Sequence[str],
    cols_z: Sequence[str],
    heavy_raw_indices: Sequence[int],
    n_raw: int,
) -> np.ndarray | None:
    if len(cols_x) != n_raw or len(cols_y) != n_raw or len(cols_z) != n_raw:
        return None
    coords = np.empty((len(heavy_raw_indices), 3), dtype=np.float64)
    for out_i, raw_i in enumerate(heavy_raw_indices):
        x = _parse_float(cols_x[raw_i])
        y = _parse_float(cols_y[raw_i])
        z = _parse_float(cols_z[raw_i])
        if x is None or y is None or z is None:
            return None
        coords[out_i, 0] = x
        coords[out_i, 1] = y
        coords[out_i, 2] = z
    return coords


def _extract_smiles(block: gemmi.cif.Block) -> str | None:
    desc_types = list(block.find_values("_pdbx_chem_comp_descriptor.type"))
    desc_programs = list(block.find_values("_pdbx_chem_comp_descriptor.program"))
    desc_values = list(block.find_values("_pdbx_chem_comp_descriptor.descriptor"))
    n_desc = len(desc_types)
    if n_desc == 0 or len(desc_values) != n_desc:
        return None
    has_programs = len(desc_programs) == n_desc

    best_score = -1
    best_smiles: str | None = None
    for i in range(n_desc):
        dtype = _clean_cif_str(desc_types[i]).upper()
        if dtype == "SMILES_CANONICAL":
            type_score = 20
        elif dtype == "SMILES":
            type_score = 10
        else:
            continue
        smiles = _clean_cif_str(desc_values[i])
        if not smiles:
            continue
        prog = _clean_cif_str(desc_programs[i]).upper() if has_programs else ""
        if prog.startswith("OPENEYE"):
            prog_score = 3
        elif prog.startswith("RDKIT"):
            prog_score = 2
        elif prog.startswith("CACTVS"):
            prog_score = 1
        else:
            prog_score = 0
        score = type_score + prog_score
        if score > best_score:
            best_score = score
            best_smiles = smiles
    return best_smiles


def _build_adjacency(
    n_atoms: int,
    bonds: Sequence[tuple[int, int, int]],
) -> list[dict[int, int]]:
    adj: list[dict[int, int]] = [{} for _ in range(n_atoms)]
    for src, dst, order in bonds:
        if src == dst or not (0 <= src < n_atoms and 0 <= dst < n_atoms):
            continue
        ord_i = int(order)
        adj[src][dst] = ord_i
        adj[dst][src] = ord_i
    return adj


def _compress_colors(keys: Sequence[Any]) -> list[int]:
    unique = {key: idx for idx, key in enumerate(sorted(set(keys)))}
    return [unique[key] for key in keys]


def find_heavy_atom_automorphisms(
    elements: Sequence[int],
    charges: Sequence[int],
    bonds: Sequence[tuple[int, int, int]],
    *,
    max_perms: int = 256,
    max_nodes: int = 50_000,
    fixed_atoms: Collection[int] = (),
) -> list[tuple[int, ...]]:
    """Find bond-order-preserving heavy-atom graph automorphisms.

    Args:
        elements: Atomic numbers for each heavy atom.
        charges: Formal charges for each heavy atom.
        bonds: Undirected ``(src, dst, bond_order)`` edges between heavy atoms.
        max_perms: Maximum number of automorphisms to collect before stopping.
        max_nodes: Maximum backtracking search nodes before aborting with the identity
            permutation.
        fixed_atoms: Atom indices that must map to themselves.

    Returns:
        List of permutation tuples ``perm`` where atom ``i`` maps to ``perm[i]``.
        The identity permutation is emitted first when ``max_perms >= 1``.
    """
    n_atoms = len(elements)
    if len(charges) != n_atoms:
        raise ValueError(
            f"elements and charges must have equal length; got {n_atoms} and {len(charges)}"
        )
    if max_perms < 1:
        raise ValueError(f"max_perms must be >= 1; got {max_perms}")
    if max_nodes < 1:
        raise ValueError(f"max_nodes must be >= 1; got {max_nodes}")
    fixed_set = set(fixed_atoms)
    for idx in fixed_set:
        if not (0 <= idx < n_atoms):
            raise ValueError(f"fixed atom index {idx} out of range for {n_atoms} atoms")
    if n_atoms == 0:
        return [()]
    if n_atoms == 1:
        return [(0,)]

    adj = _build_adjacency(n_atoms, bonds)

    # Color atoms by (element, charge, degree, sorted incident bond orders, is_fixed_unique_id),
    # run 3 rounds of Weisfeiler-Lehman color refinement, group atoms by color class, and
    # backtrack over color-preserving bijections checking exact bond-order adjacency against
    # already-assigned vertices; terminate once len(perms) == max_perms.
    raw_colors = [
        (
            int(elements[i]),
            int(charges[i]),
            len(adj[i]),
            tuple(sorted(adj[i].values())),
            i if i in fixed_set else -1,
        )
        for i in range(n_atoms)
    ]
    colors = _compress_colors(raw_colors)
    for _ in range(3):
        if len(set(colors)) == n_atoms:
            return [tuple(range(n_atoms))]
        refined = [
            (colors[i], tuple(sorted((order, colors[nbr]) for nbr, order in adj[i].items())))
            for i in range(n_atoms)
        ]
        colors = _compress_colors(refined)

    if len(set(colors)) == n_atoms:
        return [tuple(range(n_atoms))]

    color_classes: dict[int, list[int]] = {}
    for atom_idx, color in enumerate(colors):
        color_classes.setdefault(color, []).append(atom_idx)

    # Order vertices preferring smallest color classes and connectivity to placed vertices.
    remaining = set(range(n_atoms))
    placed_set: set[int] = set()
    order: list[int] = []
    while remaining:
        u = min(
            remaining,
            key=lambda i: (
                len(color_classes[colors[i]]),
                -sum(1 for nbr in adj[i] if nbr in placed_set),
                i,
            ),
        )
        order.append(u)
        remaining.remove(u)
        placed_set.add(u)

    candidates_by_u: list[list[int]] = []
    for u in order:
        cls = color_classes[colors[u]]
        # Place u first so the identity permutation is always found first.
        candidates_by_u.append([u, *(cand for cand in cls if cand != u)])

    mapping = [-1] * n_atoms
    inv_mapping = [-1] * n_atoms
    perms: list[tuple[int, ...]] = []
    nodes = 0
    exhausted = False

    def _backtrack(depth: int) -> None:
        nonlocal nodes, exhausted
        if exhausted or len(perms) >= max_perms:
            return
        nodes += 1
        if nodes > max_nodes:
            exhausted = True
            return
        if depth == n_atoms:
            perms.append(tuple(mapping))
            return
        u = order[depth]
        u_adj = adj[u]
        color_u = colors[u]
        best_nbr_adj: dict[int, int] | None = None
        for nbr in u_adj:
            mapped_nbr = mapping[nbr]
            if mapped_nbr != -1:
                nbr_adj = adj[mapped_nbr]
                if best_nbr_adj is None or len(nbr_adj) < len(best_nbr_adj):
                    best_nbr_adj = nbr_adj
        if best_nbr_adj is not None:
            if len(best_nbr_adj) < len(candidates_by_u[depth]):
                cand_iter: Sequence[int] = (
                    (u, *(cand for cand in best_nbr_adj if cand != u))
                    if u in best_nbr_adj
                    else tuple(best_nbr_adj)
                )
            else:
                cand_iter = [cand for cand in candidates_by_u[depth] if cand in best_nbr_adj]
        else:
            cand_iter = candidates_by_u[depth]
        for cand in cand_iter:
            if inv_mapping[cand] != -1 or colors[cand] != color_u:
                continue
            cand_adj = adj[cand]
            ok = True
            for nbr, bond_order in u_adj.items():
                mapped_nbr = mapping[nbr]
                if mapped_nbr != -1 and cand_adj.get(mapped_nbr, -1) != bond_order:
                    ok = False
                    break
            if not ok:
                continue
            for nbr, bond_order in cand_adj.items():
                unmapped_nbr = inv_mapping[nbr]
                if unmapped_nbr != -1 and u_adj.get(unmapped_nbr, -1) != bond_order:
                    ok = False
                    break
            if not ok:
                continue
            mapping[u] = cand
            inv_mapping[cand] = u
            _backtrack(depth + 1)
            mapping[u] = -1
            inv_mapping[cand] = -1
            if exhausted or len(perms) >= max_perms:
                return

    _backtrack(0)
    if exhausted:
        return [tuple(range(n_atoms))]
    return perms


def _hash_u64(payload: str) -> int:
    digest = hashlib.blake2b(payload.encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _rdkit_available() -> bool:
    try:
        import rdkit  # noqa: F401
    except ImportError:
        return False
    return True


def _rdkit_mol_from_ccd_graph(
    elements: Sequence[int],
    charges: Sequence[int],
    bonds: Sequence[tuple[int, int, int]],
) -> Any | None:
    from rdkit import Chem

    n_atoms = len(elements)
    if n_atoms == 0 or any(int(z) <= 0 for z in elements):
        return None
    bond_types = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }
    try:
        rw = Chem.RWMol()
        for z, chg in zip(elements, charges, strict=True):
            atom = Chem.Atom(int(z))
            atom.SetFormalCharge(int(chg))
            rw.AddAtom(atom)
        for src, dst, order in bonds:
            rw.AddBond(int(src), int(dst), bond_types.get(int(order), Chem.BondType.SINGLE))
        mol = rw.GetMol()
    except (RuntimeError, ValueError):
        return None
    try:
        Chem.SanitizeMol(mol)
    except (RuntimeError, ValueError):
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.SetAromaticity(mol)
        except (RuntimeError, ValueError):
            return None
    return mol


def _rdkit_morgan_from_mol(mol: Any) -> bytes:
    from rdkit.Chem import AllChem

    try:
        from rdkit.Chem import rdFingerprintGenerator

        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=_FP_BITS)
        bit_vect = generator.GetFingerprint(mol)
    except (ImportError, AttributeError):
        bit_vect = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=_FP_BITS)
    bits = bytearray(_FP_BYTES)
    for idx in bit_vect.GetOnBits():
        bits[idx >> 3] |= 1 << (idx & 7)
    return bytes(bits)


def _rdkit_morgan_fingerprint_2048(
    elements: Sequence[int],
    charges: Sequence[int],
    bonds: Sequence[tuple[int, int, int]],
    smiles: str | None = None,
) -> bytes:
    from rdkit import Chem

    mol = _rdkit_mol_from_ccd_graph(elements, charges, bonds)
    if mol is None and smiles:
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return bytes(_FP_BYTES)
    try:
        return _rdkit_morgan_from_mol(mol)
    except (RuntimeError, ValueError):
        return bytes(_FP_BYTES)


def compute_fingerprint_2048(
    elements: Sequence[int],
    charges: Sequence[int],
    bonds: Sequence[tuple[int, int, int]],
    smiles: str | None = None,
) -> bytes:
    """Compute a packed 256-byte (2048-bit) radius-2 molecular fingerprint.

    When ``rdkit`` is installed, always operates in the RDKit Morgan ``r=2`` bit space
    (building the molecule from the CCD graph first, falling back to ``smiles``, or returning
    all-zero bytes if both fail so uncorrelated bit spaces are never mixed). When ``rdkit`` is
    not installed, uses a deterministic pure-Python BLAKE2b radius-2 circular hash bitset.
    """
    n_atoms = len(elements)
    if len(charges) != n_atoms:
        raise ValueError(
            f"elements and charges must have equal length; got {n_atoms} and {len(charges)}"
        )
    if n_atoms == 0:
        return bytes(_FP_BYTES)

    if _rdkit_available():
        return _rdkit_morgan_fingerprint_2048(elements, charges, bonds, smiles=smiles)

    adj = _build_adjacency(n_atoms, bonds)
    bits = bytearray(_FP_BYTES)

    invariants: list[int] = []
    for i in range(n_atoms):
        incident = ",".join(str(order) for order in sorted(adj[i].values()))
        h = _hash_u64(f"0:{int(elements[i])}:{int(charges[i])}:{len(adj[i])}:{incident}")
        bit = h % _FP_BITS
        bits[bit >> 3] |= 1 << (bit & 7)
        invariants.append(h)

    for radius in (1, 2):
        next_invariants: list[int] = []
        for i in range(n_atoms):
            nbr_pairs = sorted((order, invariants[nbr]) for nbr, order in adj[i].items())
            nbr_sig = ",".join(f"{order}:{nbr_inv}" for order, nbr_inv in nbr_pairs)
            h = _hash_u64(f"{radius}:{invariants[i]}:{nbr_sig}")
            bit = h % _FP_BITS
            bits[bit >> 3] |= 1 << (bit & 7)
            next_invariants.append(h)
        invariants = next_invariants

    return bytes(bits)


def tanimoto_from_bytes(fp_a: bytes, fp_b: bytes) -> float:
    """Compute exact Tanimoto similarity between two equal-length packed bitsets."""
    if len(fp_a) != len(fp_b):
        raise ValueError(f"Fingerprint byte lengths must match; got {len(fp_a)} and {len(fp_b)}")
    a = int.from_bytes(fp_a, "big")
    b = int.from_bytes(fp_b, "big")
    union = (a | b).bit_count()
    if union == 0:
        return 0.0
    return (a & b).bit_count() / union


def _embed_rdkit_mol(mol: Any, ccd_to_rd: Sequence[int]) -> np.ndarray | None:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    try:
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 0
        if AllChem.EmbedMolecule(mol_h, params) != 0:
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(mol_h, params) != 0:
                return None
    except (RuntimeError, ValueError):
        return None
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_h):
            AllChem.MMFFOptimizeMolecule(mol_h)
        else:
            AllChem.UFFOptimizeMolecule(mol_h)
    except (RuntimeError, ValueError):
        pass

    conf = mol_h.GetConformer()
    coords = np.empty((len(ccd_to_rd), 3), dtype=np.float64)
    for ccd_idx, rd_idx in enumerate(ccd_to_rd):
        pos = conf.GetAtomPosition(rd_idx)
        coords[ccd_idx, 0] = pos.x
        coords[ccd_idx, 1] = pos.y
        coords[ccd_idx, 2] = pos.z
    return coords if np.isfinite(coords).all() else None


def _match_smiles_to_ccd(
    mol: Any,
    elements: Sequence[int],
    charges: Sequence[int],
    bonds: Sequence[tuple[int, int, int]],
) -> list[int] | None:
    from rdkit import Chem
    from rdkit.Chem import rdqueries

    n_heavy = len(elements)
    if mol.GetNumAtoms() != n_heavy:
        return None
    if n_heavy == 1:
        atom = mol.GetAtomWithIdx(0)
        if atom.GetAtomicNum() != elements[0] or atom.GetFormalCharge() != charges[0]:
            return None
        return [0]

    bond_types = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }
    for match_bond_order in (True, False):
        if not match_bond_order and mol.GetNumBonds() != len(bonds):
            return None
        query = Chem.RWMol()
        for z, chg in zip(elements, charges, strict=True):
            qatom = rdqueries.AtomNumEqualsQueryAtom(int(z))
            qatom.ExpandQuery(rdqueries.FormalChargeEqualsQueryAtom(int(chg)))
            query.AddAtom(qatom)
        for src, dst, order in bonds:
            btype = (
                bond_types.get(int(order), Chem.BondType.SINGLE)
                if match_bond_order
                else Chem.BondType.UNSPECIFIED
            )
            query.AddBond(int(src), int(dst), btype)
        match = mol.GetSubstructMatch(query.GetMol())
        if len(match) == n_heavy:
            return list(match)
    return None


def _rdkit_coords_from_smiles(
    elements: Sequence[int],
    charges: Sequence[int],
    bonds: Sequence[tuple[int, int, int]],
    smiles: str | None = None,
) -> np.ndarray | None:
    if not _rdkit_available():
        return None
    from rdkit import Chem

    n_heavy = len(elements)
    mol_graph = _rdkit_mol_from_ccd_graph(elements, charges, bonds)
    if mol_graph is not None:
        coords = _embed_rdkit_mol(mol_graph, range(n_heavy))
        if coords is not None:
            return coords

    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.RemoveHs(mol)
    ccd_to_rd = _match_smiles_to_ccd(mol, elements, charges, bonds)
    if ccd_to_rd is None:
        return None
    return _embed_rdkit_mol(mol, ccd_to_rd)


def _open_cif_text(path: Path) -> Any:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def _iter_cif_blocks(components_cif: Path) -> Iterator[str]:
    buf: list[str] = []
    in_semicolon = False
    with _open_cif_text(components_cif) as fh:
        for line in fh:
            if line.startswith(";"):
                in_semicolon = not in_semicolon
            elif not in_semicolon and line.startswith("data_"):
                if buf:
                    yield "".join(buf)
                buf = [line]
                continue
            if buf:
                buf.append(line)
    if buf:
        yield "".join(buf)


def _parse_ccd_block(block_text: str) -> dict[str, Any] | None:
    doc = gemmi.cif.read_string(block_text)
    if len(doc) == 0:
        return None
    block = doc[0]
    code = _clean_cif_str(block.find_value("_chem_comp.id")) or block.name.strip()
    if not code:
        return None

    chem_type = _clean_cif_str(block.find_value("_chem_comp.type"))
    is_saccharide = "SACCHARIDE" in chem_type.upper()
    parent_raw = _clean_cif_str(block.find_value("_chem_comp.mon_nstd_parent_comp_id"))
    parent_comp_id = parent_raw or None
    smiles = _extract_smiles(block)

    atom_ids = list(block.find_values("_chem_comp_atom.atom_id"))
    type_symbols = list(block.find_values("_chem_comp_atom.type_symbol"))
    n_raw = len(atom_ids)
    if n_raw == 0 or len(type_symbols) != n_raw:
        return CCDEntry(
            code=code,
            chem_type=chem_type,
            is_saccharide=is_saccharide,
            parent_comp_id=parent_comp_id,
            smiles=smiles,
            valid=False,
            atom_names=(),
            atom_elements=(),
            atom_charges=(),
            leaving_flags=(),
            bonds_src=(),
            bonds_dst=(),
            bonds_order=(),
            ref_pos=(),
            fp_bytes=bytes(_FP_BYTES),
            sym_perms=None,
            sym_n_perms=1,
        ).to_arrow_dict()

    charges_col = list(block.find_values("_chem_comp_atom.charge"))
    leaving_col = list(block.find_values("_chem_comp_atom.pdbx_leaving_atom_flag"))
    has_charges = len(charges_col) == n_raw
    has_leaving = len(leaving_col) == n_raw

    atom_names: list[str] = []
    atom_elements: list[int] = []
    atom_charges: list[int] = []
    leaving_flags: list[bool] = []
    heavy_raw_indices: list[int] = []
    raw_id_to_idx: dict[str, int] = {}

    for raw_i in range(n_raw):
        symbol = _clean_cif_str(type_symbols[raw_i]).upper()
        atomic_num = _symbol_to_atomic_number(symbol)
        if symbol in _HYDROGEN_SYMBOLS or atomic_num == 1:
            continue
        atom_id = _clean_cif_str(atom_ids[raw_i])
        if not atom_id:
            continue
        raw_id_to_idx[atom_id] = len(atom_names)
        atom_names.append(atom_id)
        atom_elements.append(atomic_num)
        atom_charges.append(_parse_charge(charges_col[raw_i]) if has_charges else 0)
        leaving_flags.append(
            _clean_cif_str(leaving_col[raw_i]).upper() == "Y" if has_leaving else False
        )
        heavy_raw_indices.append(raw_i)

    bond_id_1 = list(block.find_values("_chem_comp_bond.atom_id_1"))
    bond_id_2 = list(block.find_values("_chem_comp_bond.atom_id_2"))
    bond_orders_raw = list(block.find_values("_chem_comp_bond.value_order"))
    bond_arom_raw = list(block.find_values("_chem_comp_bond.pdbx_aromatic_flag"))
    n_raw_bonds = min(len(bond_id_1), len(bond_id_2))
    has_order = len(bond_orders_raw) >= n_raw_bonds
    has_arom = len(bond_arom_raw) >= n_raw_bonds

    bond_map: dict[tuple[int, int], int] = {}
    for bi in range(n_raw_bonds):
        u = raw_id_to_idx.get(_clean_cif_str(bond_id_1[bi]))
        v = raw_id_to_idx.get(_clean_cif_str(bond_id_2[bi]))
        if u is None or v is None or u == v:
            continue
        if has_arom and _clean_cif_str(bond_arom_raw[bi]).upper() == "Y":
            order = 4
        elif has_order:
            order = _BOND_ORDER_MAP.get(_clean_cif_str(bond_orders_raw[bi]).upper(), 1)
        else:
            order = 1
        key = (u, v) if u < v else (v, u)
        if key not in bond_map or order > bond_map[key]:
            bond_map[key] = order

    bonds = sorted((u, v, order) for (u, v), order in bond_map.items())
    bonds_src = tuple(u for u, _, _ in bonds)
    bonds_dst = tuple(v for _, v, _ in bonds)
    bonds_order = tuple(order for _, _, order in bonds)

    n_heavy = len(atom_names)
    coords: np.ndarray | None = None
    if n_heavy > 0:
        coords = _extract_coords(
            list(block.find_values("_chem_comp_atom.pdbx_model_Cartn_x_ideal")),
            list(block.find_values("_chem_comp_atom.pdbx_model_Cartn_y_ideal")),
            list(block.find_values("_chem_comp_atom.pdbx_model_Cartn_z_ideal")),
            heavy_raw_indices,
            n_raw,
        )
        if coords is None:
            coords = _extract_coords(
                list(block.find_values("_chem_comp_atom.model_Cartn_x")),
                list(block.find_values("_chem_comp_atom.model_Cartn_y")),
                list(block.find_values("_chem_comp_atom.model_Cartn_z")),
                heavy_raw_indices,
                n_raw,
            )
        if coords is None:
            coords = _rdkit_coords_from_smiles(atom_elements, atom_charges, bonds, smiles=smiles)

    if coords is not None and coords.shape == (n_heavy, 3) and np.isfinite(coords).all():
        centered = (coords - coords.mean(axis=0, keepdims=True)).astype(np.float32)
        ref_pos = tuple(float(v) for v in centered.ravel())
        valid = True
    else:
        ref_pos = ()
        valid = False

    fp_bytes = compute_fingerprint_2048(atom_elements, atom_charges, bonds, smiles=smiles)

    sym_perms: tuple[int, ...] | None = None
    sym_n_perms = 1
    if n_heavy > 1:
        perms = find_heavy_atom_automorphisms(
            atom_elements,
            atom_charges,
            bonds,
            max_perms=_MAX_STORED_SYMMETRIES + 1,
        )
        if 1 < len(perms) <= _MAX_STORED_SYMMETRIES:
            sym_perms = tuple(idx for perm in perms for idx in perm)
            sym_n_perms = len(perms)

    return CCDEntry(
        code=code,
        chem_type=chem_type,
        is_saccharide=is_saccharide,
        parent_comp_id=parent_comp_id,
        smiles=smiles,
        valid=valid,
        atom_names=tuple(atom_names),
        atom_elements=tuple(atom_elements),
        atom_charges=tuple(atom_charges),
        leaving_flags=tuple(leaving_flags),
        bonds_src=bonds_src,
        bonds_dst=bonds_dst,
        bonds_order=bonds_order,
        ref_pos=ref_pos,
        fp_bytes=fp_bytes,
        sym_perms=sym_perms,
        sym_n_perms=sym_n_perms,
    ).to_arrow_dict()


def _parse_block_batch(blocks: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for block_text in blocks:
        row = _parse_ccd_block(block_text)
        if row is not None:
            rows.append(row)
    return rows


def _iter_block_batches(components_cif: Path, batch_size: int) -> Iterator[list[str]]:
    batch: list[str] = []
    for block_text in _iter_cif_blocks(components_cif):
        batch.append(block_text)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def build_ccd_index(
    components_cif: Path,
    out_parquet: Path,
    *,
    workers: int = 1,
) -> dict[str, int]:
    """Stream a wwPDB ``components.cif[.gz]`` file into a Parquet CCD index.

    Args:
        components_cif: Path to ``components.cif`` or ``components.cif.gz``.
        out_parquet: Destination Parquet file matching ``CCD_INDEX_SCHEMA``.
        workers: Number of worker processes (``1`` runs in-process).

    Returns:
        Summary counts with keys ``total``, ``valid``, ``invalid``, ``saccharides``,
        and ``with_sym_perms``.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1; got {workers}")

    rows: list[dict[str, Any]] = []
    if workers == 1:
        for block_text in _iter_cif_blocks(components_cif):
            row = _parse_ccd_block(block_text)
            if row is not None:
                rows.append(row)
    else:
        max_in_flight = 2 * workers
        pending: set[Future[list[dict[str, Any]]]] = set()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for batch in _iter_block_batches(components_cif, _WORKER_BATCH_SIZE):
                pending.add(pool.submit(_parse_block_batch, batch))
                if len(pending) >= max_in_flight:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        rows.extend(fut.result())
            if pending:
                done, _ = wait(pending)
                for fut in done:
                    rows.extend(fut.result())

    rows.sort(key=lambda r: r["code"])
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=CCD_INDEX_SCHEMA)
    tmp_path = out_parquet.with_name(f".{out_parquet.name}.tmp")
    pq.write_table(table, tmp_path)
    tmp_path.replace(out_parquet)

    n_valid = sum(1 for r in rows if r["valid"])
    return {
        "total": len(rows),
        "valid": n_valid,
        "invalid": len(rows) - n_valid,
        "saccharides": sum(1 for r in rows if r["is_saccharide"]),
        "with_sym_perms": sum(1 for r in rows if r["sym_perms"] is not None),
    }


def load_ccd_index(parquet_path: Path) -> dict[str, CCDEntry]:
    """Load a Parquet CCD index written by :func:`build_ccd_index` keyed by CCD code."""
    table = pq.read_table(parquet_path)
    entries: dict[str, CCDEntry] = {}
    for row in table.to_pylist():
        sym_perms_raw = row["sym_perms"]
        entry = CCDEntry(
            code=row["code"],
            chem_type=row["chem_type"],
            is_saccharide=bool(row["is_saccharide"]),
            parent_comp_id=row["parent_comp_id"],
            smiles=row["smiles"],
            valid=bool(row["valid"]),
            atom_names=tuple(row["atom_names"]),
            atom_elements=tuple(row["atom_elements"]),
            atom_charges=tuple(row["atom_charges"]),
            leaving_flags=tuple(row["leaving_flags"]),
            bonds_src=tuple(row["bonds_src"]),
            bonds_dst=tuple(row["bonds_dst"]),
            bonds_order=tuple(row["bonds_order"]),
            ref_pos=tuple(row["ref_pos"]),
            fp_bytes=bytes(row["fp_bytes"]),
            sym_perms=None if sym_perms_raw is None else tuple(sym_perms_raw),
            sym_n_perms=int(row["sym_n_perms"]),
        )
        entries[entry.code] = entry
    return entries
