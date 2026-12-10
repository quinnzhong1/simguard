"""Coverage filter for sequence-cluster members of an acceptable set.

The RCSB sequence search used by step 2 applies a 95% identity cutoff to a local alignment
without a coverage requirement. When the anchor sequence carries a common expression tag
(e.g. ``MGSSHHHHHHSSGLVPRGS``), unrelated proteins with the same tag can match at >=95%
over about 20 residues.

A candidate member is kept iff

* it is the seed, or
* one of its protein entities maps (SIFTS) to an anchor UniProt accession, or
* the best local alignment (BLOSUM62) of the anchor sequence against one of its protein
  entities covers >= ``MIN_COVERAGE`` of the shorter sequence over
  >= min(``MIN_ALIGNED``, ``MIN_COVERAGE`` x shorter length) residues with identity
  >= ``MIN_IDENTITY``, or
* RCSB returns no record for it (cannot be checked; kept so the filter never adds errors
  of its own).

Removed members are labelled ``tag_only`` (>= ``TAG_FRACTION`` of the aligned anchor residues
lie outside the anchor entity's UniProt-aligned segment), ``short_match`` (other coverage
failures) or ``unrelated`` (coverage met, identity below ``MIN_IDENTITY``).

The anchor sequence follows ``02_materialize_gt.anchor_seq``: the seed's longest protein
entity mapped to an anchor accession, else its longest protein entity.
"""
from __future__ import annotations

import gzip
import json
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from Bio import Align
from Bio.Align import substitution_matrices

GRAPHQL_URL = "https://data.rcsb.org/graphql"
MIN_COVERAGE = 0.5
MIN_IDENTITY = 0.5
MIN_ALIGNED = 30
TAG_FRACTION = 0.8

_QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    polymer_entities {
      entity_poly { pdbx_seq_one_letter_code_can rcsb_entity_polymer_type }
      rcsb_polymer_entity_container_identifiers { uniprot_ids }
      rcsb_polymer_entity_align {
        reference_database_name reference_database_accession
        aligned_regions { entity_beg_seq_id ref_beg_seq_id length }
      }
    }
  }
}
"""


@dataclass(frozen=True)
class Entity:
    """One protein entity: sequence, SIFTS UniProt ids and UniProt-aligned regions.

    Attributes:
        seq: One-letter canonical sequence.
        uniprot: SIFTS UniProt accessions.
        regions: ``(accession, entity_beg, ref_beg, length)`` aligned regions.
    """

    seq: str
    uniprot: Tuple[str, ...]
    regions: Tuple[Tuple[str, int, int, int], ...]

    def covered(self, accessions: Iterable[str]) -> Set[int]:
        """1-based entity positions aligned to any of ``accessions``."""
        acc = set(accessions)
        return {b + k for a, b, _, n in self.regions if a in acc for k in range(n)}


@dataclass(frozen=True)
class Hit:
    """Best local alignment of the anchor sequence against one member entity.

    Attributes:
        identity: Identical / aligned residue pairs.
        aligned: Aligned (ungapped) residue pairs.
        coverage: ``aligned`` / length of the shorter sequence.
        tag_fraction: Share of aligned anchor residues outside the anchor's UniProt segment.
        shorter: Length of the shorter sequence.
    """

    identity: float
    aligned: int
    coverage: float
    tag_fraction: float
    shorter: int


@dataclass(frozen=True)
class Decision:
    """Keep / remove decision for one candidate member.

    Attributes:
        keep: Whether the member stays in the class.
        category: ``seed``, ``same_protein``, ``aligned``, ``missing``, ``tag_only``,
            ``short_match`` or ``unrelated``.
        hit: Best alignment (None when no alignment was needed).
    """

    keep: bool
    category: str
    hit: Optional[Hit] = None


def compact(entry: Optional[Mapping]) -> Optional[List[list]]:
    """Protein entities of a GraphQL entry as plain lists (None for a missing entry)."""
    if entry is None:
        return None
    out = []
    for pe in entry.get("polymer_entities") or []:
        ep = pe.get("entity_poly") or {}
        if ep.get("rcsb_entity_polymer_type") != "Protein" or not ep.get("pdbx_seq_one_letter_code_can"):
            continue
        ups = (pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("uniprot_ids") or []
        regs = [[al.get("reference_database_accession"), r["entity_beg_seq_id"], r["ref_beg_seq_id"], r["length"]]
                for al in pe.get("rcsb_polymer_entity_align") or [] if al.get("reference_database_name") == "UniProt"
                for r in al.get("aligned_regions") or []]
        out.append([ep["pdbx_seq_one_letter_code_can"], sorted(ups), regs])
    return out


def to_entities(cached: Optional[Sequence[Sequence]]) -> Optional[List[Entity]]:
    """Turn cached lists into :class:`Entity` objects (None stays None)."""
    if cached is None:
        return None
    return [Entity(s, tuple(u), tuple(tuple(r) for r in regs)) for s, u, regs in cached]


def fetch_entities(ids: Iterable[str], cache_path: Path, batch: int = 100,
                   retries: int = 3) -> Dict[str, Optional[List[list]]]:
    """Protein entities of every id, fetching only ids missing from a gzip JSON cache.

    Args:
        ids: PDB ids.
        cache_path: ``{id: compact entities or None}`` cache, rewritten after a fetch.
        batch: Ids per GraphQL request.
        retries: Attempts per request.
    """
    cache: Dict[str, Optional[List[list]]] = {}
    if cache_path.exists():
        with gzip.open(cache_path, "rt") as fh:
            cache = json.load(fh)
    todo = sorted({i.upper() for i in ids} - set(cache))
    for k in range(0, len(todo), batch):
        chunk = todo[k:k + batch]
        body = json.dumps({"query": _QUERY, "variables": {"ids": chunk}}).encode()
        for a in range(retries):
            try:
                req = urllib.request.Request(GRAPHQL_URL, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = json.load(r)["data"]["entries"]
                break
            except Exception:
                if a == retries - 1:
                    raise
                time.sleep(2.0 * (a + 1))
        got = {e["rcsb_id"].upper(): e for e in data if e}
        for i in chunk:
            cache[i] = compact(got.get(i))
    if todo:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(cache_path, "wt") as fh:
            json.dump(cache, fh, sort_keys=True)
    return {i.upper(): cache[i.upper()] for i in ids}


def make_aligner() -> Align.PairwiseAligner:
    """Local aligner with BLOSUM62 and affine gaps (-11 / -1)."""
    al = Align.PairwiseAligner(mode="local")
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score, al.extend_gap_score = -11.0, -1.0
    return al


def align(anchor: str, other: str, anchor_uniprot_pos: Set[int], aligner: Align.PairwiseAligner) -> Hit:
    """Summarise the best local alignment of ``anchor`` against ``other``.

    Args:
        anchor: Anchor sequence.
        other: Member entity sequence.
        anchor_uniprot_pos: 1-based anchor positions on UniProt; empty means the anchor has
            no UniProt segment and therefore no tag.
        aligner: From :func:`make_aligner`.
    """
    shorter = min(len(anchor), len(other))
    try:
        a = aligner.align(anchor, other)[0]
    except (IndexError, ValueError, OverflowError):
        return Hit(0.0, 0, 0.0, 0.0, shorter)
    pos = [(i, j) for (b1, e1), (b2, e2) in zip(*a.aligned) for i, j in zip(range(b1, e1), range(b2, e2))]
    if not pos:
        return Hit(0.0, 0, 0.0, 0.0, shorter)
    ident = sum(anchor[i] == other[j] for i, j in pos)
    outside = sum((i + 1) not in anchor_uniprot_pos for i, _ in pos) if anchor_uniprot_pos else 0
    return Hit(ident / len(pos), len(pos), len(pos) / shorter, outside / len(pos), shorter)


def anchor_entity(seed_entities: Sequence[Entity], anchors: Sequence[str]) -> Optional[Entity]:
    """The seed entity ``02_materialize_gt.anchor_seq`` uses."""
    matching = [e for e in seed_entities if set(e.uniprot) & set(anchors)]
    pool = matching or list(seed_entities)
    return max(pool, key=lambda e: len(e.seq)) if pool else None


def decide_hit(hit: Optional[Hit], min_coverage: float = MIN_COVERAGE) -> Decision:
    """Decision for a member with no anchor mapping, from its best alignment."""
    if hit is None or hit.aligned == 0:
        return Decision(False, "short_match", hit)
    long_enough = hit.aligned >= min(MIN_ALIGNED, min_coverage * hit.shorter)
    if hit.coverage >= min_coverage and long_enough:
        if hit.identity >= MIN_IDENTITY:
            return Decision(True, "aligned", hit)
        return Decision(False, "unrelated", hit)
    return Decision(False, "tag_only" if hit.tag_fraction >= TAG_FRACTION else "short_match", hit)


def filter_class(seed: str, anchors: Sequence[str], members: Iterable[str],
                 records: Mapping[str, Optional[Sequence[Sequence]]],
                 min_coverage: float = MIN_COVERAGE) -> Tuple[List[str], Dict[str, Decision]]:
    """Apply the coverage filter to one class.

    Args:
        seed: Seed PDB id.
        anchors: Anchor UniProt accessions.
        members: Candidate member ids (the seed is always kept).
        records: ``{id: compact entities or None}`` from :func:`fetch_entities`.
        min_coverage: Coverage threshold.

    Returns:
        Sorted kept ids, and the decision for every member.

    Raises:
        ValueError: the seed has no protein entity.
    """
    seed = seed.upper()
    anc = anchor_entity(to_entities(records.get(seed)) or [], anchors)
    if anc is None:
        raise ValueError(f"no protein entity for seed {seed}")
    anc_pos = anc.covered(anchors) if set(anc.uniprot) & set(anchors) else anc.covered(anc.uniprot)
    aligner = make_aligner()
    decisions: Dict[str, Decision] = {}
    for m in sorted({x.upper() for x in members} | {seed}):
        ents = to_entities(records.get(m))
        if m == seed:
            decisions[m] = Decision(True, "seed")
        elif ents is None:
            decisions[m] = Decision(True, "missing")
        elif any(set(e.uniprot) & set(anchors) for e in ents):
            decisions[m] = Decision(True, "same_protein")
        else:
            hits = [align(anc.seq, e.seq, anc_pos, aligner) for e in ents]
            best = max(hits, key=lambda h: (h.coverage >= min_coverage, h.identity, h.coverage), default=None)
            decisions[m] = decide_hit(best, min_coverage)
    return sorted(m for m, d in decisions.items() if d.keep), decisions
