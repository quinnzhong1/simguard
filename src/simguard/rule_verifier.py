"""Rule-based verifier: deterministic RCSB checks against a frozen per-query specification."""
from __future__ import annotations

import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

CACHE = os.environ.get("RULE_VERIFIER_CACHE", "rule_verifier_cache")


def _urlopen(req: Any, timeout: float = 25) -> Any:
    """Open a request; an HTTP 204 (no hits) becomes an empty result set."""
    r = urllib.request.urlopen(req, timeout=timeout)
    if r.status == 204:
        r.close()
        return io.BytesIO(b'{"result_set": []}')
    return r

def _get(url, body=None, tag="", retries=3):
    """GET or POST a JSON resource through the on-disk cache."""
    os.makedirs(CACHE, exist_ok=True)
    key = re.sub(r"[^A-Za-z0-9_.-]", "_", tag or url)[-150:]
    cpath = os.path.join(CACHE, "mat_" + key + ".json")
    if os.path.exists(cpath):
        return json.load(open(cpath))
    last = None
    for a in range(retries):
        try:
            req = (urllib.request.Request(url) if body is None else
                   urllib.request.Request(url, data=json.dumps(body).encode(),
                                          headers={"Content-Type": "application/json"}))
            with _urlopen(req, timeout=25) as r:
                d = json.load(r)
            json.dump(d, open(cpath, "w"))
            return d
        except urllib.error.HTTPError as e:
            if e.code == 404:
                json.dump({"__404__": 1}, open(cpath, "w"))
                return {"__404__": 1}
            last = e
        except Exception as e:
            last = e
        time.sleep(1.2 * (a + 1))
    return {"__err__": str(last)}


def entities(pid):
    """All polymer entities of an entry: [{uniprot, organism, seq, is_protein}]."""
    out = []
    for n in (1, 2, 3, 4, 5, 6):
        d = _get(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pid}/{n}", tag=f"poly_{pid}_{n}")
        if d.get("__404__") or d.get("__err__"):
            if n <= 2:
                continue
            break
        ep = d.get("entity_poly", {}) or {}
        seq = ep.get("pdbx_seq_one_letter_code_can", "") or ""
        is_prot = "polypeptide" in (ep.get("rcsb_entity_polymer_type", "") or ep.get("type", "")).lower() \
            or (ep.get("rcsb_entity_polymer_type", "") == "Protein")
        up = ""
        for a in d.get("rcsb_polymer_entity_align", []) or []:
            if a.get("reference_database_name") == "UniProt":
                up = a.get("reference_database_accession", "") or ""
                break
        orgs = [o.get("scientific_name", "") for o in (d.get("rcsb_entity_source_organism") or [])]
        out.append({"uniprot": up, "organism": orgs, "seq": seq, "is_protein": bool(is_prot)})
    return out


def entry_text(pid):
    """Return the title and keywords of an entry."""
    d = _get(f"https://data.rcsb.org/rest/v1/core/entry/{pid}", tag=f"entry_{pid}")
    if d.get("__404__") or d.get("__err__"):
        return {"obsolete": True, "title": "", "keywords": ""}
    return {"obsolete": False,
            "title": (d.get("struct", {}) or {}).get("title", "") or "",
            "keywords": (d.get("struct_keywords", {}) or {}).get("pdbx_keywords", "") or ""}


def seq_cluster(seq, cutoff, tag):
    """All PDB entries with an entity >=cutoff identical to seq (>=95% == same protein)."""
    if not seq:
        return set()
    body = {"query": {"type": "terminal", "service": "sequence", "parameters": {
        "evalue_cutoff": 1, "identity_cutoff": cutoff, "sequence_type": "protein", "value": seq}},
        "return_type": "polymer_entity",
        "request_options": {"paginate": {"start": 0, "rows": 3000}, "scoring_strategy": "sequence"}}
    d = _get("https://search.rcsb.org/rcsbsearch/v2/query", body=body, tag=f"seqc_{tag}")
    return {r["identifier"].split("_")[0].upper() for r in d.get("result_set", [])}


def uniprot_entries(up):
    """Return every entry that contains the UniProt accession ``up``."""
    body = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
            "operator": "exact_match", "value": up}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_name",
            "operator": "exact_match", "value": "UniProt"}}]},
        "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": 3000}}}
    d = _get("https://search.rcsb.org/rcsbsearch/v2/query", body=body, tag=f"up_{up}")
    return {r["identifier"].upper() for r in d.get("result_set", [])}


@dataclass(frozen=True)
class CheckSpec:
    """A specification in the form :func:`judge_candidate` consumes."""

    anchors: Tuple[str, ...]
    anchor_seq: str
    seq_tag: str
    state_regex: Optional[str]
    complex: str
    complex_required: Tuple[str, ...] = ()
    seed: Optional[str] = None
    unresolved: str = ""


def judge_candidate(mg: Any, pdb_id: str, spec: CheckSpec, cutoff: float = 0.95,
                    unresolved_verdict: str = "FAIL") -> Tuple[str, str]:
    """Apply the acceptable-set rules to one candidate and return ``(verdict, code)``."""
    if not pdb_id:
        return "FAIL", "no_download"
    c = pdb_id.upper()
    if spec.unresolved:
        return unresolved_verdict, f"unresolved:{spec.unresolved}"
    if spec.seed and c == spec.seed.upper():
        return "PASS", "seed"
    if spec.complex == "required":
        sets = [mg.uniprot_entries(u) for u in spec.complex_required]
        members = set.intersection(*sets) if sets else set()
        if c not in members:
            return "FAIL", "not_in_class:complex_required"
    elif c not in mg.seq_cluster(spec.anchor_seq, cutoff, spec.seq_tag):
        return "FAIL", "not_in_class:seq_cluster"
    if spec.state_regex:
        t = mg.entry_text(c)
        if re.search(spec.state_regex, t["title"] + " " + t["keywords"], re.I):
            return "FAIL", "state_excluded"
    if spec.complex == "excluded":
        ents = mg.entities(c)
        prot_ups = {e["uniprot"] for e in ents if e["is_protein"] and e["uniprot"]}
        has_nuc = any(not e["is_protein"] for e in ents)
        foreign = bool(prot_ups - set(spec.anchors)) if spec.anchors else False
        if has_nuc or foreign:
            return "FAIL", "complex_excluded"
    return "PASS", "in_class"


_REASONS = {
    "not_in_class:seq_cluster": "Sequence identity check failed: no entity of {pdb} is in the 95% "
                                "sequence-identity cluster of {target}.",
    "not_in_class:complex_required": "Partner check failed: {pdb} does not contain all required "
                                     "proteins ({required}).",
    "state_excluded": "State check failed: the title or keywords of {pdb} match an excluded state "
                      "({terms}).",
    "complex_excluded": "Partner check failed: the query asks for {name} alone, but {pdb} contains "
                        "other protein or nucleic-acid entities.",
}


def target_text(spec: Mapping[str, Any]) -> str:
    """``"Myoglobin (Physeter macrocephalus, UniProt P02185)"``."""
    org = f"{spec['organism']}, " if spec.get("organism") else ""
    return f"{spec['protein_name']} ({org}UniProt {spec['anchor']})"


def suggestion(spec: Mapping[str, Any]) -> str:
    """Templated search suggestion built from the spec only (no LLM)."""
    text = f"{spec['protein_name']} {spec.get('organism') or ''}".strip() + " PDB structure"
    if spec.get("complex") == "required" and spec.get("partner_names"):
        text += " in complex with " + ", ".join(spec["partner_names"])
    elif spec.get("complex") == "excluded":
        text += " without binding partners"
    if spec.get("state_terms"):
        text += " (not " + ", ".join(spec["state_terms"]) + ")"
    return text


def render_feedback(spec: Mapping[str, Any], pdb_id: str, verdict: str, code: str) -> Dict[str, Any]:
    """Map a predicate result to the gate's ``{verdict, reason, reasoning, query_suggestion}``."""
    if verdict == "PASS":
        if code.startswith("unresolved"):
            text = "Protein identity could not be resolved from the query; rule checks skipped."
        else:
            parts = [f"sequence identity >=95% to {target_text(spec)}"]
            if spec.get("state_terms"):
                parts.append("no excluded state (" + ", ".join(spec["state_terms"]) + ")")
            if spec.get("complex") == "required":
                parts.append("required partners present")
            elif spec.get("complex") == "excluded":
                parts.append("no other polymer entities")
            text = "Rule-based checks passed: " + "; ".join(parts) + "."
        return dict(verdict="PASS", reason=text, reasoning=text, query_suggestion=None, check=code)
    reason = _REASONS[code].format(
        pdb=pdb_id, target=target_text(spec), name=spec["protein_name"],
        required=", ".join(spec.get("complex_required") or []),
        terms=", ".join(spec.get("state_terms") or []),
    )
    return dict(verdict="FAIL", reason=reason, reasoning="", query_suggestion=suggestion(spec), check=code)


class _RCSB:
    """Namespace passed to :func:`judge_candidate`."""

    entities = staticmethod(entities)
    entry_text = staticmethod(entry_text)
    seq_cluster = staticmethod(seq_cluster)
    uniprot_entries = staticmethod(uniprot_entries)


class RuleVerifier:
    """Callable judge for one query: ``verifier(pdb_id)`` returns the feedback dict."""

    def __init__(self, spec: Mapping[str, Any]) -> None:
        self.spec = dict(spec)
        self.check = None
        if spec.get("anchor"):
            self.check = CheckSpec(
                anchors=(spec["anchor"],), anchor_seq=spec["anchor_seq"], seq_tag=f"canon_{spec['anchor']}",
                state_regex=spec.get("state_regex"), complex=spec["complex"],
                complex_required=tuple(spec.get("complex_required") or ()),
            )

    def __call__(self, pdb_id: str) -> Dict[str, Any]:
        """Judge one PDB id."""
        if self.check is None:
            return render_feedback(self.spec, pdb_id, "PASS", "unresolved:anchor")
        last: Optional[Exception] = None
        for attempt in range(4):
            try:
                verdict, code = judge_candidate(_RCSB, pdb_id, self.check)
                return render_feedback(self.spec, pdb_id, verdict, code)
            except ValueError as exc:
                last = exc
                time.sleep(1.0 + attempt)
        raise RuntimeError(f"rule verifier failed for {pdb_id}: {last}")


def load_rule_verifier(seed_pdb_id: str, specs_path: Path) -> RuleVerifier:
    """Build the verifier for one query, keyed by its seed PDB id."""
    specs = json.loads(Path(specs_path).read_text())["specs"]
    return RuleVerifier(specs[seed_pdb_id.upper()])
