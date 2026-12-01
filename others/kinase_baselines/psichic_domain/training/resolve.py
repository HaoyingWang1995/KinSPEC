"""Resolve sequence identities against the frozen release. Record proposed exceptions separately."""
import csv
import hashlib
import json
import re
from collections import defaultdict

from paths import DOMAINS, WORK

REFERENCE = DOMAINS / "kinase_reference.csv"
SNAPSHOT = DOMAINS / "uniprot_snapshot.json"
COLUMN = "Protein_kinase_domain"


def pocket_score(pocket, sequence):
    """Length of the longest ordered matching residue subsequence. KLIFS omits intervening residues."""
    positions = {}
    for pos, residue in enumerate(sequence):
        positions[residue] = positions.get(residue, 0) | (1 << pos)
    state = 0
    for residue in pocket.replace('-', ''):
        matches = state | positions.get(residue, 0)
        state = matches & ~(matches - (2 * state + 1))
    return bin(state).count('1')


def resolve_rows(pairs, db):
    reference = defaultdict(list)
    for row in csv.DictReader(REFERENCE.open()):
        reference[row['KLIFS']].append(row)
    records = db['records']
    exceptions = {'O43172': ('Q13523', 'Reference O43172 is PRPF4 and lacks a kinase domain.'),
                  'O75582-2': ('O75582', 'Isoform 2 lacks the complete KLIFS-matched C-terminal domain.')}
    rows = []
    for pocket, fulls in pairs.items():
        if len(fulls) != 1:
            raise ValueError(('conflicting input sequences', pocket))
        full = fulls[0]
        candidates = [r for r in reference[pocket] if db['isoforms'].get(r['UniProt_ID'],
                      records[r['UniProt_ID'].split('-')[0]].get('sequence', {}).get('value')) == full]
        if len(candidates) != 1:
            raise ValueError(('accession/full-length ambiguity', pocket, candidates))
        source = candidates[0]
        uid = source['UniProt_ID']
        accession, note = exceptions.get(uid, (uid, ''))
        record = records[accession]
        if record['organism']['taxonId'] != 9606:
            raise ValueError(accession)
        sequence = record['sequence']['value']
        domains = []
        for f in record.get('features', []):
            desc = f['description']
            if f['type'] != 'Domain' or not (re.fullmatch(r'Protein kinase(?: [12]|; inactive)?', desc)
                    or (accession == 'P42345' and desc == 'PI3K/PI4K catalytic')):
                continue
            loc = f['location']
            if any(loc[x].get('modifier') != 'EXACT' for x in ('start', 'end')):
                raise ValueError((accession, loc))
            a, b = loc['start']['value'], loc['end']['value']
            domain = sequence[a-1:b]
            if not 1 <= a <= b <= len(sequence):
                raise ValueError((accession, loc))
            domains.append((pocket_score(pocket, domain), desc, a, b, domain))
        domains.sort(reverse=True)
        if not domains or (len(domains) > 1 and domains[0][0] == domains[1][0]):
            raise ValueError(('unresolved domain', accession, domains))
        score, desc, a, b, domain = domains[0]
        if note and score != len(pocket.replace('-', '')):
            raise ValueError(('proposed correction lacks exact pocket support', accession, score))
        rows.append({'KLIFS': pocket, 'kinase_name': source['kinase_name'], 'reference_UniProt_ID': uid,
                     'domain_UniProt_ID': accession, 'feature': desc, 'start_1based': a, 'end_inclusive': b,
                     'release': db['release'], 'entry_version': record['entryAudit']['entryVersion'],
                     'sequence_version': record['entryAudit']['sequenceVersion'],
                     'source_full_sha256': hashlib.sha256(full.encode()).hexdigest(),
                     'pocket_matched': score, 'pocket_length': len(pocket.replace('-', '')),
                     'candidate_scores': '|'.join('{}={}'.format(x[1], x[0]) for x in domains),
                     'exception': note, COLUMN: domain})
    return rows


def main():
    db = json.loads(SNAPSHOT.read_text())
    inventory = json.loads((DOMAINS / 'inventory.json').read_text())
    rows = resolve_rows(inventory['pairs'], db)
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / 'domain_mapping.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'mapped targets;', sum(bool(r['exception']) for r in rows), 'proposed exceptions')


if __name__ == '__main__':
    main()
