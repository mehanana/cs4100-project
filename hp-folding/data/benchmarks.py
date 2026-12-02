"""Standard 2D HP benchmark sequences with optimal / best-known energies.

Sources (checked 12/1):
  - Lewis/Johnston et al. GA study, Table I (HP-20 ... HP-50, with ground-state degeneracies):
    https://www-wales.ch.cam.ac.uk/Telluride.papers/rlj_06_1.pdf
  - Istrail benchmark as tabulated in NeurIPS ML4PS 2022 (20mer-A, 20mer-B):
    https://ml4physicalsciences.github.io/2022/files/NeurIPS_ML4PS_2022_20.pdf
  The original set traces back to Unger & Moult (1993); cite the table you actually use.

Format matches hp.runner.run_experiments: (seq_id, sequence, best_known_energy).
Sequences are written in compressed notation from the source table and expanded below,
which avoids hand-copying typos.
"""
import re


def expand(notation: str) -> str:
    """Expand run-length notation like 'P2H(P2H2)2' -> 'PPHPPHHPPHH'."""
    while "(" in notation:
        notation = re.sub(r"\(([HP0-9]+)\)(\d*)",
                          lambda m: m.group(1) * int(m.group(2) or 1), notation)
    return re.sub(r"([HP])(\d+)", lambda m: m.group(1) * int(m.group(2)), notation)


_TABLE = [
    # seq_id,   compressed notation,                           E*   (# optimal folds)
    ("S1-20",  "HPHPPHHPHPPHPHHPPHPH",                          -9),   # 2
    ("S1-20b", "HHHPPHPHPHPPHPHPHPPH",                         -10),
    ("S2-24",  "HHPP(HPP)6HH",                                  -9),   # 19
    ("S3-25",  "PPHPP(H2P4)3HH",                                -8),   # 16
    ("S4-36",  "P3H2P2H2P5H7P2H2P4H2P2HP2",                    -14),   # 192
    ("S5-48",  "P2H(P2H2)2P5H10P6(H2P2)2HP2H5",                -23),   # 285
    ("S6-50",  "H2(PH)3PH4P(HP3)3P(HP3)2HPH4(PH)4H",           -21),   # 370
]

BENCHMARKS = [(sid, expand(nota), e) for sid, nota, e in _TABLE]

# Short sequences with exact optima (see tests/test_env.py KNOWN_OPTIMA), for fast development.
SHORT = [
    ("hand10", "HPHPPHHPHH", -4),
    ("hand12", "HPHPPHHPHPPH", -5),
]

if __name__ == "__main__":
    for sid, seq, e in BENCHMARKS:
        print(f"{sid:7} n={len(seq):2}  E*={e:4}  {seq}")