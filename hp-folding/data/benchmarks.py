"""
Standard 2D HP benchmark sequences (Unger and Moult, 1993) with optimal or best-known energies.
Each entry is (seq_id, sequence, best_known_energy), the format run_experiments takes.

Sources checked 12/1:
  - GA study, Table I (20-50 residues): https://www-wales.ch.cam.ac.uk/Telluride.papers/rlj_06_1.pdf
  - Istrail benchmark in NeurIPS ML4PS 2022 (both 20-residue sequences):
    https://ml4physicalsciences.github.io/2022/files/NeurIPS_ML4PS_2022_20.pdf
  60 and 64: best-known energies; cite the source you took them from.
"""
BENCHMARKS = [
    ("S1-1", "HPHPPHHPHPPHPHHPPHPH", -9),
    ("S1-1b", "HHHPPHPHPHPPHPHPHPPH", -10),
    ("S1-2", "HHPPHPPHPPHPPHPPHPPHPPHH", -9),
    ("S1-3", "PPHPPHHPPPPHHPPPPHHPPPPHH", -8),
    ("S1-4", "PPPHHPPHHPPPPPHHHHHHHPPHHPPPPHHPPHPP", -14),
    ("S1-5", "PPHPPHHPPHHPPPPPHHHHHHHHHHPPPPPPHHPPHHPPHPPHHHHH", -23),
    ("S1-6", "HHPHPHPHPHHHHPHPPPHPPPHPPPPHPPPHPPPHPHHHHPHPHPHPHH", -21),
    ("S1-7", "PPHHHPHHHHHHHHPPPHHHHHHHHHHPHPPPHHHHHHHHHHHHPPPPHHHHHHPHHPHP", -36),
    ("S1-8", "HHHHHHHHHHHHPHPHPPHHPPHHPPHPPHHPPHHPPHPPHHPPHHPPHPHPHHHHHHHHHHHH", -42),
]

# Short sequences with exact optima (see tests/test_env.py KNOWN_OPTIMA), for fast development.
SHORT = [
    ("hand10", "HPHPPHHPHH", -4),
    ("hand12", "HPHPPHHPHPPH", -5),
]

if __name__ == "__main__":
    for sid, seq, e in BENCHMARKS:
        print(f"{sid:6} n={len(seq):2}  E*={e:4}  {seq}")