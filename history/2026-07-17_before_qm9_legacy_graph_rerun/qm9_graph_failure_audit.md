# QM9 graph-generation failure audit

- Records audited: 149
- Share of chemically curated records: 0.515%
- Unique SMILES: 149
- Duplicate or non-finite records: 0 / 0

## Mutually exclusive structural classes

- Eight-membered rings with explicit E/Z constraints: 105
- Nine-membered rings containing both E/Z and a cyclic alkyne: 11
- Nine-membered cyclic alkynes without E/Z: 7
- Four-ring bridged/fused aromatic systems: 26

## Read-only control experiments

- Removing atom/bond stereo annotations recovered and force-field-converged 116 records. All are the E/Z ring cases; this changes molecular identity and is not an acceptable production fix.
- Disabling ETKDG basic-knowledge and torsion priors recovered and converged 44 records. This covers the cyclic-alkyne and bridged/fused classes, plus their overlap with E/Z.
- Relaxed-prior structures had median MMFF94 energy 67.270, versus 5.425 for a fixed 500-record training sample.
- The relaxed-prior median is above the normal sample's 95th percentile (51.064), consistent with unusually strained geometries.

## Gap distribution

- Failed records: mean 6.072650 eV, median 6.171542 eV, range 3.904834-7.801505 eV.
- Retained training records: mean 6.125026 eV, median 6.024601 eV.
- Mean difference (failed - retained): -0.052376 eV.

## Recommendation

Keep all 149 records excluded. Every failure belongs to a narrow, highly constrained structural family. The only complete recovery routes either erase E/Z identity or disable ETKDG chemical geometry priors and yield unusually high-strain structures. At 0.515% of the chemically curated set, exclusion has low distributional impact and is more reproducible than adding a special-case conformer policy.
