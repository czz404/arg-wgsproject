# Working with the WGS code

## Naming Rules

Command-line arguments and canonical metadata fields must use English Latin
species names and ASCII task IDs.

Use:

```bash
--species "Klebsiella pneumoniae"
--species "Enterobacter cloacae complex"
--species "Staphylococcus aureus"
```

Do not pass Chinese species names or mixed Chinese/English display strings to
`--species`. Chinese names can appear in explanatory docs, PPT crosswalks, or
optional display columns, but not in canonical metadata or command arguments.

Task IDs should be ASCII, for example:

```text
abaumannii_ipm_full_public_jcm
ecloacae_complex_carbapenem_public
kpneumoniae_carbapenem_public
saureus_methicillin_public
```

## Analysis conventions

Keep each evaluation specific to a species and a drug. Document the source of
the phenotype, the definition of the label, the split, and the sample counts.
Use the task configuration and the README for public cohort status. Keep local
data, infrastructure notes, and meeting materials outside version control.
