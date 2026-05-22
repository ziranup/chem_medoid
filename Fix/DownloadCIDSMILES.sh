#!/bin/bash
wget -A "*.gz,*.md5" --no-directories \
https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz \
https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz.md5
md5sum -c CID-SMILES.gz.md5