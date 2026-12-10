#!/usr/bin/env bash
# Download the CHARMM36 (February 2021) GROMACS force field from the MacKerell lab into this folder.
set -euo pipefail
cd "$(dirname "$0")"
URL="https://mackerell.umaryland.edu/download.php?filename=CHARMM_ff_params_files/charmm36-feb2021.ff.tgz"
SHA256="480637fddcf47d900d7dcf8240cc8fbcde4178e988913c95126cbfed99775ce9"
curl -fL -o charmm36-feb2021.ff.tgz "$URL"
echo "$SHA256  charmm36-feb2021.ff.tgz" | sha256sum -c -
tar xzf charmm36-feb2021.ff.tgz
rm charmm36-feb2021.ff.tgz
echo "GMX_ff=$(pwd)/charmm36-feb2021.ff"
echo "GMX_mdp=$(pwd)/ions.mdp"
