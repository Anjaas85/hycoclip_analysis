The project venv inherits the installed imagegen environment's Python 3.11,
CUDA-enabled PyTorch and torchvision binaries. Only project-local packages were
installed; the base environment and drivers were not changed.

`requirements-resolved.txt` is the full `pip freeze` for the execution environment.
It also lists inherited applications that this experiment does not import (for
example transformers/diffusers). The installed local huggingface-hub 0.36.0
supports the download API used here; inherited transformers expects a newer hub
but is not imported or used by this experiment. All imports used by the actual
pipeline are verified by execution. CUDA version suffixes are recorded in
`cache/*.json`; the installed wheel reports torch 2.13.0+cu130 and torchvision
0.28.0+cu130. GPU driver 580.105.08 was observed via the focused device check.

The workspace's network filesystem disallows executable mappings for newly
installed extension modules. After confirming the same failure outside the
sandbox, the isolated venv was moved to `/tmp/hycoclip-continual-20afd9f31d82`;
`.venv-continual` is a project-local symlink to it. This leaves all data/model/
cache/run artifacts on the durable workspace. If `/tmp` is cleared on reboot,
recreate the venv there with `/opt/miniconda/envs/imagegen/bin/python -m venv
--system-site-packages`, install the pinned additional packages, and recreate
the `.venv-continual` symlink. No shared environment or driver was changed.

For a clean recreation, use `requirements-pilot.txt`: it pins the 64 installed
used distributions and their transitive dependencies, including requested CUDA
extras. `scripts/lock_continual_environment.py` generated this closure and checked
that every active dependency requirement is satisfied. Unused inherited
applications are excluded, so the forensic full-freeze transformers/hub conflict
does not apply to this installable pilot specification. `requirements-resolved.txt`
remains the complete original runtime snapshot used in training identities.
