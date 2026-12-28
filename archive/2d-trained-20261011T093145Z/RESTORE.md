# Preserved trained 2D version

project.tar.gz contains the original project files, datasets, models and XFOIL
records. The manifest records exclusions and checksums. Extract into an empty
folder; do not extract over either live project.

Recreate a Python environment and install runtime-requirements.txt, then install
the extracted project in editable mode with --no-deps. Reinstall website packages
with web/pnpm-lock.yaml. Reinstallable runtimes, build caches and .env secrets were
excluded. The included .tools XFOIL binary is for the original Mac/platform.
Absolute run-directory paths in the preserved CSV/JSON refer to the original
folder; relocate copied records when restoring elsewhere, preserving solver
request/settings hashes and recording the changed CSV file checksum.

The independently prepared 3D copy already contains relocated run records.
The original project remains available and unchanged in its original folder.
