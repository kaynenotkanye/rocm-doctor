test:
    PYTHONPATH=src python3 -m unittest discover -s tests -v

run *args:
    PYTHONPATH=src python3 -m rocm_doctor {{args}}

build:
    python3 -m build

zipapp:
    mkdir -p dist
    python3 -c 'import zipapp; zipapp.create_archive("src", "dist/rocm-doctor", interpreter="/usr/bin/env python3", main=None, filter=lambda p: "__pycache__" not in p.parts and not any(part.endswith(".egg-info") for part in p.parts), compressed=True)'
    chmod a+x dist/rocm-doctor
