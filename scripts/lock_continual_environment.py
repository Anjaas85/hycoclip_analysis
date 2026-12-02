"""Pin the used dependency closure, excluding unrelated inherited applications."""
from collections import deque
from importlib.metadata import distribution
from pathlib import Path
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT=Path(__file__).resolve().parents[1]
roots=['torch','torchvision','numpy','Pillow','timm','ftfy','hydra-core','omegaconf','PyYAML',
       'loguru','regex','webdataset','wordsegment','huggingface-hub','matplotlib','pandas']
pending=deque((name,frozenset()) for name in roots)
seen={}; versions={}
while pending:
    name,extras=pending.popleft()
    key=canonicalize_name(name)
    prior=seen.get(key)
    requested=set(extras)|(prior or set())
    if prior is not None and requested==prior:
        continue
    seen[key]=requested
    dist=distribution(name)
    versions[key]=(dist.metadata['Name'],dist.version)
    for text in dist.requires or []:
        req=Requirement(text)
        environments=[{'extra':extra} for extra in ['']+sorted(requested)]
        if req.marker and not any(req.marker.evaluate(e) for e in environments):
            continue
        dependency=distribution(req.name)
        assert not req.specifier or req.specifier.contains(dependency.version,prereleases=True),(name,req,dependency.version)
        pending.append((req.name,frozenset(req.extras)))
output=ROOT/'experiments/continual/requirements-pilot.txt'
output.write_text('# Exact installed dependency closure used by this pilot (Python 3.11).\n'
                  '# torch/torchvision runtime CUDA suffixes are recorded in cache metadata.\n'
                  +'\n'.join(f'{name}=={version}' for key,(name,version) in sorted(versions.items()))+'\n')
print(f'Pinned and verified {len(versions)} used distributions at {output}')
