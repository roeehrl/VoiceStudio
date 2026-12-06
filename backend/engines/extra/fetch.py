"""Download named files of a Hugging Face model. Run by an engine's own Python
during setup: ``python fetch.py <repo> <target dir, or - for the shared cache> <file>...``"""
import sys

from huggingface_hub import snapshot_download

repo, target, patterns = sys.argv[1], sys.argv[2], sys.argv[3:]
where = snapshot_download(repo_id=repo, allow_patterns=patterns or None,
                          **({} if target == "-" else {"local_dir": target}))
print(f"{repo}: {', '.join(patterns) or 'all files'} -> {where}")
