"""Download named files of a Hugging Face model. Run by an engine's own Python
during setup: ``python fetch.py <repo>[@<revision>] <target dir, or - for the shared cache> <file>...``

Give a revision for files kept in the engine's own folder, so every install gets the
same bytes. Files a library later loads from the shared cache by name are fetched
without one, because the library looks them up on the default branch."""
import sys

from huggingface_hub import snapshot_download

source, target, patterns = sys.argv[1], sys.argv[2], sys.argv[3:]
repo, _, revision = source.partition("@")
where = snapshot_download(repo_id=repo, revision=revision or None, allow_patterns=patterns or None,
                          **({} if target == "-" else {"local_dir": target}))
print(f"{source}: {', '.join(patterns) or 'all files'} -> {where}")
