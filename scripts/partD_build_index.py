# The default support index is rebuilt in memory from data/help_center.json by partD_support.py.
# This script is kept as the one-command index rebuild entry point.
import json
from pathlib import Path
docs=json.load(open("data/help_center.json"))
Path("chroma_store").mkdir(exist_ok=True)
Path("chroma_store/index_manifest.json").write_text(json.dumps({"count":len(docs),"doc_ids":[d["doc_id"] for d in docs]},indent=2))
print(f"Support index manifest rebuilt: {len(docs)} documents")
