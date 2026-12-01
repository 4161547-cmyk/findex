"""py-spy target: load the index once, then run 4 queries x 40 (Lab 8 flame graphs).

uv run py-spy record -o docs/profiles/search_flame_after.svg -- python scripts/profile_search_loop.py
"""

from pathlib import Path

from findex import store
from findex.ranking import Searcher

ix = store.load(Path("index.bin"))
s = Searcher(ix, cache_size=0)
for _ in range(40):
    for q in ["python async await", "the", "dataframe groupby", "memoryview"]:
        s.search(q)
