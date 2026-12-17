from pathlib import Path
import re

import sklbench_script_lib


def test_the_lib_does_not_import_the_rest_of_the_repository():
    # A script has to run with this package alone (`pip install`).
    sources = Path(sklbench_script_lib.__file__).parent.rglob("*.py")
    importers = [
        str(path)
        for path in sources
        if re.search(r"^\s*(from|import) +sklbench\b", path.read_text(), flags=re.MULTILINE)
    ]
    assert importers == []
