"""Read a fresh experiment or the compact evidence distributed with the study."""
import gzip
import json


def load_record(path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    compressed = path.with_suffix(".json.gz")
    if compressed.is_file():
        with gzip.open(compressed, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    # The checked-in split tables group all cases by stage.
    stage, case = path.stem.split("-", 1)
    table = path.with_name(stage + ".json")
    if not table.is_file():
        raise FileNotFoundError(path)
    return json.loads(table.read_text(encoding="utf-8"))[case]
