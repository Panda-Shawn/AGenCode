"""Bounded-memory records for a potentially million-scene official train pool."""
from bisect import bisect_right
from functools import lru_cache
import json
from pathlib import Path


class OfficialTrainRecords:
    def __init__(self, root, index):
        self.root = Path(root)
        self.index = index
        self.objects = index['objects']
        self.starts = [r['index_start'] for r in self.objects]

    def __len__(self):
        return self.index['scenes']

    def object_for_index(self, index):
        if not isinstance(index, int) or not 0 <= index < len(self):
            raise IndexError(index)
        row = self.objects[bisect_right(self.starts, index) - 1]
        return row, index - row['index_start']

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        obj, ordinal = self.object_for_index(index)
        path = self.root / 'operator_data/records' / ('official_train_%09d.json' % index)
        if path.exists():
            return json.loads(path.read_text())
        return dict(sample_id='official_train_%09d' % index, object_id=obj['object_id'],
                    base_object_id=obj['base_object_id'], source_scene_id=ordinal,
                    data_path='operator_data/scenes/official_train_%09d.npz' % index,
                    has_teacher=False, clutter=[], scene_cache_pending=True)


@lru_cache(maxsize=8)
def records(root_string):
    root = Path(root_string)
    base = json.loads((root / 'operator_splits.json').read_text())
    protocol = json.loads((root / 'protocol.json').read_text())
    if protocol.get('official_scene_index'):
        index = json.loads(Path(protocol['official_scene_index']).read_text())
        base['train'] = OfficialTrainRecords(root, index)
    return base
