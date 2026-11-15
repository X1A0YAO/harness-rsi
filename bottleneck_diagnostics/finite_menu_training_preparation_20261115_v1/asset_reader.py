"""Phase-separated gold access. Caller owns the Access terminal-adapter seal."""
import json
from pathlib import Path


class Assets:
    def __init__(self, folder, access, trace=lambda row: None):
        self.folder, self.access, self.trace = Path(folder), access, trace

    def _read(self, name, expected):
        self.trace({'event': 'gold_sidecar_read', 'file': name})
        value = json.loads((self.folder/name).read_text())
        if set(value) != set(expected):
            raise RuntimeError('Gold partition does not match authorized IDs')
        return value

    def training_gold(self):
        self.access.allow('train_reward', tuple(self.access.train))
        return self._read('TRAIN_GOLD.json', self.access.train)

    def evaluation_support_gold(self):
        self.access.allow('eval_parent', tuple(self.access.support))
        return self._read('EVALUATION_SUPPORT_GOLD.json', self.access.support)

    def evaluation_query_gold(self):
        self.access.allow('eval_query', tuple(self.access.query))
        return self._read('EVALUATION_QUERY_GOLD.json', self.access.query)
