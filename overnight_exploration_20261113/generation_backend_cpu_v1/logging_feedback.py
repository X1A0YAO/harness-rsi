"""Persist full immutable parent context before any component is sampled."""
import hashlib,json
from feedback import FeedbackRenderer

class LoggedFeedbackRenderer(FeedbackRenderer):
    def __init__(self,codec,registry,writer):
        super().__init__(codec,registry);self.writer=writer
    def shared(self,registry,catalog,parent_observations):
        raw=super().shared(registry,catalog,parent_observations)
        self.writer({'event':'shared_context','sha256':hashlib.sha256(raw).hexdigest(),'context':json.loads(raw)})
        return raw
