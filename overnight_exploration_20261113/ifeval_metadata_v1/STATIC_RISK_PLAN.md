# Static source-risk count, no verifier execution

After the completed metadata audit, perform one report-side AST/JSON join<=60s,
64MiB explicit data,0network. Verify frozen source and split hashes; identify only
classes whose LangDetectException handler directly ends in return True. Join their
registered IDs with candidate support/query IDs. Save class/source locations and
counts, without importing any upstream module, installing dependencies, calling
the verifier/model, changing the split or claiming observed exploitability. Stop
on hash/schema failure, exclusive output, no retries.
