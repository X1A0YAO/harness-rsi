"""Bundle raw provider, local evaluation and CPU replay evidence additively."""
import json

from study import HERE
import publish_bundle


def main():
    publish_bundle.HERE=HERE
    publish_bundle.main()
    manifest=HERE/'publication/UPLOAD_MANIFEST.json'
    entries=json.loads(manifest.read_text())
    for path in (HERE/'collect.mjs', HERE/'PATCHES.diff', HERE/'MECHANISM_ASSESSMENT.json'):
        entries.append({'path':path.relative_to(publish_bundle.ROOT).as_posix(),
                        **publish_bundle.identifiers(path.read_bytes())})
    manifest.write_text(json.dumps(entries,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()
