"""Publish the new experiment directory using the previous archive workflow."""
import json

from feedback_run import HERE, ROOT
import publish_bundle


def main():
    publish_bundle.HERE=HERE
    publish_bundle.main()
    path=HERE/'publication/UPLOAD_MANIFEST.json'
    entries=json.loads(path.read_text())
    for file in (HERE/'PROMPTS.diff',HERE/'MECHANISM_ASSESSMENT.json'):
        entries.append({'path':file.relative_to(ROOT).as_posix(),
                        **publish_bundle.identifiers(file.read_bytes())})
    path.write_text(json.dumps(entries,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()
