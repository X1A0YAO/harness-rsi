"""One bounded official-source acquisition; no inference or imports from source."""
import datetime,hashlib,json,time,urllib.request
from pathlib import Path
B=Path(__file__).resolve().parent;START=time.monotonic()
REV='3101c7d5072418e28b9008a6636bde82a006892c'
assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc)
assert not (B/'SOURCE_MANIFEST.json').exists()
paths=('README.md','LICENSE','grade_school_math/dataset.py','grade_school_math/data/train.jsonl','grade_school_math/data/test.jsonl')
expected={'train.jsonl':'17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465',
 'test.jsonl':'3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'}
files=[];total=0
with (B/'acquisition_events.jsonl').open('x') as log:
    for path in paths:
        assert time.monotonic()-START<95,'Acquisition wall cap'
        target=B/'sources'/path;target.parent.mkdir(parents=True,exist_ok=True)
        part=target.with_suffix(target.suffix+'.part')
        assert not target.exists() and not part.exists()
        url=f'https://raw.githubusercontent.com/openai/grade-school-math/{REV}/{path}'
        log.write(json.dumps({'event':'request_start','path':path,'url':url})+'\n');log.flush()
        size=0
        with urllib.request.urlopen(url,timeout=18) as response,part.open('xb') as out:
            assert response.status==200 and response.url==url
            while True:
                block=response.read(65536)
                if not block:break
                size+=len(block);total+=len(block)
                assert size<=5*1024**2 and total<=6*1024**2 and time.monotonic()-START<95
                out.write(block)
        value=hashlib.sha256(part.read_bytes()).hexdigest()
        if target.name in expected:assert value==expected[target.name],'Frozen data checksum mismatch'
        part.rename(target)
        row={'upstream_path':path,'url':url,'bytes':size,'sha256':value};files.append(row)
        log.write(json.dumps({'event':'complete',**row})+'\n');log.flush()
    license_text=(B/'sources/LICENSE').read_text()
    assert license_text.startswith('MIT License')
    with (B/'UPSTREAM_LICENSE').open('x') as f:f.write(license_text)
result={'status':'PASS_BOUNDED_SOURCE_ACQUISITION','repository':'openai/grade-school-math',
 'revision':REV,'source_downloads':5,'total_bytes':total,'files':files,
 'metadata_resolution':'One GitHub branch GET after three small connector file reads; no download retry',
 'elapsed_seconds':time.monotonic()-START,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
with (B/'SOURCE_MANIFEST.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))
