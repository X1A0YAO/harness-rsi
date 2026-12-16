from pathlib import Path
import unittest
import json
from .backend import apply_edits


def request(old, new, path="a"):
    return dict(text=json.dumps(dict(diagnosis='a",} ,]', edits=[dict(path=path, old=old, new=new)])))


class TestNormalization(unittest.TestCase):
    def test_offset(self):
        a={}
        r=request("    a\n      b","    f\n      g")
        r["text"]="\x60\x60\x60json\n"+r["text"][:-2]+",],}\n\x60\x60\x60"
        p,d=apply_edits({"a":"x\n  a\n    b"},r,audit=a)
        self.assertEqual(p["a"],"x\n  f\n    g")
        self.assertEqual(d,'a",} ,]')
        self.assertEqual(len(a["steps"]),4)

    def test_reject(self):
        parent={"a":"x\na\n b\n  a\n   b"}
        raw=request("x","z")
        for r in [request("    a\n     b","    c"), request("   a\n     b","   c"),
                  dict(raw,truncated=True),request("x","z","../a"),request(parent["a"],"f"),
                  dict(text=raw["text"]+"\nnotes"),dict(text=raw["text"]*2),
                  dict(text=raw["text"][:-1]+",,}"),dict(text=raw["text"][:-1]+',"edits":[]}')]:
            with self.assertRaises(ValueError):
                apply_edits(parent,r)

    def test_archive(self):
        root=Path("local/pi/tb41")
        if not (root/"vram/fla").exists():
            self.skipTest("local archive unavailable")
        rows=archive(root)
        self.assertEqual(len(rows),5)
        for m,p,c in [("strict",0,0),("fence",4,0),("normalized",5,1)]:
            self.assertEqual(sum(x[m]["parsed"] for x in rows),p)
            self.assertEqual(sum(x[m]["changed"] for x in rows),c)
        self.assertEqual(sum(x["fence"]["applied"] for x in rows),3)


def archive(root):
    parent=json.loads((root/"H0.json").read_bytes())
    rows=[]
    for folder in ("capped","fla"):
        for f in sorted((root/"vram"/folder).glob("reply-*.json")):
            row={"path":str(f),"reply":json.loads(f.read_bytes())["text"]}
            for m in ("strict","fence","normalized"):
                row[m]={}
                try:
                    apply_edits(parent,{"text":row["reply"]},audit=row[m],mode=m)
                except ValueError:
                    pass
            rows.append(row)
    return rows

