"""Prepare the pinned dependencies and road graph files used by the experiments."""
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
SOURCES = {'gnnmim': ('francescoferrini/gnnmim',
            'bf6ba08619ff998d632ee12ff2109f6f725991b4',
            {'models.py': 'a11ceeea6523db9235ba7f47c061b9aef4e94066c49760e48acb67daa0ae600e',
             'LICENSE': '5e0ff6feecf26480480cd7cf4ca9a38336d418928a6406e7f7341bc47910f82d'}),
 'fp': ('twitter-research/feature-propagation',
        'af2733589eab4023fca67f7e71a3b46ddbbea8cd',
        {'src/feature_propagation.py': '49bdc1af0d5131e2a06b17496a18015292f3857315859289372ac48353b7cac1',
         'src/utils.py': '555b07fcbed34659a30908f72a8c078898c90d853a2eb7fc730b961d1e5ed000',
         'LICENSE': '283ea6cc2997a1a70da0049e09adf9317bb60ca1b51279b65196b83a69e1996b'}),
 'fisf': ('daehoum1/fisf',
          '5001a7061d5f4271715129cdfaafda9e73236e09',
          {'fisf.py': '1626c4a736f98111b9d8ccc8f45c2a26d11fa79c7258fc41cc7aec380dd10d19',
           'LICENSE': 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'}),
 'dcrnn': ('liyaguang/DCRNN',
           '602afd9d767d3aa1c9b3eac51710d6aeee12c227',
           {'scripts/gen_adj_mx.py': '21c0539c577bed1b1b815aeb878364c90a808e1348a8f8e53a70196b4da7f556',
            'data/sensor_graph/distances_la_2012.csv': 'a576a2a3e28dbb959be6da22688e24dd1b246b81264595e129147c256cd53de5',
            'data/sensor_graph/graph_sensor_ids.txt': '3ba026caa2e6263ab0ea54b0fa1b125dbfa7216544cd05313b555e826292b990',
            'LICENSE': '29414ec274aafdfde2e0e5f5e55f136fcd3d5e8514ab54f1809298eeb1fd5a43'})}
BAY_GRAPH = {'adj_mx_bay.pkl': '116275f5704d0d492018e14c047f7ae5004385b450aa907f88424055a4a97370',
 'distances_bay_2017.csv': 'e5feed06bfa1ba4c554a946d0e03d99f2018365eec5a8f28fd8504dea9d082b5',
 'graph_sensor_locations_bay.csv': '276ee01059610774d4e59572507f7e32eaac21f1f5882fcd9e3d7d426a4b7a6c'}


def fetch(url, target, expected):
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected checksum for {url}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    temporary.write_bytes(data)
    temporary.replace(target)


def main():
    for name, (repo, commit, files) in SOURCES.items():
        destination = WORK / "sources" / name
        prefix = f"https://raw.githubusercontent.com/{repo}/{commit}"
        for path, expected in files.items():
            fetch(f"{prefix}/{path}", destination / path, expected)
        entries = {f: {"sha256": h} for f, h in files.items()} if name == "dcrnn" else files
        manifest = {"repo": repo, "commit": commit, "files": entries}
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))

    repo, commit, _ = SOURCES["dcrnn"]
    graph_root = f"https://raw.githubusercontent.com/{repo}/{commit}/data/sensor_graph"
    for name, expected in BAY_GRAPH.items():
        fetch(f"{graph_root}/{name}", WORK / "pems_bay/data" / name, expected)

    (WORK / "metr_la").mkdir(parents=True, exist_ok=True)
    settings = {
        "raw_sha256": "64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05",
        "periods": {"train":"2012-03", "val":"2012-04", "target_may":"2012-05", "target_june":"2012-06"},
        "orientations": [0, 1], "seeds": list(range(400, 410)),
        "source_a": 0.6, "target_a": [0.6, 0.3, 0.0, -0.3, -0.6]
    }
    (ROOT / "experiments/metr_la/protocol.json").write_text(json.dumps(settings, indent=2))
    print("Verified three upstream model sources and the DCRNN graph files.")


if __name__ == "__main__":
    main()
