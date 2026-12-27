"""Compares two ONNX Runtime versions: Search by Meaning's vectors and hits, and the speed of three models."""

import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).parent
OUT = pathlib.Path(os.environ.get("ORT_COMPARE_OUT", "ort_compare_out")).resolve()
os.environ.setdefault("NEGPY_USER_DIR", str(OUT / "user"))
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
RELEASES = "https://github.com/woodychow/photo-upright/releases/download"
ORIENT = {"lite": "model-v0.1.0-alpha/orient_v0.1.0-alpha.onnx", "full": "model-full-v0.1.0-alpha/orient_full_v0.1.0-alpha.onnx"}
THINGS = "dog,cat,horse,bird,cow,sheep,elephant,fish,butterfly,insect,duck,flower,rose,tree,forest,palm tree,mushroom,grass,mountain,snow,beach,sea,lake,river,waterfall,desert,sunset,night sky,clouds,fog,rain,fire,car,truck,bus,motorcycle,bicycle,train,airplane,helicopter,boat,ship,tractor,street,bridge,tower,skyscraper,house,castle,church,statue,stairs,window,door,room,kitchen,bedroom,office,classroom,library,shop,restaurant,market,stadium,concert,wedding,party,parade,protest,man,woman,child,baby,old person,crowd,couple,soldier,police,dancer,musician,guitar,piano,drum,football,basketball,tennis,swimming,skiing,surfing,running,skateboard,food,cake,pizza,salad,fruit,bread,coffee,wine,beer,plate,bottle,cup,knife,table,chair,sofa,bed,lamp,clock,book,newspaper,poster,sign,map,painting,drawing,toy,doll,balloon,flag,hat,glasses,dress,shoes,jewelry,mask,uniform,computer,phone,camera,television,machine,engine,wheel,tools,garden,farm,field,road,tunnel,ruins,cave,rocks,ice".split(",")
QUERIES = [f"a photo of a {thing}" if i % 2 else thing for i, thing in enumerate(THINGS)]


def fetch(url, target):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as answer:
        part.write_bytes(answer.read())
    part.replace(target)


def download():
    from negpy.services.assets import semantic_model

    ids = (HERE / "photos.txt").read_text().split()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: fetch(f"https://open-images-dataset.s3.amazonaws.com/test/{i}.jpg", OUT / "photos" / f"{i}.jpg"), ids))
        list(pool.map(lambda name: fetch(f"{RELEASES}/{ORIENT[name]}", OUT / f"{name}.onnx"), ORIENT))
    semantic_model.download_clip_model()


def reference():
    """The search model without the 8-bit rounding of its inputs. Same weights."""
    import numpy as np
    import onnx
    from negpy.services.assets import semantic_model
    from onnx import helper, numpy_helper

    source, target = pathlib.Path(semantic_model._model_dir()), OUT / "reference"
    target.mkdir(parents=True, exist_ok=True)
    (target / semantic_model.MERGES_FILE).write_bytes((source / semantic_model.MERGES_FILE).read_bytes())
    for name in (semantic_model.VISION_FILE, semantic_model.TEXT_FILE):
        model = onnx.load(source / name)
        graph = model.graph
        weights = {w.name: w for w in graph.initializer}
        made_by = {output: node for node in graph.node for output in node.output}
        nodes = []
        for node in graph.node:
            rounding = made_by.get(node.input[0]) if node.op_type in ("MatMulInteger", "ConvInteger") else None
            if rounding is None or rounding.op_type != "DynamicQuantizeLinear" or node.input[1] not in weights:
                nodes.append(node)
                continue
            weight = numpy_helper.to_array(weights[node.input[1]]).astype(np.float32)
            zero = numpy_helper.to_array(weights[node.input[3]]).astype(np.float32) if len(node.input) > 3 else np.float32(0)
            if node.op_type == "ConvInteger" and np.size(zero) > 1:
                zero = np.reshape(zero, (-1, 1, 1, 1))
            out = node.output[0]
            graph.initializer.append(numpy_helper.from_array(np.asarray(weight - zero, dtype=np.float32), out + "_w"))
            exact = helper.make_node("MatMul" if node.op_type == "MatMulInteger" else "Conv", [rounding.input[0], out + "_w"], [out + "_f"])
            exact.attribute.extend(node.attribute)
            nodes += [exact, helper.make_node("Div", [out + "_f", rounding.output[1]], [out])]
        del graph.node[:], graph.value_info[:]
        graph.node.extend(nodes)
        onnx.save(model, target / name)


def photos():
    from PIL import Image

    for path in sorted((OUT / "photos").glob("*.jpg")):
        with Image.open(path) as picture:
            picture = picture.convert("RGB")
        picture.thumbnail((512, 512))
        yield picture


def vectors(name):
    import numpy as np
    from negpy.services.assets import semantic_model

    if name == "reference":
        semantic_model._model_dir = lambda: str(OUT / "reference")
    if name == "noise":
        plain, random = semantic_model._preprocess_image, np.random.default_rng(1)
        semantic_model._preprocess_image = lambda p: (lambda a: (a + random.normal(0, 1e-5, a.shape)).astype(np.float32))(plain(p))
    model = semantic_model.ClipModel()
    np.savez(OUT / f"{name}.npz", v=np.stack([model.embed_image(p) for p in photos()]), w=np.stack([model.embed_text(q) for q in QUERIES]))


def speed():
    import numpy as np
    import onnxruntime
    from negpy.services.assets import semantic_model

    def median(run, items):
        run(items[0])
        times = []
        for item in items:
            start = time.perf_counter()
            run(item)
            times.append((time.perf_counter() - start) * 1000)
        return statistics.median(times)

    clip, some = semantic_model.ClipModel(), [p for _, p in zip(range(30), photos())]
    line = [f"search photo {median(clip.embed_image, some):.0f}", f"search text {median(clip.embed_text, QUERIES[:30]):.0f}"]
    batch = np.random.default_rng(0).random((4, 6, 288, 288), dtype=np.float32)
    for name in ORIENT:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        session = onnxruntime.InferenceSession(str(OUT / f"{name}.onnx"), options, providers=["CPUExecutionProvider"])
        line.append(f"orientation {name} {median(lambda b: session.run(None, {'pixel_values': b}), [batch] * 12):.0f}")
    print(f"{onnxruntime.__version__}: " + ", ".join(line) + " ms")


def report():
    import numpy as np

    old, new, noise, exact = (np.load(OUT / f"{name}.npz") for name in ("old", "new", "noise", "reference"))

    def hits(v, w):
        scores = v @ w
        return set(np.flatnonzero(scores >= scores.mean() + 3.0 * scores.std()).tolist())

    def compare(label, v, w, base):
        pairs = [(hits(v, w[q]), hits(base["v"], base["w"][q])) for q in range(len(w))]
        kept, before, now = (sum(map(len, group)) for group in ([a & b for a, b in pairs], [b for _, b in pairs], [a for a, _ in pairs]))
        print(f"{label}: {kept} of {before} hits kept ({kept / before:.0%}), {now - kept} added")

    def cosine(a, b):
        c = (a * b).sum(1)
        return f"median {np.median(c):.4f}, lowest {c.min():.4f}"

    print(f"{len(old['v'])} photos, {len(QUERIES)} searches")
    print("same vectors in both versions: photos", np.array_equal(old["v"], new["v"]), "| texts", np.array_equal(old["w"], new["w"]))
    print("cosine to the exact model: photos old", cosine(old["v"], exact["v"]), "| new", cosine(new["v"], exact["v"]))
    print("cosine to the exact model: texts old", cosine(old["w"], exact["w"]), "| new", cosine(new["w"], exact["w"]))
    compare("against old: new, photos indexed before", old["v"], new["w"], old)
    compare("against old: new, photos indexed again", new["v"], new["w"], old)
    compare("against old: old with invisible noise in the photos", noise["v"], old["w"], old)
    compare("against exact: old", old["v"], old["w"], exact)
    compare("against exact: new, photos indexed before", old["v"], new["w"], exact)
    compare("against exact: new, photos indexed again", new["v"], new["w"], exact)


def everything():
    def step(version, *what, extra=()):
        packages = [f"onnxruntime=={version}", "numpy==2.4.4", "pillow==12.2.0", *extra]
        command = ["uv", "run", "-q", "--no-project", "--python", "3.13", *(f"--with={p}" for p in packages), "python", str(HERE / "compare.py"), *what]
        done = subprocess.run(command, env={**os.environ, "PYTHONPATH": str(HERE.parent)}, stdout=subprocess.PIPE, text=True, check=True)
        return done.stdout.strip()

    old, new = "1.23.2", "1.32.0"
    step(new, "download")
    step(new, "reference", extra=["onnx"])
    for version, name in ((old, "old"), (new, "new"), (old, "noise"), (new, "reference")):
        step(version, "vectors", name)
    lines = [f"{platform.platform()}, {platform.machine()}, {os.cpu_count()} cores, {processor()}"]
    lines += [step(version, "speed") for _ in range(3) for version in (old, new)]
    lines += step(new, "report").splitlines()
    print("\n".join(lines))
    if os.environ.get("GITHUB_ACTIONS"):
        print("::notice title=ONNX Runtime comparison::" + "%0A".join(line.replace("%", "%25") for line in lines))


def processor():
    try:
        return next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


if __name__ == "__main__":
    globals()[sys.argv[1] if len(sys.argv) > 1 else "everything"](*sys.argv[2:])
