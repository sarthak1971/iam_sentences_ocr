"""Scriptorium OCR server: serves index.html and runs the ONNX model (+ post-processing) on CPU.

Put server.py, live.js, postprocess.py and index.html in the project root (next to
dataset/, sentences.csv and Models/). Run:  python server.py
"""
import argparse
import base64
import os
import re
import threading
import time

import cv2
import numpy as np
import pandas as pd
from flask import Flask, Response, abort, jsonify, request, send_file

from mltu.configs import BaseModelConfigs
from mltu.inferenceModel import OnnxInferenceModel
from mltu.transformers import ImageResizer
from mltu.utils.text_utils import ctc_decoder, get_cer, get_wer

import docproc

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_ROOT = os.path.join(ROOT, "Models", "04_sentence_recognition")
DATASET_DIR = os.path.join(ROOT, "dataset")
CSV_PATH = os.path.join(ROOT, "sentences.csv")
HTML_PATH = os.path.join(ROOT, "index.html")
JS_PATH = os.path.join(ROOT, "live.js")
RESULTS_CSV = os.path.join(ROOT, "eval_results.csv")

app = Flask(__name__)
eval_lock = threading.Lock()
pp_train_lock = threading.Lock()

MODEL_DIR = None
MODEL = None
PNG_INDEX = {}
PP_ALL = None    # lexicon from ALL labels: used for serving
PP_TRAIN = None  # lexicon from train.csv only: used for honest held-out evaluation


class OcrModel(OnnxInferenceModel):
    def __init__(self, char_list, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.char_list = char_list

    def predict(self, image):
        h, w = self.input_shapes[0][1:3]
        image = ImageResizer.resize_maintaining_aspect_ratio(image, w, h)
        x = np.expand_dims(image, axis=0).astype(np.float32)
        preds = self.model.run(self.output_names, {self.input_names[0]: x})[0]
        return ctc_decoder(preds, self.char_list)[0]


def find_model_dir(explicit=None):
    """Latest timestamp folder that has BOTH configs.yaml and model.onnx."""
    if explicit:
        return explicit
    if not os.path.isdir(MODEL_ROOT):
        raise FileNotFoundError(f"Model folder not found: {MODEL_ROOT}")
    ok = [
        os.path.join(MODEL_ROOT, d)
        for d in sorted(os.listdir(MODEL_ROOT))
        if os.path.isfile(os.path.join(MODEL_ROOT, d, "configs.yaml"))
        and os.path.isfile(os.path.join(MODEL_ROOT, d, "model.onnx"))
    ]
    if not ok:
        raise FileNotFoundError(f"No folder with configs.yaml + model.onnx under {MODEL_ROOT}")
    return ok[-1]


def read_pairs(path):
    """(image_path, label) pairs as exact strings; tolerates a header row or none."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, header=None)
    if len(df) and str(df.iloc[0, 0]).strip().lower() in {"image_path", "path", "filename", "0"}:
        df = df.iloc[1:]
    return list(zip(df.iloc[:, 0].astype(str), df.iloc[:, 1].astype(str)))


def make_pp(pairs, name):
    from postprocess import PostProcessor
    t = time.perf_counter()
    pp = PostProcessor(extra_words=[w for _, lbl in pairs for w in str(lbl).split()])
    print(f"Post-processor '{name}' ready in {time.perf_counter() - t:.1f}s")
    return pp


def load_all(model_dir=None, use_pp=True):
    global MODEL_DIR, MODEL, PNG_INDEX, PP_ALL
    MODEL_DIR = find_model_dir(model_dir)
    cfg = BaseModelConfigs.load(os.path.join(MODEL_DIR, "configs.yaml"))
    MODEL = OcrModel(char_list=cfg.vocab, model_path=os.path.join(MODEL_DIR, "model.onnx"), force_cpu=True)
    PNG_INDEX = {}
    for root, _, files in os.walk(DATASET_DIR):
        for f in files:
            if f.lower().endswith(".png"):
                PNG_INDEX[f] = os.path.join(root, f)
    print(f"Model: {MODEL_DIR}  vocab={len(cfg.vocab)}  dataset pngs={len(PNG_INDEX)}")
    if use_pp:
        PP_ALL = make_pp(read_pairs(CSV_PATH), "all-labels")


def split_path(name):
    return os.path.join(MODEL_DIR, name)


def eval_pp(split):
    """Return (post-processor, lexicon_is_clean). A clean lexicon never saw val labels."""
    global PP_TRAIN
    if split == "val" and os.path.isfile(split_path("train.csv")):
        with pp_train_lock:
            if PP_TRAIN is None:
                PP_TRAIN = make_pp(read_pairs(split_path("train.csv")), "train-only")
        return PP_TRAIN, True
    return PP_ALL, False


def decode_image(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:  # composite transparency onto white paper
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        return (img[:, :, :3].astype(np.float32) * a + 255.0 * (1 - a)).astype(np.uint8)
    return img


def fix(pp, raw):
    if pp is None:
        return raw
    try:
        return pp.correct_line(raw)
    except Exception as exc:  # post-processing must never break a prediction
        print(f"Post-process failed on {raw!r}: {exc}")
        return raw


def is_numeric(label):
    s = label.strip()
    return bool(re.fullmatch(r"[\d\s.,:/\-+%]+", s)) and any(c.isdigit() for c in s)


def agg(items):
    if not items:
        return {"n": 0, "raw_cer": None, "raw_wer": None, "pp_cer": None, "pp_wer": None,
                "changed": 0, "improved": 0, "worsened": 0}
    m = lambda k: float(np.mean([i[k] for i in items]))
    ch = [i for i in items if i["pred"] != i["raw"]]
    return {
        "n": len(items), "raw_cer": m("raw_cer"), "raw_wer": m("raw_wer"), "pp_cer": m("cer"), "pp_wer": m("wer"),
        "changed": len(ch),
        "improved": sum(i["cer"] < i["raw_cer"] for i in ch),
        "worsened": sum(i["cer"] > i["raw_cer"] for i in ch),
    }


@app.get("/")
def home():
    with open(HTML_PATH, "r", encoding="utf-8") as fh:
        html = fh.read()
    tags = '<script src="/live.js"></script><script src="/doc.js"></script></body>'
    return Response(html.replace("</body>", tags), mimetype="text/html")


@app.get("/live.js")
def live_js():
    return send_file(JS_PATH, mimetype="application/javascript", max_age=0)


@app.get("/doc.js")
def doc_js():
    return send_file(os.path.join(ROOT, "doc.js"), mimetype="application/javascript", max_age=0)


def png_b64(img):
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


@app.post("/api/document")
def document():
    """Multi-line page: clean -> split into lines -> recognise each line."""
    f = request.files.get("image")
    if f is None:
        return jsonify(error="No image uploaded"), 400
    img = decode_image(f.read())
    if img is None:
        return jsonify(error="Could not decode image"), 400
    try:
        n_lines = max(0, int(request.form.get("lines") or 0))
    except ValueError:
        n_lines = 0
    use_pp = request.form.get("pp", "1") == "1" and PP_ALL is not None
    res = docproc.split_document(img, drop_red=request.form.get("drop_red", "1") == "1", n_lines=n_lines)
    if not res["lines"]:
        return jsonify(error="No ink found in the image"), 422
    out, m_ms, p_ms = [], 0.0, 0.0
    for i, ln in enumerate(res["lines"]):
        try:
            t = time.perf_counter()
            raw = MODEL.predict(ln["crop"])
            m_ms += (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            text = fix(PP_ALL, raw) if use_pp else raw
            p_ms += (time.perf_counter() - t) * 1000
        except Exception as exc:  # one bad line must not kill the page
            print(f"Line {i + 1} failed: {exc}")
            raw = text = ""
        out.append({"n": i + 1, "text": text, "raw": raw, "box": ln["box"], "thumb": png_b64(ln["crop"])})
    return jsonify(lines=out, text="\n".join(o["text"] for o in out), overlay=png_b64(res["overlay"]),
                   pitch=res["pitch"], postprocessed=use_pp, model_ms=round(m_ms), post_ms=round(p_ms))


@app.get("/api/status")
def status():
    return jsonify(
        model_dir=os.path.basename(MODEL_DIR),
        has_val=os.path.isfile(split_path("val.csv")),
        has_train=os.path.isfile(split_path("train.csv")),
        pp_enabled=PP_ALL is not None,
        dataset_pngs=len(PNG_INDEX),
    )


@app.post("/api/predict")
def predict():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="No image uploaded"), 400
    img = decode_image(f.read())
    if img is None:
        return jsonify(error="Could not decode image"), 400
    t = time.perf_counter()
    raw = MODEL.predict(img)
    model_ms = (time.perf_counter() - t) * 1000
    use_pp = request.form.get("pp", "1") == "1" and PP_ALL is not None
    t = time.perf_counter()
    text = fix(PP_ALL, raw) if use_pp else raw
    post_ms = (time.perf_counter() - t) * 1000
    return jsonify(text=text, raw=raw, postprocessed=use_pp, model_ms=round(model_ms),
                   post_ms=round(post_ms), latency_ms=round(model_ms + post_ms))


@app.get("/api/image")
def image():
    path = PNG_INDEX.get(os.path.basename(request.args.get("name", "")))
    if not path:
        abort(404)
    return send_file(path, mimetype="image/png")


@app.post("/api/batch")
def batch():
    body = request.get_json(silent=True) or {}
    split = body.get("split", "val")
    limit = int(body.get("limit") or 0)
    warnings = []
    if split == "val" and not os.path.isfile(split_path("val.csv")):
        split = "all"
        warnings.append("val.csv not found (training did not finish): this is ALL rows including training data.")
    if not eval_lock.acquire(blocking=False):
        return jsonify(error="An evaluation is already running"), 409
    try:
        pp, clean = eval_pp(split)
        if split == "val" and not clean and pp is not None:
            warnings.append("train.csv not found: post-processing lexicon includes val-set words, so PP scores are optimistic.")
        pairs = read_pairs(split_path("val.csv") if split == "val" else CSV_PATH)
        if limit > 0:
            pairs = pairs[:limit]
        items, skipped, m_lat, p_lat = [], 0, [], []
        for p, label in pairs:
            label = str(label).strip()
            name = os.path.basename(p.replace("\\", "/"))
            if label == "":
                print(f"Skipping empty label: {name}")
                skipped += 1
                continue
            path = PNG_INDEX.get(name)
            img = cv2.imread(path) if path else None
            if img is None:
                print(f"Image not found/unreadable: {name}")
                skipped += 1
                continue
            try:
                t = time.perf_counter()
                raw = MODEL.predict(img)
                m_lat.append((time.perf_counter() - t) * 1000)
                t = time.perf_counter()
                pred = fix(pp, raw)
                p_lat.append((time.perf_counter() - t) * 1000)
                items.append({
                    "file": name, "label": label, "raw": raw, "pred": pred,
                    "raw_cer": float(get_cer(raw, label)), "raw_wer": float(get_wer(raw, label)),
                    "cer": float(get_cer(pred, label)), "wer": float(get_wer(pred, label)),
                })
            except Exception as exc:  # one bad row must not kill the run
                print(f"Failed on {name}: {exc}")
                skipped += 1
        items.sort(key=lambda r: r["cer"], reverse=True)
        pd.DataFrame(items).to_csv(RESULTS_CSV, index=False)
        label_txt = ("Held-out validation split (val.csv)" if split == "val"
                     else "ALL rows, includes training data (optimistic)")
        return jsonify(
            split=split, split_label=label_txt, warnings=warnings, skipped=skipped, pp_used=pp is not None,
            overall=agg(items),
            numeric=agg([i for i in items if is_numeric(i["label"])]),
            no_digits=agg([i for i in items if not any(c.isdigit() for c in i["label"])]),
            model_ms=round(float(np.mean(m_lat))) if m_lat else None,
            post_ms=round(float(np.mean(p_lat)), 1) if p_lat else None,
            rows=items[:50],
        )
    finally:
        eval_lock.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model-dir", default=None, help="Folder containing configs.yaml + model.onnx")
    ap.add_argument("--no-postprocess", action="store_true", help="Disable the lexicon post-processor")
    args = ap.parse_args()
    load_all(args.model_dir, use_pp=not args.no_postprocess)
    print(f"Open http://{args.host}:{args.port}")
    try:
        from waitress import serve
        serve(app, host=args.host, port=args.port, threads=4)
    except ImportError:
        app.run(host=args.host, port=args.port)