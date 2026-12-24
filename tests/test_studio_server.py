"""Offline studio contract tests using only generated images and ephemeral loopback ports."""

import hashlib
import http.client
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from openfurryaf_data.cli import main
from openfurryaf_data.contracts import (
    ALLOWED_CATEGORIES, ALLOWED_NEG_CATEGORIES, ALLOWED_SCENE_TAGS, ALLOWED_STYLE_TAGS,
    read_jsonl, write_jsonl_atomic,
)
from openfurryaf_data.errors import PathSafetyError, SchemaValidationError
from openfurryaf_data.linter import lint_manifest
from openfurryaf_data.studio_server import StudioServer

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "src" / "openfurryaf_data" / "assets" / "studio_ui.html"
HEAD = {"ann_id": 1, "category": "head", "instance_id": 1, "bbox_xyxy": [.1, .1, .9, .9]}
IMG = "img_0001"
BLUR = {"image_id": IMG, "mode": "mosaic", "strength": 18, "regions": [[.25, .25, .75, .75]]}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fixture(root, index, suffix, size):
    name = f"img_{index:04d}"
    path = root / "images" / (name + suffix)
    w, h = size
    pixels = np.random.default_rng(index).integers(0, 256, (h, w, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return {
        "schema_version": "0.1", "image_id": name, "file_name": path.name,
        "sha256": digest(path.read_bytes()), "width": w, "height": h,
        "orientation": "portrait" if w < h else "landscape",
        "shoot_id": "shoot_demo01", "consent_tier": "L1_dual_consent",
        "sample_type": "positive", "scene_tags": ["outdoor_natural"], "annotations": [HEAD],
        "privacy_scrubbed": False,
    }


def request(port, path, body=None, headers=(), method=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        conn.putrequest(method or ("GET" if body is None else "POST"), path, skip_host=True)
        if not any(k.lower() == "host" for k, _ in headers):
            conn.putheader("Host", f"127.0.0.1:{port}")
        for name, value in headers:
            conn.putheader(name, value)
        if body is not None:
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            conn.putheader("Content-Length", str(len(body)))
            if not any(k.lower() == "content-type" for k, _ in headers):
                conn.putheader("Content-Type", "application/json")
        conn.endheaders(body)
        response = conn.getresponse()
        return response.status, response.headers, response.read()
    finally:
        conn.close()


class StudioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT, prefix="ofaf-studio-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "raw_manifest.jsonl"
        self.images = self.root / "images"
        self.images.mkdir()
        self.png = self.images / "img_0001.png"
        self.rows = [fixture(self.root, 1, ".png", (96, 128)), fixture(self.root, 2, ".jpg", (128, 96))]
        self.rows[1].update(sample_type="hard_negative", neg_category="real_dog", annotations=[])
        write_jsonl_atomic(self.manifest, self.rows)
        hints = self.root / "qc.jsonl"
        self.hint = {"image_id": IMG, "hint_type": "missing_head", "message": "复核头框",
                     "bbox_xyxy": [.1, .2, .3, .4], "score": .8}
        write_jsonl_atomic(hints, [self.hint])
        self.server = StudioServer(self.manifest, qc_hints=hints)
        self.port = self.server.server_port
        self.auth = [("X-OFAF-Token", self.server.token)]
        self.thread = threading.Thread(target=self.serve)
        self.thread.start()
        self.addCleanup(self.stop)

    def serve(self):
        with self.server:
            self.server.serve_forever(poll_interval=.02)

    def stop(self):
        if self.thread.is_alive():
            self.server.shutdown()
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())

    def api(self, path, body=None, status=200, headers=None, **kwargs):
        code, meta, raw = request(self.port, path, body, self.auth if headers is None else headers, **kwargs)
        self.assertEqual(code, status, raw[:600])
        self.assertEqual(meta["Content-Type"], "application/json; charset=utf-8")
        self.assertEqual(meta["Cache-Control"], "no-store")
        return json.loads(raw)

    def test_loopback_and_bootstrap(self):
        for host in ("0.0.0.0", "::1", "localhost"):
            with self.assertRaises(PathSafetyError):
                StudioServer(self.manifest, host=host)
        self.assertEqual(self.server.server_address, ("127.0.0.1", self.port))
        with StudioServer(self.manifest) as other:
            self.assertNotEqual(other.token, self.server.token)
        page = "/?token=" + self.server.token
        status, meta, html = request(self.port, page)
        self.assertEqual(status, 200)
        self.assertEqual(meta["Content-Type"], "text/html; charset=utf-8")
        self.assertEqual(meta["Cache-Control"], "no-store")
        self.assertEqual(meta["Content-Security-Policy"],
                         "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
                         "script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.assertEqual(html, ASSET.read_bytes())
        self.assertGreater(len(html), 5000)
        self.assertIn(b"OpenFurryAF", html)
        self.assertNotRegex(html, rb"(?i)https?://|innerHTML|\beval\s*\(")
        self.assertNotIn(self.server.token.encode(), html)
        scripts = re.findall(rb"<script>(.*?)</script>", html, re.S)
        self.assertTrue(scripts)
        if node := shutil.which("node"):
            for script in scripts:
                run = subprocess.run([node, "--check"], input=script, capture_output=True, timeout=10)
                self.assertEqual(run.returncode, 0, run.stderr.decode("utf-8", "replace"))
        for row, mime, headers, query in [(self.rows[0], "image/png", [], page[1:] + "&v=" + self.rows[0]["sha256"]),
                                          (self.rows[1], "image/jpeg", self.auth, "")]:
            path = row["file_name"]
            status, meta, raw = request(self.port, "/images/" + path + query, headers=headers)
            self.assertEqual(status, 200)
            self.assertEqual(meta["Cache-Control"], "no-store")
            self.assertEqual(meta["Content-Type"], mime)
            self.assertEqual(raw, (self.images / path).read_bytes())

    def test_thumbnails_use_current_scrubbed_image(self):
        self.rows[0] = fixture(self.root, 1, ".png", (480, 640))
        write_jsonl_atomic(self.manifest, self.rows)
        path = "/thumbs/" + self.png.name
        self.api(path, status=401, headers=[])
        self.api(path, status=403, headers=self.auth + [("Host", "example.org")])
        self.api("/thumbs/..%2Fsecret.png", status=400)
        code, headers, raw = request(self.port, path + "?token=" + self.server.token)
        self.assertEqual(code, 200)
        self.assertEqual(headers["Content-Type"], "image/jpeg")
        self.assertEqual(headers["Cache-Control"], "no-store")
        with Image.open(io.BytesIO(raw)) as thumb:
            self.assertEqual((thumb.format, thumb.size), ("JPEG", (270, 360)))
            self.assertFalse(thumb.getexif())
        self.assertEqual(self.server._thumb_cache[(self.png.name, self.rows[0]["sha256"])], raw)
        self.api("/api/image/blur", BLUR)
        code, _, changed = request(self.port, path, headers=self.auth)
        self.assertEqual(code, 200)
        self.assertNotEqual(raw, changed)
        self.api("/api/image/undo_blur", {"image_id": IMG})
        self.assertEqual(request(self.port, path, headers=self.auth)[2], raw)
        self.png.write_bytes(b"changed")
        self.assertEqual(self.api(path, status=400)["error_code"], "IMAGE_CORRUPT")

    def test_unscrubbed_external_batch_cannot_serve_images(self):
        exif = Image.Exif()
        exif[315] = "private-artist"
        Image.new("RGB", (96, 128)).save(self.png, exif=exif)
        self.rows[0]["sha256"] = digest(self.png.read_bytes())
        write_jsonl_atomic(self.manifest, self.rows)
        for prefix in ("/images/", "/thumbs/"):
            result = self.api(prefix + self.png.name, status=400)
            self.assertEqual(result["error_code"], "IMAGE_CORRUPT")
            self.assertNotIn("private-artist", str(result))

    def test_grid_follows_queue_and_selects_scrubbed_image(self):
        self.rows[0]["consent_tier"] = "L2_public_scrubbed"
        write_jsonl_atomic(self.manifest, self.rows)
        self.run_ui("""
  check.equal(key("g",$("strength")),false);
  check.equal(gridOpen,false);
  check.ok(key("G"));
  const cards = () => $("gridCards").firstChild.children;
  check.equal(cards().length,2);
  check.match(cards()[0].title,/L2/);
  check.equal(cards()[0].firstChild.loading,"lazy");
  check.ok(cards()[0].firstChild.src.startsWith("/thumbs/img_0001.png?token="+token));
  key("x");
  check.equal(reviewOf(rec),"unreviewed");
  check.ok(key("Escape"));
  check.equal($("gridView").hidden,true);
  $("gridToggle").onclick();
  $("filters").children[6].onclick();
  await ready(()=>filter===6 && picture);
  check.equal(cards().length,1);
  check.equal(cards()[0].title,"img_0002");
  $("filters").children[0].onclick();
  cards()[0].onclick();
  await ready(()=>!gridOpen && index===0 && picture);
  check.equal(rec.image_id,"img_0001");
""")

    def test_all_ui_routes_have_live_handlers(self):
        routes = set(re.findall(r"/api/[a-zA-Z0-9_./-]+", ASSET.read_text(encoding="utf-8")))
        calls = {
            "/api/state": None,
            "/api/record/save": {"image_id": IMG, "annotations": [HEAD]},
            "/api/image/blur": BLUR,
            "/api/image/undo_blur": {"image_id": IMG},
            "/api/lint": {"strict_l2_scrubbed": False},
            "/api/package": {"output_name": None, "strict_l2_scrubbed": False},
            "/api/shutdown": {},
        }
        self.assertEqual(routes, calls.keys())
        for route, payload in calls.items():
            with self.subTest(route=route):
                self.api(route, {} if payload is None else None, 404)
                self.assertTrue(self.api(route, payload)["ok"])

    def test_empty_queue_and_uneditable_input(self):
        write_jsonl_atomic(self.manifest, [])
        state = self.api("/api/state")
        self.assertEqual(state["records"], [])
        self.assertEqual(state["summary"]["portrait_share"], 0)
        self.assertEqual(self.api("/api/package", {}, 422)["errors"][0]["code"], "EMPTY_MANIFEST")
        self.assertFalse(list(self.root.glob("*.tar")))
        for annotations in (None, [HEAD, HEAD], [dict(HEAD, ann_id=2**53)]):
            write_jsonl_atomic(self.manifest, [dict(self.rows[0], annotations=annotations)])
            self.assertEqual(self.api("/api/state", status=400)["error_code"], "SCHEMA_INVALID")
        with patch("openfurryaf_data.studio_server._UI", self.root / "missing.html"):
            self.api("/?token=" + self.server.token, status=404)

    @unittest.skipUnless(shutil.which("node"), "Node is optional")
    def run_ui(self, actions, url=None, *, stored_preset="", guide_seen=True):
        """Run the actual inline script with minimal DOM stand-ins and real HTTP requests."""
        node = shutil.which("node")
        if subprocess.check_output([node, "-p", "typeof fetch"], timeout=10).strip() != b"function":
            self.skipTest("Node lacks built-in fetch")
        script, = re.findall(r"<script>(.*?)</script>", ASSET.read_text(encoding="utf-8"), re.S)
        dom = r"""
const check = require("node:assert/strict"), location = new URL(process.env.STUDIO_URL);
const listeners = {}, elements = new Map(), nativeFetch = global.fetch;
const storage = new Map([["ofaf_domain_preset",process.env.STORED_PRESET]]);
if (process.env.GUIDE_SEEN === "1") storage.set("ofaf_studio_guide_v1","done");
const localStorage = {
  getItem(k){if(process.env.STORED_PRESET==="blocked") throw Error("restricted"); return storage.get(k);},
  setItem(k,v){if(process.env.STORED_PRESET==="blocked") throw Error("restricted"); storage.set(k,v);}
};
const window = {location, matchMedia:()=>({matches:true}), addEventListener(k,f){listeners[k]=f;},
  history:{replaceState(a,b,path){check.equal(path,"/"); location.search="";}}};
const fetch = (path,opts) => nativeFetch(new URL(path,location),opts).catch(error=>{
  console.error("Loopback fetch failed",error.cause?.code,error.cause?.message);
  throw error;
});
class Element {
  constructor(tag){this.tag=tag; this.style={setProperty(){}}; this.children=[];}
  append(...items){this.children.push(...items);}
  replaceChildren(...items){this.children=items;}
  get firstChild(){return this.children[0];}
  getContext(){return new Proxy({measureText:()=>({width:30})},{get:(obj,k)=>obj[k]??(()=>{})});}
  setPointerCapture(id){this.pointer=id;}
  hasPointerCapture(id){return this.pointer===id;}
  releasePointerCapture(){this.pointer=null;}
  getBoundingClientRect(){return {left:0,top:0};}
  prepend(...items){this.children.unshift(...items);}
  setAttribute(){} removeAttribute(){} scrollIntoView(){} replaceWith(){} focus(){}
  matches(s){return s.split(",").includes(this.tag);}
  closest(s){return this.matches(s);}
  showModal(){this.open=true;} close(){this.open=false;}
  classList={toggle(k,v){this[k]=v;},contains(k){return this[k];},remove(k){delete this[k];}};
}
const document = {body:new Element("body"), createElement:t=>new Element(t),
  createElementNS:(ns,t)=>new Element(t), querySelector:()=>new Element("svg"),
  createDocumentFragment:()=>new Element(), getElementById(id){
    if(!elements.has(id)) elements.set(id,new Element(({mode:"select",strength:"input"})[id]));
    return elements.get(id);
  }};
const requestAnimationFrame=()=>1, ResizeObserver=class{observe(){}};
class Image {
  set src(path){this.path=path; this.load();}
  async load(){
    const url=new URL(this.path,location);
    check.equal(url.searchParams.get("token"),token);
    const response=await fetch(this.path);
    check.equal(response.status,200);
    const hash=require("node:crypto").createHash("sha256").update(Buffer.from(await response.arrayBuffer())).digest("hex");
    check.equal(url.searchParams.get("v"),hash);
    this.naturalWidth=rec.width; this.naturalHeight=rec.height; this.onload();
  }
}
"""
        helpers = r"""
function key(key,target=canvas,ctrlKey=false,repeat=false,code=""){
  let prevented=false;
  listeners.keydown({key,code,target,ctrlKey,repeat,preventDefault(){prevented=true;}});
  return prevented;
}
async function ready(condition){
  for(let i=0;i<500;i++){
    if(!busy && condition()) return;
    await new Promise(resolve=>setTimeout(resolve,10));
  }
  throw new Error("UI did not settle: "+$("title").textContent+" / "+$("empty").firstChild?.textContent);
}
function dragBox([x,y,u,b]){
  const event=(x,y)=>{
    const [clientX,clientY]=screen([x,y],view());
    return {button:0,pointerId:1,clientX,clientY,preventDefault(){}};
  };
  canvas.onpointerdown(event(x,y));
  canvas.onpointermove(event(u,b));
  canvas.onpointerup(event(u,b));
  draw(0);
}
function inspectorItem(text,el=$("inspector")){
  if(el.textContent===text) return el;
  for(const child of el.children){
    const match=inspectorItem(text,child);
    if(match) return match;
  }
}
function checkFamily(boxes){
  check.deepEqual(boxes.map(a=>a.ann_id),[1,2,3,4]);
  check.deepEqual(boxes.map(a=>a.category),["eye","eye","head","body"]);
  check.deepEqual(boxes.map(a=>a.parent_ann_id),[3,3,4,null]);
  check.equal(new Set(boxes.map(a=>a.instance_id)).size,1);
}
(async()=>{
  canvas.clientWidth=900; canvas.clientHeight=800;
  await ready(()=>picture);
  check.equal(location.search,"");
"""
        finish = r"""
  clearTimeout(toastTimer);
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
        result = subprocess.run([node, "-"], input=(dom + script + helpers + actions + finish).encode(),
                                capture_output=True, timeout=25,
                                env=dict(os.environ, STUDIO_URL=url or self.server.url,
                                         STORED_PRESET=stored_preset,
                                         GUIDE_SEEN="1" if guide_seen else "0"))
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))

    def test_desktop_launcher_validation_and_navigation(self):
        from openfurryaf_data.launcher_server import LauncherServer

        for invalid in ("https://example.invalid/", "http://localhost:8000/?token=a",
                        "http://127.0.0.1:0/?token=a", "http://127.0.0.1:65536/?token=a",
                        "http://127.0.0.1:80@other/?token=a", "http://127.0.0.1:80/?token=a#b"):
            with self.subTest(invalid=invalid), self.assertRaises(PathSafetyError):
                StudioServer(self.manifest, desktop_mode=True, launcher_url=invalid)
        with LauncherServer(desktop_mode=True) as desk:
            thread = threading.Thread(target=desk.serve_forever, args=(.02,))
            thread.start()
            try:
                opened = desk.open_batch({"manifest_path": str(self.manifest)}, ingest=False)
                self.run_ui("""
  const moves=[];
  location.assign=url=>moves.push(url);
  check.equal($("backLauncher").hidden,false);
  const target=state.launcher_url;
  state.launcher_url="https://example.invalid/";
  $("backLauncher").onclick();
  check.deepEqual(moves,[]);
  state.launcher_url=target;
  sceneFold.open=true;
  const buttonIndex=state.taxonomy.scene_tags.findIndex(t=>!rec.scene_tags.includes(t.id));
  sceneFold.children[1].children[buttonIndex].onclick();
  check.ok(sceneFold.open);
  check.match(sceneFold.firstChild.textContent,/已选 2/);
  await flush();
  check.ok(sceneFold.open);
  go(1); await ready(()=>index===1 && picture);
  check.match(sceneFold.firstChild.textContent,/已选 1/);
  check.ok(sceneFold.open);
  pending.set(rec.image_id,[[0,0,1,1]]);
  $("backLauncher").onclick();
  check.equal(window.ofafCanClose(),false);
  check.deepEqual(moves,[]);
  pending.clear(); modal.close();
  rec.scene_tags=["invalid_scene"]; changed();
  $("backLauncher").onclick();
  await ready(()=>failure);
  check.equal(closed,false);
  check.deepEqual(moves,[]);
  modal.close();
  check.equal(window.ofafCanClose(),false);
  await ready(()=>failure);
  check.equal(closed,false);
  modal.close();
  rec.scene_tags=["convention_indoor"]; changed();
  $("backLauncher").onclick();
  await ready(()=>closed);
  check.deepEqual(moves,[target]);
  check.equal((await fetch(target)).status,200);
""", opened["studio_url"])
                self.assertEqual(read_jsonl(self.manifest)[1]["scene_tags"], ["convention_indoor"])
                self.run_ui("""
  const moves=[];
  location.assign=url=>moves.push(url);
  rec.scene_tags=["convention_indoor"]; changed();
  check.equal(window.ofafCanClose(),false);
  await ready(()=>!dirty);
  await exclusive(shutdown);
  check.deepEqual(moves,[state.launcher_url]);
  check.equal((await fetch(moves[0])).status,200);
""", opened["studio_url"])
                self.assertIsNone(desk.config()["studio_url"])
            finally:
                desk.shutdown()
                thread.join(5)

    def test_preset_url_auth_and_storage_priority(self):
        query = "?token=" + self.server.token + "&preset=kiger"
        self.assertEqual(request(self.port, "/" + query)[0], 200)
        self.assertEqual(request(self.port, "/?preset=kiger")[0], 401)
        self.assertEqual(request(self.port, "/?token=wrong&preset=kiger")[0], 401)
        self.run_ui("""
  check.equal(names.head,"头壳");
  check.equal(shortNames.eye,"眼片");
  check.equal(localStorage.getItem("ofaf_domain_preset"),"kiger");
  check.ok(inspectorItem("正样本（Kiger）"));
  check.ok(inspectorItem("Kiger"));
  check.equal($("domainTip").textContent,"全身主体(Q) 须包含头壳 · 头壳(W) 含假发刘海完整轮廓 · 眼片(E) 仅标可见眼片（遮死不标） · 真人Coser/娃娃/立牌/表情嘴禁标眼片");
""", self.server.url + "&preset=kiger", stored_preset="furry")
        self.run_ui('check.equal(names.head,"头壳");', self.server.url + "&preset=unknown", stored_preset="kiger")
        self.run_ui('check.equal(names.head,"兽头"); check.equal(localStorage.getItem("ofaf_domain_preset"),"furry");',
                    self.server.url + "&preset=furry", stored_preset="kiger")
        self.run_ui("""
  check.equal(names.head,"兽头");
  $("settings").onclick(); $("presetKiger").onclick(); $("settingsClose").onclick();
  check.equal(names.eye,"眼片");
""", stored_preset="blocked")

    def test_live_domain_switch_preserves_drafts_and_schema(self):
        self.run_ui("""
  check.equal(preset,"furry");
  check.ok($("presetBadge").hidden);
  check.ok(inspectorItem("正样本（兽装）"));
  check.ok(inspectorItem("面具系"));
  check.equal($("domainTip").textContent,"全身主体(Q) 必须从头顶包住兽头 · 兽头(W) 残头≥12%必标 · 兽眼(E) 露出<30%不标 · 毛爪/玩偶禁标兽头");
  key("e"); addBox("eye",[.3,.3,.5,.5]);
  const original = JSON.stringify(rec);
  $("settings").onclick(); check.ok($("settingsDialog").open);
  key("n"); check.ok(!modal.open);
  $("presetKiger").onclick();
  check.equal(JSON.stringify(rec),original);
  check.equal(tool,"eye"); check.ok(dirty);
  check.equal(localStorage.getItem("ofaf_domain_preset"),"kiger");
  check.ok(!$("presetBadge").hidden); check.ok($("presetInfo").hidden);
  check.equal(controls.get("body").title,"全身主体（含头壳） (Q)");
  check.equal(controls.get("head").textContent,"头壳");
  check.equal(controls.get("eye").textContent,"眼片");
  check.ok(inspectorItem("头壳 #1")); check.ok(inspectorItem("眼片 #2"));
  check.equal(key("Escape"),true); check.ok(!$("settingsDialog").open);
  check.equal(tool,"eye"); check.equal(current().ann_id,2);
  cycleParent(); check.match($("toast").textContent,/头壳/);
  inspectorItem("Kiger").onclick(); await flush();
  check.equal(rec.sample_type,"positive");
  check.deepEqual(rec.annotations.map(a=>a.category),["head","eye"]);
  check.deepEqual(rec.style_tags,["kig"]);
  check.ok(!("preset" in rec));
  key("n");
  const cards = ()=>$("content").children[1].children;
  check.equal(cards().length,10);
  check.deepEqual(cards().map(card=>card.children[1].textContent),[
    "纯真狗","长毛蓬松犬","猫/熊/野生毛绒动物","真人与宠物合影","真人 / 真人 Coser（禁混入）",
    "棉花娃娃 / 毛绒玩偶","毛毯/地毯/毛绒外套","手持云台 / 反光杂物 / 室内背景",
    "痛包 / 二次元立牌 / 海报","服饰蝴蝶结 / 无头壳局部空镜"]);
  check.equal(cards()[4].children[2].textContent,"漫展路人、彩色假发/头饰/天使翼 Coser");
  key("Escape"); go(1); await ready(()=>index===1 && picture);
  key("n"); key("5"); await ready(()=>!dirty && !modal.open);
  check.ok(inspectorItem("真人 / 真人 Coser（禁混入）"));
  check.match($("toast").textContent,/真人 Coser/);
  $("settings").onclick(); $("presetFurry").onclick(); $("settingsClose").onclick();
  check.equal(controls.get("head").textContent,"兽头");
  check.ok(inspectorItem("真人/漫展路人/非兽装Coser"));
  check.equal(localStorage.getItem("ofaf_domain_preset"),"furry");
  key("n"); check.equal(cards()[4].children[1].textContent,"真人/漫展路人/非兽装Coser");
  key("Escape");
""")
        first, second = read_jsonl(self.manifest)
        self.assertEqual(first["style_tags"], ["kig"])
        self.assertEqual([a["category"] for a in first["annotations"]], ["head", "eye"])
        self.assertEqual((second["sample_type"], second["neg_category"]), ("hard_negative", "human_or_cosplayer"))
        self.assertTrue(lint_manifest(self.manifest, images_dir=self.images)["ok"])
        self.assertNotIn("kiger", self.manifest.read_text(encoding="utf-8").lower())

    def test_ui_interactions_against_loopback(self):
        self.rows[0].update(consent_tier="L2_public_scrubbed", review_status="draft_auto")
        write_jsonl_atomic(self.manifest, self.rows)
        self.run_ui(r"""
  const first=rec.image_id, original=rec.sha256;
  check.ok(visibleModels.has(1)); check.ok(key("2")); check.ok(!visibleModels.has(1));
  key("2"); check.ok(visibleModels.has(1)); check.equal(anns().length,1);
  key("w"); addBox(tool,[.15,.15,.85,.85]);
  key("e"); addBox(tool,[.4,.4,.6,.6]);
  const parent=current().parent_ann_id;
  check.ok(key("Tab")); check.notEqual(current().parent_ann_id,parent);
  check.ok(key("Tab",canvas,false,true)); check.notEqual(current().parent_ann_id,parent);
  check.equal(key("Enter",new Element("button")),false);
  for(const tag of ["input","select","textarea"]){
    for(const k of ["Tab","Delete","1","2","3","v","m","n","·"," "]) check.equal(key(k,new Element(tag)),false);
  }
  check.equal(tool,"eye"); check.equal(anns().length,3);
  key("v"); selected=current().parent_ann_id; key("Delete");
  check.equal(anns().at(-1).parent_ann_id,null); check.ok(liveLint().errors.length);
  check.ok(key("s",canvas,true)); await ready(()=>!dirty);
  check.equal(liveLint().errors[0].code,"INVALID_PARENT");
  key("z",canvas,true); await flush(); check.equal(liveLint().errors.length,0);
  key("m"); $("mode").value="mosaic"; $("strength").value="20";
  pending.set(first,[[.2,.2,.65,.8]]); $("apply").onclick();
  await ready(()=>picture && rec.sha256!==original); check.ok(rec.privacy_scrubbed);
  $("revert").onclick(); await ready(()=>picture && rec.sha256===original); check.ok(!rec.privacy_scrubbed);
  $("package").onclick(); await ready(()=>modal.open); check.match($("title").textContent,/审核/);
  modal.close(); key("n"); check.ok(modal.open); key("0"); await ready(()=>picture && index===1);
  const saved=(await api("/api/state")).records[0];
  check.deepEqual(saved.annotations,[]); check.equal(saved.sample_type,"hard_negative");
  check.equal(saved.neg_category,state.taxonomy.neg_categories[9].id);
  state.records=[]; activate(-1);
  check.match($("empty").firstChild.textContent,/没有图片/); check.ok($("package").disabled);
  $("exit").onclick(); check.ok(modal.open); check.ok(!closed);
  $("content").children.at(-1).onclick(); await ready(()=>closed);
""")

    def test_ui_eye_drag_keeps_manual_parent_and_rechecks_after_exit(self):
        self.run_ui(r"""
  rec.annotations=[];
  addBox("head",[.10,.1,.44,.5]);
  addBox("head",[.24,.1,.85,.5]);
  addBox("head",[.69,.1,.94,.5]);
  addBox("eye",[.40,.26,.46,.34]);
  check.equal(current().parent_ann_id,2);
  check.ok(key("Tab")); check.equal(current().parent_ann_id,1);
  key("v");
  dragBox([.43,.30,.42,.31]);  // Move, still closer to head 2.
  dragBox([.45,.35,.47,.37]);  // Resize by the lower right corner.
  check.ok(Math.abs(current().bbox_xyxy[2]-.47)<1e-8);
  check.equal(candidates(current().bbox_xyxy,"head")[0].ann_id,2);
  await flush();
  check.deepEqual([current().parent_ann_id,current().instance_id],[1,1]);
  dragBox([.43,.32,.78,.32]);
  check.equal(current().parent_ann_id,null);
  check.match($("toast").textContent,/多个候选/);
  await flush();
  check.equal(liveLint().errors[0].code,"INVALID_PARENT");
  key("z",canvas,true);
  dragBox([.43,.32,.56,.32]);
  check.deepEqual([current().parent_ann_id,current().instance_id],[2,2]);
  dragBox([.56,.32,.56,.85]);
  check.equal(current().parent_ann_id,null);
  dragBox([.56,.85,.43,.32]);
  check.equal(current().parent_ann_id,2);
  check.match($("toast").textContent,/多头重叠/);
  await flush();
""")

    def test_ui_head_parent_cycle_and_bidirectional_detach(self):
        self.run_ui(r"""
  const first=newBox("body",[.08,.08,.49,.92],1);
  const second=newBox("body",[.38,.10,.82,.9],2);
  const taken=newBox("body",[.10,.10,.50,.91],3);
  const other=newBox("head",[.12,.11,.19,.22],4);
  const head=newBox("head",[.20,.15,.40,.35],5);
  const eye=newBox("eye",[.25,.20,.29,.25],6);
  rec.annotations=[first,second,taken,other,head,eye];
  attach(other,taken); attach(eye,head);
  selectBox(5);
  const verify=(parent,instance)=>{
    check.equal(head.parent_ann_id,parent);
    check.equal(head.instance_id,instance);
    check.deepEqual([eye.parent_ann_id,eye.instance_id],[5,instance]);
  };
  check.ok(inspectorItem("未关联全身主体"));
  check.equal(controls.get("parent").disabled,false);
  check.ok(key("Tab")); verify(1,1);
  check.ok(inspectorItem("所属全身主体 #1"));
  inspectorItem("切全身").onclick(); verify(2,2);  // Only the edge overlaps.
  dragBox([.4,.35,.41,.36]); verify(2,2);
  controls.get("parent").onclick(); verify(null,4);
  check.ok(inspectorItem("未关联全身主体"));
  check.match($("toast").textContent,/独立兽头/);
  key("Tab"); verify(1,1);
  dragBox([.32,.3,.87,.3]); verify(null,4);
  check.match($("toast").textContent,/解除旧关联/);
  key("z",canvas,true);
  selectBox(1);
  dragBox([.08,.08,.44,.45]);  // Resize body away from the head.
  check.equal(anns()[4].parent_ann_id,null);
  check.equal(anns()[4].instance_id,4);
  check.equal(anns()[5].instance_id,4);
  await flush();
  check.equal(anns()[3].parent_ann_id,3);
  check.equal(anns()[5].instance_id,anns()[4].instance_id);
""")

    def test_ui_crowd_cycle_undo_and_duplicate_instances(self):
        self.run_ui(r"""
  rec.annotations=[];
  for(let i=0;i<30;i++){
    const id=3*i+1;
    const body=newBox("body",[.1,.05,.9,.92],id,i===29 ? Number.MAX_SAFE_INTEGER : id);
    const head=newBox("head",[.3,.15,.65,.48],id+1);
    const eye=newBox("eye",[.4,.23,.48,.31],id+2);
    rec.annotations.push(body,head,eye);
    attach(head,body); attach(eye,head);
  }
  rec.annotations.push(newBox("body",[.1,.05,.9,.92],91));
  selectBox(2);
  const original=structuredClone(anns());
  key("Tab");
  check.deepEqual([anns()[1].instance_id,anns()[2].instance_id],[91,91]);
  key("Tab");
  const solo=anns()[1].instance_id;
  check.ok(Number.isSafeInteger(solo));
  check.equal(anns()[2].instance_id,solo);
  check.equal(anns()[1].parent_ann_id,null);
  check.deepEqual(liveLint().errors,[]);
  check.ok(!anns().some(a=>a.category==="body" && a.instance_id===solo));
  dragBox([.65,.48,.66,.49]);
  check.equal(anns()[1].parent_ann_id,null);
  key("z",canvas,true);
  key("z",canvas,true);
  check.deepEqual([anns()[1].parent_ann_id,anns()[2].instance_id],[91,91]);
  key("z",canvas,true);
  check.deepEqual(anns(),original);
  await flush(); check.deepEqual(liveLint().errors,[]);
  rec.annotations.push(newBox("body",[.1,.1,.8,.8],92,1),newBox("head",[.1,.1,.4,.4],93,1));
  changed();
  const codes=()=>liveLint().errors.map(e=>e.code);
  check.deepEqual(codes(),["DUPLICATE_BODY_INSTANCE","DUPLICATE_HEAD_INSTANCE"]);
  await flush();
  check.deepEqual(codes(),["DUPLICATE_BODY_INSTANCE","DUPLICATE_HEAD_INSTANCE"]);
""")

    def test_ui_crowd_neck_crop_uses_own_head_or_nearby_unpaired_head(self):
        self.run_ui(r"""
  const front=newBox("body",[.20,.36,.80,.95],1);
  const own=newBox("head",[.33,.37,.59,.56],2,1);
  const back=newBox("body",[.27,.1,.72,.73],3);
  const rear=newBox("head",[.32,.16,.52,.35],4,3);
  rec.annotations=[front,own,back,rear];
  changed();
  check.deepEqual(liveLint().warnings,[]);
  check.equal(neckCrop(front,[front,back,rear]),false);
  check.equal(neckCrop(front,[front,rear]),true);
  check.equal(neckCrop(front,[front,own,rear]),false);
  own.bbox_xyxy=[.33,.1,.59,.3];
  check.equal(neckCrop(front),true);
  check.equal(neckCrop(front,[front,own]),true);
  check.equal(neckCrop(front,[front,newBox("head",[.33,.1,.59,.3],5)]),false);
  check.equal(neckCrop(front,[front,newBox("head",[.75,.2,.9,.36],6)]),false);
  await flush();
""")

    def test_ui_crowd_zoom_snap_and_static_error_outlines(self):
        self.run_ui(r"""
  const wheel=deltaY=>canvas.onwheel({clientX:500,clientY:340,deltaY,preventDefault(){}});
  const anchor=normalized([500,340],view());
  wheel(-1200); check.ok(zoom>4 && zoom<10);
  wheel(-1200); check.equal(zoom,10); check.equal($("zoom").textContent,"1000%");
  check.ok(normalized([500,340],view()).every((n,i)=>Math.abs(n-anchor[i])<1e-8));
  wheel(4000); check.equal(zoom,.5); key("r");
  rec.annotations=[];
  addBox("head",[.012,.1,.989,.984]);
  check.equal(current().truncated,false);
  check.deepEqual(current().bbox_xyxy,[.012,.1,.989,.984]);
  check.ok(liveLint().warnings.some(w=>w.code==="BORDER_HEAD" && /画面边缘/.test(w.message)));
  addBox("head",[.007,.007,.994,.994]);
  check.deepEqual(current().bbox_xyxy,[0,0,1,1]);
  check.equal(current().truncated,true);
  rec.annotations=Array.from({length:120},(_,i)=>newBox("eye",[.4,.4,.5,.5],i+1));
  selected=1;
  window.matchMedia=()=>({matches:false});
  const strokes=[];
  ctx.strokeRect=()=>strokes.push([ctx.strokeStyle,ctx.lineWidth]);
  check.equal(liveLint().errors.length,120);
  paint(); check.ok(frame);
  draw(); check.equal(frame,null);
  check.equal(strokes.filter(([color,width])=>color==="#ef4444" && width===3).length,119);
  check.deepEqual(strokes.slice(-2),[["#fff",6],["#ef4444",4]]);
  await flush();
""")

    def test_ui_modal_shortcut_isolation(self):
        self.run_ui(r"""
  key("?");
  const shortcuts=$("content").firstChild.children.filter(el=>el.tag==="kbd").map(el=>el.textContent);
  check.deepEqual(shortcuts.slice(0,3),["· / ~","1","2–9"]);
  check.ok(!shortcuts.includes("H") && !shortcuts.includes("0"));
  key("Escape");
  const chosen=[];
  classify=c=>chosen.push(c.id);
  key("N"); check.ok(modal.open);
  check.equal(key("·"),false);
  for(const k of "1234567890") check.ok(key(k));
  check.deepEqual(chosen,state.taxonomy.neg_categories.map(c=>c.id));
  check.deepEqual([...visibleModels],[1]); check.equal(showHuman,true);
""")

    def test_ui_rejected_orphan_cannot_be_approved(self):
        self.rows[0].update(review_status="rejected", annotations=[dict(HEAD, category="eye")])
        write_jsonl_atomic(self.manifest, self.rows)
        self.api("/api/record/save", {"image_id": IMG, "review_status": "approved"}, 400)
        self.run_ui(r"""
  key("Enter"); await ready(()=>true);
  check.equal(index,0);
  check.equal((await api("/api/state")).records[0].review_status,"rejected");
  check.match($("toast").textContent,/暂不能通过/);
""")

    def test_ui_eye_first_mask_and_l2_package(self):
        self.rows[0].update(annotations=[], consent_tier="L2_public_scrubbed")
        write_jsonl_atomic(self.manifest, self.rows)
        self.run_ui(r"""
  for(const [id,,shortcut] of tools){
    check.equal(controls.get(id).firstChild.tag,"kbd");
    check.equal(controls.get(id).firstChild.textContent,shortcut);
  }
  canvas.onwheel({clientX:400,clientY:300,deltaY:-200,preventDefault(){}});
  check.ok(zoom>1); key("R"); check.equal(zoom,1);
  for(const exit of ["click","M","Escape","close","V","Q","W","E"]){
    if(exit==="click") controls.get("mask").onclick({detail:1});
    else key("M");
    check.equal(tool,"mask"); check.equal($("maskBar").hidden,false);
    dragBox([.2,.2,.4,.4]); check.equal(regions().length,1);
    for(const input of [$("strength"),$("mode")]){
      for(const k of ["·","1","2","X","Enter"]) check.equal(key(k,input),false);
    }
    check.ok(visibleModels.has(1) && showHuman);
    if(exit==="click") controls.get("mask").onclick({detail:1});
    else if(exit==="close") $("closeMask").onclick({detail:1});
    else key(exit,$("strength"));
    check.equal(tool,({Q:"body",W:"head",E:"eye"})[exit]||"select");
    check.ok($("maskBar").hidden); check.equal(pending.size,0);
  }
  key("E"); dragBox([.32,.2,.4,.27]); dragBox([.6,.2,.68,.27]);
  await flush(); check.equal(liveLint().errors.length,2);
  key("W"); dragBox([.23,.1,.77,.45]);
  key("Q"); dragBox([.1,.05,.9,.95]);
  await flush(); checkFamily(anns()); check.deepEqual(liveLint().errors,[]);
  const saved=await api("/api/state");
  checkFamily(saved.records[0].annotations);
  check.equal(saved.records[0].privacy_scrubbed,false);
  check.deepEqual(saved.record_lint[rec.image_id].errors,[]);
  check.deepEqual((await api("/api/lint",{})).errors,[]);
  key("z",canvas,true); key("Q"); dragBox([.15,.48,.85,.95]);
  check.equal(liveLint().warnings[0].code,"BODY_EXCLUDES_HEAD");
  await flush();
  const receipt=await api("/api/package",{});
  check.equal(receipt.record_count,2);
  check.equal(receipt.warnings[0].code,"BODY_EXCLUDES_HEAD");
  check.deepEqual(liveLint().errors,[]);
""")

    def test_ui_overlay_adoption_undo_and_review(self):
        self.rows[0].update(review_status="approved")
        self.rows[1].update(review_status="draft_auto")
        self.rows.append(fixture(self.root, 3, ".png", (96, 128)))
        write_jsonl_atomic(self.manifest, self.rows)
        model = self.root / "model.jsonl"
        boxes = [{"category": category, "bbox_xyxy": box, "score": .88} for category, box in (
            ("eye", [.32, .2, .4, .27]), ("eye", [.6, .2, .68, .27]),
            ("head", [.23, .1, .77, .45]), ("body", [.1, .05, .9, .95]),
        )]
        write_jsonl_atomic(model, [{"image_id": IMG, "annotations": boxes}])
        self.run_cli_ui(self.manifest, r"""
  const original=structuredClone(rec.annotations);
  check.deepEqual(models().map(m=>[m.slot,m.key,m.name]),[[1,"2","模型A"],[2,"3","模型B"],[3,"4","质检提示"]]);
  check.equal(new Set(models().map(m=>m.color)).size,3);
  check.equal(modelBoxes(models()[1])[0].score,.88);
  check.equal(hints()[0].message,"复核头框");
  draw(0);
  const layers=()=>$("layers").children;
  check.deepEqual(layers().map(el=>(el.tag==="button" ? el : el.firstChild).firstChild.textContent),["1","·","2","3","4"]);
  check.equal(layers()[0].children.at(-1).textContent,"人工标注");
  check.equal(layers()[1].title,"· / ~ 全部模型显隐");
  check.equal(key("0"),false); check.equal(key("H"),false);
  check.equal(showHuman,true); check.deepEqual([...visibleModels],[1,2,3]);
  key("1"); check.equal(showHuman,false); check.deepEqual([...visibleModels],[1,2,3]);
  key("2"); check.deepEqual([...visibleModels],[2,3]);
  key("3"); check.deepEqual([...visibleModels],[3]);
  key("·"); check.equal(visibleModels.size,0); check.deepEqual(hints(),[]);
  key("·",canvas,false,true); check.equal(visibleModels.size,0);
  key("Process",canvas,false,false,"Backquote"); check.deepEqual([...visibleModels],[1,2,3]);
  key("~"); check.equal(visibleModels.size,0);
  key("`"); check.deepEqual([...visibleModels],[1,2,3]); check.equal(showHuman,false);
  layers()[0].onclick(); check.equal(showHuman,true);
  layers()[1].onclick(); check.equal(visibleModels.size,0); layers()[1].onclick();
  key("N"); check.ok(modal.open); key("1");
  await ready(()=>index===1 && picture);
  check.deepEqual([...visibleModels],[1,2,3]);
  key("a"); await ready(()=>index===0 && picture);
  key("z",canvas,true); await flush(); check.deepEqual(anns(),original);
  const adopt=()=>{
    const btn=layers().filter(el=>el.className==="model")[1].children[1];
    check.equal(btn.className,"adopt"); check.ok(!btn.disabled); btn.onclick({detail:1});
  };
  adopt(); check.equal(reviewOf(rec),"draft_auto");
  await flush(); checkFamily(anns()); check.deepEqual(liveLint().errors,[]);
  const saved=(await api("/api/state")).records[0];
  check.equal(saved.review_status,"draft_auto"); check.equal(saved.label_source,"auto_model"); checkFamily(saved.annotations);
  check.deepEqual(saved.annotations.map(a=>a.bbox_xyxy),modelBoxes(models()[1]).map(a=>a.bbox_xyxy));
  key("z",canvas,true); await flush();
  const restored=(await api("/api/state")).records[0];
  check.deepEqual(restored.annotations,original); check.equal(restored.review_status,"approved");
  check.equal(restored.label_source,"manual");
  adopt(); key("Enter"); await ready(()=>index===1 && picture);
  key("X"); await ready(()=>index===2 && picture);
  const reviewed=(await api("/api/state")).records;
  checkFamily(reviewed[0].annotations); check.equal(reviewed[0].label_source,"auto_model");
  check.equal(reviewed[0].review_status,"approved"); check.equal(reviewed[1].review_status,"rejected");
  const receipt=await api("/api/package",{});
  check.equal(receipt.record_count,2); check.equal(receipt.excluded_rejected_count,1);
  await shutdown();
""", "--model-labels", f"模型A={self.manifest}", "--model-labels", f"模型B={model}",
                        "--qc-hints", self.root / "qc.jsonl")

    def test_ui_overlay_keeps_explicit_parent_and_flags(self):
        # Eye 33 is inside both heads and closer to 21. Its annotation belongs to 11.
        boxes = [
            dict(ann_id=33, category="eye", bbox_xyxy=[.52, .34, .58, .41],
                 parent_ann_id=11, instance_id=7, occluded=True),
            dict(ann_id=11, category="head", bbox_xyxy=[.1, .1, .62, .65], instance_id=7),
            dict(ann_id=21, category="head", bbox_xyxy=[.4, .1, .86, .65], instance_id=8, blurry=True),
        ]
        model = self.root / "linked.jsonl"
        write_jsonl_atomic(model, [{"image_id": IMG, "annotations": boxes}])
        conflict = self.root / "conflict.jsonl"
        write_jsonl_atomic(conflict, [{"image_id": IMG, "annotations": [boxes[0] | {"instance_id": 8}, *boxes[1:]]}])
        self.run_cli_ui(self.manifest, r"""
  const original=structuredClone(anns());
  check.equal(modelBoxes(models()[1]).length,3);
  adoptModel(models()[1]); await flush();
  check.deepEqual(anns(),original);
  check.match($("toast").textContent,/未替换/);
  adoptModel(models()[0]); await flush();
  const saved=(await api("/api/state")).records[0];
  check.equal(saved.review_status,"draft_auto");
  const [eye,left,right]=saved.annotations;
  check.deepEqual([eye.ann_id,eye.parent_ann_id,eye.instance_id],[33,11,7]);
  check.equal(left.ann_id,11); check.equal(eye.occluded,true); check.equal(right.blurry,true);
  key("z",canvas,true); await flush();
  check.deepEqual((await api("/api/state")).records[0].annotations,original);
  await shutdown();
""", "--model-labels", f"linked={model}", "--model-labels", f"conflict={conflict}")

    def test_ui_overlay_ambiguous_eye_needs_manual_parent(self):
        (self.root / f"{IMG}.txt").write_bytes(
            b"2 .55 .375 .06 .07\n1 .36 .375 .52 .55\n1 .63 .375 .46 .55\n")
        self.run_cli_ui(self.manifest, r"""
  adoptModel(models()[0]); await flush();
  check.equal(anns()[0].parent_ann_id,null);
  organize(); check.equal(anns()[0].parent_ann_id,null);
  key("Enter"); await ready(()=>true);
  check.equal(index,0); check.match($("toast").textContent,/暂不能通过/);
  selected=anns()[0].ann_id;
  key("Tab"); check.equal(anns()[0].parent_ann_id,anns()[2].ann_id);
  key("Tab"); check.equal(anns()[0].parent_ann_id,anns()[1].ann_id);
  key("Enter"); await ready(()=>index===1 && picture);
  const saved=(await api("/api/state")).records[0];
  check.equal(saved.review_status,"approved");
  check.equal(saved.annotations[0].parent_ann_id,saved.annotations[1].ann_id);
  await shutdown();
""", "--model-labels", f"YOLO={self.root}")

    def test_coco_overlay_resolves_local_ids_per_image(self):
        path = self.root / "links.json"
        data = {"images": [{"id": i, "file_name": row["file_name"]} for i, row in enumerate(self.rows)],
                "categories": [{"id": 1, "name": "head"}, {"id": 2, "name": "eye"}], "annotations": []}
        for i in range(2):
            data["annotations"].extend([
                dict(id=10+i, image_id=i, category_id=2, ann_id=33, bbox=[32, 30, 8, 8],
                     attributes=dict(parent_ann_id=0, group_id=7, occluded=True)),
                dict(id=20+i, image_id=i, category_id=1, ann_id=0, bbox=[10, 10, 64, 60], instance_id=7),
            ])
        for invalid in ({}, {"parent_ann_id": 21}, {"ann_id": 0}, {"occluded": "false"}):
            with self.subTest(invalid=invalid):
                rows = data["annotations"]
                path.write_text(json.dumps(data | {"annotations": [rows[0] | invalid, *rows[1:]]}), encoding="utf-8")
                with StudioServer(self.manifest, model_labels=[f"COCO={path}"]) as server:
                    images = server.state()["model_overlays"][0]["by_image"]
                for key, boxes in images.items():
                    if key == IMG and invalid:
                        self.assertTrue(all(b.get("adoption_error") for b in boxes))
                        continue
                    eye, head = (b["fields"] for b in boxes)
                    self.assertGreater(head["ann_id"], 0)
                    self.assertEqual(eye["parent_ann_id"], head["ann_id"])
                    self.assertEqual(eye["instance_id"], 7)
                    self.assertTrue(eye["occluded"])

    def test_overlay_nullable_attributes_and_link_fallback(self):
        model = self.root / "nullable.jsonl"
        coco = self.root / "nullable.json"
        head = dict(HEAD, attributes=None)
        # The nearer head would be ambiguous without the nested parent. Its group
        # number is intentionally unrelated to any local or inferred annotation ID.
        eye = dict(ann_id=2, category="eye", bbox_xyxy=[.4, .4, .5, .5],
                   parent_ann_id=None, attributes={"parent_ann_id": 1})
        near = dict(HEAD, ann_id=3, bbox_xyxy=[.3, .3, .6, .6], instance_id=None,
                    attributes={"instance_id": None, "group_id": 77})
        write_jsonl_atomic(model, [{"image_id": IMG, "annotations": [head, eye, near]}])
        coco.write_text(json.dumps({
            "images": [{"id": 1, "file_name": self.png.name}],
            "categories": [{"id": 1, "name": "head"}, {"id": 2, "name": "eye"}],
            "annotations": [
                dict(id=1, image_id=1, category_id=1, bbox=[10, 10, 70, 80], attributes=None, instance_id=1),
                dict(id=2, image_id=1, category_id=2, bbox=[32, 32, 8, 8], instance_id=None,
                     parent_ann_id=None, attributes=eye["attributes"]),
                dict(id=3, image_id=1, category_id=1, bbox=[22, 22, 28, 28], instance_id=None,
                     attributes=near["attributes"]),
            ],
        }), encoding="utf-8")
        with StudioServer(self.manifest, model_labels=[f"JSONL={model}", f"COCO={coco}"]) as server:
            for layer in server.state()["model_overlays"]:
                boxes = layer["by_image"][IMG]
                self.assertFalse(any(b.get("adoption_error") for b in boxes))
                self.assertEqual(boxes[1]["fields"]["parent_ann_id"], 1)
                self.assertEqual(boxes[1]["fields"]["instance_id"], 1)
                self.assertEqual(boxes[2]["fields"]["instance_id"], 77)
        body = dict(HEAD, category="body", instance_id=None, attributes={"instance_id": None, "group_id": 77})
        write_jsonl_atomic(model, [{"image_id": IMG, "annotations": [body, dict(body, ann_id=2)]}])
        with StudioServer(self.manifest, model_labels=[f"JSONL={model}"]) as server:
            boxes = server.state()["model_overlays"][0]["by_image"][IMG]
            self.assertTrue(all(b.get("adoption_error") for b in boxes))
        for invalid in ([], False, ""):
            write_jsonl_atomic(model, [{"image_id": IMG, "annotations": [dict(head, attributes=invalid)]}])
            with StudioServer(self.manifest, model_labels=[f"JSONL={model}"]) as server:
                box, = server.state()["model_overlays"][0]["by_image"][IMG]
                self.assertTrue(box["adoption_error"])

    def run_cli_ui(self, manifest, actions, *options):
        cmd = [sys.executable, *(["-O"] if sys.flags.optimize else []), "-m", "openfurryaf_data",
               "studio", "--manifest", manifest, "--no-open", "--json", *options]
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env) as proc:
            timer = threading.Timer(40, proc.kill)
            timer.start()
            try:
                startup = json.loads(proc.stdout.readline())
                self.assertTrue(startup["ok"], startup)
                self.run_ui(actions, startup["url"])
                self.assertEqual(proc.communicate(timeout=10), (b"", b""))
                self.assertEqual(proc.returncode, 0)
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()

    def test_ui_exif_prelabels_to_package(self):
        raw, labels = self.root / "raw", self.root / "labels"
        raw.mkdir()
        labels.mkdir()
        exif = Image.Exif()
        exif[274] = 6
        coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "head"}]}
        for i in (1, 2):
            name = f"photo_{i}.jpg"
            Image.new("RGB", (160, 96), (100*i, 10, 30)).save(raw / name, exif=exif)
            (labels / f"photo_{i}.txt").write_bytes(b"1 .25 .5 .25 .5")
            (labels / f"photo_{i}.json").write_text(json.dumps({
                "imagePath": name, "imageWidth": 160, "imageHeight": 96,
                "shapes": [{"label": "head", "shape_type": "rectangle", "points": [[20, 24], [60, 72]]}],
            }), encoding="utf-8")
            coco["images"].append({"id": i, "file_name": name, "width": 160, "height": 96})
            coco["annotations"].append({"id": i, "image_id": i, "category_id": 1, "bbox": [20, 24, 40, 48]})
        source = labels / "coco.json"
        source.write_text(json.dumps(coco), encoding="utf-8")
        for fmt in ("yolo", "coco", "xanylabeling"):
            with self.subTest(fmt=fmt):
                out = self.root / fmt
                cmd = [sys.executable, *(["-O"] if sys.flags.optimize else []), "-m", "openfurryaf_data",
                       "ingest", "--json", "--input", raw, "--out", out, "--shoot-id", "shoot_demo01",
                       "--consent", "L2_public_scrubbed", "--scene", "convention_indoor",
                       "--with-labels", source if fmt == "coco" else labels, "--label-format", fmt,
                       "--labels-oriented-as", "raw"]
                env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
                result = subprocess.run(cmd, capture_output=True, env=env, timeout=20)
                self.assertEqual(result.returncode, 0, result.stdout)
                manifest = Path(json.loads(result.stdout)["manifest_path"])
                self.assertTrue(lint_manifest(manifest, images_dir=out / "images")["ok"])
                self.run_cli_ui(manifest, r"""
  for(const r of state.records){
    check.equal(r.review_status,"draft_auto");
    check.deepEqual([r.width,r.height],[96,160]);
    check.deepEqual(r.annotations[0].bbox_xyxy,[.25,.125,.75,.375]);
  }
  $("package").onclick(); await ready(()=>modal.open);
  check.match($("title").textContent,/审核/); key("Escape");
  key("Enter"); await ready(()=>index===1 && picture);
  await check.rejects(api("/api/package",{}),err=>err.data.errors.length===1 &&
    err.data.errors[0].code==="DRAFT_AUTO_UNREVIEWED" && err.data.errors[0].image_id===rec.image_id);
  key("X"); await ready(()=>reviewOf(rec)==="rejected");
  $("package").onclick(); await ready(()=>modal.open);
  check.equal($("title").textContent,"打包成功");
  await shutdown();
""")
                approved, rejected = read_jsonl(manifest)
                self.assertEqual([approved["review_status"], rejected["review_status"]], ["approved", "rejected"])
                package, = out.glob("*.tar")
                with tarfile.open(package) as archive:
                    self.assertEqual(json.loads(archive.extractfile("labeled_manifest.jsonl").read()), approved)
                    self.assertNotIn("images/" + rejected["file_name"], archive.getnames())

    def test_ui_qc_slot_and_text_only_hint(self):
        text = self.root / "text.jsonl"
        write_jsonl_atomic(text, [{"image_id": IMG, "hint_type": "missing_head", "message": "请检查"}])
        self.run_cli_ui(self.manifest, r"""
  check.equal(qcModel().slot,8);
  for(let i=1;i<=8;i++){
    key(String(i+1)); check.ok(!visibleModels.has(i));
    check.equal(hints().length,i===8 ? 0 : 1);
  }
  key("2"); draw(0);
  check.equal(modelBoxes(models()[0])[0].bbox_xyxy,null);
  check.deepEqual(hints(),[]);
  const notices=()=>$("inspector").firstChild.children.flatMap(el=>el.children)
    .filter(el=>el.className==="notice hint").map(el=>el.textContent);
  check.deepEqual(notices(),["质检提示 · 请检查"]);
  key("9"); check.ok(notices().includes("复核头框"));
  await shutdown();
""", "--model-labels", f"质检提示={text}",
                        *(arg for i in range(2, 8) for arg in ("--model-labels", f"模型{i}={self.manifest}")),
                        "--qc-hints", self.root / "qc.jsonl")

    def test_authentication_and_origin(self):
        for path in ("/", "/images/img_0001.png", "/api/state", "/api/shutdown"):
            for suffix, headers in [("", []), ("?token=wrong", [("X-OFAF-Token", "bad")])]:
                with self.subTest(path=path, suffix=suffix):
                    result = self.api(path + suffix, {} if path.endswith("shutdown") else None,
                                      401, headers=headers)
                    self.assertEqual(result["error_code"], "UNAUTHORIZED")
                    self.assertFalse(result["ok"])
        self.api("/api/state?token=" + self.server.token, status=401, headers=[])
        self.api("/", status=401)
        self.api("/api/state", status=401, headers=self.auth * 2)
        local = f"localhost:{self.port}"
        origin = f"http://{local}"
        self.api("/api/state", headers=self.auth + [
            ("Host", local), ("Origin", origin), ("Referer", origin + "/")])
        for extra in [[("Host", "localhost:0")], [("Host", local)] * 2, [("Origin", origin)] * 2,
                      [("Origin", "https://evil.example")], [("Origin", origin + "/")],
                      [("Referer", "https://evil.example/")], [("Referer", origin + "@evil.example/")]]:
            with self.subTest(extra=extra):
                self.api("/api/state", status=403, headers=self.auth + extra)

    def test_body_and_paths(self):
        for raw in [b"[]", b"null", b"false", b"{", b'{"a":NaN}', b'{"a":[Infinity]}',
                    b'{"a":1e400}', b'{"strict_l2_scrubbed":true,"strict_l2_scrubbed":false}',
                    b'{"strict_l2_scrubbed":1}', b"\xff"]:
            self.api("/api/lint", raw, 400)
        self.api("/api/lint", status=400, headers=self.auth + [
            ("Content-Length", str(2 * 1024 * 1024 + 1))], method="POST")
        self.api("/api/lint", b"{}" + b" " * (2 * 1024 * 1024 - 2))
        self.api("/api/lint", status=400, headers=self.auth + [
            ("Content-Type", "application/json"),
            ("Content-Length", str(2 * 1024 * 1024 + 1)),
        ], method="POST")
        self.api("/api/lint", {}, 400, headers=self.auth + [("Content-Length", "2")])
        self.api("/api/lint", {}, 400, headers=self.auth + [("Content-Type", "text/plain")])
        self.api("/api/lint", {}, headers=self.auth + [("Content-Type", "application/json; charset=utf-8")])
        for name in ("..%2Fsecret.jpg", "%E7%8C%AB.png", "CON.jpg", "..%5Coutside.jpg", "data.txt"):
            self.api("/images/" + name, status=400)
        (self.images / "unlisted.jpg").write_bytes(b"not in manifest")
        self.api("/images/unlisted.jpg", status=404)
        self.api("/api/state", {}, 404)

    def test_state_and_exact_lint(self):
        self.rows[0].update(annotations=[], consent_tier="L2_public_scrubbed")
        write_jsonl_atomic(self.manifest, self.rows)
        state = self.api("/api/state")
        self.assertEqual(state["records"], self.rows)
        self.assertEqual(state["manifest_name"], self.manifest.name)
        self.assertEqual(state["qc_hints"], {IMG: [self.hint]})
        self.assertEqual(state["record_lint"][IMG]["status"], "unlabeled")
        self.assertEqual(state["record_lint"][IMG]["warnings"], [])
        self.assertEqual([c["key"] for c in state["taxonomy"]["categories"]], list("QWE"))
        self.assertEqual(state["taxonomy"]["categories"][0]["label"], "全身主体（含头）")
        self.assertFalse(any("toggle_key" in c for c in state["taxonomy"]["categories"]))
        qc, = state["model_overlays"]
        self.assertEqual(qc["by_image"][IMG][0]["category"], "hint")
        self.assertEqual(qc["by_image"][IMG][0]["score"], .8)
        self.assertFalse(state["blur_undo_available"][IMG])
        self.assertEqual(state["summary"], {
            "total": 2, "positive": 1, "hard_negative": 1, "labeled_positive": 0,
            "unlabeled_positive": 1, "portrait_count": 1, "portrait_share": .5,
            "error_records": 0, "warning_records": 0, "l2_unreviewed": 1,
            "draft_auto_count": 0, "approved_count": 0, "rejected_count": 0,
        })
        for group, allowed in (("categories", ALLOWED_CATEGORIES), ("neg_categories", ALLOWED_NEG_CATEGORIES),
                               ("scene_tags", ALLOWED_SCENE_TAGS), ("style_tags", ALLOWED_STYLE_TAGS)):
            self.assertEqual({item["id"] for item in state["taxonomy"][group]}, allowed)
        self.assertEqual([i["key"] for i in state["taxonomy"]["neg_categories"]], list("1234567890"))
        for strict in (True, False):
            report = self.api("/api/lint", {"strict_l2_scrubbed": strict})
            self.assertEqual(report, lint_manifest(self.manifest, images_dir=self.images,
                                                   strict_l2_scrubbed=strict))

    def test_edit_whitelist_and_draft(self):
        old = self.manifest.read_bytes()
        for name in ("file_name", "sha256", "consent_tier", "width", "height", "schema_version", "shoot_id"):
            self.api("/api/record/save", {"image_id": IMG, name: "changed", "annotations": []}, 400)
        for edit in [{"sample_type": "unknown"}, {"scene_tags": []}, {"style_tags": ["unknown"]},
                     {"neg_category": "unknown"}, {"privacy_scrubbed": 1}, {"annotations": {}}]:
            self.api("/api/record/save", {"image_id": IMG, **edit}, 400)
        for extra in [{"ann_id": True}, {"category": "nose"}, {"parent_ann_id": 0}, {"blurry": 1},
                      {"bbox_xyxy": [0, 0, 1, float("nan")]}, {"unknown": 0}]:
            self.api("/api/record/save", {"image_id": IMG, "annotations": [dict(HEAD, **extra)]}, 400)
        self.assertEqual(old, self.manifest.read_bytes())
        eyes = [dict(HEAD, category="eye", ann_id=i, parent_ann_id=1, bbox_xyxy=[.2, .2, .3, .3])
                for i in range(2, 5)]
        draft = {"image_id": IMG, "sample_type": "positive", "neg_category": None,
                 "style_tags": ["kemono"], "scene_tags": ["convention_indoor"], "privacy_scrubbed": True,
                 "annotations": [HEAD, *eyes, dict(eyes[0], ann_id=5, parent_ann_id=None)]}
        result = self.api("/api/record/save", draft)
        self.assertTrue(result["ok"])
        self.assertEqual(result["record"], {**self.rows[0], **draft, "label_source": "manual"})
        self.assertEqual(read_jsonl(self.manifest), [result["record"], self.rows[1]])
        self.assertEqual(result["lint"]["status"], "error")
        self.assertEqual({(e["code"], e["ann_id"]) for e in result["lint"]["errors"]},
                         {("TOO_MANY_EYES", 1), ("INVALID_PARENT", 5)})
        self.assertEqual(result["summary"]["error_records"], 1)
        self.assertEqual(self.api("/api/package", {}, 422)["error_code"], "LINT_FAILED")
        self.assertFalse(list(self.root.glob("*.tar")))

    def test_privacy_status_partial_edits_and_exact_restore(self):
        self.rows[0].update(consent_tier="L2_public_scrubbed")
        write_jsonl_atomic(self.manifest, self.rows)
        self.assertEqual(self.api("/api/state")["summary"]["l2_unreviewed"], 1)

        def save(status=200, **fields):
            return self.api("/api/record/save", {"image_id": IMG, **fields}, status)

        for bad in ("unknown", [], False, "scrubbed"):
            save(400, privacy_status=bad)
        for value in ("unchecked", "no_bystander"):
            save(400, privacy_status=value, privacy_scrubbed=True)
        self.assertEqual(read_jsonl(self.manifest), self.rows)
        for value in (None, "unchecked", "no_bystander"):
            count = int(value != "no_bystander")
            saved = save(privacy_status=value)
            self.assertEqual(saved["summary"]["l2_unreviewed"], count)
            save(400, privacy_status="scrubbed")
            if value is not None:
                save(400, privacy_scrubbed=True)
            blurred = self.api("/api/image/blur", BLUR)
            self.assertEqual(blurred["privacy_status"], "scrubbed")
            self.assertTrue(blurred["privacy_scrubbed"])
            self.assertEqual(blurred["summary"]["l2_unreviewed"], 0)
            save(400, privacy_scrubbed=False)
            save(400, privacy_status="unchecked")
            save(400, privacy_status="no_bystander")
            undo = self.api("/api/image/undo_blur", {"image_id": IMG})
            self.assertFalse(undo["privacy_scrubbed"])
            self.assertEqual(undo["privacy_status"], value)
            self.assertEqual(undo["summary"]["l2_unreviewed"], count)
            self.assertEqual(read_jsonl(self.manifest)[0], saved["record"])

    def test_ui_second_blur_retires_only_unreachable_privacy_undo(self):
        self.rows[0]["consent_tier"] = "L2_public_scrubbed"
        write_jsonl_atomic(self.manifest, self.rows)
        self.run_ui(r"""
  addBox("eye",[.32,.24,.4,.32]);
  inspectorItem("确认无清晰路人").onclick();
  key("m"); $("mode").value="mosaic"; $("strength").value="20";
  for (const region of [[.25,.25,.5,.5],[.55,.55,.75,.75]]) {
    dragBox(region); $("apply").onclick();
    await ready(()=>picture && rec.privacy_scrubbed);
  }
  $("revert").onclick(); await ready(()=>picture && $("revert").disabled);
  key("z",canvas,true); await flush();
  check.equal(anns().length,1);
  check.equal(rec.privacy_status,"scrubbed"); check.equal(rec.privacy_scrubbed,true);
""")

    def test_ui_l2_confirmation_blur_undo_and_package_notice(self):
        self.rows[0]["consent_tier"] = "L2_public_scrubbed"
        write_jsonl_atomic(self.manifest, self.rows)
        self.run_ui(r"""
  inspectorItem("确认无清晰路人").onclick();
  await ready(()=>!dirty);
  check.equal((await api("/api/state")).records[0].privacy_status,"no_bystander");
  check.equal(state.summary.l2_unreviewed,0);
  inspectorItem("已确认无路人 ✓").onclick(); await flush();
  check.equal(rec.privacy_status,"unchecked"); check.equal(state.summary.l2_unreviewed,1);
  key("z",canvas,true); await flush();
  check.equal(rec.privacy_status,"no_bystander"); check.equal(state.summary.l2_unreviewed,0);
  key("z",canvas,true); await flush();
  check.equal(rec.privacy_status,null); check.equal(state.summary.l2_unreviewed,1);
  inspectorItem("确认无清晰路人").onclick();
  key("m"); $("mode").value="mosaic"; $("strength").value="20";
  dragBox([.25,.25,.75,.75]); $("apply").onclick();
  await ready(()=>picture && rec.privacy_scrubbed);
  check.equal(rec.privacy_status,"scrubbed");
  check.ok(inspectorItem("已打码脱敏 ✓")); check.ok(!inspectorItem("确认无清晰路人"));
  key("z",canvas,true); await flush();
  check.equal(rec.privacy_status,"scrubbed"); check.equal(rec.privacy_scrubbed,true);
  $("revert").onclick(); await ready(()=>picture && !rec.privacy_scrubbed);
  check.equal(rec.privacy_status,"no_bystander"); check.ok(inspectorItem("已确认无路人 ✓"));
  $("package").onclick(); await ready(()=>modal.open);
  check.ok($("content").children.some(el=>/2 张图片尚未审核/.test(el.textContent)));
  modal.close(); activate(1); await ready(()=>picture);
  check.ok(!inspectorItem("确认无清晰路人"));
""")

        receipt = self.api("/api/package", {"strict_l2_scrubbed": True})
        self.assertEqual(receipt["record_count"], 2)
        cmd = [sys.executable, *(["-O"] if sys.flags.optimize else []), "-B", "-m", "openfurryaf_data",
               "export", "--manifest", self.manifest, "--images-dir", self.images, "--out", self.root / "release",
               "--strict-l2-scrubbed", "--json"]
        run = subprocess.run(cmd, capture_output=True, env=dict(os.environ, PYTHONPATH=str(ROOT / "src")), timeout=20)
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertEqual(json.loads(run.stdout)["exported_images"], 2)

    def test_package_require_approved_excludes_rejected_and_counts_missing_status(self):
        self.rows[1]["review_status"] = "unreviewed"
        write_jsonl_atomic(self.manifest, self.rows)
        self.api("/api/package", {"require_approved": 1}, 400)
        strict = {"require_approved": True}
        blocked = self.api("/api/package", strict, 422)
        self.assertEqual(blocked["error_code"], "UNREVIEWED_MANUAL")
        self.assertEqual([e["image_id"] for e in blocked["errors"]], [r["image_id"] for r in self.rows])
        self.assertFalse(list(self.root.glob("*.tar")))
        self.assertEqual(self.api("/api/package", {})["unreviewed_count"], 2)
        self.api("/api/record/save", {"image_id": self.rows[1]["image_id"], "review_status": "rejected"})
        receipt = self.api("/api/package", {"require_approved": False})
        self.assertEqual((receipt["unreviewed_count"], receipt["excluded_rejected_count"]), (1, 1))
        self.api("/api/record/save", {"image_id": IMG, "review_status": "draft_auto"})
        drafts = self.api("/api/package", strict | {"allow_unreviewed_drafts": True}, 422)
        self.assertEqual(drafts["errors"][0]["code"], "DRAFT_AUTO_UNREVIEWED")
        self.api("/api/record/save", {"image_id": IMG, "review_status": "approved"})
        approved = self.api("/api/package", strict)
        self.assertEqual((approved["record_count"], approved["unreviewed_count"]), (1, 0))

    def test_redaction_and_exact_undo(self):
        for row, mode in [(self.rows[0], "mosaic"), (self.rows[0], "blur"), (self.rows[1], "blur")]:
            with self.subTest(mode=mode, name=row["file_name"]):
                path = self.images / row["file_name"]
                with Image.open(path) as image:
                    fmt = image.format
                    image.load()
                    exif = Image.Exif()
                    exif[270] = "synthetic"
                    image.save(path, exif=exif)
                original = path.read_bytes()
                row["sha256"] = digest(original)
                write_jsonl_atomic(self.manifest, self.rows)
                with Image.open(path) as image:
                    self.assertTrue(image.getexif())
                    before = np.asarray(image)
                key = row["image_id"]
                result = self.api("/api/image/blur", dict(BLUR, image_id=key, mode=mode))
                self.assertTrue(result["privacy_scrubbed"])
                self.assertTrue(result["blur_undo_available"])
                self.assertEqual(result["sha256"], digest(path.read_bytes()))
                state = self.api("/api/state")
                self.assertTrue(state["blur_undo_available"][key])
                self.assertEqual(next(r for r in state["records"] if r["image_id"] == key)["sha256"],
                                 result["sha256"])
                with Image.open(path) as image:
                    self.assertEqual(image.format, fmt)
                    self.assertFalse(image.getexif())
                    self.assertNotIn("exif", image.info)
                    after = np.asarray(image)
                h, w = before.shape[:2]
                mask = np.zeros((h, w), dtype=bool)
                mask[h//4:3*h//4, w//4:3*w//4] = True
                self.assertTrue(np.any(after[mask] != before[mask]))
                if fmt == "PNG":
                    self.assertTrue(np.array_equal(after[~mask], before[~mask]))
                undo = self.api("/api/image/undo_blur", {"image_id": key})
                self.assertFalse(undo["blur_undo_available"])
                self.assertFalse(undo["privacy_scrubbed"])
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual(undo["sha256"], digest(original))
                self.assertEqual(read_jsonl(self.manifest), self.rows)
                self.api("/api/image/undo_blur", {"image_id": key}, 400)

    def test_redaction_validation_and_rollback(self):
        original = self.png.read_bytes()
        for invalid in [{"mode": "other"}, {"strength": 3}, {"strength": 65}, {"strength": True},
                        {"regions": []}, {"regions": [[0, 0, 1, 1]] * 65}, {"regions": [[0, 0, 2, 1]]},
                        {"regions": [[.5, 0, .1, 1]]}, {"regions": [[0, 1, 1, 1]]}]:
            self.api("/api/image/blur", dict(BLUR, **invalid), 400)
        self.assertEqual(original, self.png.read_bytes())
        self.api("/api/image/blur", BLUR)
        first = self.png.read_bytes()
        with patch("openfurryaf_data.studio_server.write_jsonl_atomic", side_effect=PermissionError):
            self.api("/api/image/blur", dict(BLUR, mode="blur"), 500)
            self.assertEqual(first, self.png.read_bytes())
            self.api("/api/image/undo_blur", {"image_id": IMG}, 500)
            self.assertEqual(first, self.png.read_bytes())
        self.assertEqual(read_jsonl(self.manifest)[0]["sha256"], digest(first))
        self.api("/api/image/undo_blur", {"image_id": IMG})
        self.assertEqual(original, self.png.read_bytes())

    def test_image_versions_and_stale_review(self):
        stale = self.auth + [("If-Match", '"' + self.rows[0]["sha256"] + '"')]
        for strength in (4, 64):
            result = self.api("/api/image/blur", dict(BLUR, strength=strength), headers=stale)
            self.assertNotEqual(result["sha256"], self.rows[0]["sha256"])
            self.api("/api/record/save", {"image_id": IMG, "privacy_scrubbed": False}, 400, headers=stale)
            self.api("/api/image/blur", BLUR, 400, headers=stale)
            self.api("/api/image/undo_blur", {"image_id": IMG}, 400, headers=stale)
            self.assertTrue(read_jsonl(self.manifest)[0]["privacy_scrubbed"])
            undo = self.api("/api/image/undo_blur", {"image_id": IMG})
            self.assertEqual(undo["sha256"], self.rows[0]["sha256"])

    def test_policy_and_portable_default_package(self):
        manifest = self.root / "已标 清单.jsonl"
        write_jsonl_atomic(manifest, self.rows)
        policy = self.root / "policy.json"
        bounds = dict(self.server.bounds, max_eyes_per_head=1, eye_in_head_expansion_ratio=1.25)
        policy.write_text(json.dumps({"annotation_integrity": bounds}), encoding="utf-8")
        with StudioServer(manifest, policy_path=policy) as other:
            self.assertEqual(other.state()["annotation_integrity"], bounds)
            self.assertEqual(other.check({}, package=True)[1]["package_name"], "submission.tar")

    def test_parallel_updates_preserve_fields(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(self.api, "/api/record/save", {"image_id": IMG, **edit})
                    for edit in [{"style_tags": ["kemono"]}, {"scene_tags": ["action_motion"]}]]
            jobs.append(pool.submit(self.api, "/api/image/blur", BLUR))
            for job in jobs:
                self.assertTrue(job.result()["ok"])
        first, second = read_jsonl(self.manifest)
        self.assertEqual(first["sha256"], digest(self.png.read_bytes()))
        self.assertEqual(first["scene_tags"], ["action_motion"])
        self.assertEqual(first["style_tags"], ["kemono"])
        self.assertEqual(second, self.rows[1])

    def test_review_and_rejected_package(self):
        self.rows[0]["label_source"] = "auto_model"
        write_jsonl_atomic(self.manifest, self.rows)
        for edit in ({"label_source": "manual"}, {"review_status": "other"}, {"review_status": None},
                     {"label_source": "invalid", "review_status": "approved", "annotations": [HEAD]}):
            self.api("/api/record/save", {"image_id": IMG, **edit}, 400)
        for route, field in (("lint", "require_reviewed"), ("package", "allow_unreviewed_drafts"),
                             ("package", "strict_l2_scrubbed")):
            self.api("/api/" + route, {field: 1}, 400)

        def save(i, status):
            return self.api("/api/record/save", {"image_id": self.rows[i]["image_id"], "review_status": status})

        self.assertEqual(save(0, "draft_auto")["summary"]["draft_auto_count"], 1)
        self.assertEqual(save(1, "rejected")["summary"]["rejected_count"], 1)
        self.assertTrue(self.api("/api/lint", {})["ok"])
        checked = self.api("/api/lint", {"require_reviewed": True})
        self.assertEqual(checked["error_count"], 1)
        self.assertEqual(checked["errors"][0]["code"], "DRAFT_AUTO_UNREVIEWED")
        self.assertEqual(self.api("/api/package", {}, 422)["errors"], checked["errors"])
        self.assertFalse(list(self.root.glob("*.tar")))
        self.assertEqual(self.api("/api/package", {"allow_unreviewed_drafts": True})["record_count"], 1)
        approved = save(0, "approved")
        self.assertEqual(approved["record"]["label_source"], "auto_model")
        self.assertEqual(approved["summary"]["approved_count"], 1)
        self.assertEqual(self.api("/api/image/blur", BLUR)["summary"]["approved_count"], 1)
        self.api("/api/image/undo_blur", {"image_id": IMG})
        receipt = self.api("/api/package", {})
        self.assertEqual((receipt["record_count"], receipt["excluded_rejected_count"]), (1, 1))
        with tarfile.open(receipt["package_path"]) as archive:
            self.assertNotIn("images/img_0002.jpg", archive.getnames())
            self.assertNotIn(b"img_0002", archive.extractfile("SHA256SUMS").read())
            self.assertEqual(json.loads(archive.extractfile("labeled_manifest.jsonl").read()), approved["record"])
        save(0, "rejected")
        self.assertEqual(self.api("/api/package", {}, 422)["errors"][0]["code"], "EMPTY_MANIFEST")

    def test_yolo_overlay_matches_image_id_or_filename(self):
        write_jsonl_atomic(self.manifest, [self.rows[0] | {"image_id": "other_id"}])
        specs = [f"YOLO={self.root}"]
        by_id = self.root / "other_id.txt"
        by_name = self.root / "img_0001.txt"
        by_id.write_bytes(b"1 .5 .5 .25 .25")
        with StudioServer(self.manifest, model_labels=specs) as server:
            boxes = server.state()["model_overlays"][0]["by_image"]
            self.assertEqual(boxes["other_id"][0]["category"], "head")
        by_name.write_bytes(b"0 .5 .5 .5 .5")
        with self.assertRaises(SchemaValidationError):
            StudioServer(self.manifest, model_labels=specs)
        by_id.unlink()
        with StudioServer(self.manifest, model_labels=specs) as server:
            boxes = server.state()["model_overlays"][0]["by_image"]
            self.assertEqual(boxes["other_id"][0]["category"], "body")
        by_name.write_bytes(b"1 .1 .5 .24 .5")
        with self.assertRaises(SchemaValidationError):
            StudioServer(self.manifest, model_labels=specs)

    def test_model_overlays_and_invalid_inputs(self):
        coco = self.root / "model.json"
        data = {"images": [{"id": 4, "file_name": "images/img_0001.png"}],
                "categories": [{"id": 1, "name": "body"}],
                "annotations": [{"image_id": 4, "category_id": 1, "bbox": [0, 0, 48, 64], "score": .75}]}
        coco.write_text(json.dumps(data), encoding="utf-8")
        hints = self.root / "qc.jsonl"
        specs = [f"COCO={coco}", f"提示={hints}"]
        with StudioServer(self.manifest, model_labels=specs, qc_hints=hints) as server:
            a, b, c = server.state()["model_overlays"]
            self.assertEqual(a["by_image"][IMG], [{"category": "body", "bbox_xyxy": [0, 0, .5, .5],
                                                   "score": .75, "message": None}])
            self.assertEqual(b["by_image"], c["by_image"])
            self.assertEqual(c["slot"], 3)
        data["annotations"][0]["bbox"] = [-1, 0, 48, 64]
        coco.write_text(json.dumps(data), encoding="utf-8")
        for specs in (["bad"], [f"name={coco}"]):
            with self.assertRaises(SchemaValidationError):
                StudioServer(self.manifest, model_labels=specs)
        specs = [f"m{i}={hints}" for i in range(8)]
        with StudioServer(self.manifest, model_labels=specs) as server:
            self.assertEqual([(m["slot"], m["key"]) for m in server.state()["model_overlays"]],
                             [(i, str(i + 1)) for i in range(1, 9)])
        for labels, qc in ((specs + [f"extra={hints}"], None), (specs, hints)):
            with self.assertRaisesRegex(SchemaValidationError, "最多支持 8"):
                StudioServer(self.manifest, model_labels=labels, qc_hints=qc)
        bad = self.root / "bad.jsonl"
        for changes in ({"score": 2}, {"score": True}, {"bbox_xyxy": [-.01, 0, .6, .4]},
                        {"category": "invalid"}, {"bbox_xyxy": [0, 0, float("nan"), .5]}):
            bad.write_text(json.dumps({"image_id": IMG, "annotations": [HEAD | changes]}), encoding="utf-8")
            with self.assertRaises(SchemaValidationError):
                StudioServer(self.manifest, model_labels=[f"bad={bad}"])
        write_jsonl_atomic(bad, [{"file_name": "../img_0001.png", "annotations": [HEAD]}])
        with self.assertRaises(PathSafetyError):
            StudioServer(self.manifest, model_labels=[f"bad={bad}"])
        bad.write_bytes(b"invalid")
        with self.assertRaises(SchemaValidationError):
            StudioServer(self.manifest, model_labels=[f"bad={bad}"])

    def test_package_privacy_and_integrity(self):
        self.rows[0]["consent_tier"] = "L2_public_scrubbed"
        write_jsonl_atomic(self.manifest, self.rows)
        blocked = self.api("/api/package", {"strict_l2_scrubbed": True}, 422)
        self.assertEqual(blocked["error_code"], "LINT_FAILED")
        self.assertEqual(blocked["errors"][0]["code"], "L2_UNSCRUBBED")
        self.assertFalse(list(self.root.glob("*.tar")))
        review = self.api("/api/package", {"output_name": "review.tar"})
        self.assertEqual(review["warnings"], [])
        self.assertEqual(review["record_count"], 2)
        self.api("/api/record/save", {"image_id": IMG, "privacy_scrubbed": True})
        for bad in ("bad.zip", "../escape.tar", "CON.tar", "标签.tar", ""):
            self.api("/api/package", {"output_name": bad}, 400)
        self.api("/api/package", {"allow_unreviewed_l2": "true"}, 400)
        result = self.api("/api/package", {})
        self.assertEqual(result["record_count"], 2)
        self.assertEqual(result["package_name"], "submission_raw_manifest.tar")
        path = Path(result["package_path"])
        self.assertEqual(path, self.root / result["package_name"])
        self.assertEqual(result["package_sha256"], digest(path.read_bytes()))
        self.assertEqual(self.api("/api/package", {}), result)
        with tarfile.open(path) as archive:
            self.assertEqual(archive.getnames(), ["SHA256SUMS", "images/img_0001.png",
                                                  "images/img_0002.jpg", "labeled_manifest.jsonl"])
            members = {}
            for item in archive:
                self.assertEqual((item.mode, item.uid, item.gid, item.mtime), (0o444, 0, 0, 0))
                members[item.name] = archive.extractfile(item).read()
            checksums = members.pop("SHA256SUMS")
            self.assertEqual(checksums, "".join(f"{digest(v)}  {k}\n" for k, v in members.items()).encode())
            self.assertEqual(members["labeled_manifest.jsonl"], self.manifest.read_bytes())
            for row in self.rows:
                self.assertEqual(members["images/" + row["file_name"]],
                                 (self.images / row["file_name"]).read_bytes())
        self.api("/api/record/save", {"image_id": IMG, "style_tags": ["kemono"]})
        updated = self.api("/api/package", {"output_name": None})
        self.assertNotEqual(updated["package_name"], result["package_name"])
        self.assertEqual(updated, self.api("/api/package", {}))
        self.api("/api/package", {"output_name": result["package_name"]}, 400)
        self.png.write_bytes(b"changed")
        self.api("/images/img_0001.png", status=400)
        self.api("/api/package", {}, 422)
        self.assertEqual(digest(path.read_bytes()), result["package_sha256"])

    def test_shutdown_discards_backup(self):
        backup = Path(self.server.backup_dir.name)
        self.api("/api/image/blur", BLUR)
        self.assertTrue(list(backup.iterdir()))
        self.assertEqual(self.api("/api/shutdown", {}), {"ok": True, "message": "工作台已安全关闭。"})
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())
        self.assertFalse(backup.exists())

    def test_cli_browser_opt_in(self):
        for mode in ([], ["--json"]):
            for flags in ([], ["--no-open"], ["--open"]):
                with self.subTest(mode=mode, flags=flags), patch("webbrowser.open") as launch, \
                        patch.object(StudioServer, "serve_forever") as serve, patch("sys.stdout", new_callable=io.StringIO) as out:
                    self.assertEqual(main(["studio", "--manifest", str(self.manifest), *mode, *flags]), 0)
                    serve.assert_called_once_with()
                    line, = out.getvalue().splitlines()
                    url = json.loads(line)["url"] if mode else line.removeprefix("工作台已启动，请打开 ")
                    self.assertRegex(url, r"^http://127\.0\.0\.1:\d+/\?token=\S+$")
                    if flags == ["--open"]:
                        launch.assert_called_once_with(url)
                    else:
                        launch.assert_not_called()

    def test_cli_startup_json(self):
        cmd = [sys.executable, "-O", "-m", "openfurryaf_data",
               "studio", "--manifest", str(self.manifest), "--json"]
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONUNBUFFERED", None)
        help_text = subprocess.run(cmd[:5] + ["--help"], capture_output=True, env=env, timeout=15)
        self.assertEqual(help_text.returncode, 0)
        self.assertIn(b"ofaf studio", help_text.stdout)
        self.assertIn(b"--open", help_text.stdout)
        self.assertIn(b"--no-open", help_text.stdout)
        rejected = subprocess.run(cmd + ["--host", "0.0.0.0"], capture_output=True, env=env, timeout=15)
        self.assertEqual(rejected.returncode, 11)
        self.assertEqual(json.loads(rejected.stdout)["error_code"], "PATH_UNSAFE")
        labels = self.root / "labels"
        labels.mkdir()
        (labels / "img_0001.txt").write_bytes(b"2 .5 .5 .25 .25 .9")
        cmd.extend(["--model-labels", f"First={self.manifest}", "--model-labels", f"Second={labels}"])
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env) as proc:
            timer = threading.Timer(20, proc.kill)
            timer.start()
            try:
                startup = json.loads(proc.stdout.readline())
                self.assertTrue(startup["ok"])
                self.assertEqual(startup["host"], "127.0.0.1")
                self.assertEqual(startup["manifest_path"], str(self.manifest))
                self.assertEqual(startup["images_dir"], str(self.images))
                url = urlsplit(startup["url"])
                self.assertEqual((url.scheme, url.hostname, url.path), ("http", "127.0.0.1", "/"))
                self.assertEqual(url.port, startup["port"])
                token = parse_qs(url.query)["token"][0]
                status, _, page = request(url.port, url.path + "?" + url.query)
                self.assertEqual(status, 200)
                self.assertEqual(page, ASSET.read_bytes())
                status, _, raw = request(url.port, "/api/state", headers=[("X-OFAF-Token", token)])
                self.assertEqual(status, 200)
                state = json.loads(raw)
                self.assertEqual(state["records"], self.rows)
                first, second = state["model_overlays"]
                self.assertEqual([(m["name"], m["key"], m["slot"]) for m in (first, second)],
                                 [("First", "2", 1), ("Second", "3", 2)])
                self.assertNotEqual(first["color"], second["color"])
                self.assertEqual(first["by_image"][IMG][0]["category"], "head")
                self.assertEqual(second["by_image"][IMG], [{"category": "eye", "score": .9,
                                                            "bbox_xyxy": [.375, .375, .625, .625],
                                                            "message": None}])
                status, _, raw = request(url.port, "/api/shutdown", {}, [("X-OFAF-Token", token)])
                self.assertEqual(status, 200)
                self.assertTrue(json.loads(raw)["ok"])
                self.assertEqual(proc.communicate(timeout=10), (b"", b""))
                self.assertEqual(proc.returncode, 0)
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()

    def test_ui_ime_shortcuts_deadzone_and_right_pan(self):
        self.run_ui(r"""
  // Chinese IME sends key='Process' or isComposing=true on focused canvas.
  const fire = (opts) => {
    let prevented = false;
    listeners.keydown({target:canvas, ctrlKey:false, repeat:false, preventDefault(){prevented=true;}, ...opts});
    return prevented;
  };
  check.ok(fire({key:"Process", code:"KeyW"}));
  check.equal(tool, "head");
  check.ok(fire({key:"Process", code:"Digit1", isComposing:true}));
  check.equal(showHuman, false);
  check.equal(tool, "select");
  check.ok(fire({key:"Process", code:"Digit1", isComposing:true}));
  check.equal(showHuman, true);
  check.ok(fire({key:"\u00b7", code:"Backquote", isComposing:true}));
  check.equal(visibleModels.size, 0);
  check.ok(fire({key:"\u00b7", code:"Backquote", isComposing:true}));
  check.equal(visibleModels.size, 1);
  // Real text inputs still honor isComposing and ignore canvas shortcuts.
  check.ok(fire({key:"Process", code:"KeyW"}));
  check.equal(tool, "head");
  check.equal(fire({key:"Process", code:"KeyQ", isComposing:true, target:new Element("input")}), false);
  check.equal(tool, "head");
  // Accidental 2px click-jitter in draw mode must NOT spawn a tiny garbage box.
  const beforeCount = anns().length;
  const v = view();
  const [sx, sy] = screen([.5, .5], v);
  canvas.onpointerdown({button:0, pointerId:1, clientX:sx, clientY:sy, preventDefault(){}});
  canvas.onpointermove({button:0, pointerId:1, clientX:sx+2, clientY:sy+2, preventDefault(){}});
  canvas.onpointerup({button:0, pointerId:1, clientX:sx+2, clientY:sy+2, preventDefault(){}});
  check.equal(anns().length, beforeCount);
  // Accidental 2px click-jitter in select mode must NOT move box or push undo history.
  setTool("select");
  const orig = [...anns()[0].bbox_xyxy];
  const [hx, hy] = screen([.4, .4], v);
  canvas.onpointerdown({button:0, pointerId:2, clientX:hx, clientY:hy, preventDefault(){}});
  canvas.onpointermove({button:0, pointerId:2, clientX:hx+2, clientY:hy+1, preventDefault(){}});
  canvas.onpointerup({button:0, pointerId:2, clientX:hx+2, clientY:hy+1, preventDefault(){}});
  check.deepEqual(anns()[0].bbox_xyxy, orig);
  check.equal(historyForImage().length, 0);
  // Right-click drag pans the canvas cleanly.
  const panBefore = [...pan];
  canvas.onpointerdown({button:2, pointerId:3, clientX:200, clientY:200, preventDefault(){}});
  canvas.onpointermove({button:2, pointerId:3, clientX:240, clientY:225, preventDefault(){}});
  canvas.onpointerup({button:2, pointerId:3, clientX:240, clientY:225, preventDefault(){}});
  check.deepEqual(pan, [panBefore[0]+40, panBefore[1]+25]);
  // In select mode, left-dragging empty space pans; clicking empty space deselects.
  selected = anns()[0].ann_id;
  const panSel0 = [...pan];
  canvas.onpointerdown({button:0, pointerId:4, clientX:20, clientY:20, preventDefault(){}});
  canvas.onpointermove({button:0, pointerId:4, clientX:55, clientY:38, preventDefault(){}});
  canvas.onpointerup({button:0, pointerId:4, clientX:55, clientY:38, preventDefault(){}});
  check.deepEqual(pan, [panSel0[0]+35, panSel0[1]+18]);
  check.equal(selected, anns()[0].ann_id);
  canvas.onpointerdown({button:0, pointerId:5, clientX:20, clientY:20, preventDefault(){}});
  canvas.onpointerup({button:0, pointerId:5, clientX:20, clientY:20, preventDefault(){}});
  check.equal(selected, null);
""")

    def test_ui_child_hit_priority_flag_hints_and_ps_layer_drag(self):
        self.run_ui(r"""
  // 1. Child-first hit priority: eye > head > body even when parent is nearly identical size or selected.
  const b1=newBox("body",[.10,.10,.45,.90],1,1);
  const h1=newBox("head",[.12,.12,.43,.88],2,1);
  const e1=newBox("eye",[.22,.30,.24,.32],3,1);
  const b2=newBox("body",[.55,.10,.92,.90],4,2);
  const h2=newBox("head",[.60,.15,.88,.50],5,2);
  rec.annotations=[b1,h1,e1,b2,h2];
  attach(h1,b1); attach(e1,h1); attach(h2,b2);
  renderInspector();
  selectBox(1);
  const v=view();
  const eyeCenter=screen([.23,.31],v);
  check.equal(hit([.23,.31],eyeCenter,v)?.ann_id,3);
  // Clicking 3px outside a tiny eye still hits the eye via screen-space hit pad instead of falling into parent.
  const nearEye=[eyeCenter[0]+10,eyeCenter[1]];
  if (Math.abs(screen([.24,.31],v)[0]-eyeCenter[0])<14) {
    check.equal(hit(normalized([screen([.24,.31],v)[0]+3,eyeCenter[1]],v),[screen([.24,.31],v)[0]+3,eyeCenter[1]],v)?.ann_id,3);
  }
  const headSpot=screen([.38,.70],v);
  check.equal(hit([.38,.70],headSpot,v)?.ann_id,2);

  const duplicate={...e1,ann_id:6};
  rec.annotations.push(duplicate);
  selected=3;
  check.equal(hit([.23,.31],eyeCenter,v)?.ann_id,3);
  selected=1;
  check.equal(hit([.23,.31],eyeCenter,v)?.ann_id,6);
  rec.annotations.pop();
  check.equal(resolveDropParent(2,4),null);
  check.equal(reparentLayer(2,4),false);
  check.equal(h1.parent_ann_id,1);
  rec.annotations.push({...e1,ann_id:7,parent_ann_id:5},{...e1,ann_id:8,parent_ann_id:5});
  check.equal(resolveDropParent(3,5),null);
  check.equal(reparentLayer(3,5),false);
  rec.annotations.splice(-2);
  check.equal(bodyHeadWarnings([{...b1,instance_id:null},{...h1,parent_ann_id:null,instance_id:null}])[0].code,
              "BODY_HEAD_UNLINKED");
  check.deepEqual(bodyHeadWarnings([b1,{...h1,ann_id:0,parent_ann_id:null,instance_id:5}]),[]);
  setPreset("kiger");
  check.ok(inspectorItem("像 PS 图层一样，按住拖动头壳或眼片到目标父图层上即可修改归属。"));
  setPreset("furry");

  // 2. Selected box inspector clearly explains optional flags.
  selectBox(3);
  check.ok(inspectorItem("特殊情况标记（可选）"));
  check.ok(inspectorItem("画面截断"));
  check.ok(inspectorItem("局部遮挡"));
  check.ok(inspectorItem("运动微糊"));
  check.ok(inspectorItem("远景极小"));

  // 2b. Packaging dialog displays plain-Chinese warning disclaimer and formatted head/body items.
  report({
    ok: true,
    package_name: "submission_demo.tar",
    package_path: "D:/tmp/submission_demo.tar",
    package_sha256: "a".repeat(64),
    record_count: 2,
    warnings: [
      {image_id: rec.image_id, ann_id: 2, code: "BORDER_HEAD",
       message: "「头 #2」贴到画面边缘了：如果耳朵或脸有一部分被裁出画外，请勾选「画面截断（truncated）」；若整颗头都在画内，忽略即可。"},
      {image_id: rec.image_id, ann_id: 1, code: "BODY_HEAD_UNLINKED",
       message: "「身体 #1」里的「头 #3」尚未关联为同一只角色，建议点选或拖拽图层绑定（多毛同框时避免配错对）。"},
    ],
  });
  const modalTexts = [];
  (function walk(el){
    if (!el || typeof el !== "object") return;
    if (typeof el.textContent === "string" && el.textContent) modalTexts.push(el.textContent);
    for (const c of el.children || []) walk(c);
  })($("content"));
  check.ok(modalTexts.includes("以下为质检建议（非报错，文件已正常打包），点击对应条目可快速跳转复查："));
  check.ok(modalTexts.some(t => t.startsWith(`「${rec.image_id} · 头 #2」贴到画面边缘了`)));
  check.ok(modalTexts.some(t => t.startsWith(`「${rec.image_id} · 身体 #1」里的「头 #3」尚未关联`)));
  modal.close();

  // 3. PS-style nested layer drag-and-drop: eye #3 -> head #5, detach head #5 -> independent, Ctrl+Z undo.
  function findNode(root,pred){
    if(pred(root)) return root;
    for(const c of root.children||[]){
      if(c && typeof c==="object"){
        const found=findNode(c,pred);
        if(found) return found;
      }
    }
    return null;
  }
  const treeHas=(el,text)=>!!findNode(el,n=>typeof n.textContent==="string" && n.textContent.includes(text));
  const eyeRow=findNode($("inspector"),n=>n.draggable===true && treeHas(n,"兽眼 #3"));
  const head5Row=findNode($("inspector"),n=>n.draggable===true && treeHas(n,"兽头 #5"));
  check.ok(eyeRow && head5Row);
  const dt={setData(){},getData(){return "3";}};
  head5Row.ondrop({dataTransfer:dt,preventDefault(){}});
  check.equal(e1.parent_ann_id,2);
  eyeRow.ondragstart({dataTransfer:dt});
  let prevented=false;
  head5Row.ondragover({dataTransfer:dt,preventDefault(){prevented=true;}});
  check.equal(prevented,true);
  head5Row.ondrop({dataTransfer:dt,preventDefault(){}});
  check.equal(e1.parent_ann_id,5);
  check.equal(e1.instance_id,2);

  // Drag head #5 (carrying eye #3) onto detach zone -> independent layer with matching instance_id.
  const head5Again=findNode($("inspector"),n=>n.draggable===true && treeHas(n,"兽头 #5"));
  const detach=findNode($("inspector"),n=>n.className==="drop-detach");
  check.ok(head5Again && detach);
  head5Again.ondragstart({dataTransfer:{setData(){},getData(){return "5";}}});
  detach.ondrop({dataTransfer:{getData(){return "5";}},preventDefault(){}});
  check.equal(h2.parent_ann_id,null);
  check.equal(e1.parent_ann_id,5);
  check.equal(e1.instance_id,h2.instance_id);

  // Drag detached head #5 back onto body #4.
  const body4Row=findNode($("inspector"),n=>typeof n.className==="string" && n.className.includes("tree") && treeHas(n,`${names.body} #4`));
  const freeHead5=findNode($("inspector"),n=>n.draggable===true && treeHas(n,"兽头 #5"));
  check.ok(body4Row && freeHead5);
  freeHead5.ondragstart({dataTransfer:{setData(){},getData(){return "5";}}});
  body4Row.ondrop({dataTransfer:{getData(){return "5";}},preventDefault(){}});
  check.equal(h2.parent_ann_id,4);
  check.equal(h2.instance_id,2);
  check.equal(e1.instance_id,2);

  // Ctrl+Z cleanly undoes the re-mount back to independent head #5.
  key("z",canvas,true);
  check.equal(anns().find(x=>x.ann_id===5).parent_ann_id,null);
  await flush();
""")

    def test_ui_first_visit_onboarding_guide_and_reopen(self):
        self.run_ui(r"""
  // First visit auto-opens the 5-step spotlight tour and isolates canvas shortcuts while open.
  check.equal(guideOpen,true);
  check.equal($("tourLayer").hidden,false);
  check.equal($("guideCounter").textContent,"1 / 5");
  check.equal($("guidePrev").disabled,true);
  check.equal($("guideNext").textContent,"下一步");
  key("ArrowRight");
  check.equal($("guideCounter").textContent,"2 / 5");
  $("guideNext").onclick();
  check.equal($("guideCounter").textContent,"3 / 5");
  $("guideNext").onclick();
  check.equal($("guideCounter").textContent,"4 / 5");
  $("guideNext").onclick();
  check.equal($("guideCounter").textContent,"5 / 5");
  check.equal($("guideNext").textContent,"开始标注！");
  check.ok($("tourText").textContent.includes("打包提交") && $("tourText").textContent.includes(".tar"));
  $("guideMute").checked=true;
  $("guideNext").onclick();
  check.equal(guideOpen,false);
  check.equal($("tourLayer").hidden,true);
  check.equal(storage.get("ofaf_studio_guide_v1"),"done");
  $("guideBtn").onclick();
  check.equal(guideOpen,true);
  check.equal($("guideCounter").textContent,"1 / 5");
  key("Escape");
  check.equal(guideOpen,false);
""", guide_seen=False)


if __name__ == "__main__":
    unittest.main()
