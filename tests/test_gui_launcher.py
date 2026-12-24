"""Exercise the real launcher and its managed Studio using synthetic local data."""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from openfurryaf_data.cli import main
from openfurryaf_data.contracts import ALLOWED_CONSENT_TIERS, ALLOWED_SCENE_TAGS, ALLOWED_STYLE_TAGS
from openfurryaf_data.errors import ConsentError, OfaError, PathSafetyError, SchemaValidationError
from openfurryaf_data.picker import PickerSession, clear_thumb_cache
from openfurryaf_data.launcher_server import LauncherServer
from openfurryaf_data.raw_preview import RAW_EXTENSIONS
try:
    from test_studio_server import ROOT, request
except ModuleNotFoundError:
    from tests.test_studio_server import ROOT, request

ASSETS = ROOT / "src" / "openfurryaf_data" / "assets"


class LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT, prefix="ofaf-launcher-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "originals"
        self.source.mkdir()
        Image.new("RGB", (720, 480), "gray").save(self.source / "private-name.png")
        self.batch = self.root / "batch"
        self.data = dict(input_dir=str(self.source), output_dir=str(self.batch), shoot_id="shoot_demo01",
                         scene_tags=["outdoor_natural"], consent_tier="L1_dual_consent", open_studio=True)
        self.model = self.root / "model.jsonl"
        self.key = "shoot_demo01_0001"
        self.model.write_text(json.dumps({"image_id": self.key, "annotations": [
            {"category": "head", "bbox_xyxy": [.2, .2, .6, .6]}
        ]}) + "\n", encoding="utf-8")
        self.overlay = [f"Model A={self.model}"]
        self.server = LauncherServer()
        self.auth = [("X-OFAF-Token", self.server.token)]
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, args=(.02,), daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)

    def stop(self):
        self.server.shutdown()
        self.thread.join(5)
        self.server.server_close()
        self.assertFalse(self.thread.is_alive())

    def api(self, path, data=None, status=200, headers=None):
        code, meta, raw = request(self.port, "/api/" + path, data, self.auth if headers is None else headers)
        self.assertEqual(code, status, raw[:600])
        self.assertEqual(meta["Cache-Control"], "no-store")
        self.assertEqual(meta["X-Content-Type-Options"], "nosniff")
        self.assertEqual(meta["Referrer-Policy"], "no-referrer")
        return json.loads(raw)

    def child_state(self, data):
        child = urlsplit(data["studio_url"])
        self.assertEqual(child.hostname, "127.0.0.1")
        token = parse_qs(child.query)["token"][0]
        self.assertNotEqual(token, self.server.token)
        code, _, raw = request(child.port, "/api/state", headers=[("X-OFAF-Token", token)])
        self.assertEqual(code, 200)
        state = json.loads(raw)
        self.assertEqual([r["image_id"] for r in state["records"]], [self.key])
        self.assertNotIn("private-name", str(state))
        return state

    def test_automatic_port_retries_when_fetch_would_block_it(self):
        with patch("openfurryaf_data.studio_server._FETCH_BLOCKED_PORTS") as blocked:
            blocked.__contains__.side_effect = [True, False]
            with LauncherServer() as server:
                self.assertEqual(blocked.__contains__.call_count, 2)
                self.assertEqual(server.server_address, server.socket.getsockname())
                self.assertEqual(server.server_port, server.socket.getsockname()[1])

    def test_config_and_security(self):
        for host in ("::1", "0.0.0.0", "localhost"):
            with self.assertRaises(PathSafetyError):
                LauncherServer(host=host)
        self.assertEqual(self.server.server_address, ("127.0.0.1", self.port))
        cfg = self.api("config")
        self.assertEqual({x["id"] for x in cfg["scene_tags"]}, ALLOWED_SCENE_TAGS)
        self.assertEqual({x["id"] for x in cfg["style_tags"]}, ALLOWED_STYLE_TAGS)
        self.assertEqual(len(cfg["neg_categories"]), 10)
        self.assertEqual(set(cfg["consent_tiers"]), ALLOWED_CONSENT_TIERS)
        self.assertEqual(set(cfg["raw_extensions"]), RAW_EXTENSIONS)
        self.assertEqual((cfg["default_max_edge"], cfg["default_raw_min_long_edge"]), (2048, 1280))
        self.assertIsInstance(cfg["native_picker_available"], bool)
        self.assertIsNone(cfg["studio_url"])
        for headers in ([], [("X-OFAF-Token", "wrong")], self.auth * 2):
            self.api("config", status=401, headers=headers)
            self.api("shutdown?token=" + self.server.token, {}, 401, headers)
        for extra in [("Host", "example.org"), ("Origin", "https://example.org"),
                      ("Referer", f"http://127.0.0.1:{self.port}@example.org/")]:
            self.api("ingest-and-open", self.data, 403, self.auth + [extra])
        self.assertFalse(self.batch.exists())
        for suffix in ("", "?token=wrong"):
            self.assertEqual(request(self.port, "/" + suffix, headers=self.auth)[0], 401)
        code, headers, page = request(self.port, "/?token=" + self.server.token)
        self.assertEqual(code, 200)
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        self.assertEqual(page, (ASSETS / "launcher_ui.html").read_bytes())
        self.assertNotIn(self.server.token.encode(), page)
        for path in ("/images/private-name.png", "/thumbs/private-name.png", "/originals/private-name.png"):
            self.assertEqual(request(self.port, path, headers=self.auth)[0], 404)

    def test_inspect_folder_only_aggregates(self):
        folder = self.source / "images"
        nested = folder / "nested"
        nested.mkdir(parents=True)
        for file in (folder / "private.NEF", nested / "secret.nef", nested / "name.ARW",
                     folder / "hidden.JPG", nested / "nested.jsonl", self.source / "raw_manifest.jsonl"):
            file.write_bytes(b"do-not-return")
        result = self.api("inspect-folder", {"path": str(self.source)})
        self.assertEqual(result["standard_image_count"], 2)
        self.assertEqual(result["raw_image_count"], 3)
        self.assertEqual(result["raw_by_ext"], {".nef": 2, ".arw": 1})
        self.assertEqual(result["subfolders"], [{"name": "images", "standard_count": 1, "raw_count": 3}])
        self.assertTrue(result["has_images_subdir"])
        self.assertEqual(result["detected_manifests"], ["raw_manifest.jsonl"])
        self.assertNotRegex(str(result), "private|hidden|secret|do-not-return|nested")
        self.assertFalse(self.api("inspect-folder", {"path": str(self.batch)})["exists"])
        self.assertFalse(self.api("inspect-folder", {"path": str(self.model)})["is_dir"])
        with patch("openfurryaf_data.launcher_server._SCAN_LIMIT", 2):
            self.assertTrue(self.api("inspect-folder", {"path": str(self.source)})["truncated"])

    def test_native_dialog_is_post_only_and_destroyed(self):
        tk = MagicMock()
        with patch.dict(sys.modules, {"tkinter": tk, "tkinter.filedialog": tk.filedialog}):
            self.api("pick-path", status=404)
            self.api("pick-path", {"kind": "dir"}, 401, [])
            self.api("pick-path", {"kind": "other"}, 400)
            tk.Tk.assert_not_called()
            tk.filedialog.askdirectory.return_value = str(self.source)
            self.assertEqual(self.api("pick-path", {"kind": "dir", "title": "选择目录",
                                                   "initial_dir": str(self.root)})["path"], str(self.source))
            root = tk.Tk.return_value
            root.withdraw.assert_called_once()
            root.attributes.assert_called_once_with("-topmost", True)
            root.destroy.assert_called_once()
            tk.filedialog.askopenfilename.return_value = ""
            self.assertEqual(self.api("pick-path", {"kind": "file"}),
                             {"ok": True, "cancelled": True, "path": None})
            tk.filedialog.askopenfilename.side_effect = RuntimeError("no display")
            self.assertEqual(self.api("pick-path", {"kind": "file"})["error_code"], "PICKER_UNAVAILABLE")
            self.assertEqual(root.destroy.call_count, 3)

    def test_consent_and_validation_before_publication(self):
        missing = self.data.copy()
        del missing["consent_tier"]
        for data in [missing, dict(missing, consent_tier="L3"), dict(missing, consent_tier=[])]:
            self.assertEqual(self.api("ingest-and-open", data, 400)["error_code"], ConsentError.error_code)
        for invalid in (dict(model_labels=self.overlay * 9), dict(model_labels=["x"]), dict(model_labels=[42]),
                        dict(include_raw="true"), dict(raw_min_long_edge=True), dict(max_edge=2561),
                        dict(scene_tags=[]), dict(open_studio=1), dict(input_dir=42), dict(with_labels_path=False)):
            self.api("ingest-and-open", self.data | invalid, 400)
        self.assertFalse(self.batch.exists())
        self.assertIsNone(self.server._studio_server)

    def test_ingest_open_with_overlay_and_shutdown(self):
        data = self.api("ingest-and-open", dict(self.data, include_raw=True, raw_min_long_edge=1280,
                                                model_labels=self.overlay))
        self.assertEqual(data["ingest_result"]["ingested_count"], 1)
        self.assertEqual(data["ingest_result"]["raw_extracted_count"], 0)
        self.assertEqual(data["studio_url"], self.api("config")["studio_url"])
        state = self.child_state(data)
        self.assertEqual(state["records"][0]["consent_tier"], "L1_dual_consent")
        layer, = state["model_overlays"]
        self.assertEqual(layer["name"], "Model A")
        self.assertEqual(layer["by_image"][self.key][0]["category"], "head")
        thread, child = self.server._studio_thread, self.server._studio_server
        self.api("shutdown", {})
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())
        self.assertFalse(thread.is_alive())
        self.assertEqual(child.fileno(), -1)
        self.assertIsNone(self.server._studio_server)

    def test_gui_prelabels_and_cli_raw_summary(self):
        labels = self.root / "labels"
        labels.mkdir()
        (labels / "private-name.txt").write_bytes(b"0 .5 .5 .25 .4\n")
        classes = labels / "classes.txt"
        classes.write_bytes(b"head\n")
        opened = self.api("ingest-and-open", dict(self.data, with_labels_path=str(labels), label_format="yolo",
                                                  classes_path=str(classes), labels_oriented_as="raw"))
        record, = self.child_state(opened)["records"]
        self.assertEqual(record["review_status"], "draft_auto")
        self.assertEqual(record["annotations"][0]["category"], "head")

        preview = io.BytesIO()
        Image.new("RGB", (1600, 960), "gray").save(preview, "JPEG")
        (self.source / "private.cr3").write_bytes(b"synthetic" + preview.getvalue())
        cli = ["ingest", "--input", str(self.source), "--out", str(self.root / "cli"),
               "--shoot-id", self.data["shoot_id"], "--consent", self.data["consent_tier"],
               "--scene", "outdoor_natural", "--include-raw", "--raw-min-long-edge", "1500"]
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            self.assertEqual(main(cli), 0)
            self.assertIn("RAW 提取 1 张", out.getvalue())
            self.assertIn("黑白预览", out.getvalue())
        data = self.api("ingest-and-open", dict(self.data, include_raw=True, output_dir=str(self.root / "raw"),
                                                open_studio=False, raw_min_long_edge=1601))
        self.assertEqual(data["ingest_result"]["raw_extracted_count"], 0)
        self.assertEqual(len(data["ingest_result"]["rejected"]), 1)

    def test_open_folder_and_manifest_replaces_previous_child(self):
        stray = self.root / "nonempty"
        stray.mkdir()
        (stray / "stray.jpg").write_bytes(b"keep")
        self.assertEqual(self.api("ingest-and-open", dict(self.data, output_dir=str(stray)), 400)["error_code"],
                         PathSafetyError.error_code)
        data = self.api("ingest-and-open", dict(self.data, open_studio=False, consent_tier="L2_public_scrubbed"))
        self.assertIsNone(data["studio_url"])
        manifest = self.batch / "raw_manifest.jsonl"
        self.api("ingest-and-open", self.data, 400)
        opened = self.api("open-studio", {"path": str(self.batch), "model_labels": self.overlay})
        self.assertEqual(opened["manifest_path"], str(manifest))
        self.assertEqual(self.child_state(opened)["model_overlays"][0]["name"], "Model A")
        child, thread = self.server._studio_server, self.server._studio_thread
        hints = self.root / "qc.jsonl"
        hints.write_text(json.dumps({"image_id": self.key, "hint_type": "missing_head", "message": "复核"}) + "\n",
                         encoding="utf-8")
        reopened = self.api("open-studio", {"manifest_path": str(manifest), "images_dir": str(self.batch / "images"),
                                            "model_labels": self.overlay, "qc_hints": str(hints)})
        self.assertFalse(thread.is_alive())
        self.assertEqual(child.fileno(), -1)
        state = self.child_state(reopened)
        self.assertEqual([layer["name"] for layer in state["model_overlays"]], ["Model A", "质检提示"])
        labeled = self.batch / "labeled_manifest.jsonl"
        shutil.copyfile(manifest, labeled)
        self.assertEqual(self.api("open-studio", {"manifest_path": str(self.batch)})["manifest_path"], str(labeled))
        thread = self.server._studio_thread
        self.stop()
        self.assertFalse(thread.is_alive())

    def test_published_batch_recoverable_after_overlay_mismatch(self):
        self.model.write_text('{"image_id":"other","annotations":[]}\n', encoding="utf-8")
        data = self.api("ingest-and-open", dict(self.data, model_labels=self.overlay), 400)
        self.assertEqual(data["error_code"], "STUDIO_OPEN_FAILED")
        self.child_state(self.api("open-studio", {"path": data["ingest_result"]["manifest_path"]}))

    def test_gui_help_and_browser_opt_in(self):
        out = subprocess.run([sys.executable, "-B", "-m", "openfurryaf_data", "gui", "--help"],
                             capture_output=True, timeout=10, check=True)
        for flag in (b"--host", b"--port", b"--open", b"--no-open"):
            self.assertIn(flag, out.stdout)
        self.assertNotIn(b"--manifest", out.stdout)
        for flags in ([], ["--no-open"], ["--open"]):
            with patch.object(LauncherServer, "serve_forever"), patch("webbrowser.open") as launch, \
                    patch("sys.stdout", new_callable=io.StringIO) as stream:
                self.assertEqual(main(["gui", "--json", *flags]), 0)
                url = json.loads(stream.getvalue())["url"]
                self.assertRegex(url, r"^http://127\.0\.0\.1:\d+/\?token=\S+$")
                if flags == ["--open"]:
                    launch.assert_called_once_with(url)
                else:
                    launch.assert_not_called()

    @unittest.skipUnless(shutil.which("node"), "Node is optional")
    def test_launcher_preset_and_authenticated_studio_handoff(self):
        node = shutil.which("node")
        if subprocess.check_output([node, "-p", "typeof fetch"], timeout=10).strip() != b"function":
            self.skipTest("Node lacks built-in fetch")
        page = (ASSETS / "launcher_ui.html").read_text(encoding="utf-8")
        script, = re.findall(r"<script>(.*?)</script>", page, re.S)
        dom = r"""
const check = require("node:assert/strict"), location = new URL(process.env.LAUNCHER_URL);
const history = {replaceState(){location.search="";}}, launched = [], assigned = [];
location.assign=url=>assigned.push(url);
const listeners={}, window = {location,open(url){launched.push(url);},addEventListener(k,h){listeners[k]=h;}}, confirm = ()=>true;
const fetch = (path,opts)=>global.fetch(new URL(path,location),opts);
const storage = new Map();
const localStorage = {getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)};
class Element {
  constructor(){this.children=[]; this.dataset={}; this.value="";}
  setAttribute(k,v){this[k]=v;}
  getAttribute(k){return this[k];}
  removeAttribute(k){delete this[k];}
  append(...els){this.children.push(...els);}
  replaceChildren(...els){this.children=els;}
  querySelectorAll(){return this.children.filter(el=>el["aria-pressed"]==="true");}
  checkValidity(){return true;}
  showModal(){this.open=true;}
  close(){this.open=false;}
  addEventListener(){}
}
const elements = new Map(), document = {
  createDocumentFragment:()=>new Element(),createElement:()=>new Element(),querySelectorAll:()=>[],
  getElementById(id){if(!elements.has(id)) elements.set(id,new Element()); return elements.get(id);}
};
for(const [group,values] of [["tiers",["L1_dual_consent","L2_public_scrubbed"]],["sample",["positive","hard_negative"]]]){
  for(const value of values){
    const b = value==="positive" ? document.getElementById("positive") : new Element();
    b.dataset.value=value;
    b.setAttribute("aria-pressed",String(value==="positive" || value==="L1_dual_consent"));
    document.getElementById(group).append(b);
  }
}
"""
        actions = r"""
(async()=>{
  for(let i=0;i<500 && !$("negatives").children.length;i++) await new Promise(r=>setTimeout(r,10));
  // First visit auto-opens the 4-step spotlight tour.
  check.equal(guideOpen,true);
  check.equal($("tourLayer").hidden,false);
  check.equal($("guideCounter").textContent,"1 / 4");
  $("guideNext").onclick(); check.equal($("guideCounter").textContent,"2 / 4");
  $("guideNext").onclick(); check.equal($("guideCounter").textContent,"3 / 4");
  $("guideNext").onclick(); check.equal($("guideCounter").textContent,"4 / 4");
  check.equal($("guideNext").textContent,"知道了，开始！");
  $("guideMute").checked=true;
  $("guideNext").onclick();
  check.equal(guideOpen,false);
  check.equal($("tourLayer").hidden,true);
  check.equal(storage.get("ofaf_launcher_guide_v1"),"done");
  $("guideBtn").onclick(); check.equal(guideOpen,true);
  $("guideSkip").onclick(); check.equal(guideOpen,false);
  check.equal(location.search,"");
  check.equal(preset,"furry"); check.equal($("positive").textContent,"正样本");
  const chip=(id,value)=>$(id).children.find(b=>b.dataset.value===value);
  const kig=chip("styles","kig"), human=chip("negatives","human_or_cosplayer");
  check.equal(kig.textContent,"Kig 面具风");
  check.equal(human.textContent,"真人/漫展路人/非兽装Coser");
  $("sample").children[1].onclick(); human.onclick(); kig.onclick();
  $("settings").onclick(); check.ok($("settingsDialog").open);
  $("presetKiger").onclick(); $("settingsClose").onclick();
  check.equal(storage.get("ofaf_domain_preset"),"kiger");
  check.ok(!$("presetBadge").hidden); check.ok($("presetInfo").hidden);
  check.equal($("positive").textContent,"正样本（Kiger）");
  check.equal(kig.textContent,"Kiger");
  check.equal(human.textContent,"真人 / 真人 Coser（禁混入）");
  check.equal(human.title,"漫展路人、彩色假发/头饰/天使翼 Coser");
  check.equal($("negatives").children.length,10);
  check.equal(chip("negatives","real_dog").textContent,"纯真狗");
  check.deepEqual(selected("tiers"),["L1_dual_consent"]);
  check.ok(/^shoot_[a-z0-9]{6,32}$/.test($("shootId").value));
  check.deepEqual(selected("scenes"),["convention_indoor"]);
  check.deepEqual(selected("styles"),["kig"]);
  check.deepEqual(selected("negatives"),["human_or_cosplayer"]);
  $("inputDir").value=process.env.INPUT_DIR; $("inputDir").oninput();
  check.ok($("outputDir").value.startsWith(process.env.INPUT_DIR+"_ofaf_"));
  check.deepEqual(selected("tiers"),["L1_dual_consent"]);
  $("outputDir").value=process.env.OUTPUT_DIR;
  $("shootId").value="shoot_demo01"; $("maxEdge").value="2048"; $("orientation").value="transposed";
  check.equal(missing(),"");
  const scene=chip("scenes","convention_indoor");
  scene.onclick();
  check.match(missing(),/场景/);
  check.ok($("run").disabled);
  check.equal($("sceneSummary").children[1].className,"warning");
  $("presetFurry").onclick(); $("presetKiger").onclick();
  check.deepEqual(selected("scenes"),[]);
  scene.onclick();
  check.ok($("sceneSummary").children[1].textContent.includes(scene.textContent));
  check.equal(missing(),"");
  $("pickerSubfolders").checked=true; $("lightbox").hidden=true;
  await $("openPicker").onclick();
  check.equal(pickerPageData.total,1);
  for (const target of [{tagName:"INPUT"},{tagName:"TEXTAREA"},{tagName:"SELECT"},{isContentEditable:true}]) {
    listeners.keydown({key:"p",target,preventDefault(){check.fail("typing intercepted");}});
  }
  listeners.keydown({key:"p",target:{},ctrlKey:true,preventDefault(){check.fail("shortcut intercepted");}});
  check.equal(pickerMarks.size,0);
  const originalApi=api;
  const queued=[];
  api=(_,body)=>new Promise(resolve=>queued.push({resolve,body}));
  const first=loadPickerPage();
  pickerMarks.set(0,"maybe");
  pickerFilterMode="maybe";
  const second=loadPickerPage();
  check.deepEqual(queued[1].body.filter_ids,[0]);
  queued[1].resolve({session_id:pickerSession.session_id,page:1,total_pages:1,total:1,items:[{id:0,name:"a"}],matched_ids:[0]});
  await second;
  queued[0].resolve({session_id:pickerSession.session_id,page:2,total:99});
  await first;
  check.equal(pickerPageData.total,1);
  api=originalApi;
  await $("pickerSelectAll").onclick();
  check.equal(pickerPageData.total,0);
  check.ok($("pickerNext").disabled && $("pickerPrev").disabled);
  check.deepEqual(pickerKeepIds(),[0]);
  $("pickerConfirm").onclick();
  check.deepEqual(payload().selected_item_ids,[0]);
  await $("openPicker").onclick();
  check.deepEqual(pickerKeepIds(),[0]);
  $("pickerClose").onclick();
  api=async()=>({cancelling:false});
  await $("cancelRun").onclick();
  check.equal($("cancelRun").disabled,false);
  api=originalApi;
  async function openAndVerify(){
    const count=launched.length;
    await $("run").onclick();
    check.equal(launched.length,count+1,$("status").textContent);
    const url = new URL(launched.at(-1));
    check.equal(url.searchParams.get("preset"),"kiger");
    check.ok(url.searchParams.get("token"));
    check.equal($("openStudio").href,url.href);
    check.equal($("openStudio").className,"primary");
    check.equal($("run").className,"outline");
    check.equal($("direct").textContent,url.href);
    const response = await fetch(url);
    check.equal(response.status,200);
    check.match(await response.text(),/OpenFurryAF Studio/);
  }
  await openAndVerify();
  $("existing").onclick(); $("manifest").value=process.env.OUTPUT_DIR;
  await openAndVerify();
  $("settings").onclick(); $("presetFurry").onclick(); $("settingsClose").onclick();
  check.equal(new URL($("direct").href).searchParams.get("preset"),"furry");
  check.equal(kig.textContent,"Kig 面具风"); check.equal(human.textContent,"真人/漫展路人/非兽装Coser");
  check.equal(storage.get("ofaf_domain_preset"),"furry");
  cfg.desktop_mode=true;
  await $("run").onclick();
  check.equal(launched.length,2);
  check.deepEqual(assigned,[$("openStudio").href]);
  check.equal($("openStudio").target,undefined);
  check.ok($("direct").hidden);
  check.equal($("direct").href,undefined);
  check.equal($("direct").textContent,"");
  check.equal((await fetch(assigned[0])).status,200);
  check.throws(()=>studio("https://example.invalid/"));
  localStorage.getItem=localStorage.setItem=()=>{throw Error("restricted");};
  check.equal(storedPreset(),"furry"); $("presetKiger").onclick(); check.equal(preset,"kiger");
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
        run = subprocess.run([node, "-"], input=(dom + script + actions).encode(), capture_output=True, timeout=25,
                             env=dict(os.environ, LAUNCHER_URL=self.server.url, INPUT_DIR=str(self.source),
                                      OUTPUT_DIR=str(self.batch)))
        self.assertEqual(run.returncode, 0, run.stderr.decode("utf-8", "replace"))
        row = json.loads((self.batch / "raw_manifest.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(row["sample_type"], "hard_negative")
        self.assertEqual(row["neg_category"], "human_or_cosplayer")
        self.assertEqual(row["style_tags"], ["kig"])
        self.assertNotIn("preset", row)

    def test_ui_offline_and_javascript(self):
        for name in ("launcher_ui.html", "studio_ui.html"):
            page = (ASSETS / name).read_bytes()
            self.assertNotRegex(page, rb"(?i)https?://|innerHTML|outerHTML|\beval\s*\(")
            scripts = re.findall(rb"<script>(.*?)</script>", page, re.S)
            self.assertTrue(scripts)
            if node := shutil.which("node"):
                for script in scripts:
                    result = subprocess.run([node, "--check"], input=script, capture_output=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))

    def test_picker_index_pages_thumbs_cache_auto_subdir_and_selected_ingest(self):
        sub_a = self.source / "day1_stage"
        sub_b = self.source / "day2_outdoor"
        sub_a.mkdir()
        sub_b.mkdir()
        for name, color in (("a1.jpg", "red"), ("a2.jpg", "green")):
            Image.new("RGB", (900, 600), color).save(sub_a / name, "JPEG", quality=90)
        Image.new("RGB", (800, 1000), "blue").save(sub_b / "b1.jpg", "JPEG", quality=90)

        cache_dir = self.root / "local_thumb_cache"
        self.server._thumb_cache_dir = cache_dir

        idx = self.api("picker/index", {"path": str(self.source), "include_raw": True})
        self.assertEqual(idx["total_count"], 4)
        self.assertEqual(len(idx["item_folder_idx"]), 4)
        sid = idx["session_id"]

        page_a = self.api("picker/page", {"session_id": sid, "folder": "day1_stage", "page": 1, "page_size": 10})
        self.assertEqual(page_a["total"], 2)
        self.assertEqual(len(page_a["matched_ids"]), 2)
        picked_ids = [page_a["items"][0]["id"], page_a["items"][1]["id"]]

        # Thumbnail requires token and populates isolated local cache (outside batch dir)
        self.assertEqual(request(self.port, f"/thumbs/picker/{sid}/{picked_ids[0]}")[0], 401)
        code, meta, jpg = request(self.port, f"/thumbs/picker/{sid}/{picked_ids[0]}?token={self.server.token}")
        self.assertEqual(code, 200)
        self.assertEqual(meta["Content-Type"], "image/jpeg")
        with Image.open(io.BytesIO(jpg)) as th:
            self.assertLessEqual(max(th.size), 360)
        self.assertTrue(list(cache_dir.rglob("*.jpg")))

        # Preview endpoint returns higher-res preview
        code_p, _, jpg_p = request(self.port, f"/thumbs/preview/{sid}/{picked_ids[0]}?token={self.server.token}")
        self.assertEqual(code_p, 200)
        self.assertGreaterEqual(len(jpg_p), 500)

        # Clear cache leaves originals untouched
        cleared = self.api("picker/clear-cache", {})
        self.assertGreaterEqual(cleared["removed_files"], 1)
        self.assertTrue((sub_a / "a1.jpg").is_file())

        # Non-empty parent folder works seamlessly with auto_subdir=True and selected_item_ids
        parent_out = self.root / "existing_parent"
        parent_out.mkdir()
        (parent_out / "keep_old.txt").write_text("existing", encoding="utf-8")
        res = self.api("ingest-and-open", dict(
            self.data,
            output_dir=str(parent_out),
            shoot_id="shoot_pick01",
            auto_subdir=True,
            workers=2,
            picker_session_id=sid,
            selected_item_ids=picked_ids,
            open_studio=False,
        ))
        self.assertEqual(res["ingest_result"]["ingested_count"], 2)
        self.assertTrue((parent_out / "batch_shoot_pick01" / "raw_manifest.jsonl").is_file())
        self.assertTrue((parent_out / "keep_old.txt").is_file())

        # Idle ingest-status and cancel return clean JSON
        st = self.api("ingest-status")
        self.assertFalse(st["active"])
        self.assertFalse(self.api("ingest-cancel", {})["cancelling"])

    def test_marks_filtered_across_16000_items_before_paging(self):
        sub = self.source / "day" / "sub"
        sub.mkdir(parents=True)
        (sub / "one.nef").touch()
        session = PickerSession(self.source, cache_dir=self.root / "cache")
        self.assertEqual([f["total_count"] for f in session.folders], [2, 1, 1])
        raw = next(item for item in session.items if item.is_raw)
        session.items = [replace(raw, item_id=i) for i in range(16000)]
        self.server._picker = session
        ids = [*range(81), 15999]
        query = dict(session_id=session.session_id, folder="day", filter_ids=ids, page=3, page_size=80)
        page = self.api("picker/page", query)
        self.assertEqual((page["total"], page["total_pages"], page["page"]), (82, 2, 2))
        self.assertEqual([i["id"] for i in page["items"]], [80, 15999])
        self.assertEqual(page["matched_ids"], ids)
        for override in (dict(filter_ids=[]), dict(kind="standard"), dict(include_subfolders=False)):
            self.assertEqual(self.api("picker/page", query | override)["total"], 0)
        for override in (dict(filter_ids=[True]), dict(filter_ids=[16000]), dict(session_id=None)):
            self.api("picker/page", query | override, 400)

    def test_cache_prune_clear_and_stale_sources(self):
        cache = self.root / "thumbs"
        session = PickerSession(self.source, cache_dir=cache)
        other = PickerSession(self.source, cache_dir=cache)
        album = cache / "aa"
        album.mkdir(parents=True)
        unrelated = [cache / "original.jpg", album / "extra.jpg", album / ("b" * 40 + ".jpg")]
        for path in unrelated:
            path.write_bytes(b"preserved")
        with ThreadPoolExecutor(max_workers=8) as pool:
            thumbs = list(pool.map(lambda i: (session if i % 2 else other).get_thumbnail_bytes(0), range(12)))
        self.assertEqual(len(set(thumbs)), 1)
        self.assertEqual(clear_thumb_cache(cache)["removed_files"], 1)
        with patch("openfurryaf_data.picker._PRUNE_INTERVAL", 1), patch("openfurryaf_data.picker._MAX_CACHE_BYTES", 1):
            session.get_thumbnail_bytes(0)
        self.assertEqual(clear_thumb_cache(cache)["removed_files"], 0)
        for path in unrelated:
            self.assertEqual(path.read_bytes(), b"preserved")
        with patch("openfurryaf_data.picker.extract_fast_thumbnail",
                   side_effect=lambda *a, **kw: clear_thumb_cache(cache) and thumbs[0]):
            other.get_thumbnail_bytes(0)
        self.assertEqual(clear_thumb_cache(cache)["removed_files"], 0)
        session.items[0].abs_path.write_bytes(b"changed")
        with self.assertRaises(PathSafetyError):
            session.resolve_selected_paths([0])
        with self.assertRaises(PathSafetyError):
            session.get_thumbnail_bytes(0)

    def test_launcher_cancel_busy_recovery_and_picker_validation(self):
        indexed = self.api("picker/index", {"path": str(self.source)})
        sid = indexed["session_id"]
        self.assertEqual(request(self.port, f"/thumbs/preview/{sid}/0")[0], 401)
        self.assertEqual(request(self.port, f"/thumbs/preview/{sid}/9999999", headers=self.auth)[0], 404)
        for bad in ({"auto_subdir": True, "shoot_id": "invalid"}, {"selected_item_ids": [0]},
                    {"picker_session_id": sid}, {"picker_session_id": "stale", "selected_item_ids": [0]}):
            self.api("ingest-and-open", self.data | bad, 400)
        started = threading.Event()

        def paused(*args, **kw):
            started.set()
            if not kw["cancel_event"].wait(5):
                raise AssertionError("missing cancel")
            raise OfaError("cancel", error_code="INGEST_CANCELLED")

        with patch("openfurryaf_data.launcher_server.ingest_shoot", side_effect=paused), ThreadPoolExecutor(1) as pool:
            run = pool.submit(self.server.open_batch, self.data, ingest=True)
            self.assertTrue(started.wait(5))
            for ingest in (True, False):
                with self.assertRaises(OfaError) as busy:
                    self.server.open_batch(self.data, ingest=ingest)
                self.assertEqual(busy.exception.error_code, "INGEST_BUSY")
            self.assertTrue(self.api("ingest-cancel", {})["cancelling"])
            with self.assertRaises(OfaError):
                run.result(timeout=5)
        self.assertFalse(self.server.ingest_status()["active"])
        self.assertFalse(self.batch.exists())
        self.api("ingest-and-open", self.data | {"open_studio": False})

    def test_slow_index_does_not_replace_newer_picker(self):
        first_started = threading.Event()
        resume = threading.Event()

        def scan(root, **options):
            if options["include_raw"]:
                first_started.set()
                if not resume.wait(5):
                    raise AssertionError("new scan timed out")
            return PickerSession(root, **options)

        params = {"path": str(self.source)}
        with patch("openfurryaf_data.launcher_server.PickerSession", side_effect=scan), ThreadPoolExecutor(1) as pool:
            slow = pool.submit(self.server.picker_index, params)
            self.assertTrue(first_started.wait(5))
            latest = self.server.picker_index(params | {"include_raw": False})
            resume.set()
            with self.assertRaises(SchemaValidationError):
                slow.result(timeout=5)
        self.assertEqual(self.server.picker_page({"session_id": latest["session_id"]})["total"], 1)

    def test_desktop_cli_validation_and_json(self):
        for args, error in ((["--host", "localhost"], "PATH_UNSAFE"),
                            (["--port", "-1"], "INVALID_ARGUMENT"),
                            (["--port", "65536"], "INVALID_ARGUMENT"),
                            (["--port", "invalid"], "INVALID_ARGUMENT"),
                            ([], "DESKTOP_RUNTIME_MISSING")):
            with self.subTest(args=args), patch.dict(sys.modules, webview=None), \
                    patch("sys.stdout", new_callable=io.StringIO) as out:
                code = main(["desktop", "--json", *args])
                data = json.loads(out.getvalue())
                self.assertEqual((code, data["error_code"]), (data["exit_code"], error))
        with patch("openfurryaf_data.desktop.launch_desktop", return_value=0), \
                patch("sys.stdout", new_callable=io.StringIO) as out:
            self.assertEqual(main(["--json", "desktop"]), 0)
            self.assertEqual(json.loads(out.getvalue()), {"desktop_mode": True, "ok": True, "exit_code": 0})

    def test_desktop_dialog_paths_cancel_and_shutdown_race(self):
        from openfurryaf_data.desktop import _choose_path, _resolve_initial_dir

        self.assertEqual(_resolve_initial_dir(None), "")
        self.assertEqual(_resolve_initial_dir(self.source), str(self.source.resolve()))
        self.assertEqual(_resolve_initial_dir(self.model), str(self.root.resolve()))
        self.assertEqual(_resolve_initial_dir(self.batch / "missing"), "")
        self.assertEqual(_resolve_initial_dir(Path(".")), str(Path.cwd().resolve()))
        with patch.object(Path, "is_symlink", return_value=True):
            self.assertEqual(_resolve_initial_dir(self.source), "")
        win = MagicMock(native=None)
        for result in (None, (), [], "", (str(self.source),), str(self.source)):
            win.create_file_dialog.return_value = result
            self.assertEqual(_choose_path(win, 1, ""), str(self.source) if result else None)
        win.create_file_dialog.side_effect = RuntimeError("dialog failed")
        self.server._dialog_handler = lambda *_: _choose_path(win, 1, "")
        body = {"kind": "dir"}
        self.assertEqual(self.api("pick-path", body)["error_code"], "PICKER_UNAVAILABLE")
        entered, release = threading.Event(), threading.Event()

        def pause(*_):
            entered.set()
            release.wait(5)

        self.server._dialog_handler = pause
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self.api, "pick-path", body)
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(self.api("pick-path", body, 400)["error_code"], "PICKER_BUSY")
                self.assertEqual(self.api("shutdown", {}, 400)["error_code"], "LAUNCHER_BUSY")
            finally:
                release.set()
            self.assertTrue(pending.result(timeout=5)["cancelled"])
        self.assertTrue(self.api("shutdown", {})["ok"])

    def test_shutdown_cancels_and_waits_for_active_ingest(self):
        entered, cancelled, release = threading.Event(), threading.Event(), threading.Event()
        done = threading.Event()
        self.server._on_shutdown = done.set

        def pause(*args, **kwargs):
            entered.set()
            if kwargs["cancel_event"].wait(5):
                cancelled.set()
            release.wait(5)
            raise OfaError("cancel", error_code="INGEST_CANCELLED")

        with patch("openfurryaf_data.launcher_server.ingest_shoot", side_effect=pause), ThreadPoolExecutor(2) as pool:
            ingest = pool.submit(self.api, "ingest-and-open", self.data, 400)
            self.assertTrue(entered.wait(5))
            stop = pool.submit(self.api, "shutdown", {})
            try:
                self.assertTrue(cancelled.wait(5))
                self.assertFalse(stop.done())
                self.assertFalse(done.is_set())
                self.assertEqual(self.api("shutdown", {}, 400)["error_code"], "LAUNCHER_BUSY")
            finally:
                release.set()
            self.assertEqual(ingest.result(timeout=5)["error_code"], "INGEST_CANCELLED")
            self.assertTrue(stop.result(timeout=5)["ok"])
            self.assertTrue(done.wait(5))

    def test_desktop_mode_dialog_handoff_and_shutdown(self):
        picked = []
        closed_event = threading.Event()

        def fake_dialog(kind, title, initial):
            picked.append((kind, title, initial))
            return str(self.source)

        with LauncherServer(desktop_mode=True, dialog_handler=fake_dialog, on_shutdown=closed_event.set) as desk:
            thread = threading.Thread(target=desk.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            try:
                auth = [("X-OFAF-Token", desk.token)]
                code, _, raw = request(desk.server_port, "/api/config", headers=auth)
                cfg = json.loads(raw)
                self.assertEqual(code, 200)
                self.assertTrue(cfg["desktop_mode"])
                self.assertTrue(cfg["native_picker_available"])

                code, _, raw = request(
                    desk.server_port,
                    "/api/pick-path",
                    {"kind": "dir", "title": "选择原片", "initial_dir": str(self.source)},
                    headers=auth,
                )
                res = json.loads(raw)
                self.assertEqual(code, 200)
                self.assertFalse(res["cancelled"])
                self.assertEqual(res["path"], str(self.source))
                self.assertEqual(picked[0][0], "dir")

                desk_batch = self.root / "desk_batch"
                code, _, raw = request(
                    desk.server_port,
                    "/api/ingest-and-open",
                    self.data | {"output_dir": str(desk_batch), "open_studio": True},
                    headers=auth,
                )
                opened = json.loads(raw)
                self.assertEqual(code, 200)
                studio_url = urlsplit(opened["studio_url"])
                studio_token = parse_qs(studio_url.query)["token"][0]
                code, _, raw = request(studio_url.port, "/api/state", headers=[("X-OFAF-Token", studio_token)])
                st = json.loads(raw)
                self.assertEqual(code, 200)
                self.assertTrue(st["desktop_mode"])
                self.assertEqual(st["launcher_url"], desk.url)

                desk._can_shutdown = lambda: False
                code, _, raw = request(desk.server_port, "/api/shutdown", {}, headers=auth)
                self.assertEqual((code, json.loads(raw)["error_code"]), (400, "STUDIO_BUSY"))
                self.assertFalse(closed_event.is_set())
                self.assertEqual(desk.config()["studio_url"], opened["studio_url"])
                desk._can_shutdown = lambda: True
                code, _, raw = request(desk.server_port, "/api/shutdown", {}, headers=auth)
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(raw)["ok"])
                self.assertTrue(closed_event.wait(5))
            finally:
                desk.shutdown()
                thread.join(timeout=5)
