"""Film the break viewer frame by frame (docs clip). Needs playwright and ffmpeg.

    python scripts/film_viewer.py --model p2_128k --wall-model h_wall_physics --out outputs/clip.mp4 [--modules node_modules]

First the same shots on three copies (teacher recording, radius rule, RIFT), then RIFT alone,
shot after shot on one wall. The pieces are moved by the page's own rigid-body physics.
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
STEP = """async ([dt, turn]) => {
  const { views, shown, draw, camera, orbit, THREE } = window.rift;
  for (let i = 0; i < 4; i++) shown().forEach(v => v.step(dt / 4));
  const from = camera.position.clone().sub(orbit.target).applyAxisAngle(new THREE.Vector3(0, 1, 0), turn);
  camera.position.copy(orbit.target).add(from); orbit.update(); draw();
}"""
# u, v: where on the object's face (0 to 1); from: +1 shoots from behind towards the camera, -1 away from it.
SHOOT = """async ([u, v, from, recorded]) => {
  const { THREE, shown, shoot, objects } = window.rift, o = objects[document.getElementById("object").value], view = shown()[0];
  const box = new THREE.Box3().setFromObject(view.group), size = box.getSize(new THREE.Vector3());
  const dir = new THREE.Vector3(.1, .03, from).normalize();
  if (recorded !== null) {
    const w = o.toWorld([0, 1, 2].map(k => o.hits[3 * recorded + k] * o.scale + o.offset[k]));
    return shoot(new THREE.Vector3(w[0], w[1] + o.lift, w[2]), dir);
  }
  const at = new THREE.Vector3(box.min.x + u * size.x, box.min.y + v * size.y, from > 0 ? -50 : 50);
  const ray = new THREE.Raycaster(at, new THREE.Vector3(0, 0, from));
  const h = ray.intersectObjects(view.cells.filter(m => view.alive[m.userData.cell]), false)[0];
  if (h) await shoot(h.point.clone(), dir);
}"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="shipped model for the slab")
    parser.add_argument("--wall-model", required=True, help="shipped model trained without walls")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modules", type=Path, help="local node_modules, when the CDN cannot be reached")
    parser.add_argument("--size", default="1280x720")
    parser.add_argument("--quick", action="store_true", help="every 12th frame only, to check the framing")
    args = parser.parse_args()
    width, height = map(int, args.size.split("x"))
    frames = Path(tempfile.mkdtemp())
    count = 0

    def local(route):
        url = route.request.url
        if args.modules and "/npm/" in url:
            path = url.split("/npm/")[1].split("?")[0]
            for name in ("three", "onnxruntime-web", "@dimforge/rapier3d-compat"):
                if path.startswith(name + "@"):
                    path = name + "/" + path[len(name) + 1:].split("/", 1)[1]
            kind = "application/wasm" if path.endswith("wasm") else "text/javascript"
            return route.fulfill(body=(args.modules / path).read_bytes(), headers={"access-control-allow-origin": "*", "content-type": kind})
        return route.abort() if args.modules and url.startswith("http") else route.continue_()

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader", "--allow-file-access-from-files"])
        page = browser.new_page(viewport=dict(width=width, height=height))
        page.on("pageerror", lambda e: print("page error:", e))
        page.route("**/*", local)
        page.goto((ROOT / "outputs/viewer/index.html").as_uri())
        page.wait_for_function("window.riftReady", timeout=120000)
        page.wait_for_timeout(2500)
        page.evaluate("window.riftFilm = true")
        page.add_style_tag(content="""header,#note{display:none!important}.view select{appearance:none;pointer-events:none}.view p{margin-bottom:58px!important}
            #title{position:absolute;inset:auto 0 0 0;background:#ffc61a;color:#1b1a16;padding:9px 18px;font:600 24px/1.2 "Barlow Semi Condensed",sans-serif;z-index:9}""")
        page.evaluate("""() => { const t = document.createElement("div"); t.id = "title"; document.querySelector("main").append(t); }""")

        def scene(title, family, model, model_only, level, turn, shots, seconds, slow=()):
            nonlocal count
            page.evaluate("""([title, family, solo, level, model]) => {
              const { objects, views } = window.rift, $ = id => document.getElementById(id);
              $("title").textContent = title;
              if ($("solo").checked !== solo) $("solo").click();
              $("keep").checked = solo; $("paint").checked = !solo; $("level").value = level;
              ["teacher", "rule", "model:" + model].forEach((c, i) => { views[i].choice = views[i].menu.value = c; });
              $("object").value = objects.findIndex(o => o.family === family); $("object").onchange();
            }""", [title, family, model_only, level, model])
            time, waiting = 0., list(shots)
            while time < seconds:
                if waiting and time >= waiting[0][0]:
                    page.evaluate(SHOOT, waiting.pop(0)[1:])
                pace = .3 if any(a <= time < b for a, b in slow) else 1.
                page.evaluate(STEP, [pace / 30, turn])
                if not args.quick or count % 12 == 0:
                    page.screenshot(path=frames / f"{count // 12 if args.quick else count:05d}.jpg", type="jpeg", quality=93)
                count += 1
                time += 1 / 30
        shown = lambda t, hit: (t, 0, 0, 1, hit)
        # Only show shapes that the network on screen has never been trained on.
        scene("A slab. This RIFT never trained on slabs", "slab", args.model, False, 5, .0016, [shown(.5, 0)], 4.2, [(.5, 1.6)])
        scene("A wall. This RIFT never trained on walls", "wall", args.wall_model, False, 5, -.0016, [shown(.4, 3)], 4.2, [(.4, 1.4)])
        scene("Shot after shot: each hit is a new RIFT prediction on the damaged wall", "wall", args.wall_model, True, 4, .0024,
              [(.5, .25, .45, 1, None), (1.6, .7, .6, 1, None), (2.7, .47, .8, 1, None), (3.8, .85, .3, 1, None),
               (4.9, .5, .3, 1, None), (6., .12, .75, 1, None), (7.1, .65, .35, 1, None)], 10.)
        browser.close()
    rate = "2.5" if args.quick else "30"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", rate, "-i", str(frames / "%05d.jpg"), "-c:v", "libx264",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)], check=True)
    print(f"{count} frames -> {args.out}")


if __name__ == "__main__":
    main()
