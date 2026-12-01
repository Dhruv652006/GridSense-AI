"""Adaptive Three.js 3D Smart Building Digital Twin (Light / Dark / System Blueprint)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st
import streamlit.components.v1 as components

from frontend.theme import get_theme_choice

THREE_JS_PATH = Path(__file__).resolve().parent.parent / "static" / "three.min.js"


@st.cache_resource(show_spinner=False)
def _load_threejs_source() -> str:
    if THREE_JS_PATH.exists():
        return THREE_JS_PATH.read_text(encoding="utf-8")
    return ""


def render_threejs_digital_twin(
    twin_state: Dict[str, Any],
    selected_zone_code: Optional[str] = None,
    sim_result: Optional[Dict[str, Any]] = None,
    solar_pv_kw: float = 0.0,
    height: int = 560,
) -> None:
    """Render interactive Three.js 3D Digital Twin with live theme adaptation."""
    three_src = _load_threejs_source()
    choice = get_theme_choice()
    theme_mode = "light" if choice == "Light Mode" else ("dark" if choice == "Dark Mode" else "system")

    payload = {
        "zones": twin_state.get("zones", []),
        "floors": twin_state.get("floors", [1]),
        "selectedZoneCode": selected_zone_code,
        "buildingStatus": twin_state.get("building_status", "Optimal"),
        "totalKw": twin_state.get("total_kw", 0.0),
        "timestamp": twin_state.get("selected_timestamp", ""),
        "solarPvKw": solar_pv_kw,
        "themeMode": theme_mode,
        "simImpacts": {
            z["code"]: z for z in (sim_result.get("zone_impacts", []) if sim_result else [])
        },
    }
    data_json = json.dumps(payload)

    html_doc = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  :root {{
    --bg: #EEF3F9; --hud: rgba(255,255,255,0.92); --border: #D5E0EE;
    --text: #0F172A; --muted: #475569; --accent: #0284C7; --chip: #F4F7FB;
  }}
  html.dark {{
    --bg: #070B14; --hud: rgba(15,23,42,0.92); --border: #243451;
    --text: #F8FAFC; --muted: #94A3B8; --accent: #00E5FF; --chip: #162136;
  }}
  html, body {{
    margin: 0; padding: 0; width: 100%; height: 100%;
    overflow: hidden; background: var(--bg);
    font-family: 'Inter', -apple-system, sans-serif; color: var(--text);
  }}
  #canvas-wrap {{ position: relative; width: 100%; height: {height}px; border-radius: 10px; overflow: hidden; border: 1px solid var(--border); }}
  #hud-top {{
    position: absolute; top: 12px; left: 12px; z-index: 10;
    display: flex; gap: 6px; flex-wrap: wrap; align-items: center; max-width: 65%;
  }}
  .hud-btn {{
    background: var(--hud); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 5px 10px; font-size: 11.5px; font-weight: 600; cursor: pointer;
    transition: all 0.15s ease; backdrop-filter: blur(6px);
  }}
  .hud-btn:hover, .hud-btn.active {{
    border-color: var(--accent); color: var(--accent);
  }}
  #hud-legend {{
    position: absolute; bottom: 12px; left: 12px; z-index: 10;
    background: var(--hud); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; font-size: 11px; color: var(--muted);
    display: flex; gap: 12px; align-items: center; backdrop-filter: blur(6px);
  }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; }}
  #hud-inspector {{
    position: absolute; top: 12px; right: 12px; width: 265px; z-index: 10;
    background: var(--hud); border: 1px solid var(--border);
    border-left: 3px solid var(--accent); border-radius: 8px; padding: 12px 14px;
    backdrop-filter: blur(10px);
  }}
  .ins-title {{ font-size: 13.5px; font-weight: 700; color: var(--text); }}
  .ins-sub {{ font-size: 11px; color: var(--muted); margin-bottom: 8px; }}
  .ins-row {{ display: flex; justify-content: space-between; font-size: 12px; padding: 2.5px 0; color: var(--text); }}
  .ins-val {{ font-family: 'JetBrains Mono', monospace; color: var(--accent); font-weight: 600; }}
  .eq-chip {{
    display: inline-block; background: var(--chip); border: 1px solid var(--border);
    border-radius: 4px; padding: 2px 6px; font-size: 10px; margin: 3px 3px 0 0; color: var(--text);
  }}
  #hover-tip {{
    position: absolute; pointer-events: none; z-index: 15; display: none;
    background: var(--hud); border: 1px solid var(--accent); border-radius: 6px;
    padding: 5px 9px; font-size: 11px; color: var(--text); white-space: nowrap;
  }}
  #labels-layer {{ position: absolute; inset: 0; pointer-events: none; z-index: 5; overflow: hidden; }}
  .zone-pin {{
    position: absolute; transform: translate(-50%, -50%);
    background: var(--hud); border: 1px solid var(--border);
    border-radius: 4px; padding: 1px 5px; font-size: 10px; font-family: 'JetBrains Mono', monospace;
    color: var(--text); font-weight: 600;
  }}
</style>
</head>
<body>
<div id="canvas-wrap">
  <div id="labels-layer"></div>
  <div id="hover-tip"></div>
  <div id="hud-top">
    <button class="hud-btn active" onclick="setFloorFilter(null, this)">All Floors</button>
    <span id="floor-buttons"></span>
    <button class="hud-btn" id="btn-explode" onclick="toggleExplode(this)">Explode Floors</button>
    <button class="hud-btn" id="btn-mode" onclick="cycleColorMode(this)">Mode: Load %</button>
    <button class="hud-btn" onclick="resetCamera()">Reset View</button>
  </div>
  <div id="hud-inspector">
    <div class="ins-title" id="ins-name">Select a Zone</div>
    <div class="ins-sub" id="ins-sub">Click any 3D zone · Drag to orbit · Scroll to zoom</div>
    <div id="ins-body"></div>
  </div>
  <div id="hud-legend">
    <span><span class="dot" style="background:#059669"></span>Eco (&lt;30%)</span>
    <span><span class="dot" style="background:#0284C7"></span>Nominal (30–72%)</span>
    <span><span class="dot" style="background:#D97706"></span>Elevated (72–88%)</span>
    <span><span class="dot" style="background:#E11D48"></span>Critical (&ge;88%)</span>
    <span style="color:var(--accent);font-weight:600;margin-left:6px;">● Solar PV: {solar_pv_kw:.0f} kW</span>
  </div>
</div>

<script>{three_src}</script>
<script>
const DATA = {data_json};
const isDark = DATA.themeMode === 'dark' || (DATA.themeMode === 'system' && window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
if (isDark) document.documentElement.classList.add('dark');

const wrap = document.getElementById('canvas-wrap');
const labelsLayer = document.getElementById('labels-layer');
const hoverTip = document.getElementById('hover-tip');
const floorButtonsEl = document.getElementById('floor-buttons');

DATA.floors.forEach(f => {{
  const b = document.createElement('button');
  b.className = 'hud-btn';
  b.innerText = 'F' + f;
  b.onclick = () => setFloorFilter(f, b);
  floorButtonsEl.appendChild(b);
}});

const bgHex = isDark ? 0x070B14 : 0xEEF3F9;
const slabHex = isDark ? 0x0F172A : 0xFFFFFF;
const edgeHex = isDark ? 0x243451 : 0x94A3B8;
const gridMainHex = isDark ? 0x243451 : 0xCBD5E1;
const gridSubHex = isDark ? 0x111B2E : 0xE2E8F0;
const accentHex = isDark ? 0x00E5FF : 0x0284C7;

const scene = new THREE.Scene();
scene.background = new THREE.Color(bgHex);
scene.fog = new THREE.FogExp2(bgHex, 0.018);

const camera = new THREE.PerspectiveCamera(42, wrap.clientWidth / {height}, 0.1, 160);
const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
renderer.setSize(wrap.clientWidth, {height});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
wrap.appendChild(renderer.domElement);

const grid = new THREE.GridHelper(22, 22, gridMainHex, gridSubHex);
grid.position.y = -0.18;
scene.add(grid);

const plinth = new THREE.Mesh(
  new THREE.BoxGeometry(8.4, 0.16, 6.6),
  new THREE.MeshPhongMaterial({{ color: slabHex }})
);
plinth.position.y = -0.09;
scene.add(plinth);
scene.add(new THREE.LineSegments(
  new THREE.EdgesGeometry(new THREE.BoxGeometry(8.4, 0.16, 6.6)),
  new THREE.LineBasicMaterial({{ color: accentHex, transparent: true, opacity: 0.55 }})
)).position.y = -0.09;

const bessGroup = new THREE.Group();
const bessBox = new THREE.Mesh(
  new THREE.BoxGeometry(0.95, 0.65, 1.8),
  new THREE.MeshPhongMaterial({{ color: slabHex, emissive: 0x10B981, emissiveIntensity: 0.25 }})
);
bessBox.position.set(-4.95, 0.32, 0);
bessGroup.add(bessBox);
bessGroup.add(new THREE.LineSegments(
  new THREE.EdgesGeometry(new THREE.BoxGeometry(0.95, 0.65, 1.8)),
  new THREE.LineBasicMaterial({{ color: 0x059669 }})
)).position.set(-4.95, 0.32, 0);
scene.add(bessGroup);

scene.add(new THREE.AmbientLight(isDark ? 0x94A3B8 : 0xFFFFFF, isDark ? 0.95 : 1.15));
const dirLight = new THREE.DirectionalLight(accentHex, isDark ? 1.05 : 0.75);
dirLight.position.set(9, 16, 11);
scene.add(dirLight);
const fillLight = new THREE.DirectionalLight(0x10B981, 0.45);
fillLight.position.set(-9, 8, -9);
scene.add(fillLight);

let exploded = false;
let colorMode = 'util';
let selectedCode = DATA.selectedZoneCode || (DATA.zones[0] ? DATA.zones[0].code : null);
const floorSpacing = 1.65;

const zoneMeshes = [];
const floorGroups = {{}};
const animatedFans = [];
const conduitParticles = [];
const zonePins = [];

function getColorForZone(u) {{
  if (colorMode === 'temp') {{
    const t = u.zone.indoor_temp_c || 22.0;
    if (t >= 23.6) return isDark ? 0xFF4D6D : 0xE11D48;
    if (t >= 22.8) return isDark ? 0xF59E0B : 0xD97706;
    if (t >= 21.8) return accentHex;
    return isDark ? 0x10F59E : 0x059669;
  }}
  if (colorMode === 'kw') {{
    const kw = u.displayKw;
    if (kw >= 45) return isDark ? 0xFF4D6D : 0xE11D48;
    if (kw >= 28) return isDark ? 0xF59E0B : 0xD97706;
    if (kw >= 14) return accentHex;
    return isDark ? 0x10F59E : 0x059669;
  }}
  const pct = u.displayUtil;
  if (pct >= 88) return isDark ? 0xFF4D6D : 0xE11D48;
  if (pct >= 72) return isDark ? 0xF59E0B : 0xD97706;
  if (pct >= 30) return accentHex;
  return isDark ? 0x10F59E : 0x059669;
}}

function buildScene() {{
  const maxH = DATA.floors.length * floorSpacing;
  [[-3.35, -2.55], [3.35, -2.55], [-3.35, 2.55], [3.35, 2.55]].forEach(([cx, cz]) => {{
    const colMesh = new THREE.Mesh(
      new THREE.CylinderGeometry(0.06, 0.06, maxH, 10),
      new THREE.MeshPhongMaterial({{ color: edgeHex, emissive: accentHex, emissiveIntensity: 0.15 }})
    );
    colMesh.position.set(cx, maxH / 2, cz);
    scene.add(colMesh);
  }});

  const riser = new THREE.Mesh(
    new THREE.BoxGeometry(0.36, maxH, 0.36),
    new THREE.MeshPhongMaterial({{ color: slabHex, transparent: true, opacity: 0.65 }})
  );
  riser.position.set(0, maxH / 2, 0);
  scene.add(riser);

  for (let p = 0; p < 14; p++) {{
    const pMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.075, 8, 8),
      new THREE.MeshBasicMaterial({{ color: accentHex }})
    );
    pMesh.position.set(0, (p / 14) * maxH, 0);
    pMesh.userData.maxH = maxH;
    scene.add(pMesh);
    conduitParticles.push(pMesh);
  }}

  DATA.floors.forEach(f => {{
    const grp = new THREE.Group();
    grp.userData.floor = f;
    grp.position.y = (f - 1) * floorSpacing;
    const slabGeo = new THREE.BoxGeometry(6.8, 0.08, 5.2);
    grp.add(new THREE.Mesh(slabGeo, new THREE.MeshPhongMaterial({{ color: slabHex, transparent: true, opacity: isDark ? 0.84 : 0.92 }})));
    grp.add(new THREE.LineSegments(new THREE.EdgesGeometry(slabGeo), new THREE.LineBasicMaterial({{ color: edgeHex }})));
    scene.add(grp);
    floorGroups[f] = grp;
  }});

  const topGrp = floorGroups[DATA.floors[DATA.floors.length - 1]];
  if (topGrp) {{
    const pvActive = DATA.solarPvKw > 0;
    for (let i = -2; i <= 0; i++) {{
      const pv = new THREE.Mesh(
        new THREE.BoxGeometry(1.1, 0.05, 1.5),
        new THREE.MeshPhongMaterial({{
          color: pvActive ? 0x10B981 : 0x1E3A5F,
          emissive: pvActive ? 0x10B981 : 0x000000,
          emissiveIntensity: pvActive ? 0.45 : 0.0
        }})
      );
      pv.position.set(i * 1.3 - 0.3, 1.55, -1.2);
      pv.rotation.x = 0.22;
      topGrp.add(pv);
    }}
    [1.3, 2.4].forEach(tx => {{
      const tower = new THREE.Mesh(
        new THREE.CylinderGeometry(0.36, 0.42, 0.55, 14),
        new THREE.MeshPhongMaterial({{ color: isDark ? 0x1E293B : 0x64748B }})
      );
      tower.position.set(tx, 1.65, 1.3);
      topGrp.add(tower);
      const blade = new THREE.Mesh(new THREE.BoxGeometry(0.58, 0.04, 0.1), new THREE.MeshBasicMaterial({{ color: accentHex }}));
      blade.position.set(tx, 1.95, 1.3);
      topGrp.add(blade);
      animatedFans.push(blade);
    }});
  }}

  DATA.zones.forEach(z => {{
    const grp = floorGroups[z.floor_number];
    if (!grp) return;
    const pos = z.position || {{ x: 0, z: 0, w: 2.6, d: 2.0 }};
    const sim = DATA.simImpacts[z.code];
    const displayKw = sim ? sim.simulated_kw : z.current_kw;
    const displayUtil = Math.min(130, (displayKw / Math.max(z.rated_kw, 0.1)) * 100);
    const volH = Math.max(0.45, Math.min(1.25, 0.45 + (displayUtil / 100) * 0.75));

    const uData = {{ zone: z, sim: sim, displayKw: displayKw, displayUtil: displayUtil }};
    const col = getColorForZone(uData);
    uData.baseColor = col;

    const boxGeo = new THREE.BoxGeometry(pos.w, volH, pos.d);
    const mesh = new THREE.Mesh(
      boxGeo,
      new THREE.MeshPhongMaterial({{ color: col, emissive: col, emissiveIntensity: isDark ? 0.22 : 0.08, transparent: true, opacity: isDark ? 0.40 : 0.48 }})
    );
    mesh.position.set(pos.x, volH / 2 + 0.06, pos.z);
    mesh.userData = uData;

    const wire = new THREE.LineSegments(new THREE.EdgesGeometry(boxGeo), new THREE.LineBasicMaterial({{ color: col, transparent: true, opacity: 0.92 }}));
    mesh.add(wire);
    mesh.userData.wire = wire;

    (z.equipment || []).forEach((eq, i) => {{
      const cat = eq.category.toLowerCase();
      const eqGeo = (cat.includes('chiller') || cat.includes('hvac') || cat.includes('cooling'))
        ? new THREE.CylinderGeometry(0.16, 0.16, 0.30, 12)
        : new THREE.BoxGeometry(0.24, 0.30, 0.24);
      const eqMesh = new THREE.Mesh(eqGeo, new THREE.MeshPhongMaterial({{ color: isDark ? 0xF1F5F9 : 0x334155, emissive: col, emissiveIntensity: 0.35 }}));
      eqMesh.position.set((i - 0.5) * 0.65, -volH / 2 + 0.22, 0);
      mesh.add(eqMesh);
    }});

    grp.add(mesh);
    zoneMeshes.push(mesh);

    const pin = document.createElement('div');
    pin.className = 'zone-pin';
    pin.innerText = `F${{z.floor_number}} · ${{displayKw.toFixed(1)}} kW`;
    labelsLayer.appendChild(pin);
    zonePins.push({{ el: pin, mesh: mesh }});
  }});
}}

function updateInspector(zObj) {{
  if (!zObj) return;
  const z = zObj.zone;
  const sim = zObj.sim;
  document.getElementById('ins-name').innerText = z.name;
  document.getElementById('ins-sub').innerText = `Floor ${{z.floor_number}} · ${{z.area_sqm}} m² · ${{DATA.timestamp}}`;
  const eqHtml = (z.equipment || []).map(e => `<span class="eq-chip">${{e.name}} (${{e.current_kw}} kW)</span>`).join('');
  const simRow = sim ? `<div class="ins-row"><span>Simulated Load</span><span class="ins-val">${{sim.simulated_kw}} kW (${{sim.delta_pct > 0 ? '+' : ''}}${{sim.delta_pct}}%)</span></div>` : '';
  document.getElementById('ins-body').innerHTML = `
    <div class="ins-row"><span>Live Load</span><span class="ins-val">${{z.current_kw}} kW</span></div>
    ${{simRow}}
    <div class="ins-row"><span>Rated Capacity</span><span class="ins-val">${{z.rated_kw}} kW</span></div>
    <div class="ins-row"><span>Utilization</span><span class="ins-val">${{zObj.displayUtil.toFixed(1)}}%</span></div>
    <div class="ins-row"><span>Est. Zone Temp</span><span class="ins-val">${{z.indoor_temp_c}} °C</span></div>
    <div style="margin-top:6px;">${{eqHtml}}</div>
  `;
}}

function highlightSelected() {{
  const selWire = isDark ? 0xFFFFFF : 0x0F172A;
  zoneMeshes.forEach(m => {{
    const col = getColorForZone(m.userData);
    m.userData.baseColor = col;
    m.material.color.setHex(col);
    m.material.emissive.setHex(col);
    const isSel = m.userData.zone.code === selectedCode;
    m.material.opacity = isSel ? 0.72 : (isDark ? 0.35 : 0.44);
    m.userData.wire.material.color.setHex(isSel ? selWire : col);
    if (isSel) updateInspector(m.userData);
  }});
}}

window.cycleColorMode = function(btn) {{
  const modes = ['util', 'kw', 'temp'];
  const labels = {{ util: 'Mode: Load %', kw: 'Mode: Power kW', temp: 'Mode: Thermal °C' }};
  colorMode = modes[(modes.indexOf(colorMode) + 1) % modes.length];
  btn.innerText = labels[colorMode];
  highlightSelected();
}};

window.setFloorFilter = function(f, btn) {{
  document.querySelectorAll('#hud-top .hud-btn').forEach(b => {{
    if (b.id !== 'btn-explode' && b.id !== 'btn-mode') b.classList.remove('active');
  }});
  if (btn) btn.classList.add('active');
  Object.keys(floorGroups).forEach(k => {{ floorGroups[k].visible = (f === null || Number(k) === f); }});
}};

window.toggleExplode = function(btn) {{
  exploded = !exploded;
  btn.classList.toggle('active', exploded);
  const sp = exploded ? 2.6 : 1.65;
  Object.keys(floorGroups).forEach(k => {{ floorGroups[k].position.y = (Number(k) - 1) * sp; }});
}};

let theta = 0.76, phi = 1.00, radius = 12.6;
let targetY = (DATA.floors.length - 1) * 0.78;
let dragging = false, prevX = 0, prevY = 0;

function updateCamera() {{
  camera.position.x = radius * Math.sin(phi) * Math.cos(theta);
  camera.position.y = targetY + radius * Math.cos(phi);
  camera.position.z = radius * Math.sin(phi) * Math.sin(theta);
  camera.lookAt(0, targetY, 0);
}}

window.resetCamera = function() {{ theta = 0.76; phi = 1.00; radius = 12.6; updateCamera(); }};

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let downX = 0, downY = 0;

renderer.domElement.addEventListener('pointerdown', e => {{ dragging = true; prevX = e.clientX; prevY = e.clientY; downX = e.clientX; downY = e.clientY; }});
window.addEventListener('pointerup', e => {{
  if (dragging && Math.hypot(e.clientX - downX, e.clientY - downY) < 5) {{
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(zoneMeshes.filter(m => m.parent.visible), false);
    if (hits.length > 0) {{ selectedCode = hits[0].object.userData.zone.code; highlightSelected(); }}
  }}
  dragging = false;
}});
window.addEventListener('pointermove', e => {{
  const rect = renderer.domElement.getBoundingClientRect();
  if (dragging) {{
    theta -= (e.clientX - prevX) * 0.008;
    phi = Math.max(0.28, Math.min(1.48, phi - (e.clientY - prevY) * 0.008));
    prevX = e.clientX; prevY = e.clientY;
    updateCamera();
    hoverTip.style.display = 'none';
    return;
  }}
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(zoneMeshes.filter(m => m.parent.visible), false);
  if (hits.length > 0 && e.clientX >= rect.left && e.clientX <= rect.right) {{
    const u = hits[0].object.userData;
    hoverTip.style.display = 'block';
    hoverTip.style.left = (e.clientX - rect.left + 12) + 'px';
    hoverTip.style.top = (e.clientY - rect.top + 12) + 'px';
    hoverTip.innerHTML = `<b>${{u.zone.name}}</b> · ${{u.displayKw.toFixed(1)}} kW (${{u.displayUtil.toFixed(0)}}%)`;
    renderer.domElement.style.cursor = 'pointer';
  }} else {{
    hoverTip.style.display = 'none';
    renderer.domElement.style.cursor = 'grab';
  }}
}});
renderer.domElement.addEventListener('wheel', e => {{
  e.preventDefault();
  radius = Math.max(6.5, Math.min(24.0, radius + e.deltaY * 0.01));
  updateCamera();
}}, {{ passive: false }});

window.addEventListener('resize', () => {{
  camera.aspect = wrap.clientWidth / {height};
  camera.updateProjectionMatrix();
  renderer.setSize(wrap.clientWidth, {height});
}});

buildScene();
highlightSelected();
updateCamera();

const tmpVec = new THREE.Vector3();
function animate() {{
  requestAnimationFrame(animate);
  animatedFans.forEach(f => {{ f.rotation.y += 0.09; }});
  conduitParticles.forEach(p => {{ p.position.y += 0.025; if (p.position.y > p.userData.maxH) p.position.y = 0; }});
  const w = wrap.clientWidth, h = {height};
  zonePins.forEach(pin => {{
    if (!pin.mesh.parent.visible) {{ pin.el.style.display = 'none'; return; }}
    pin.mesh.getWorldPosition(tmpVec);
    tmpVec.project(camera);
    if (tmpVec.z > 1) {{ pin.el.style.display = 'none'; return; }}
    pin.el.style.display = 'block';
    pin.el.style.left = ((tmpVec.x * 0.5 + 0.5) * w) + 'px';
    pin.el.style.top = ((-tmpVec.y * 0.5 + 0.5) * h) + 'px';
  }});
  renderer.render(scene, camera);
}}
animate();
</script>
</body>
</html>
"""
    components.html(html_doc, height=height + 6, scrolling=False)
