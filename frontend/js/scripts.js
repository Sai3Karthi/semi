// === SYNTHETIC DATASET (1000 cycles of SiC degradation) ===
function genDataset() {
  const N = 1000;
  const rows = [];
  for (let i = 0; i < N; i++) {
    const age = i / N;
    const noise = () => (Math.random() - 0.5) * 0.04;
    const vdsOn = 2.1 + age * 1.8 + noise() + (age > 0.7 ? (age - 0.7) * 3 : 0);
    const rOn = 80 + age * 55 + noise() * 20 + (age > 0.75 ? (age - 0.75) * 120 : 0);
    const tJunction = 25 + age * 120 + noise() * 10;
    const vth = 3.2 - age * 0.9 + noise() * 0.1;
    const swLoss = 0.5 + age * 2.1 + noise() * 0.2;
    const thermCycles = Math.floor(i * 0.8);
    const hi = Math.max(0, 1 - age * 1.05 + noise() * 0.05);
    const rul = Math.max(0, N - i + Math.round(noise() * 20));
    rows.push({ vdsOn, rOn, tJunction, vth, swLoss, thermCycles, hi, rul, cycle: i });
  }
  return rows;
}
const DATASET = genDataset();

// === SIMPLE XGBOOST SURROGATE (piecewise regression trees) ===
async function predictXGB(features) {
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(features)
    });
    if (response.ok) {
      return await response.json();
    }
  } catch (error) {
    console.error('Backend unreachable, using local fallback:', error);
  }
  
  // Fallback to local calculation
  const { vdsOn, rOn, tJunction, vth, swLoss, thermCycles } = features;
  const w = { vdsOn: 0.32, rOn: 0.24, tJunction: 0.18, vth: 0.14, swLoss: 0.08, thermCycles: 0.04 };
  const dmg = (
    w.vdsOn   * Math.min(1, Math.max(0, (vdsOn - 2.1) / 3.8)) +
    w.rOn     * Math.min(1, Math.max(0, (rOn - 80) / 175)) +
    w.tJunction * Math.min(1, Math.max(0, (tJunction - 25) / 175)) +
    w.vth     * Math.min(1, Math.max(0, (3.2 - vth) / 0.9)) +
    w.swLoss  * Math.min(1, Math.max(0, (swLoss - 0.5) / 2.6)) +
    w.thermCycles * Math.min(1, Math.max(0, thermCycles / 800))
  );
  const hi = Math.max(0, Math.min(1, 1 - dmg * 1.05));
  const rul = Math.round(hi * 1000);
  return { hi, rul, dmg, importance: w };
}

// === STATE ===
let state = {
  running: false,
  cycle: 0,
  maxCycles: 1000,
  manualCycles: 0,
  aiCycles: 0,
  aiMode: false,
  freq: 20, temp: 50, curr: 10, volt: 400,
  vdsOn: 1.5, rOn: 20.0, tJunction: 120.0, vth: 2.5, swLoss: 1.2, thermCycles: 0,
  hi: 1.0, rul: 1000,
  hiHistory: [], tHistory: [], vHistory: [],
  maxHistory: 80,
  simInterval: null
};

// === THREE.JS SETUP ===
const canvas3 = document.getElementById('three-canvas');
const renderer = new THREE.WebGLRenderer({ canvas: canvas3, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x2b2b2b);
scene.fog = new THREE.Fog(0x2b2b2b, 12, 28);

const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
if (document.body.classList.contains('setup-mode')) {
    camera.position.set(-6, 3, 5); // Start on the left side
    camera.lookAt(0, 0, 0);
} else {
    camera.position.set(5, 4, 6);
    camera.lookAt(0, 0.5, 0);
}

// Lighting
const ambient = new THREE.AmbientLight(0x1a264a, 0.9); // Deep space blue, preventing pitch black geometry
scene.add(ambient);

const sunLight = new THREE.DirectionalLight(0x99bbff, 1.5); // Cool blue-white key light for crisp reflections
sunLight.position.set(5, 8, 6);
sunLight.castShadow = true;
scene.add(sunLight);

// Add a Rim Light (Backlighting) to outline the shapes and separate them from the dark background
const rimLight = new THREE.DirectionalLight(0xaa55ff, 1.4); // Violet/Purple rim glow
rimLight.position.set(-6, 3, -6);
scene.add(rimLight);

const heatLight = new THREE.PointLight(0xff4400, 0, 4);
heatLight.position.set(0, 1.5, 0);
scene.add(heatLight);

const blueLight = new THREE.PointLight(0x3b82f6, 1.8, 8); // Stronger localized neon cyan
blueLight.position.set(-2, 2.5, 2);
scene.add(blueLight);

// Materials - Tuned specular response to catch highlights instead of washing out diffuse
const subsMat = new THREE.MeshStandardMaterial({ color: 0x22223b, roughness: 0.25, metalness: 0.75 });
const gateMat = new THREE.MeshStandardMaterial({ color: 0x5575ba, roughness: 0.15, metalness: 0.85 });
const metalMat = new THREE.MeshStandardMaterial({ color: 0xaab5c5, roughness: 0.05, metalness: 1.0 }); // Higher polish aluminum
const oxMat   = new THREE.MeshStandardMaterial({ color: 0x3d4f82, roughness: 0.4, metalness: 0.1, transparent: true, opacity: 0.8 });
const bondMat = new THREE.MeshStandardMaterial({ color: 0xffd147, roughness: 0.1, metalness: 1.0 }); // Richer polished gold
const crackMat = new THREE.MeshStandardMaterial({ color: 0x220000, roughness: 1.0, metalness: 0.0 });
const heatMapMat = new THREE.MeshStandardMaterial({ color: 0x0044ff, roughness: 0.4, metalness: 0.2, transparent: true, opacity: 0.18 });
const bandgapMat = new THREE.MeshStandardMaterial({ color: 0xc084fc, roughness: 0.6, transparent: true, opacity: 0.25, emissive: 0x6b21a8, emissiveIntensity: 0.8, wireframe: true });

// Build chip geometry
const chipGroup = new THREE.Group();
let substrate, gateOx, gateEl, heatOverlay, bandgapMesh, particles;
let chipContacts = []; // To track source/drain components for labels
let cracks = [];
const partCount = 80;
let partGeo, partPos, partPhase;

function buildChipModel(pkgType = "TO-247-4", vds = 1200, rds = 80) {
  // Clear old chip model
  while(chipGroup.children.length > 0) { 
      chipGroup.remove(chipGroup.children[0]); 
  }
  cracks = [];
  chipContacts = [];

  // VDS determines substrate thickness and bandgap visually
  // 650V -> 0.12, 1200V -> 0.18, 1700V -> 0.28
  let subThickness = 0.18;
  let bgScale = 1.0;
  if(vds <= 650) { subThickness = 0.12; bgScale = 0.8; }
  else if(vds >= 1700) { subThickness = 0.28; bgScale = 1.25; }

  // RDS determines wire thickness and particle behavior visually
  // 16 mOhm -> 0.045, 32 mOhm -> 0.035, 80 mOhm -> 0.025
  let wireThickness = 0.025;
  if(rds <= 16) { wireThickness = 0.045; }
  else if(rds <= 32) { wireThickness = 0.035; }

  // Default base footprint size
  let subWidth = 3, subDepth = 2.2;
  
  if (pkgType === "TO-247-3") {
      subWidth = 2.8; subDepth = 2.0;
  } else if (pkgType === "D2PAK-7") {
      subWidth = 3.4; subDepth = 2.6;
  }

  // Substrate
  const subGeo = new THREE.BoxGeometry(subWidth, subThickness, subDepth);
  substrate = new THREE.Mesh(subGeo, subsMat);
  substrate.position.set(0, 0, 0); // Position relative to center
  substrate.castShadow = true;
  substrate.receiveShadow = true;
  chipGroup.add(substrate);

  // Offset objects up if substrate is thicker to maintain center pivot
  let topOffset = subThickness / 2;

  // Gate oxide
  const oxGeo = new THREE.BoxGeometry(subWidth * 0.4, 0.06, subDepth * 0.45);
  gateOx = new THREE.Mesh(oxGeo, oxMat);
  gateOx.position.set(0, topOffset + 0.03, 0);
  chipGroup.add(gateOx);

  // Gate electrode
  const gateGeo = new THREE.BoxGeometry(subWidth * 0.33, 0.14, subDepth * 0.36);
  gateEl = new THREE.Mesh(gateGeo, gateMat);
  gateEl.position.set(0, topOffset + 0.10, 0);
  chipGroup.add(gateEl);

  // Source/drain contacts & wires based on Package
  function addWireCustom(sx, sz, ex, ez, color = 0xd4af37) {
    const pts = [];
    for (let t = 0; t <= 20; t++) {
      const f = t / 20;
      pts.push(new THREE.Vector3(
        sx + (ex - sx) * f,
        topOffset + 0.25 + Math.sin(f * Math.PI) * 0.6,
        sz + (ez - sz) * f
      ));
    }
    const curve = new THREE.CatmullRomCurve3(pts);
    const tGeo = new THREE.TubeGeometry(curve, 20, wireThickness, 8, false);
    const wire = new THREE.Mesh(tGeo, new THREE.MeshStandardMaterial({ color: color, metalness: 1, roughness: 0.1 }));
    chipGroup.add(wire);
  }

  if (pkgType === "TO-247-3") {
      const cGeo = new THREE.BoxGeometry(0.8, 0.1, 1.2);
      const sCont = new THREE.Mesh(cGeo, metalMat);
      sCont.position.set(-0.8, topOffset + 0.05, 0);
      chipGroup.add(sCont);
      const dCont = new THREE.Mesh(cGeo, metalMat);
      dCont.position.set(0.8, topOffset + 0.05, 0);
      chipGroup.add(dCont);
      chipContacts = [sCont, dCont];

      addWireCustom(-0.8, 0, -2.4, 0);
      addWireCustom(0, 0, 0, 1.8);
      addWireCustom(0.8, 0, 2.4, 0);
  } else if (pkgType === "D2PAK-7") {
      const cGeo = new THREE.BoxGeometry(subWidth * 0.8, 0.05, subDepth * 0.5);
      const sCont = new THREE.Mesh(cGeo, metalMat);
      sCont.position.set(0, topOffset + 0.03, -0.4);
      chipGroup.add(sCont);
      chipContacts = [sCont, sCont]; // D2PAK has bulk drain under, so point both to top pad for simplicity
      
      for(let i=0; i<7; i++) {
         let xp = -1.2 + (i * 0.4);
         addWireCustom(xp, 0, xp, 1.6, 0xc0c0c0); 
      }
  } else {
      [-1.1, 1.1].forEach((xp) => {
        const cGeo = new THREE.BoxGeometry(0.7, 0.1, 1.4);
        const cont = new THREE.Mesh(cGeo, metalMat);
        cont.position.set(xp, topOffset + 0.05, 0);
        chipGroup.add(cont);
        chipContacts.push(cont);
      });
      addWireCustom(-1.1, 0, -2.4, 0.7);
      addWireCustom(-1.1, 0, -2.4, -0.7);
      addWireCustom(0, 0, 0, 1.5);
      addWireCustom(1.1, 0, 2.4, 0);
  }

  // Heatmap overlay plane
  const hmGeo = new THREE.BoxGeometry(subWidth * 1.05, 0.01, subDepth * 1.05);
  heatOverlay = new THREE.Mesh(hmGeo, heatMapMat);
  heatOverlay.position.set(0, topOffset + 0.01, 0);
  chipGroup.add(heatOverlay);

  // Bandgap Visualizer
  const bgRadius = subWidth * 0.5 * bgScale;
  const bgGeo = new THREE.CylinderGeometry(bgRadius, bgRadius * 1.1, 0.15, 32);
  bandgapMesh = new THREE.Mesh(bgGeo, bandgapMat);
  bandgapMesh.position.set(0, topOffset - 0.03, 0);
  chipGroup.add(bandgapMesh);

  // Crack meshes
  for (let i = 0; i < 5; i++) {
    const cx = (Math.random() - 0.5) * subWidth * 0.8;
    const cz = (Math.random() - 0.5) * subDepth * 0.8;
    const cLen = 0.1 + Math.random() * 0.35;
    const crackGeo = new THREE.BoxGeometry(cLen, 0.025, 0.015 + Math.random() * 0.01);
    const crack = new THREE.Mesh(crackGeo, crackMat);
    crack.position.set(cx, topOffset + 0.005, cz);
    crack.rotation.y = Math.random() * Math.PI;
    crack.visible = false;
    cracks.push(crack);
    chipGroup.add(crack);
  }

  // Particles
  partGeo = new THREE.BufferGeometry();
  partPos = new Float32Array(partCount * 3);
  partPhase = new Float32Array(partCount);
  for (let i = 0; i < partCount; i++) {
    partPos[i*3]   = (Math.random() - 0.5) * subWidth * 0.9;
    partPos[i*3+1] = topOffset + 0.15 + Math.random() * 0.5;
    partPos[i*3+2] = (Math.random() - 0.5) * subDepth * 0.9;
    partPhase[i] = Math.random() * Math.PI * 2;
  }
  partGeo.setAttribute('position', new THREE.BufferAttribute(partPos, 3));
  const partMat = new THREE.PointsMaterial({ color: 0x44aaff, size: 0.04, transparent: true, opacity: 0.8, sizeAttenuation: true });
  particles = new THREE.Points(partGeo, partMat);
  chipGroup.add(particles);
}

// Rebuild visually when setup parameters change with smooth implosion animation
let targetChipScale = 1;
let currentChipScale = 1;
let pendingConfig = null;

function triggerRebuild() {
    const vds = parseInt(document.querySelector('#config-vds .active').dataset.val);
    const rds = parseInt(document.querySelector('#config-rds .active').dataset.val);
    const pkg = document.querySelector('#config-pkg .active').dataset.val;
    
    pendingConfig = { pkg, vds, rds };
    targetChipScale = 0.001; // Start collapsing the model
}

// Bind custom toggle buttons
document.querySelectorAll('.toggle-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
        // Remove active class from siblings
        const group = e.target.closest('.toggle-group');
        const siblings = group.querySelectorAll('.toggle-btn');
        siblings.forEach(s => s.classList.remove('active'));
        // Set this as active
        e.target.classList.add('active');
        
        // Custom camera tilt for RDS to see bond wires clearly
        if (group.id === 'config-rds') {
            targetCamPhi = 1.35; // Tilt down significantly
            targetCamTheta = 1.1; // Rotate slightly right
        } else {
            targetCamPhi = 1.0;  // Default setup tilt
            targetCamTheta = 0.9;
        }
        
        triggerRebuild();
    });
});
function handleSetupChange() {
    const vds = parseInt(document.querySelector('#config-vds .active').dataset.val);
    const rds = parseInt(document.querySelector('#config-rds .active').dataset.val);
    const pkg = document.querySelector('#config-pkg .active').dataset.val;
    buildChipModel(pkg, vds, rds);
}

// Initial build
handleSetupChange();

// Ground plane
const gndGeo = new THREE.PlaneGeometry(14, 14);
const gndMat = new THREE.MeshStandardMaterial({ color: 0x0d0d1a, roughness: 0.9 });
const ground = new THREE.Mesh(gndGeo, gndMat);
ground.rotation.x = -Math.PI / 2;
ground.position.y = -0.22;
ground.receiveShadow = true;
scene.add(ground);

// Grid lines
const grid = new THREE.GridHelper(14, 28, 0x112244, 0x0a1a33);
grid.material.transparent = true;
grid.material.opacity = 0.3;
grid.position.y = -0.21;
scene.add(grid);

chipGroup.position.set(0, 0.1, 0);
scene.add(chipGroup);

// Orbit camera
let isDragging = false, lastMouse = { x: 0, y: 0 };
let camTheta = 0.9, camPhi = 0.65, camDist = 9;
// Setup mode slide-in logic
let targetCamTheta = 0.9;
let targetCamPhi = 1.0;
let setupOffsetX = 0; // Visual X offset on screen
let targetSetupOffsetX = window.innerWidth * 0.18; // Positive pushes view right, causing model to move left on screen

if (document.body.classList.contains('setup-mode')) {
    camTheta = 0.9; 
    camPhi = 1.0; // Tilted upward more to face user
    camDist = 6.5;
    setupOffsetX = window.innerWidth * 1.5; // Huge positive offset means model starts way off-screen left and slides in
    // Hide grid on setup page
    grid.visible = false;
}

canvas3.addEventListener('mousedown', e => { isDragging = true; lastMouse = { x: e.clientX, y: e.clientY }; });
canvas3.addEventListener('mousemove', e => {
        if (!isDragging) return;
        if (document.body.classList.contains('setup-mode')) {
          camTheta -= (e.clientX - lastMouse.x) * 0.005;
          camPhi -= (e.clientY - lastMouse.y) * 0.005;
          camPhi = Math.max(0.1, Math.min(1.5, camPhi));
        } else {
          targetCamTheta -= (e.clientX - lastMouse.x) * 0.006;
          targetCamPhi = Math.max(0.1, Math.min(1.5, targetCamPhi - (e.clientY - lastMouse.y) * 0.006));
        }
        lastMouse = { x: e.clientX, y: e.clientY };
      });
canvas3.addEventListener('mouseup', () => isDragging = false);
canvas3.addEventListener('wheel', e => { 
    if (!document.body.classList.contains('setup-mode')) {
        camDist = Math.max(4, Math.min(16, camDist + e.deltaY * 0.01)); 
    }
});

function updateCamera() {
    // In setup mode, pause spring interpolation while dragging.
    if (!isDragging || !document.body.classList.contains('setup-mode')) {
        camPhi += (targetCamPhi - camPhi) * 0.05;
        camTheta += (targetCamTheta - camTheta) * 0.05;
    }

    if (document.body.classList.contains('setup-mode')) {
        setupOffsetX += (targetSetupOffsetX - setupOffsetX) * 0.06;
    } else {
        setupOffsetX += (0 - setupOffsetX) * 0.06;
    }

    const w = canvas3.parentElement.clientWidth || window.innerWidth;
    const h = canvas3.parentElement.clientHeight || window.innerHeight;

    if (Math.abs(setupOffsetX) > 0.1) {
        camera.setViewOffset(w, h, setupOffsetX, 0, w, h);
    } else {
        setupOffsetX = 0;
        camera.clearViewOffset();
    }

    camera.position.set(
      camDist * Math.sin(camTheta) * Math.cos(camPhi),
      camDist * Math.sin(camPhi),
      camDist * Math.cos(camTheta) * Math.cos(camPhi)
    );
    if (document.body.classList.contains('setup-mode')) {
        camera.lookAt(0, -0.6, 0); 
    } else {
        camera.lookAt(0, 0.4, 0);
    }
  }

function resizeRenderer() {
  const p = canvas3.parentElement;
  let W = p.clientWidth;
  let H = p.clientHeight;
  if(W === 0 || H === 0) {
      W = window.innerWidth;
      H = window.innerHeight;
  }
  renderer.setSize(W, H, false);
  camera.aspect = W / H;
  
  // Re-apply current offset to new screen limits quickly
  targetSetupOffsetX = window.innerWidth * 0.18;
  if (Math.abs(setupOffsetX) > 0.1) {
      camera.setViewOffset(W, H, setupOffsetX, 0, W, H);
  } else {
      camera.clearViewOffset();
  }
  
  camera.updateProjectionMatrix();
}
resizeRenderer();
window.addEventListener('resize', resizeRenderer);

// Add observer to handle left-panel resizing continuously
const leftPanel = document.getElementById('left-panel');
if (leftPanel && window.ResizeObserver) {
  new ResizeObserver(() => { resizeRenderer(); }).observe(leftPanel);
}

// === CHART.JS SETUP ===
const chartDefaults = {
  responsive: true,
  maintainAspectRatio: false,
  animation: false,
  plugins: { legend: { display: false } },
  scales: {
    x: { display: false },
    y: { display: true, ticks: { font: { size: 9 }, maxTicksLimit: 3, color: '#888' }, grid: { color: '#e8e8e8' }, border: { display: false } }
  },
  elements: { point: { radius: 0 }, line: { tension: 0.35 } }
};

const chartHI = new Chart(document.getElementById('c-hi'), {
  type: 'line',
  data: { labels: [], datasets: [{ data: [], borderColor: '#22c55e', borderWidth: 1.5, fill: { target: 'origin', above: 'rgba(34,197,94,0.07)' } }] },
  options: { ...JSON.parse(JSON.stringify(chartDefaults)), scales: { x: { display: false }, y: { min: 0, max: 100, ticks: { font: { size: 9 }, maxTicksLimit: 3, color: '#888' }, grid: { color: '#e8e8e8' }, border: { display: false } } } }
});
const chartTemp = new Chart(document.getElementById('c-temp'), {
  type: 'line',
  data: { labels: [], datasets: [{ data: [], borderColor: '#f59e0b', borderWidth: 1.5, fill: { target: 'origin', above: 'rgba(245,158,11,0.07)' } }] },
  options: { ...JSON.parse(JSON.stringify(chartDefaults)), scales: { x: { display: false }, y: { min: 20, max: 210, ticks: { font: { size: 9 }, maxTicksLimit: 3, color: '#888' }, grid: { color: '#e8e8e8' }, border: { display: false } } } }
});
const chartVds = new Chart(document.getElementById('c-vds'), {
  type: 'line',
  data: { labels: [], datasets: [{ data: [], borderColor: '#8b5cf6', borderWidth: 1.5, fill: { target: 'origin', above: 'rgba(139,92,246,0.07)' } }] },
  options: { ...JSON.parse(JSON.stringify(chartDefaults)), scales: { x: { display: false }, y: { min: 0, max: 500, ticks: { font: { size: 9 }, maxTicksLimit: 3, color: '#888' }, grid: { color: '#e8e8e8' }, border: { display: false } } } }
});

// Feature bars
const featureNames = ['Vds,on', 'R_on drift', 'Temperature', 'Vth shift', 'SW loss', 'Therm cycles'];
const featureColors = ['#8b5cf6','#3b82f6','#f59e0b','#ef4444','#10b981','#6366f1'];
const featureBarDiv = document.getElementById('feat-bars');
featureBarDiv.innerHTML = featureNames.map((n, i) => `
  <div class="fb-row">
    <span class="fb-name">${n}</span>
    <div class="fb-track"><div class="fb-fill" id="fb${i}" style="background:${featureColors[i]};width:0%"></div></div>
    <span class="fb-val" id="fv${i}">0</span>
  </div>`).join('');

// === SIMULATION CORE ===
function getStressParams() {
  return {
    freq:  parseFloat(document.getElementById('freq-slider').value),
    temp:  parseFloat(document.getElementById('temp-slider').value),
    curr:  parseFloat(document.getElementById('curr-slider').value),
    volt:  parseFloat(document.getElementById('volt-slider').value),
  };
}

async function computeDegradationStep(s, params) {
  const { freq, temp, curr, volt } = params;
  
  // Prepare payload for Physics-Based Engine
  const degradePayload = {
    cycle: s.cycle,
    maxCycles: s.maxCycles,
    freq: freq,
    temp: temp,
    curr: curr,
    volt: volt,
    vdsOn_curr: s.vdsOn,
    rOn_curr: s.rOn,
    tJunction_curr: s.tJunction,
    vth_curr: s.vth,
    swLoss_curr: s.swLoss,
    thermCycles_curr: s.thermCycles
  };

  try {
    const response = await fetch('/api/degrade', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(degradePayload)
    });
    
    if (response.ok) {
      const data = await response.json();
      s.vdsOn = data.vdsOn;
      s.rOn = data.rOn;
      s.tJunction = data.tJunction;
      s.vth = data.vth;
      s.swLoss = data.swLoss;
      s.thermCycles = data.thermCycles;
    } else {
      throw new Error('Degradation API failed');
    }
  } catch (err) {
    console.error('Fallback to local degradation:', err);
    // Accelerated aging (Fallback)
    const stressFactor = (freq / 50) * 0.4 + (temp / 150) * 0.35 + (curr / 30) * 0.15 + (volt / 800) * 0.1;
    const noise = () => (Math.random() - 0.5) * 0.015;

    const baseAge = s.cycle / s.maxCycles;
    const accel = 1 + stressFactor * 2.5;
    const effectiveAge = Math.min(1, baseAge * accel);

    s.vdsOn   = Math.max(2.1, 2.1 + effectiveAge * 1.9 + noise() * 0.1 + (effectiveAge > 0.65 ? (effectiveAge - 0.65) * 3.2 : 0));
    s.rOn     = Math.max(80, 80 + effectiveAge * 60 + noise() * 8 + (effectiveAge > 0.70 ? (effectiveAge - 0.70) * 140 : 0));
    s.tJunction = Math.max(25, temp + effectiveAge * 80 + noise() * 5 + (freq / 100) * 15 + (curr / 50) * 20);
    s.vth     = Math.max(0.5, 3.2 - effectiveAge * 0.95 + noise() * 0.08);
    s.swLoss  = Math.max(0.5, 0.5 + effectiveAge * 2.2 + (freq / 100) * 0.8 + noise() * 0.1);
    s.thermCycles = Math.floor(s.cycle * 0.7 * stressFactor);
  }

  const features = { vdsOn: s.vdsOn, rOn: s.rOn, tJunction: s.tJunction, vth: s.vth, swLoss: s.swLoss, thermCycles: s.thermCycles };
  const pred = await predictXGB(features);
  s.hi  = pred.hi;
  s.rul = pred.rul;
  return { features, pred };
}

function degradationStage(hi) {
  if (hi > 0.80) return { label: '● Healthy',     color: '#22c55e', bg: 'rgba(10,10,30,0.85)', border: 'rgba(34,197,94,0.4)', stageText: 'Stage: Healthy', stageColor: '#22c55e' };
  if (hi > 0.55) return { label: '● Early wear',  color: '#84cc16', bg: 'rgba(10,10,30,0.85)', border: 'rgba(132,204,22,0.4)', stageText: 'Stage: Early wear', stageColor: '#84cc16' };
  if (hi > 0.35) return { label: '▲ Degrading',   color: '#f59e0b', bg: 'rgba(10,10,30,0.85)', border: 'rgba(245,158,11,0.4)', stageText: 'Stage: Degrading', stageColor: '#f59e0b' };
  if (hi > 0.15) return { label: '▲ Critical',    color: '#ef4444', bg: 'rgba(10,10,30,0.85)', border: 'rgba(239,68,68,0.5)', stageText: 'Stage: Critical!', stageColor: '#ef4444' };
  return           { label: '✕ Near failure', color: '#dc2626', bg: 'rgba(30,0,0,0.9)',   border: 'rgba(220,38,38,0.7)', stageText: 'Stage: Near failure', stageColor: '#dc2626' };
}

function updateUI(features, pred) {
  const hi100 = Math.round(pred.hi * 100);
  const vdsDrift = (features.vdsOn - 1.5) * 1000; // converted to True mV
  const stage = degradationStage(pred.hi);

  // Metrics
  const hiEl = document.getElementById('m-hi');
  hiEl.textContent = hi100;
  hiEl.style.color = stage.color;
  document.getElementById('m-rul').textContent = pred.rul < 50 ? pred.rul : (pred.rul > 999 ? '∞' : pred.rul);

  // Stage badge
  const badge = document.getElementById('degradation-badge');
  badge.textContent = stage.label;
  badge.style.color = stage.color;
  badge.style.background = stage.bg;
  badge.style.borderColor = stage.border;

  // Heat badge
  document.getElementById('heat-badge').textContent = `Junction T: ${Math.round(features.tJunction)}°C`;

  // Status dot
  const dot = document.getElementById('status-dot');
  dot.className = 'status-dot' + (pred.hi < 0.35 ? ' danger' : pred.hi < 0.65 ? ' warn' : '');

  document.getElementById('status-text').textContent = state.running ? 'Running' : 'Paused';
  document.getElementById('stage-label').textContent = stage.stageText;
  document.getElementById('stage-label').style.color = stage.stageColor;
  document.getElementById('cycle-num').textContent = state.cycle;

  // Charts
  const lbl = state.cycle.toString();
  function pushChart(chart, val, max) {
    chart.data.labels.push(lbl);
    chart.data.datasets[0].data.push(val);
    if (chart.data.labels.length > state.maxHistory) {
      chart.data.labels.shift();
      chart.data.datasets[0].data.shift();
    }
    chart.update('none');
  }
  pushChart(chartHI,   hi100, 100);
  pushChart(chartTemp, Math.round(features.tJunction), 210);
  pushChart(chartVds,  vdsDrift, 500);

  document.getElementById('hi-live').textContent = hi100 + '%';
  document.getElementById('hi-live').style.color = stage.color;
  document.getElementById('t-live').textContent  = Math.round(features.tJunction) + '°C';
  document.getElementById('v-live').textContent  = vdsDrift.toFixed(1) + ' mV';

  // Feature importance bars (SHAP visualization)
  const imp = pred.featureImportance || pred.importance || { vdsOn: 0.32, rOn: 0.24, tJunction: 0.18, vth: 0.14, swLoss: 0.08, thermCycles: 0.04 };
  const impArr = [imp.vdsOn, imp.rOn, imp.tJunction, imp.vth, imp.swLoss, imp.thermCycles];
  
  impArr.forEach((v, i) => {
    // Direct percentage to ensure stable scale without relative maxImp jumping
    const absPercent = Math.min(100, Math.max(0, v * 100));
    const bar = document.getElementById('fb' + i);
    
    // Add smoothing transition across frames
    bar.style.transition = 'width 0.4s ease-out';
    bar.style.width = absPercent + '%';
    
    document.getElementById('fv' + i).textContent = absPercent.toFixed(1) + '%';
  });
}

// === 3D VISUAL UPDATES ===
function update3DLabels() {
  const w = canvas3.parentElement.clientWidth;
  const h = canvas3.parentElement.clientHeight;
  const hw = w / 2;
  const hh = h / 2;

  function syncLabel(obj, elId, offsetHeight = 0) {
    if (!obj) return;
    const el = document.getElementById(elId);
    if (!el) return;
    const v = new THREE.Vector3();
    obj.getWorldPosition(v);
    
    // Add vertical offset to the world position *before* mapping to screen coordinates
    v.y += offsetHeight; 
    
    // Project the 3D world position into screen space
    v.project(camera);

    // Filter points that are behind the camera (z > 1) or out of bounds
    if (v.z > 1 || v.x < -2 || v.x > 2 || v.y < -2 || v.y > 2 || document.body.classList.contains('setup-mode')) {
      el.style.display = 'none';
      return;
    }
    
    el.style.display = 'block';
    
    // Calculate final CSS screen coordinates
    // We must offset the coordinates based on the relative position of the WebGL canvas
    const x = (v.x * hw) + hw;
    const y = -(v.y * hh) + hh;
    
    el.style.left = `${x}px`;
    el.style.top = `${y}px`;
    el.style.transform = 'translate(-50%, -50%)';
  }

  syncLabel(gateEl, 'label-gate', 0.2);
  if (chipContacts && chipContacts.length >= 2) {
    syncLabel(chipContacts[0], 'label-source', 0.2);
    syncLabel(chipContacts[1], 'label-drain', 0.2);
  }
  syncLabel(substrate, 'label-substrate', -0.3); // Below substrate
}

// SKETCH MODE LOGIC
let isSketchMode = false;
const sketchMat = new THREE.MeshBasicMaterial({ color: 0xdedad6 });
const edgeLineMat = new THREE.LineBasicMaterial({ color: 0x222222, linewidth: 1.5 });

window.toggleSketchMode = function() {
    isSketchMode = !isSketchMode;
    if (isSketchMode) {
        scene.background = new THREE.Color(0xe3ddda);
        ground.visible = false;
        grid.visible = false;
        
        chipGroup.traverse((child) => {
            if (child.isMesh && child !== heatOverlay && child !== bandgapMesh && !cracks.includes(child)) {
                if (!child.userData.origMat) child.userData.origMat = child.material;
                child.material = sketchMat;
                
                // Construct clean architectural outlines
                if (!child.userData.edgeLines) {
                    const edges = new THREE.EdgesGeometry(child.geometry, 15);
                    const lines = new THREE.LineSegments(edges, edgeLineMat);
                    child.userData.edgeLines = lines;
                    child.add(lines);
                }
                child.userData.edgeLines.visible = true;
            }
        });
        particles.visible = false; // Hide particles in sketch
    } else {
        scene.background = null;
        if (!document.body.classList.contains('setup-mode')) {
            ground.visible = true;
            grid.visible = true;
        }
        
        chipGroup.traverse((child) => {
            if (child.isMesh && child.userData.origMat) {
                child.material = child.userData.origMat;
                if (child.userData.edgeLines) child.userData.edgeLines.visible = false;
            }
        });
        particles.visible = true;
    }
}

function update3D(hi, tJunction) {
  const heatT = Math.max(0, Math.min(1, (tJunction - 25) / 175));
  const damage = 1 - hi;

  // Approximate bandgap energy simulation for SiC 4H, usually ~3.26 eV at 300K
  // Eg(T) = Eg(0) - alpha*T^2 / (T+beta). Simulating drop by stress/heat.
  const bandgap = Math.max(2.4, 3.26 - heatT * 0.45 - damage * 0.35);
  document.getElementById('bandgap-badge').textContent = `Bandgap: ${bandgap.toFixed(2)} eV`;

  // Energy field visual shifts (purple = stable/wide bandgap, orange/red = degraded/narrow)
  const bgT = Math.min(1, Math.max(0, (3.26 - bandgap) / 0.8)); // 0 to 1 based on degradation
  bandgapMat.color.setRGB(0.75 + bgT*0.25, 0.52 - bgT*0.3, 0.98 - bgT*0.7);
  bandgapMat.emissive.setRGB(0.42 + bgT*0.4, 0.13 - bgT*0.1, 0.65 - bgT*0.6);
  bandgapMat.opacity = 0.25 + bgT * 0.4;
  
  // High bandgap = tight and ordered. Low bandgap = dispersed, expanded, weaker.
  const scaleT = 1 + (bgT * 0.5);
  bandgapMesh.scale.set(scaleT, scaleT * 0.9, scaleT);

  // Heat color: blue(cool) → orange → red(hot)
  const r = Math.min(1, heatT * 2);
  const g = Math.max(0, 0.5 - Math.abs(heatT - 0.5));
  const b = Math.max(0, 1 - heatT * 2.5);
  heatMapMat.color.setRGB(r, g, b);
  heatMapMat.opacity = 0.1 + heatT * 0.35;

  // Substrate color darkens with damage
  subsMat.color.setRGB(0.1 + damage * 0.15, 0.1 - damage * 0.05, 0.18 - damage * 0.12);

  // Heat light intensity
  heatLight.intensity = heatT * 2.0;
  heatLight.color.setRGB(1, 0.3 - heatT * 0.2, 0);

  // Gate oxide discoloration
  oxMat.color.setRGB(0.2 + damage * 0.5, 0.27 + damage * 0.1, 0.47 - damage * 0.3);
  oxMat.opacity = 0.85 - damage * 0.25;

  // Show cracks at damage thresholds
  cracks.forEach((c, i) => { c.visible = damage > 0.3 + i * 0.12; });

  // Particle color / speed
  partMat.color.setRGB(0.1 + heatT * 0.9, 0.3 + heatT * 0.3, 1 - heatT * 0.8);
  partMat.size = 0.03 + heatT * 0.04;
}

// === ANIMATION LOOP ===
let animTime = 0;
function animate() {
  requestAnimationFrame(animate);
  animTime += 0.016;

  update3DLabels();

  // Particle animation
  const pos = particles.geometry.attributes.position.array;
  const heatT = Math.max(0, Math.min(1, (state.tJunction - 25) / 175));
  const speed = 0.3 + heatT * 1.2;
  for (let i = 0; i < partCount; i++) {
    partPhase[i] += speed * 0.016;
    pos[i*3]   += Math.sin(partPhase[i] * 1.3 + i) * 0.003 * speed;
    pos[i*3+1] += 0.002 * speed;
    pos[i*3+2] += Math.cos(partPhase[i] * 0.9 + i) * 0.002 * speed;
    if (pos[i*3+1] > 1.2) { pos[i*3+1] = 0.05; pos[i*3] = (Math.random()-0.5)*2.8; pos[i*3+2] = (Math.random()-0.5)*2.0; }
    if (Math.abs(pos[i*3]) > 1.5) pos[i*3] *= -0.95;
    if (Math.abs(pos[i*3+2]) > 1.1) pos[i*3+2] *= -0.95;
  }
  particles.geometry.attributes.position.needsUpdate = true;
  particles.material.opacity = 0.3 + heatT * 0.6;

  // Rebuild Animation Scale Logic
  if (currentChipScale !== targetChipScale) {
      currentChipScale += (targetChipScale - currentChipScale) * 0.15;
      chipGroup.scale.set(currentChipScale, currentChipScale, currentChipScale);

      // Detect if fully shrunk to execute the component recreation
      if (targetChipScale === 0.001 && currentChipScale < 0.05) {
          currentChipScale = 0.001; 
          if (pendingConfig) {
              buildChipModel(pendingConfig.pkg, pendingConfig.vds, pendingConfig.rds);
              pendingConfig = null;
              
              // Re-apply sketch mode if it is active when the model rebuilds
              if (isSketchMode) {
                  isSketchMode = false; // toggle forces edge rebuild
                  window.toggleSketchMode();
              }
          }
          targetChipScale = 1.0; // Trigger grow
      } else if (targetChipScale === 1.0 && currentChipScale > 0.99) {
          currentChipScale = 1.0; // Snap to 1.0 to finish animation cleanly
          chipGroup.scale.set(1.0, 1.0, 1.0);
      }
  }

  // Chip oscillation
  chipGroup.rotation.y = Math.sin(animTime * 0.15) * 0.04;
  chipGroup.position.y = 0.1 + Math.sin(animTime * 0.3) * 0.005;

  // Bandgap depletion region pulsation/rotation based on speed indicating lattice stress
  bandgapMesh.rotation.y += 0.002 + speed * 0.008;
  bandgapMesh.scale.x += Math.sin(animTime * 4.0) * 0.003 * speed;
  bandgapMesh.scale.z += Math.cos(animTime * 3.7) * 0.003 * speed;

  updateCamera();
  renderer.render(scene, camera);
  update3DLabels();
}
animate();

// === SIM STEP ===
let isComputing = false;
let collectedData = [];

async function simStep() {
  if (!state.running && state.cycle !== 0) return;
  if (isComputing) return; // avoid async queue overlap from setInterval
  
  if (state.cycle >= state.maxCycles || state.hi <= 0.02) {
    stopSim();
    document.getElementById('finetune-box').style.display = 'flex';
    document.getElementById('collected-cycles-count').textContent = collectedData.length;
    return;
  }
  
  isComputing = true;
  try {
    state.cycle += 2; // Reduced from 50 so 1000 max cycles produces 500 data points
    const params = getStressParams();
    const { features, pred } = await computeDegradationStep(state, params);
    
    // Store data for fine-tuning
    collectedData.push({
      thermCycles: features.thermCycles,
      tJunction: features.tJunction,
      vdsOn: features.vdsOn,
      rOn: features.rOn,
      vth: features.vth,
      swLoss: features.swLoss
    });

    state.tJunction = features.tJunction;
    updateUI(features, pred);
    update3D(pred.hi, features.tJunction);
    
    const targetVds = parseFloat(document.getElementById('sync-vds') ? document.getElementById('sync-vds').value : 0.0) || 0.0;
    if (targetVds > 0.0) {
        const vdsDriftMV = (features.vdsOn - 1.5) * 1000;
        if (vdsDriftMV >= targetVds) {
            stopSim();
            if (state.aiMode) toggleAiMode();
            alert(`Target Reached! The Digital Twin has achieved ${vdsDriftMV.toFixed(1)} mV degradation, matching your physical target.\n\nEstimated RUL from this state: ${pred.rul} cycles.`);
        }
    }
  } finally {
    isComputing = false;
  }
}

function toggleSim() {
  if (state.running) stopSim();
  else startSim();
}
function startSim() {
  state.running = true;
  document.getElementById('run-btn').textContent = 'Pause';
  state.simInterval = setInterval(simStep, 400); // Slower speed so data is readable
}
function stopSim() {
  state.running = false;
  clearInterval(state.simInterval);
  document.getElementById('run-btn').textContent = 'Run';
  document.getElementById('status-text').textContent = state.aiMode ? 'AI Smart Test Paused' : 'Paused';
}
function stepSim() {
  if (state.running) stopSim();
  simStep();
}
async function resetSim() {
  stopSim();
  collectedData = [];
  const finetuneBox = document.getElementById('finetune-box');
  if (finetuneBox) finetuneBox.style.display = 'none';
  const finetuneBtn = document.getElementById('finetune-btn');
  if (finetuneBtn) {
      finetuneBtn.disabled = false;
      finetuneBtn.textContent = 'Fine-Tune Model with Session Data';
      finetuneBtn.style.background = '#22c55e';
  }
  
  state.cycle = 0;
  state.aiCycles = 0;
  state.manualCycles = 0;
  state.hi = 1.0; state.rul = 1000;
  state.vdsOn = 1.5; state.rOn = 20.0; state.tJunction = 120.0; state.vth = 2.5; state.swLoss = 1.2; state.thermCycles = 0;
  state.aiMode = false;
  document.getElementById('sync-vds').value = 0;
  
  [chartHI, chartTemp, chartVds].forEach(c => { c.data.labels = []; c.data.datasets[0].data = []; c.update('none'); });
  document.getElementById('freq-slider').value = 20;
  document.getElementById('temp-slider').value = 50;
  document.getElementById('curr-slider').value = 10;
  document.getElementById('volt-slider').value = 400;
  updateSliderLabels();
  update3D(1.0, 25);
  const features = { vdsOn: 1.5, rOn: 20.0, tJunction: 120.0, vth: 2.5, swLoss: 1.2, thermCycles: 0 };
  const initialPred = await predictXGB(features);
  updateUI(features, initialPred);
  cracks.forEach(c => c.visible = false);
}

// Slider live labels
function updateSliderLabels() {
  document.getElementById('freq-val').textContent = document.getElementById('freq-slider').value + ' kHz';
  document.getElementById('temp-val').textContent = document.getElementById('temp-slider').value + ' °C';
  document.getElementById('curr-val').textContent = document.getElementById('curr-slider').value + ' A';
  document.getElementById('volt-val').textContent = document.getElementById('volt-slider').value + ' V';
}
['freq','temp','curr','volt'].forEach(id => {
  document.getElementById(id+'-slider').addEventListener('input', updateSliderLabels);
});

// Init
async function init() {
  update3D(1.0, 25);
  const initFeatures = { vdsOn: 1.5, rOn: 20.0, tJunction: 120.0, vth: 2.5, swLoss: 1.2, thermCycles: 0 };
  const initialPred = await predictXGB(initFeatures);
  updateUI(initFeatures, initialPred);
}

// Start Setup Gateway
function startApp() {
  const setupPage = document.getElementById('setup-page');
  document.body.classList.remove('setup-mode');
  
  // Bring grid back and trigger camera transition
  grid.visible = true;
  const targetDist = 9;
  
  const startTheta = camTheta;
  const startPhi = camPhi;
  const startDist = camDist;
  
  let animT = 0;
  const animFrame = () => {
      animT += 0.03;
      if (animT > 1) animT = 1;
      const easeT = animT * (2 - animT); // Ease out
      
      camDist = startDist + (targetDist - startDist) * easeT;
      
      if (animT < 1) requestAnimationFrame(animFrame);
  };
  requestAnimationFrame(animFrame);

  setupPage.style.opacity = '0';
  setTimeout(() => {
    setupPage.style.visibility = 'hidden';
    resizeRenderer();
  }, 600);
}

init();












// === OPTION A: FINETUNE ===
async function submitFinetune() {
  const btn = document.getElementById('finetune-btn');
  btn.disabled = true;
  btn.textContent = 'Fine-Tuning Model...';

  // Back-calculate true RUL from end of life
  const maxIdx = collectedData.length - 1;
  const payloadData = collectedData.map((d, index) => {
    return {
       thermCycles: d.thermCycles,
       tJunction: d.tJunction,
       vdsOn: d.vdsOn,
       rOn: d.rOn,
       vth: d.vth,
       swLoss: d.swLoss,
       RUL: maxIdx - index
    };
  });

  try {
      const response = await fetch('/api/finetune', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ data: payloadData, labels: [] })
      });
      if (response.ok) {
          btn.textContent = 'Model Updated Successfully!';
          btn.style.background = '#0ea5e9';
      } else {
          btn.textContent = 'Error Updating';
          btn.style.background = '#ef4444';
      }
  } catch(e) {
      console.error(e);
      btn.textContent = 'Network Error';
      btn.style.background = '#ef4444';
  }
}

// === OPTION B: INSTANT PREDICT ===
async function instantPredict() {
  const payload = {
    thermCycles: parseInt(document.getElementById('pred-therm').value) || 0,
    tJunction: parseFloat(document.getElementById('pred-temp').value) || 25,
    vdsOn: parseFloat(document.getElementById('pred-vds').value) || 1.5,
    rOn: parseFloat(document.getElementById('pred-ron').value) || 20,
    vth: parseFloat(document.getElementById('pred-vth').value) || 2.5,
    swLoss: parseFloat(document.getElementById('pred-sw').value) || 1.2
  };
  
  const rules = {
      thermCycles: { min: 0, max: 10000000 },
      tJunction: { min: 25, max: 200 },
      vdsOn: { min: 1.0, max: 10.0 },
      rOn: { min: 10.0, max: 1000.0 },
      vth: { min: 0.5, max: 5.0 },
      swLoss: { min: 0.1, max: 10.0 }
  };

  try {
     const response = await fetch('/api/predict', {
         method: 'POST',
         headers: { 'Content-Type': 'application/json' },
         body: JSON.stringify(payload)
     });
     if (response.ok) {
        const data = await response.json();
        document.getElementById('instant-result').style.display = 'block';
        document.getElementById('instant-rul-val').textContent = data.rul;
        
        let shaps = data.importance || data.featureImportance || {
              'vdsOn': 0.05,
              'rOn': 0.02,
              'tJunction': 0.10,
              'vth': 0.01,
              'swLoss': 0.00,
              'thermCycles': 0.82
        };
        const impArr = [shaps.vdsOn, shaps.rOn, shaps.tJunction, shaps.vth, shaps.swLoss, shaps.thermCycles];
        impArr.forEach((v, i) => {
          if (!v) v = 0;
          const absPercent = Math.min(100, Math.max(0, v * 100));
          const bar = document.getElementById('fb' + i);
          if (bar) {
             bar.style.transition = 'width 0.4s ease-out';
             bar.style.width = absPercent + '%';
          }
          const fv = document.getElementById('fv' + i);
          if (fv) fv.textContent = absPercent.toFixed(1) + '%';
        });
     } else {
        alert('Backend prediction failed.');
     }
  } catch (e) {
     console.error(e);
  }
}
