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
grid.position.y = -0.21;
scene.add(grid);

chipGroup.position.set(0, 0.1, 0);
scene.add(chipGroup);

// Orbit camera
let isDragging = false, lastMouse = { x: 0, y: 0 };
let camTheta = 0.9, camPhi = 0.65, camDist = 9;
canvas3.addEventListener('mousedown', e => { isDragging = true; lastMouse = { x: e.clientX, y: e.clientY }; });
canvas3.addEventListener('mousemove', e => {
  if (!isDragging) return;
  camTheta -= (e.clientX - lastMouse.x) * 0.006;
  camPhi = Math.max(0.1, Math.min(1.3, camPhi - (e.clientY - lastMouse.y) * 0.006));
  lastMouse = { x: e.clientX, y: e.clientY };
});
canvas3.addEventListener('mouseup', () => isDragging = false);
canvas3.addEventListener('wheel', e => { camDist = Math.max(4, Math.min(16, camDist + e.deltaY * 0.01)); });

function updateCamera() {
  camera.position.set(
    camDist * Math.sin(camTheta) * Math.cos(camPhi),
    camDist * Math.sin(camPhi),
    camDist * Math.cos(camTheta) * Math.cos(camPhi)
  );
  camera.lookAt(0, 0.4, 0);
}

function resizeRenderer() {
  const p = canvas3.parentElement;
  const W = p.clientWidth, H = p.clientHeight;
  renderer.setSize(W, H, false);
  camera.aspect = W / H;
  camera.updateProjectionMatrix();
}
resizeRenderer();
window.addEventListener('resize', resizeRenderer);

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

function computeDegradationStep(s, params) {
  const { freq, temp, curr, volt } = params;
  // Accelerated aging: higher stress → faster degradation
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

  const features = { vdsOn: s.vdsOn, rOn: s.rOn, tJunction: s.tJunction, vth: s.vth, swLoss: s.swLoss, thermCycles: s.thermCycles };
  const pred = predictXGB(features);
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
  const vdsDrift = Math.round((features.vdsOn - 2.1) * 100);
  const stage = degradationStage(pred.hi);

  // Metrics
  const hiEl = document.getElementById('m-hi');
  hiEl.textContent = hi100;
  hiEl.style.color = stage.color;
  document.getElementById('m-rul').textContent = pred.rul < 50 ? pred.rul : (pred.rul > 999 ? '∞' : pred.rul);
  document.getElementById('m-vds').textContent = vdsDrift.toFixed(1);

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

  // Feature importance bars
  const imp = pred.importance;
  const impArr = [imp.vdsOn, imp.rOn, imp.tJunction, imp.vth, imp.swLoss, imp.thermCycles];
  const maxImp = Math.max(...impArr);
  impArr.forEach((v, i) => {
    document.getElementById('fb' + i).style.width = Math.round((v / 0.35) * 100) + '%';
    document.getElementById('fv' + i).textContent = (v * 100).toFixed(0) + '%';
  });
}

// === 3D VISUAL UPDATES ===
function update3D(hi, tJunction) {
  const heatT = Math.max(0, Math.min(1, (tJunction - 25) / 175));
  const damage = 1 - hi;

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

  // Chip oscillation
  chipGroup.rotation.y = Math.sin(animTime * 0.15) * 0.04;
  chipGroup.position.y = 0.1 + Math.sin(animTime * 0.3) * 0.005;

  updateCamera();
  renderer.render(scene, camera);
}
animate();

// === SIM STEP ===
function simStep() {
  if (state.cycle >= state.maxCycles || state.hi <= 0.02) {
    stopSim();
    return;
  }
  state.cycle++;
  const params = getStressParams();
  const { features, pred } = computeDegradationStep(state, params);
  state.tJunction = features.tJunction;
  updateUI(features, pred);
  update3D(pred.hi, features.tJunction);
}

function toggleSim() {
  if (state.running) stopSim();
  else startSim();
}
function startSim() {
  state.running = true;
  document.getElementById('run-btn').textContent = '⏸ Pause';
  state.simInterval = setInterval(simStep, 80);
}
function stopSim() {
  state.running = false;
  clearInterval(state.simInterval);
  document.getElementById('run-btn').textContent = '▶ Run';
  document.getElementById('status-text').textContent = 'Paused';
}
function stepSim() {
  if (state.running) stopSim();
  simStep();
}
function resetSim() {
  stopSim();
  state.cycle = 0;
  state.hi = 1.0; state.rul = 1000;
  state.vdsOn = 2.1; state.rOn = 80; state.tJunction = 25; state.vth = 3.2; state.swLoss = 0.5; state.thermCycles = 0;
  [chartHI, chartTemp, chartVds].forEach(c => { c.data.labels = []; c.data.datasets[0].data = []; c.update('none'); });
  document.getElementById('freq-slider').value = 20;
  document.getElementById('temp-slider').value = 50;
  document.getElementById('curr-slider').value = 10;
  document.getElementById('volt-slider').value = 400;
  updateSliderLabels();
  update3D(1.0, 25);
  const features = { vdsOn: 2.1, rOn: 80, tJunction: 25, vth: 3.2, swLoss: 0.5, thermCycles: 0 };
  updateUI(features, { hi: 1, rul: 1000, importance: { vdsOn: 0.32, rOn: 0.24, tJunction: 0.18, vth: 0.14, swLoss: 0.08, thermCycles: 0.04 } });
  cracks.forEach(c => c.visible = false);
}
function applyMaxStress() {
  document.getElementById('freq-slider').value = 100;
  document.getElementById('temp-slider').value = 200;
  document.getElementById('curr-slider').value = 50;
  document.getElementById('volt-slider').value = 1200;
  updateSliderLabels();
  if (!state.running) startSim();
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
update3D(1.0, 25);
const initFeatures = { vdsOn: 2.1, rOn: 80, tJunction: 25, vth: 3.2, swLoss: 0.5, thermCycles: 0 };
updateUI(initFeatures, { hi: 1, rul: 1000, importance: { vdsOn: 0.32, rOn: 0.24, tJunction: 0.18, vth: 0.14, swLoss: 0.08, thermCycles: 0.04 } });
