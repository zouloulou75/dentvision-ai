'use strict';
// Web page of the API: POST /detect, then POST /second-opinion for each numbered tooth.
// Nothing is stored: the radiograph stays in this page and is sent only to this API.

const CLASSES = {
  Caries: { fr: 'Carie', color: '#f4b740' },
  'Deep Caries': { fr: 'Carie profonde', color: '#ef6f4e' },
  'Periapical Lesion': { fr: 'Lésion périapicale', color: '#b08cff' },
  Impacted: { fr: 'Dent incluse', color: '#4cc9f0' },
};
const TEETH = ['incisive centrale', 'incisive latérale', 'canine', 'première prémolaire', 'deuxième prémolaire',
  'première molaire', 'deuxième molaire', 'troisième molaire'];
const QUADRANTS = [, 'supérieure droite', 'supérieure gauche', 'inférieure gauche', 'inférieure droite'];

const $ = (id) => document.getElementById(id);
const classOf = (name) => CLASSES[name] || { fr: name, color: '#a9c3cc' };
const number = (value) => value.toFixed(2).replace('.', ',');
const toothName = (n) => `Dent ${n}, ${TEETH[(n % 10) - 1]} ${QUADRANTS[Math.floor(n / 10)]}`;
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);

function element(tag, text = '', className = '') {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

let file = null, imageUrl = null, findings = [], selected = null, detectId = 0;

// ---- API ---------------------------------------------------------------------
async function call(path, fields) {
  const form = new FormData();
  form.append('file', file);
  for (const [name, value] of Object.entries(fields)) form.append(name, value);
  let response;
  try {
    response = await fetch(path, { method: 'POST', body: form });
  } catch {
    throw new Error('L’API ne répond pas. Vérifiez qu’elle est démarrée.');
  }
  if (response.ok) return response.json();
  throw new Error({
    413: 'Le fichier dépasse 20 Mo.',
    429: 'Trop de demandes en ce moment. Réessayez dans une minute.',
    504: 'Trop de demandes en ce moment. Réessayez dans une minute.',
    422: 'Image refusée : elle est illisible, dépasse 16 millions de pixels, ou la région est inutilisable.',
    503: 'Le modèle n’est pas installé sur ce serveur.',
  }[response.status] || `Erreur ${response.status} de l’API.`);
}

async function showStatus() {
  let health = null;
  try { health = await (await fetch('/health')).json(); } catch { /* shown as not available */ }
  const models = [['Détection', health && health.detector_status === 'candidate'], ['Numéro des dents', health && health.teeth_status === 'candidate'], ['Second avis', health && health.model_status !== 'not_trained']];
  $('status').replaceChildren(...models.filter(([, on]) => !on).map(([name]) => element('li', `${name} : indisponible`)));
}

// ---- detection -----------------------------------------------------------------
const key = (d) => [d.diagnosis, d.box.x, d.box.y].join();

async function detect() {
  const id = ++detectId;
  $('pano').classList.add('busy');
  $('message').textContent = 'Analyse en cours…';
  try {
    const result = await call(`/detect?min_confidence=${$('threshold').value}`, {});
    if (id !== detectId) return; // a newer request replaced this one
    // a new threshold keeps the teeth and reviews already entered
    const known = new Map(findings.map((f) => [key(f), f]));
    findings = result.detections.map((d) => known.get(key(d)) || { ...d, auto: !!d.tooth, opinion: null, review: null });
    if (!findings.includes(selected)) selected = findings[0] || null;
    showWarning(result.unusual_reasons);
    const hidden = result.hidden_outside_teeth;
    $('message').textContent = (findings.length ? '' : 'Aucune détection à ce niveau de confiance. ')
      + (hidden ? `${hidden} détection${hidden > 1 ? 's' : ''} hors des dents masquée${hidden > 1 ? 's' : ''}.` : '');
  } catch (error) {
    if (id !== detectId) return;
    findings = []; selected = null;
    $('message').textContent = error.message;
  }
  $('pano').classList.remove('busy');
  render();
  for (const finding of [...findings]) { // one at a time: each request sends the radiograph
    if (id !== detectId) return;
    if (finding.tooth && !finding.opinion) await askOpinion(finding);
  }
}

const UNUSUAL = {
  proportions: 'ses proportions',
  content: 'son contenu (cadrage, orientation ou type d’image)',
  exposure: 'sa luminosité, son contraste ou sa netteté',
};

function showWarning(reasons) {
  $('warning').hidden = !reasons.length;
  $('warning').textContent = `Cette image ne ressemble pas aux radiographies d’apprentissage, à cause de ${
    reasons.map((reason) => UNUSUAL[reason]).join(' et de ')}. Les résultats peuvent être faux, même avec une confiance élevée.`;
}

function open(newFile) {
  if (!newFile) return;
  if (!['image/png', 'image/jpeg'].includes(newFile.type)) {
    $('message').textContent = 'Choisissez un fichier PNG ou JPEG.';
    return;
  }
  file = newFile; findings = []; selected = null;
  $('warning').hidden = true;
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageUrl = URL.createObjectURL(file);
  $('image').src = imageUrl;
  $('drop').hidden = true; $('pano').hidden = false;
  render();
  detect();
}

// ---- second opinion ------------------------------------------------------------
function setTooth(tooth) {
  if (!selected) return;
  selected.tooth = tooth; selected.auto = false;
  askOpinion(selected);
}

async function askOpinion(finding) {
  const { tooth } = finding;
  finding.opinion = { pending: true };
  render();
  let opinion;
  try {
    const { x, y, width, height } = finding.box;
    opinion = await call('/second-opinion', { x, y, width, height, tooth });
  } catch (error) {
    opinion = { error: error.message };
  }
  if (finding.tooth !== tooth) return; // the user chose another tooth meanwhile
  finding.opinion = opinion;
  renderList();
  renderDetail();
}

// ---- rendering -------------------------------------------------------------------
function boxNode(tag, finding, index) {
  const { naturalWidth: w, naturalHeight: h } = $('image'), { box } = finding, node = element(tag, '', 'box');
  node.style.setProperty('--c', classOf(finding.diagnosis).color);
  Object.assign(node.style, { left: `${(100 * box.x) / w}%`, top: `${(100 * box.y) / h}%`, width: `${(100 * box.width) / w}%`, height: `${(100 * box.height) / h}%` });
  node.classList.toggle('rejected', finding.review === 'rejected');
  node.append(element('span', String(index + 1)));
  return node;
}

// The second model names another anomaly: the page then gives both names, not one.
const disagrees = (f) => !!f.opinion?.prediction && f.opinion.prediction !== f.diagnosis;
const nameOf = (f) => classOf(f.diagnosis).fr + (disagrees(f) ? ` ou ${classOf(f.opinion.prediction).fr.toLowerCase()}` : '');

function select(finding) { selected = finding; render(); }

function renderList() {
  const focused = document.activeElement?.dataset?.finding;
  $('boxes').replaceChildren(...findings.map((f, i) => {
    const node = boxNode('button', f, i);
    node.dataset.finding = `box-${i}`;
    node.setAttribute('aria-label', `Détection ${i + 1} : ${nameOf(f)}`);
    node.setAttribute('aria-pressed', f === selected);
    node.onclick = () => select(f);
    return node;
  }));
  $('list').replaceChildren(...findings.map((f, i) => {
    const item = element('li'), button = element('button', '', f.review === 'rejected' ? 'rejected' : '');
    const name = element('span', nameOf(f) + (f.tooth ? `, dent ${f.tooth}` : ''), 'name dot');
    name.style.setProperty('--c', classOf(f.diagnosis).color);
    const review = { accepted: 'confirmée', rejected: 'écartée' }[f.review] || (disagrees(f) ? 'à vérifier' : '');
    button.append(element('span', String(i + 1), 'num'), name, element('span', review, 'muted'), element('span', number(f.confidence), 'score'));
    button.dataset.finding = `item-${i}`;
    button.setAttribute('aria-pressed', f === selected);
    button.onclick = () => select(f);
    item.append(button);
    return item;
  }));
  $('count').textContent = findings.length ? `${findings.length}, avec leur confiance` : 'aucune pour l’instant';
  if (focused) document.querySelector(`[data-finding="${focused}"]`)?.focus();
}

function drawZoom({ box }) {
  const canvas = $('zoom'), ctx = canvas.getContext('2d'), scale = Math.min(canvas.width / (box.width * 1.6), canvas.height / (box.height * 1.3));
  const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.setTransform(scale, 0, 0, scale, canvas.width / 2 - cx * scale, canvas.height / 2 - cy * scale);
  ctx.drawImage($('image'), 0, 0);
  ctx.strokeStyle = '#b8e4d4'; ctx.lineWidth = 3 / scale;
  ctx.strokeRect(box.x, box.y, box.width, box.height);
}

function renderDetail() {
  $('no-selection').hidden = !!selected; $('selection').hidden = !selected;
  if (!selected) return;
  const { diagnosis, confidence, tooth, opinion, review } = selected;
  drawZoom(selected);
  $('diagnosis').textContent = disagrees(selected) ? `À vérifier : ${nameOf(selected).toLowerCase()}` : `${classOf(diagnosis).fr} · confiance ${number(confidence)}`;
  $('tooth').textContent = tooth ? toothName(tooth) + (selected.auto ? ' (numéro trouvé automatiquement, à vérifier)' : '') : 'Dent non trouvée : indiquez-la dans le schéma';
  $('accept').setAttribute('aria-pressed', review === 'accepted');
  $('reject').setAttribute('aria-pressed', review === 'rejected');
  const text = $('opinion-text'), host = $('opinion');
  host.replaceChildren();
  if (!opinion) text.textContent = 'Cliquez sur le numéro de la dent dans le schéma : un second modèle analysera cette région.';
  else if (opinion.pending) text.textContent = 'Calcul en cours…';
  else if (opinion.error) text.textContent = opinion.error;
  else {
    text.textContent = `Modèle tabulaire, à partir des mesures de la région et de la dent ${tooth}.`;
    const ranked = Object.entries(opinion.probabilities).sort((a, b) => b[1] - a[1]);
    for (const [name, value] of ranked) {
      const row = element('div', '', 'prob'), track = element('div', '', 'track'), bar = element('i');
      bar.style.width = `${100 * value}%`;
      track.style.setProperty('--c', classOf(name).color);
      track.append(bar);
      row.append(element('span', classOf(name).fr), track, element('b', number(value)));
      host.append(row);
    }
    const same = opinion.prediction === diagnosis;
    let verdict = same ? 'Les deux modèles donnent le même avis.' : `Avis différents : ${classOf(diagnosis).fr.toLowerCase()} pour la détection, ${classOf(opinion.prediction).fr.toLowerCase()} pour le second avis. Sur nos données de test interne, dans ce cas, la détection est juste 53 fois sur 100 et le second avis 14 fois.`;
    if (opinion.prediction === 'Periapical Lesion') verdict += ' Pour cette réponse, le second modèle se trompe souvent : 18 % de précision sur nos données de test interne.';
    host.append(element('p', verdict, 'verdict'));
  }
}

function toothFindings() { // one finding per tooth: the selected one first
  const map = {};
  for (const f of findings) if (f.tooth && f.review !== 'rejected' && (!map[f.tooth] || f === selected)) map[f.tooth] = f;
  return map;
}

function renderChart(map) {
  for (const button of $('chart').querySelectorAll('button')) {
    const finding = map[button.textContent];
    button.disabled = !selected;
    button.classList.toggle('found', !!finding);
    button.style.setProperty('--c', finding ? classOf(finding.diagnosis).color : '');
    button.setAttribute('aria-pressed', !!selected && selected.tooth === Number(button.textContent));
  }
}

let viewer = null, scene = '';
function render3d(map) {
  if (!viewer) return;
  const next = JSON.stringify([Object.entries(map).map(([n, f]) => [n, f.diagnosis]), selected && selected.tooth]);
  if (next !== scene) { // rebuilding 32 teeth is slow: only when something changed
    scene = next;
    if (selected && selected.tooth) viewer.state.yaw = [2, 3].includes(Math.floor(selected.tooth / 10)) ? 50 : -50; // show that side
    viewer.update(Object.fromEntries(Object.entries(map).map(([n, f]) => [n, { cls: f.diagnosis, color: rgb(classOf(f.diagnosis).color) }])), selected && selected.tooth);
  }
  viewer.draw();
}

function render() {
  const map = toothFindings();
  renderList(); renderDetail(); renderChart(map);
  $('print').disabled = !findings.length;
  requestAnimationFrame(() => render3d(map));
}

// ---- printed summary ----------------------------------------------------------------
function buildReport() {
  const pano = element('div', '', 'pano'), image = element('img'), table = element('table'), head = element('tr');
  image.src = imageUrl || '';
  pano.append(image, ...findings.map((f, i) => boxNode('div', f, i)));
  head.append(...['N°', 'Détection', 'Confiance', 'Dent', 'Second avis', 'Avis du lecteur'].map((t) => element('th', t)));
  table.append(head, ...findings.map((f, i) => {
    const row = element('tr'), opinion = f.opinion && f.opinion.prediction;
    row.append(...[i + 1, nameOf(f), number(f.confidence), f.tooth ? `${f.tooth}${f.auto ? ' (auto)' : ''}` : 'non indiquée',
      opinion ? `${classOf(opinion).fr} (${number(f.opinion.probabilities[opinion])})` : 'non demandé',
      { accepted: 'confirmée', rejected: 'écartée' }[f.review] || 'à relire'].map((t) => element('td', String(t))));
    return row;
  }));
  $('report').replaceChildren(element('h1', 'DentVision AI : synthèse de lecture'),
    element('p', `Le ${new Date().toLocaleString('fr-FR')}, confiance minimale ${number(Number($('threshold').value))}`),
    ...($('warning').hidden ? [] : [element('p', $('warning').textContent)]), pano, table,
    element('p', 'Prototype de recherche, pas un dispositif médical. Une absence de détection ne signifie pas que les dents sont saines.'));
}

// ---- start ---------------------------------------------------------------------------
$('legend').append(...Object.values(CLASSES).map(({ fr, color }) => {
  const item = element('li', fr, 'dot');
  item.style.setProperty('--c', color);
  return item;
}));
for (const [right, left] of [[1, 2], [4, 3]]) {
  const row = element('div', '', 'jaw'), tooth = (n) => {
    const button = element('button', String(n));
    button.setAttribute('aria-label', toothName(n));
    button.title = toothName(n);
    button.onclick = () => setTooth(n);
    return button;
  };
  for (let i = 8; i > 0; i--) row.append(tooth(right * 10 + i));
  row.append(element('i'));
  for (let i = 1; i < 9; i++) row.append(tooth(left * 10 + i));
  $('chart').append(row);
}

$('import').onclick = $('drop').onclick = () => $('file').click();
$('file').onchange = (e) => { open(e.target.files[0]); e.target.value = ''; };
for (const type of ['dragover', 'dragleave', 'drop']) {
  $('stage').addEventListener(type, (e) => {
    e.preventDefault();
    $('stage').classList.toggle('over', type === 'dragover');
    if (type === 'drop') open(e.dataTransfer.files[0]);
  });
}
$('image').onload = () => render(); // the boxes need the size of the image
$('image').onerror = () => { $('message').textContent = 'Image illisible.'; };
$('threshold').oninput = (e) => { $('threshold-value').textContent = number(Number(e.target.value)); };
$('threshold').onchange = () => { if (file) detect(); };
const review = (value) => () => { selected.review = selected.review === value ? null : value; render(); };
$('accept').onclick = review('accepted');
$('reject').onclick = review('rejected');
$('print').onclick = () => window.print();
window.addEventListener('beforeprint', buildReport);

const canvas = $('gl');
try {
  viewer = DentVisionDentition.createViewer(canvas, {}, { yaw: 7, pitch: 22, dist: 222, opening: 60, target: [0, 12, -31], fov: 30 });
  new ResizeObserver(() => {
    canvas.width = canvas.clientWidth * devicePixelRatio; canvas.height = canvas.clientHeight * devicePixelRatio;
    viewer.draw();
  }).observe(canvas);
  let last = null;
  canvas.onpointerdown = (e) => { last = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); };
  canvas.onpointerup = canvas.onpointercancel = () => { last = null; };
  canvas.onpointermove = (e) => {
    if (!last) return;
    viewer.state.yaw -= (e.clientX - last[0]) * 0.35;
    viewer.state.pitch = Math.max(-10, Math.min(70, viewer.state.pitch + (e.clientY - last[1]) * 0.25));
    last = [e.clientX, e.clientY];
    viewer.draw();
  };
} catch { // no WebGL2: the tooth chart below is enough
  canvas.hidden = true;
  $('hint-3d').textContent = 'La vue 3D n’est pas disponible dans ce navigateur. Le schéma ci-dessous suffit.';
}
showStatus();
render();
