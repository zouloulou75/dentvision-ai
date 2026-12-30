'use strict';
// The seven places around the radiograph. Every number drawn here comes from DONNEES or from docs/09. Local units: 0,0 is the centre of the place.
(() => {
  const { el, trait, lisse, hachures, place, hasard, FORMES, NERFS, COL } = window.GRAVURE;
  const T = (x, y, t, o = {}) => { const { s = 46, g = 500, ...a } = o; return el('text', { x, y, 'font-size': s, 'font-weight': g, ...a }, t); };
  const plein = (d, w = 5, o = {}) => el('path', { class: 'plein', d, style: `--w:${w}`, ...o });
  const boite = (x, y, w, h, r = 0) => `M${x + r} ${y}h${w - 2 * r}${r ? `a${r} ${r} 0 0 1 ${r} ${r}` : ''}v${h - 2 * r}${r ? `a${r} ${r} 0 0 1 ${-r} ${r}` : ''}h${-(w - 2 * r)}${r ? `a${r} ${r} 0 0 1 ${-r} ${-r}` : ''}v${-(h - 2 * r)}${r ? `a${r} ${r} 0 0 1 ${r} ${-r}` : ''}Z`;
  const bloc = (x, y, w, h, o = {}) => { const d = boite(x, y, w, h, o.r || 0); return plein(d, o.w || 5) + trait(hachures(d, [x, y + 6, x + w, y + h], o.pas || 13, o.part || 0.16), 1.8, { opacity: 0.6 }); };
  const rond = (x, y, r) => `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`;
  /** Something the mouse can touch: a title, a sentence, and sometimes a capture or a file to open. */
  const poste = (titre, texte, dessin, piece) => el('g', { class: 'poste', 'data-titre': titre, 'data-texte': texte, ...(piece ? { 'data-piece': piece } : {}) }, dessin);
  const prise = (x, y, w, h) => el('rect', { x, y, width: w, height: h, class: 'prise' });
  const station = (id, x, y, pas, dessin) => el('g', { id: `st-${id}`, class: 'station', transform: `translate(${x} ${y})`, 'data-x': x, 'data-y': y, 'data-scene': pas }, el('rect', { x: -1450, y: -820, width: 2900, height: 1640, class: 'prise' }) + dessin);
  const dent = (g, f, boiteHachures, w = 5) => { const d = place(FORMES[g], f); return plein(d, w) + trait(hachures(d, boiteHachures, 12, 0.3), 2, { opacity: 0.7 }) + trait(place(COL, f), w * 0.6) + trait(place(NERFS[g], f), w * 0.45, { opacity: 0.6 }); };

  // 1. The launch: the four anomalies on one lower molar
  function lancement() {
    const f = (x, y) => [-1000 + x * 960, -700 + y * 1380], corps = place(FORMES.molaire, f);
    const g = (x, y) => { const a = (-74 * Math.PI) / 180, u = (x - 0.5) * 400, v = (y - 0.4) * 560; return [700 + u * Math.cos(a) - v * Math.sin(a), 230 + u * Math.sin(a) + v * Math.cos(a)]; };
    const pulpe = place('M.3 .3C.36 .22 .44 .29 .5 .28C.56 .29 .64 .22 .7 .3C.74 .4 .78 .7 .81 .94C.74 .75 .68 .5 .6 .43C.55 .39 .45 .39 .4 .43C.32 .5 .26 .75 .19 .94C.22 .7 .26 .4 .3 .3Z', f);
    const email = place('M.07 .36C.04 .27 .05 .2 .08 .16C.12 .07 .18 .07 .26 .1C.35 .13 .42 .09 .5 .12C.6 .09 .67 .13 .74 .1C.84 .07 .9 .08 .92 .17C.95 .27 .93 .32 .91 .37', f);
    const gencive = lisse([[-1450, -160], [-1250, -190], [-1080, -130], [-930, -40]]) , gencive2 = lisse([[-60, -40], [80, -130], [330, -170], [700, -150], [1050, -190], [1420, -160]]);
    const osG = lisse([[-1450, 60], [-1250, 30], [-1040, 90], [-920, 150]]), osD = lisse([[-70, 150], [90, 70], [360, 20], [520, -40], [900, -60], [1150, 20], [1430, 0]]);
    let grain = ''; for (let i = 0; i < 260; i++) { const x = -1440 + hasard() * 2860, y = 160 + hasard() * 620; grain += `M${x | 0} ${y | 0}l${8 + (hasard() * 22 | 0)} ${(hasard() * 12 - 6) | 0}`; }
    const tache = (cx, cy, r) => lisse(Array.from({ length: 9 }, (_, i) => { const a = (i / 9) * 2 * Math.PI, q = r * (0.75 + hasard() * 0.45); return [cx + q * Math.cos(a), cy + q * Math.sin(a)]; }), true);
    const [ax, ay] = f(0.3, 0.075), [px, py] = f(0.2, 1);
    const profonde = place('M.93 .16C.88 .15 .82 .19 .78 .24C.74 .29 .7 .3 .7 .34C.76 .36 .84 .33 .89 .3C.95 .27 .97 .2 .93 .16Z', f);
    const repere = (n, x, y, x2, y2, t, a) => trait(`M${x} ${y}L${x2} ${y2}`, 3, { 'stroke-dasharray': '10 9' }) + el('path', { d: rond(x2, y2, 40), class: 'pastille' }) + T(x2, y2 + 16, n, { class: 'clair', g: 600, 'text-anchor': 'middle' }) + T(x2 + (a === 'end' ? -62 : 62), y2 + 16, t, { g: 600, s: 54, 'text-anchor': a || 'start' });
    return trait(grain, 2, { opacity: 0.35 }) + trait(osG, 5) + trait(osD, 5) + trait(gencive, 3.5, { 'stroke-dasharray': '20 12' }) + trait(gencive2, 3.5, { 'stroke-dasharray': '20 12' })
      + poste('Lésion périapicale', 'L’os disparaît autour de la pointe de la racine. 158 annotations seulement : la plus rare.', el('path', { d: rond(px + 10, py - 10, 150), class: 'zone' }) + trait(rond(px + 10, py - 10, 150), 4, { 'stroke-dasharray': '14 12' }) + trait(rond(px + 10, py - 10, 108), 2.5, { opacity: 0.6 }) + prise(px - 150, py - 170, 320, 320))
      + plein(corps, 7) + trait(hachures(corps, [-1000, -700, -40, 690], 13, 0.24), 2.2, { opacity: 0.7 }) + trait(email, 3.5) + el('path', { d: pulpe, class: 'pulpe' }) + trait(pulpe, 3)
      + poste('Carie', 'Une petite tache dans l’émail. C’est la plus fréquente : 2 184 annotations.', el('path', { d: tache(ax, ay, 50), class: 'tache' }) + prise(ax - 110, ay - 100, 220, 200))
      + poste('Carie profonde', 'Elle a creusé jusqu’à toucher la pulpe, là où passe le nerf. 575 annotations.', el('path', { d: profonde, class: 'tache' }) + prise(-330, -500, 300, 300))
      + poste('Dent incluse', 'Une dent couchée dans l’os, qui ne peut pas sortir. 604 annotations.', dent('molaire', g, [380, 0, 1080, 480], 6) + prise(400, -10, 680, 480))
      + repere('1', ax + 30, ay - 40, -260, -765, 'Carie') + repere('2', ...f(0.93, 0.2), 230, -440, 'Carie profonde') + repere('3', px + 130, py + 60, -430, 765, 'Lésion périapicale') + repere('4', 760, 370, 700, 620, 'Dent incluse');
  }

  // 2. The data: one small film per radiograph, one dot for ten annotations
  function donnees() {
    const films = (n, x, y) => { let d = ''; for (let i = 0; i < n; i++) { const a = x + Math.floor(i / 20) * 70, b = y + (i % 20) * 34; d += `M${a} ${b}h60v26h-60zM${a + 10} ${b + 8}q20 17 40 0`; } return d; };
    const Y = -700, meuble = (x, w, t, n) => trait(boite(x - 26, Y - 26, w + 52, 726, 16), 5) + T(x - 20, Y + 772, n, { s: 78, g: 600 }) + T(x - 20, Y + 832, t, { s: 44 });
    const bloc = (titre, texte, n, x, w, t, c) => poste(titre, texte, el('path', { d: boite(x - 26, Y - 26, w + 52, 726, 16), class: 'zone' }) + trait(films(n, x, Y), 2, { class: `trait ${c}` }) + meuble(x, w, t, String(n)) + prise(x - 26, Y - 26, w + 52, 880));
    const POINTS = [['Carie', 2184], ['Dent incluse', 604], ['Carie profonde', 575], ['Lésion périapicale', 158]];
    let classes = '';
    POINTS.forEach(([t, n], i) => {
      const y = 330 + i * 142, k = Math.round(n / 10); let d = '';
      for (let j = 0; j < k; j++) { const x = -480 + Math.floor(j / 5) * 25, yy = y + (j % 5) * 25; d += rond(x, yy, 9.5); }
      classes += poste(t, `${n.toLocaleString('fr-FR')} annotations sur 3 521. Un point vaut dix annotations.`, el('path', { d, class: i === 3 ? 'points rare' : 'points' }) + T(-520, y + 66, t, { 'text-anchor': 'end', g: 600, s: 48 }) + T(-480 + Math.ceil(k / 5) * 25 + 18, y + 66, n.toLocaleString('fr-FR'), { s: 48 }) + prise(-1120, y - 16, 1960, 134));
    });
    return bloc('537 radios pour apprendre', 'Seules images que les réseaux voient pendant l’entraînement.', 537, -1400, 1880, 'pour apprendre (Train)', '')
      + bloc('140 radios pour choisir', 'Elles servent à comparer les modèles entre eux.', 140, 590, 480, 'pour choisir (Dev)', '')
      + bloc('46 radios pour la note finale', 'Validation officielle de DENTEX. Utilisées une seule fois, à la fin.', 46, 1180, 200, 'note finale', 'fort') + classes;
  }

  // 3. The trainings: each ridge is the real mAP50 on Dev, epoch after epoch
  const X = (e) => -1260 + (e - 1) * 58, HAUT = 1500, BASE = (i) => -40 + i * 190;
  const Yv = (i, v) => BASE(i) - v * HAUT;
  function entrainements() {
    let soleil = ''; for (let i = 0; i < 36; i++) { const a = (i / 36) * 2 * Math.PI; soleil += `M${(-930 + 118 * Math.cos(a)) | 0} ${(-640 + 118 * Math.sin(a)) | 0}L${(-930 + (i % 2 ? 160 : 190) * Math.cos(a)) | 0} ${(-640 + (i % 2 ? 160 : 190) * Math.sin(a)) | 0}`; }
    const cretes = window.DONNEES.essais.map((r, i) => {
      const p = r.courbe.map((v, e) => [X(e + 1), Yv(i, v)]), fin = p[p.length - 1], ligne = lisse(p), d = `${lisse([[X(1) - 190, BASE(i) + 40], [X(1) - 90, BASE(i) - 60], ...p, [fin[0] + 90, fin[1] + 210], [fin[0] + 260, BASE(i) + 40]])}V${BASE(4) + 260}H${X(1) - 190}Z`;
      let pente = ''; for (let j = 1; j < p.length; j++) for (let q = 0; q < 5; q++) { const t = q / 5, x = p[j - 1][0] + (p[j][0] - p[j - 1][0]) * t, y = p[j - 1][1] + (p[j][1] - p[j - 1][1]) * t, l = (p[j][1] > p[j - 1][1] ? 150 : 55) * (i === 4 ? 2.1 : 1) * (0.5 + hasard()); pente += `M${x | 0} ${(y + 8) | 0}l${(l * 0.22) | 0} ${l | 0}`; }
      const best = i === 4 ? 22 : r.courbe.indexOf(Math.max(...r.courbe)), [bx, by] = p[best], note = r.note.toFixed(3).replace('.', ',');
      const drapeau = trait(`M${bx} ${by}v-120`, i === 4 ? 6 : 4) + el('path', { d: `M${bx} ${by - 120}l88 26l-88 26z`, class: i === 4 ? 'drapeau champion' : 'drapeau' }) + (i === 4 ? T(bx - 20, by - 40, 'époque 23', { s: 40, g: 600, 'text-anchor': 'end', class: 'halo' }) : '');
      return el('g', { 'data-prof': (0.25 + i * 0.32).toFixed(2) }, poste(r.nom, `mAP50 de ${note} sur Dev, après ${r.courbe.length} époques.${i === 4 ? ' C’est le modèle retenu.' : ''}`, el('path', { d, class: 'crete' }) + trait(pente, 1.8, { opacity: 0.55 }) + trait(ligne, i === 4 ? 9 : 5.5, { class: `trait${i === 4 ? ' fort' : ''}` }) + drapeau)
        + T(fin[0] + 40, fin[1] + 6, r.nom, { s: 42, g: 600, class: 'halo' }) + T(fin[0] + 40, fin[1] + 58, note, { s: 46, g: 600, class: i === 4 ? 'halo fort' : 'halo' }));
    }).join('');
    const axe = [1, 10, 20, 30].map((e) => trait(`M${X(e)} ${BASE(4) + 40}v26`, 3) + T(X(e), BASE(4) + 112, e === 1 ? 'époque 1' : String(e), { s: 38, 'text-anchor': 'middle' })).join('');
    return el('g', { 'data-prof': '-0.4' }, trait(rond(-930, -640, 90), 4) + trait(hachures(rond(-930, -640, 90), [-1020, -730, -840, -550], 13, 0.5), 2) + trait(soleil, 3)) + cretes + axe;
  }

  // 4. The MLOps chain: a tooth goes through eight machines
  function machine() {
    const roue = (x, y, r, n, sens, dur) => { let d = ''; for (let i = 0; i < n; i++) { const a = (k) => ((i + k) / n) * 2 * Math.PI, q = (k, R) => `${(R * Math.cos(a(k))).toFixed(1)} ${(R * Math.sin(a(k))).toFixed(1)}`; d += `${i ? 'L' : 'M'}${q(0, r)}L${q(0.14, r * 1.17)}L${q(0.4, r * 1.17)}L${q(0.54, r)}`; }
      return `<g transform="translate(${x} ${y})"><g>${plein(`${d}Z`, 4.5) + trait(rond(0, 0, r * 0.62), 3) + trait(rond(0, 0, r * 0.2), 5) + trait([0, 1, 2, 3, 4].map((i) => { const a = (i / 5) * 2 * Math.PI; return `M${(r * 0.2 * Math.cos(a)).toFixed(0)} ${(r * 0.2 * Math.sin(a)).toFixed(0)}L${(r * 0.62 * Math.cos(a)).toFixed(0)} ${(r * 0.62 * Math.sin(a)).toFixed(0)}`; }).join(''), 4)}<animateTransform attributeName="transform" type="rotate" from="0" to="${360 * sens}" dur="${dur}s" repeatCount="indefinite"/></g></g>`; };
    const tapis = (y) => { let r = ''; for (let x = -1330; x <= 1330; x += 133) r += rond(x, y + 36, 22); return bloc(-1400, y, 2800, 72, { r: 36, pas: 30, part: 0.02 }) + trait(r, 3); };
    const Yh = -170, Yb = 590, xs = [-1050, -350, 350, 1050];
    const nom = (x, y, n, t, o) => T(x, y + 132, `${n} · ${t}`, { s: 46, g: 600, 'text-anchor': 'middle' }) + T(x, y + 182, o, { s: 40, 'text-anchor': 'middle' });
    const M = [];
    // drawers
    let x = xs[0], y = Yh; M.push(poste('Données suivies', 'DVC garde chaque version des radios et des modèles. On peut toujours revenir en arrière.', bloc(x - 190, y - 440, 380, 440) + [0, 1, 2].map((i) => trait(boite(x - 160, y - 410 + i * 136, 320, 112), 4) + trait(`M${x - 40} ${y - 350 + i * 136}h80`, 7)).join('') + prise(x - 330, y - 520, 660, 740), 'dvc.yaml') + nom(x, y, 1, 'Données', 'DVC · DagsHub'));
    // engine
    x = xs[1]; M.push(poste('Entraînement', 'Les réseaux apprennent sur une carte graphique, sur Kaggle ou Colab. Les réglages sont dans des fichiers.', bloc(x - 220, y - 330, 440, 330, { r: 18 }) + roue(x - 80, y - 165, 104, 14, 1, 9) + roue(x + 108, y - 118, 66, 9, -1, 5.8) + trait(`M${x + 120} ${y - 330}v-120h56v120`, 5) + trait(lisse([[x + 148, y - 470], [x + 190, y - 520], [x + 140, y - 560], [x + 200, y - 610]]), 3, { opacity: 0.7 }) + prise(x - 330, y - 520, 660, 740), 'results_yolo11s-1024.csv') + nom(x, y, 2, 'Entraînement', 'Kaggle · GPU'));
    // register
    x = xs[2]; M.push(poste('Suivi des essais', 'MLflow garde 32 exécutions, avec leurs réglages et leurs scores. Celles qui ont échoué restent visibles.', bloc(x - 60, y - 120, 120, 120) + plein(`M${x} ${y - 380}C${x - 90} ${y - 440} ${x - 190} ${y - 430} ${x - 250} ${y - 400}V${y - 130}C${x - 190} ${y - 160} ${x - 90} ${y - 170} ${x} ${y - 110}C${x + 90} ${y - 170} ${x + 190} ${y - 160} ${x + 250} ${y - 130}V${y - 400}C${x + 190} ${y - 430} ${x + 90} ${y - 440} ${x} ${y - 380}Z`, 5) + trait(`M${x} ${y - 380}V${y - 110}`, 4) + trait([0, 1, 2, 3, 4].map((i) => `M${x - 215} ${y - 368 + i * 42}q90 -24 180 10`).join(''), 2.5, { opacity: 0.7 }) + trait(lisse([[x + 40, y - 170], [x + 80, y - 270], [x + 130, y - 310], [x + 210, y - 340]]), 7, { class: 'trait fort' }) + prise(x - 330, y - 520, 660, 740), 'captures/mlflow.webp') + nom(x, y, 3, 'Suivi', 'MLflow'));
    // gate
    x = xs[3]; M.push(poste('Tests', '282 tests vérifient le code à chaque modification. Si un test échoue, rien n’est mis en ligne.', plein(`M${x - 210} ${y}V${y - 300}A210 210 0 0 1 ${x + 210} ${y - 300}V${y}H${x + 130}V${y - 290}A130 130 0 0 0 ${x - 130} ${y - 290}V${y}Z`, 5) + trait(hachures(`M${x - 210} ${y}V${y - 300}A210 210 0 0 1 ${x + 210} ${y - 300}V${y}H${x + 130}V${y - 290}A130 130 0 0 0 ${x - 130} ${y - 290}V${y}Z`, [x - 210, y - 510, x + 210, y], 13, 0.12), 2) + trait(`M${x - 70} ${y - 235}l50 54l104 -122`, 16, { class: 'trait fort' }) + prise(x - 330, y - 520, 660, 740), 'captures/actions.webp') + nom(x, y, 4, 'Tests', 'GitHub Actions'));
    // crate
    x = xs[3]; y = Yb; M.push(poste('Paquet', 'Docker met l’application et ses outils dans une boîte. Elle marche pareil partout.', bloc(x - 220, y - 300, 440, 300) + trait([1, 2, 3, 4, 5, 6].map((i) => `M${x - 220 + i * 63} ${y - 280}v260`).join(''), 4) + trait(`M${x - 220} ${y - 300}L${x} ${y - 420}L${x + 220} ${y - 300}`, 4) + prise(x - 330, y - 460, 660, 670)) + nom(x, y, 5, 'Paquet', 'Docker'));
    // two doors
    x = xs[2]; const porte = (a, t, c) => bloc(a, y - 360, 180, 360, { part: 0.1 }) + trait(boite(a + 26, y - 330, 128, 170), 3) + trait(rond(a + 150, y - 140, 9), 5) + el('path', { d: rond(a + 90, y - 245, 34), class: c }) + T(a + 90, y - 385, t, { s: 36, 'text-anchor': 'middle' });
    M.push(poste('Mise en ligne', 'La nouvelle version démarre à côté de l’ancienne. Les visiteurs changent de porte sans coupure.', porte(x - 200, 'bleu', 'lampe bleue') + porte(x + 20, 'vert', 'lampe verte') + prise(x - 330, y - 460, 660, 670), 'ci.yml') + nom(x, y, 6, 'Mise en ligne', 'Blue/Green'));
    // browser
    x = xs[1]; M.push(poste('Site public', 'Un dentiste importe une radio et lit les réponses. Rien n’est enregistré.', bloc(x - 240, y - 380, 480, 320, { r: 16, part: 0.05 }) + trait(`M${x - 240} ${y - 318}h480M${x - 90} ${y - 60}l-30 60h240l-30 -60`, 4) + trait(rond(x - 206, y - 349, 9) + rond(x - 174, y - 349, 9), 4) + dent('molaire', (a, b) => [x - 70 + a * 140, y - 296 + b * 200], [x - 70, y - 300, x + 70, y - 90], 4) + prise(x - 330, y - 460, 660, 670), '/app/') + nom(x, y, 7, 'Site public', 'FastAPI'));
    // gauge
    x = xs[0]; let grad = ''; for (let i = 0; i <= 10; i++) { const a = Math.PI * (1 + i / 10); grad += `M${(x + 150 * Math.cos(a)).toFixed(0)} ${(y - 200 + 150 * Math.sin(a)).toFixed(0)}L${(x + 178 * Math.cos(a)).toFixed(0)} ${(y - 200 + 178 * Math.sin(a)).toFixed(0)}`; }
    M.push(poste('Surveillance', 'Prometheus compte les requêtes, les erreurs et les images inhabituelles. Grafana les affiche.', plein(rond(x, y - 200, 200), 6) + trait(hachures(rond(x, y - 200, 200), [x - 200, y - 400, x + 200, y], 13, 0.12), 2, { opacity: 0.6 }) + trait(grad, 4) + `<g transform="translate(${x} ${y - 200})"><g>${trait('M0 20L0 -140', 9, { class: 'trait fort' })}<animateTransform attributeName="transform" type="rotate" values="-52;-20;-38;12;-30;-52" dur="7s" repeatCount="indefinite"/></g></g>` + trait(rond(x, y - 200, 16), 8) + prise(x - 330, y - 460, 660, 670), 'captures/grafana.webp') + nom(x, y, 8, 'Surveillance', 'Prometheus · Grafana'));
    // the loop back to the training, on the left then under the first belt
    const retour = `M-1290 ${Yb - 200}C-1440 ${Yb - 260} -1440 ${Yh + 330} -1290 ${Yh + 262}H-430C-370 ${Yh + 262} -350 ${Yh + 250} -350 ${Yh + 214}`;
    const boucle = poste('Réentraînement', 'Prefect relance l’entraînement si les nouvelles radios ne ressemblent plus aux anciennes. Un modèle moins sûr est refusé.', trait(retour, 5, { 'stroke-dasharray': '22 16', class: 'trait fort' }) + trait(`M-378 ${Yh + 244}l28 -32l28 32`, 6, { class: 'trait fort' }) + T(-1240, Yh + 246, 'Si les données changent : Prefect', { s: 38, class: 'fort', g: 600 }) + prise(-1420, Yh + 205, 1080, 100), 'captures/prefect.webp');
    const trajet = `M-1500 ${Yh - 40}H1330C1470 ${Yh - 40} 1470 ${Yh + 60} 1440 ${Yh + 200}V${Yb - 130}C1440 ${Yb - 60} 1420 ${Yb - 40} 1330 ${Yb - 40}H-1500`;
    const petite = dent('molaire', (a, b) => [-32 + a * 64, -48 + b * 92], [-32, -48, 32, 44], 4);
    const voyage = [0, 1, 2, 3].map((i) => `<g>${petite}<animateMotion path="${trajet}" dur="28s" begin="${-i * 7}s" repeatCount="indefinite"/></g>`).join('');
    return tapis(Yh) + tapis(Yb) + trait(`M1400 ${Yh + 36}C1500 ${Yh + 60} 1500 ${Yb - 20} 1400 ${Yb + 36}`, 5) + voyage + boucle + M.join('');
  }

  // 5. The trials: three doors that stayed closed
  function essais() {
    const porte = (x, titre, quand, a, b, tampon, texte, piece) => {
      const L = 340, h = -120, bas = 260, d = `M${x - L} ${bas}V${h}A${L} ${L} 0 0 1 ${x + L} ${h}V${bas}Z`, l2 = L - 62, trou = `M${x - l2} ${bas}V${h}A${l2} ${l2} 0 0 1 ${x + l2} ${h}V${bas}Z`;
      let grille = '', pierres = '';
      for (let i = 1; i < 8; i++) { const u = -l2 + (i * 2 * l2) / 8, y = h - Math.sqrt(l2 * l2 - u * u); grille += `M${x + u} ${y.toFixed(0)}V${bas}`; }
      for (let y = h - 120; y < bas; y += 105) { const u = y < h ? Math.sqrt(l2 * l2 - (h - y) ** 2) : l2; grille += `M${(x - u).toFixed(0)} ${y}H${(x + u).toFixed(0)}`; }
      for (let i = 0; i <= 12; i++) { const t = Math.PI * (1 + i / 12); pierres += `M${(x + l2 * Math.cos(t)).toFixed(0)} ${(h + l2 * Math.sin(t)).toFixed(0)}L${(x + L * Math.cos(t)).toFixed(0)} ${(h + L * Math.sin(t)).toFixed(0)}`; }
      for (let y = h + 95; y < bas; y += 95) pierres += `M${x - L} ${y}h62M${x + l2} ${y}h62`;
      const barre = (y, [t, v, s], c) => el('rect', { x: x - L, y, width: (2 * L * v).toFixed(0), height: 56, class: `barre ${c}` }) + T(x - L + 18, y + 41, t, { s: 38, g: 600, class: c === 'neuve' ? 'clair' : 'sombre' }) + T(x - L + 2 * L * v + 16, y + 42, s, { s: 42, g: 600 });
      return poste(titre, texte, plein(d, 6) + trait(hachures(d, [x - L, h - L, x + L, bas], 14, 0.09), 2, { opacity: 0.6 }) + el('path', { d: trou, class: 'nuit' }) + trait(grille, 9, { class: 'trait grille' }) + trait(trou, 6) + trait(pierres, 3) + T(x, h - L - 82, titre, { s: 50, g: 600, 'text-anchor': 'middle' }) + T(x, h - L - 32, quand, { s: 38, 'text-anchor': 'middle' })
        + barre(320, a, 'vieille') + barre(390, b, 'neuve') + `<g transform="translate(${x} 20) rotate(-7)">${el('rect', { x: -tampon.length * 21 - 36, y: -58, width: tampon.length * 42 + 72, height: 104, class: 'sceau' })}${T(0, 18, tampon, { s: 64, g: 600, class: 'clair', 'text-anchor': 'middle' })}</g>` + prise(x - L - 40, h - L - 130, 2 * L + 80, 960), piece);
    };
    return trait('M-1430 262H1430', 6) + porte(-930, 'YOLO parti des dents', '29 décembre', ['avant', 0.493, '0,493'], ['essai', 0.487, '0,487'], 'Refusé', 'Faire partir YOLO de notre modèle des dents. Moyenne de 3 entraînements : aucun gain montré (mAP50 sur Dev).')
      + porte(0, 'ResNet18 par dent', '30 décembre', ['avant', 0.556, '0,556'], ['essai', 0.715, '0,715'], 'Refusé', 'Meilleur score (macro-F1 sur Dev), mais les lésions périapicales retrouvées tombent de 80 à 47 %. La règle l’interdit.', 'essai-resnet18.json')
      + porte(930, 'VAE ou plus simple ?', '30 décembre', ['VAE', 0.571, '57,1 %'], ['simple', 0.56, '56,0 %'], 'Écart trop petit', 'Images modifiées signalées : le VAE n’a que 1,1 point d’avance sur un réseau plus simple. Il en fallait 2. Nous gardons le VAE déjà en service.')
      + T(0, 590, 'La règle est écrite avant de voir le résultat.', { s: 56, g: 600, 'text-anchor': 'middle' }) + T(0, 654, 'Gagner au moins 0,01 et ne perdre plus de 5 points sur aucune anomalie (second avis).', { s: 38, 'text-anchor': 'middle' });
  }

  // 6. What comes next: a signpost
  function suite() {
    const colline = (p, prof) => { const d = `${lisse(p)}V820H-1450Z`; let h = ''; for (let i = 0; i < p.length - 1; i++) for (let q = 0; q < 12; q++) { const t = q / 12, x = p[i][0] + (p[i + 1][0] - p[i][0]) * t, y = p[i][1] + (p[i + 1][1] - p[i][1]) * t, l = (p[i + 1][1] > p[i][1] ? 90 : 34) * (0.5 + hasard()); h += `M${x | 0} ${(y + 10) | 0}l${(l * 0.2) | 0} ${l | 0}`; } return el('g', { 'data-prof': prof }, el('path', { d, class: 'crete' }) + trait(lisse(p), 5) + trait(h, 1.8, { opacity: 0.5 })); };
    let r = ''; for (let i = 0; i <= 24; i++) { const a = Math.PI * (1 + i / 24); r += `M${(330 + 230 * Math.cos(a)) | 0} ${(60 + 230 * Math.sin(a)) | 0}L${(330 + (i % 2 ? 290 : 350) * Math.cos(a)) | 0} ${(60 + (i % 2 ? 290 : 350) * Math.sin(a)) | 0}`; }
    const panneau = (y, sens, titre, texte, w, info) => { const a = sens > 0 ? `M-560 ${y}h${w}l70 70l-70 70h${-w}z` : `M-440 ${y}h${-w}l-70 70l70 70h${w}z`; return poste(titre, info, plein(a, 6) + trait(hachures(a, [-1500, y, 1000, y + 140], 13, 0.05), 2) + T(sens > 0 ? -520 : -480, y + 62, titre, { s: 52, g: 600, 'text-anchor': sens > 0 ? 'start' : 'end' }) + T(sens > 0 ? -520 : -480, y + 112, texte, { s: 38, 'text-anchor': sens > 0 ? 'start' : 'end' })); };
    return el('g', { 'data-prof': '-0.5' }, `<g transform="translate(0 60)">${plein('M100 60A230 230 0 0 1 560 60Z', 5) + trait(r, 3.5)}</g>`) + colline([[-1450, 60], [-1000, -60], [-600, 40], [-100, 10], [300, 70], [800, -40], [1200, 40], [1430, -20]], '0.2') + colline([[-1450, 300], [-900, 220], [-300, 300], [300, 240], [900, 320], [1430, 230]], '0.7')
      + trait(lisse([[-640, 800], [-300, 620], [120, 480], [60, 380], [260, 290]]), 5) + trait(lisse([[80, 800], [180, 640], [330, 500], [200, 390], [320, 295]]), 5) + trait(lisse([[-260, 790], [-40, 620], [220, 490], [130, 385], [290, 292]]), 4, { 'stroke-dasharray': '34 26' })
      + bloc(-530, -700, 60, 1330, { part: 0.4 }) + panneau(-640, 1, 'Mieux voir les caries', '40 % retrouvées aujourd’hui', 760, 'ResNet18 en retrouve plus. Il faut d’abord régler son seuil pour ne pas perdre les lésions rares.')
      + panneau(-450, -1, 'Plus de lésions rares', '158 exemples seulement', 700, 'Ajouter des radios déjà annotées par des experts, avec une licence qui le permet.')
      + panneau(-260, 1, 'Un autre appareil', 'le VAE n’a vu que DENTEX', 760, 'Nos images modifiées sont simulées. Il faut de vraies radios d’un autre cabinet.')
      + panneau(-70, -1, 'L’avis d’un dentiste', 'aucune validation médicale', 700, 'C’est lui qui doit choisir combien de fausses alertes sont acceptables.');
  }

  // 7. The thread: from the first day to today
  const fil = lisse([[-2200, 4250], [-3780, 3950], [-3920, 2900], [-3820, 1950], [-3400, 1690], [-2200, 1680], [-900, 1660], [-480, 1200], [-480, -300], [-900, -860], [-2200, -890], [-3500, -880], [-3920, -1500], [-3860, -3000], [-3300, -3440], [-2200, -3460], [-400, -3450], [1476, -3460], [2900, -3440], [3320, -3000], [3320, -1500], [2900, -900], [1476, -880], [200, -880], [-250, -500], [-270, 658], [-60, 1500], [1476, 1640], [3000, 1560], [3330, 900], [3380, -500], [3800, -870], [5150, -900], [6500, -870], [6860, -300], [6860, 1000], [6500, 1640], [5150, 1690], [3900, 1700], [3480, 2300], [3460, 3500], [3800, 4200], [5150, 4300]]);
  const lieu = (x, y, nom, quand) => T(x, y, nom, { s: 250, g: 600 }) + T(x, y + 200, quand, { s: 165 });
  const carte = trait(fil, 9, { 'stroke-dasharray': '2 34', class: 'trait fort' }) + el('g', { class: 'lieux' }, lieu(-3600, 2120, '1 Le lancement', '24 novembre') + lieu(-3600, -430, '2 Les données', '24 nov. au 2 déc.') + lieu(-3600, -2990, '3 Les entraînements', '3 décembre')
    + lieu(80, -2990, '4 La chaîne MLOps', '27 et 28 décembre') + lieu(80, -430, '5 YOLO  ·  6 VAE', '28 et 29 décembre') + lieu(3760, -430, '7 Les essais', '29 et 30 décembre') + lieu(3760, 2120, '8 La suite', 'après le 30 décembre'));

  document.getElementById('monde').innerHTML = `<defs>${window.RADIO_DEFS}<pattern id="grille" width="100" height="100" patternUnits="userSpaceOnUse"><circle cx="50" cy="50" r="2.6" fill="var(--encre)" opacity=".22"/></pattern></defs>
    <rect id="papier" x="-14000" y="-11000" width="32000" height="24000" fill="url(#grille)"/>
    ${carte}${station('lancement', -2200, 3200, 1, lancement())}${station('donnees', -2200, 658, 2, donnees())}${station('entrainements', -2200, -1900, 3, entrainements())}${station('machine', 1476, -1900, 4, machine())}
    ${station('essais', 5150, 658, 7, essais())}${station('suite', 5150, 3200, 8, suite())}<g id="st-radio" class="station" data-x="1476" data-y="658" data-scene="5">${window.RADIO_SVG}</g>`;
})();
