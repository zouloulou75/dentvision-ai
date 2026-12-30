'use strict';
// The camera flies from step to step (wheel, click, arrows). Between two flights the mouse looks around, lights, magnifies or turns the radiograph.
(() => {
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)], racine = document.documentElement.style;
  const scene = $('#scene'), svg = $('#monde'), tourne = $('#tourne'), fiche = $('#fiche'), bulle = $('#bulle'), panneau = $('#panneau'), tampon = $('#tampon'), boite = $('#visionneuse');
  const PAS = SCENES.flatMap((s, i) => s.pas.map((p, j) => ({ nuit: 0, tour: 0, cadres: [], ...p, px: s.droite ? 0.31 : 0.69, scene: i, rang: j })));
  const debut = SCENES.map((_, i) => PAS.findIndex((p) => p.scene === i)), calme = matchMedia('(prefers-reduced-motion: reduce)').matches, petit = matchMedia('(max-width: 800px)'); // petit: the card is under the scene
  const [LARGE, LONG] = DONNEES.taille, BORD = 0.04; // the scene is a little larger than the window, so that it can lean
  $('#frise').innerHTML = `<i></i>${SCENES.map((s, i) => `<button type="button" data-pas="${debut[i]}"><small>${s.date}</small><span>${s.nom}</span></button>`).join('')}`;
  $('#reperes').innerHTML = CADRES.map((c) => `<div class="cadre ${c.classe || ''}" id="cadre-${c.id}"><span>${c.texte}</span></div>`).join('') + PAS.map((p, i) => (p.photo ? `<button type="button" class="photo" id="photo-${i}" data-piece="${p.photo.src}" tabindex="-1"><img src="${p.photo.src}" alt=""><span>${p.photo.nom}</span></button>` : '')).join('') + '<div id="vus"></div>';
  const photos = PAS.flatMap((p, i) => (p.photo ? [{ i, box: p.photo.box, el: $(`#photo-${i}`) }] : []));
  const cadres = CADRES.map((c) => ({ ...c, el: $(`#cadre-${c.id}`) })), stations = $$('.station').map((g) => ({ g, x: +g.dataset.x, y: +g.dataset.y, ici: true }));

  const mele = (a, b, t) => a + (b - a) * t, borne = (v, a, b) => Math.max(a, Math.min(b, v)), doux = (t) => t * t * t * (t * (6 * t - 15) + 10);
  const teinte = (a, b, t) => `rgb(${a.map((v, i) => Math.round(mele(v, b[i], t))).join(' ')})`;
  const vue = (p) => ({ x: p.c[0], y: p.c[1], l: p.l, nuit: p.nuit, px: p.px });
  const lien = /^#(\d+)$/.exec(location.hash); // index.html#5 opens step 5 directly
  let n = lien ? borne(+lien[1], 0, PAS.length - 1) : 0, cam = vue(PAS[n]), de = cam, t0 = 0, duree = 0, arrive = true, neuve = true, angle = PAS[n].tour, montre = null;
  const souris = { x: innerWidth * 0.7, y: innerHeight * 0.45, vue: false }, regard = { x: 0, y: 0 };
  let e = 1, x0 = 0, y0 = 0, plan = new DOMMatrix(), pose0 = {};

  /** Window point -> point of the scene plane, which leans in 3D. */
  function redresse(sx, sy) {
    const cx = innerWidth / 2, cy = innerHeight / 2, m = plan; sx -= cx; sy -= cy;
    const a = m.m11 - sx * m.m14, b = m.m21 - sx * m.m24, c = m.m12 - sy * m.m14, d = m.m22 - sy * m.m24, u = sx * m.m44 - m.m41, v = sy * m.m44 - m.m42, k = a * d - b * c;
    return [(u * d - b * v) / k + cx + BORD * innerWidth, (a * v - c * u) / k + cy + BORD * innerHeight];
  }
  const monde = (sx, sy) => { const [x, y] = redresse(sx, sy); return [x0 + x / e, y0 + y / e]; };
  const pose = (el, [x, y, w, h]) => { el.style.cssText = `width:${w * e}px;height:${h * e}px;transform:translate(${(x - x0) * e}px,${(y - y0) * e}px)`; };

  function dessine() {
    const W = innerWidth, H = innerHeight, LW = W * (1 + 2 * BORD), LH = H * (1 + 2 * BORD);
    const m = petit.matches, px = m ? 0.5 : cam.px, py = m ? 0.27 : 0.48;
    e = m ? Math.min(W / (cam.l * 0.62), (H * 0.4) / (cam.l * 0.4)) : Math.min(W / cam.l, H / (cam.l * 0.53));
    x0 = cam.x - (W * (px + BORD)) / e; y0 = cam.y - (H * (py + BORD)) / e;
    svg.setAttribute('viewBox', `${x0} ${y0} ${LW / e} ${LH / e}`);
    // each of these repaints every style of the page: change them only by visible steps
    const nuit = Math.round(cam.nuit * 16) / 16, gros = Math.round(borne((cam.l / 5050) ** 0.8, 1, 3) * 5) / 5, carte = Math.round(borne((cam.l - 8000) / 5000, 0, 1) * 8) / 8;
    if (nuit !== pose0.nuit) { racine.setProperty('--nuit', nuit); racine.setProperty('--encre', teinte([16, 45, 58], [214, 232, 236], nuit)); racine.setProperty('--fond', teinte([240, 245, 247], [9, 25, 33], nuit)); }
    if (gros !== pose0.gros) svg.style.setProperty('--gros', gros);
    if (carte !== pose0.carte) $('.lieux').style.opacity = carte;
    pose0 = { nuit, gros, carte };
    for (const s of stations) { // places out of view are not painted
      const ici = s.x + 1700 > x0 && s.x - 1700 < x0 + LW / e && s.y + 1700 > y0 && s.y - 1700 < y0 + LH / e;
      if (ici !== s.ici) { s.ici = ici; s.g.style.display = ici ? '' : 'none'; }
    }
    cadres.forEach((c) => pose(c.el, c.box)); photos.forEach((f) => pose(f.el, f.box)); $$('#vus > *').forEach((el) => pose(el, el.box));
    panneau.style.left = `${-x0 * e}px`; panneau.style.width = `${LARGE * e}px`; panneau.style.top = `${(LONG + 110 - y0) * e}px`;
    tampon.style.left = `${(RADIO[0] - x0) * e}px`; tampon.style.top = `${(RADIO[1] - 60 - y0) * e}px`;
  }

  /** Lamp, magnifying glass or rotation, under the mouse. */
  function outils(temps) {
    const p = PAS[n], o = arrive ? p.outil : null, verre = $('#outil'), rayon = Math.min(innerWidth, innerHeight * 1.7) * 0.085;
    if (o === 'lampe' || o === 'loupe') {
      // before the first move, the light walks alone to show what it does
      const [mx, my] = souris.vue ? monde(souris.x, souris.y) : [RADIO[0] + 780 * Math.cos(temps / 1700), RADIO[1] + 40 + 190 * Math.sin(temps / 1100)], z = o === 'loupe' ? 2.3 : 1, r = rayon / e;
      verre.setAttribute('visibility', 'visible'); $('#rond').setAttribute('cx', mx); $('#rond').setAttribute('cy', my); $('#rond').setAttribute('r', r);
      const a = $('#anneau'); a.setAttribute('cx', mx); a.setAttribute('cy', my); a.setAttribute('r', r); a.setAttribute('stroke-width', 5 / e);
      $('#verre-image').setAttribute('transform', `translate(${mx * (1 - z)} ${my * (1 - z)}) scale(${z})`);
    } else verre.setAttribute('visibility', 'hidden');
    const cible = o === 'tourne' ? (souris.vue ? Math.round(borne(petit.matches ? (souris.x / innerWidth - 0.1) / 0.8 : (souris.x / innerWidth - 0.42) / 0.52, 0, 1) * 18) * 10 : Math.round((1 - Math.cos(temps / 2600)) * 4.5) * 10) : p.tour;
    if (Math.abs(cible - angle) > 0.05) { angle = calme ? cible : mele(angle, cible, 0.14); if (Math.abs(cible - angle) <= 0.05) angle = cible; tourne.setAttribute('transform', `rotate(${angle.toFixed(2)} ${RADIO})`); }
    const vu = o === 'tourne' ? cible : arrive && p.angle !== undefined ? p.angle : null;
    if (vu !== montre) {
      montre = vu; const liste = vu === null ? [] : DONNEES.angles[vu / 10].vu;
      $('#vus').innerHTML = liste.map((d) => `<div class="cadre la ${d.type === 'Impacted' ? '' : 'faux'} ${liste.some((o) => o.box[1] < d.box[1]) ? 'bas' : ''}"><span>${NOMS[d.type]} · ${pct(d.c)}</span></div>`).join('');
      $$('#vus > *').forEach((el, i) => { el.box = liste[i].box; pose(el, el.box); });
      if (o === 'tourne') { panneau.innerHTML = copie(vu); panneau.classList.add('la'); }
    }
  }
  function touche(cible) {
    const p = PAS[n], poste = arrive && p.outil !== 'carte' ? cible?.closest?.('.poste') : null, place = arrive && p.outil === 'carte' ? cible?.closest?.('.station') : null;
    let html = '';
    if (poste) html = `<b>${poste.dataset.titre}</b>${poste.dataset.texte}${poste.dataset.piece ? '<em>Cliquer pour ouvrir</em>' : ''}`;
    else if (place) html = `<b>${SCENES[+place.dataset.scene].nom}</b><em>Cliquer pour y aller</em>`;
    else if (arrive && p.nuit && p.outil !== 'tourne' && p.tour === 0 && cible?.closest?.('#scene')) {
      const [mx, my] = monde(souris.x, souris.y), d = Object.entries(DONNEES.dents).find(([, [a, b, c, f]]) => mx > a && mx < c && my > b && my < f);
      if (d) html = `<b>Dent ${d[0]}</b>numéro donné par le second YOLO`;
    }
    if (bulle.innerHTML !== html) bulle.innerHTML = html;
    bulle.classList.toggle('la', !!html); scene.style.cursor = (poste && poste.dataset.piece) || place ? 'pointer' : '';
    if (html) { const w = bulle.offsetWidth, h = bulle.offsetHeight, loin = p.outil === 'loupe' ? innerHeight * 0.15 : 0; bulle.style.transform = `translate(${souris.x + 24 + loin + w > innerWidth ? souris.x - w - 18 - loin : souris.x + 24 + loin}px,${borne(souris.y + 22, 70, innerHeight - h - 90)}px)`; }
    return { poste, place };
  }

  function image(temps) {
    if (!arrive) {
      const k = duree ? borne((temps - t0) / duree, 0, 1) : 1, d = doux(k), b = vue(PAS[n]), loin = Math.hypot(b.x - de.x, b.y - de.y), saut = Math.max(0, loin * 1.15 - Math.max(de.l, b.l) * 0.5); // step back when the next place is out of view
      cam = { x: mele(de.x, b.x, d), y: mele(de.y, b.y, d), l: Math.exp(mele(Math.log(de.l), Math.log(b.l), d)) + saut * Math.sin(Math.PI * d), nuit: mele(de.nuit, b.nuit, borne(d * 1.4 - 0.2, 0, 1)), px: mele(de.px, b.px, d) };
      if (k >= 1) { arrive = true; svg.classList.remove('vol'); pose2(); }
      neuve = true;
    }
    // the whole scene leans a little towards the mouse
    const cx = souris.vue && !calme ? (souris.x / innerWidth - 0.5) * 2 : 0, cy = souris.vue && !calme ? (souris.y / innerHeight - 0.5) * 2 : 0, f = !arrive || PAS[n].outil === 'tourne' ? 0 : 1, vite = arrive ? 0.09 : 0.25; // flat during a flight: much cheaper to paint
    regard.x = mele(regard.x, cx * f, vite); regard.y = mele(regard.y, cy * f, vite); if (!f && Math.hypot(regard.x, regard.y) < 0.004) regard.x = regard.y = 0;
    const t = !regard.x && !regard.y ? 'none' : `perspective(1500px) translate(${(-regard.x * 1.7).toFixed(3)}vw,${(-regard.y * 1.7).toFixed(3)}vh) rotateY(${(regard.x * 3.2).toFixed(3)}deg) rotateX(${(-regard.y * 2.6).toFixed(3)}deg)`;
    if (scene.dataset.t !== t) { scene.dataset.t = t; scene.style.transform = t; plan = t === 'none' ? new DOMMatrix() : new DOMMatrix(t.replace(/(-?[\d.]+)vw/, (_, v) => `${(v * innerWidth) / 100}px`).replace(/(-?[\d.]+)vh/, (_, v) => `${(v * innerHeight) / 100}px`));
      fiche.style.setProperty('--dx', `${(regard.x * 7).toFixed(1)}px`); fiche.style.setProperty('--dy', `${(regard.y * 5).toFixed(1)}px`);
      for (const g of profonds) g.setAttribute('transform', `translate(${(-regard.x * 90 * g.dataset.prof).toFixed(1)} ${(-regard.y * 34 * g.dataset.prof).toFixed(1)})`); }
    if (neuve) { neuve = false; dessine(); }
    outils(temps);
    requestAnimationFrame(image);
  }
  let profonds = [];

  function remplit() {
    const p = PAS[n], s = SCENES[p.scene];
    fiche.className = `${s.classe || ''} ${s.droite ? 'droite' : ''} ${p.panneau ? 'graphique' : ''}`;
    fiche.innerHTML = `<p class="surtitre">${s.surtitre}</p><h1>${s.titre}</h1>
      ${s.pas.length > 1 ? `<div class="pas">${s.pas.map((q, j) => `<button type="button" data-pas="${debut[p.scene] + j}"${j === p.rang ? ' aria-current="step"' : ''}>${q.nom}</button>`).join('')}</div>` : ''}
      <p class="detail${p.alerte ? ' alerte' : ''}">${p.detail}</p>${s.bas || ''}
      ${s.chiffres.length ? `<dl>${s.chiffres.map(([v, t]) => `<div><dt>${t}</dt><dd>${v}</dd></div>`).join('')}</dl>` : ''}
      ${s.pieces ? `<div class="pieces">${s.pieces.map(([g, t, f]) => (g === 'page' ? `<a href="${f}" data-genre="page">${t}</a>` : `<button type="button" data-genre="${g}" data-piece="${f}">${t}</button>`)).join('')}</div>` : ''}
      <div class="suivant"><button type="button" data-pas="${n - 1}"${n ? '' : ' disabled'}>Retour</button><button type="button" data-pas="${n + 1}"${n < PAS.length - 1 ? '' : ' disabled'}>Suivant</button></div>`;
  }
  /** What appears once the camera has arrived. */
  function pose2() {
    const p = PAS[n];
    cadres.forEach((c) => c.el.classList.toggle('la', p.cadres.includes(c.id)));
    photos.forEach((f) => f.el.classList.toggle('la', f.i === n));
    if (p.panneau) panneau.innerHTML = p.panneau; panneau.classList.toggle('la', !!p.panneau);
    if (p.tampon) tampon.textContent = p.tampon; tampon.classList.toggle('la', !!p.tampon);
    const lieu = stations.find((s) => +s.g.dataset.scene === p.scene || (p.scene === 6 && s.g.id === 'st-radio')); profonds = lieu ? $$('[data-prof]', lieu.g) : [];
  }
  let attente = 0;
  function va(cible, direct) {
    cible = borne(cible, 0, PAS.length - 1); if (cible === n && !direct) return;
    const memeScene = PAS[cible].scene === PAS[n].scene; n = cible; de = cam; arrive = false; t0 = performance.now(); if (!direct) svg.classList.add('vol');
    const b = PAS[n]; duree = calme || direct ? 0 : borne(900 + Math.hypot(b.c[0] - de.x, b.c[1] - de.y) * 0.17 + Math.abs(Math.log(b.l / de.l)) * 420, 1100, 2400);
    history.replaceState(null, '', `#${n}`); // a reload comes back to the same step
    [...cadres, ...photos].forEach((c) => c.el.classList.remove('la')); tampon.classList.remove('la'); if (!b.panneau && b.outil !== 'tourne') panneau.classList.remove('la'); bulle.classList.remove('la');
    for (const g of profonds) g.removeAttribute('transform'); profonds = [];
    $$('#frise button').forEach((x, i) => { x.classList.toggle('fait', i < b.scene); if (i === b.scene) x.setAttribute('aria-current', 'step'); else x.removeAttribute('aria-current'); });
    racine.setProperty('--avance', (b.scene + (b.rang + 1) / SCENES[b.scene].pas.length - 0.5) / SCENES.length);
    clearTimeout(attente);
    if (direct || memeScene) remplit(); else { fiche.classList.add('change'); attente = setTimeout(remplit, Math.min(520, duree * 0.35)); }
  }
  function ouvre(f, titre) {
    if (f[0] === '/') return location.assign(f);
    $('b', boite).textContent = titre;
    const texte = DONNEES.fichiers[f], sain = (t) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;');
    $('.contenu', boite).innerHTML = texte ? `<pre>${sain(texte).replace(/("(?:mAP50|recall|AP50|confidence|diagnosis|tooth|macro_f1|prediction|outcome)": )("[^"]*"|[\d.]+)/g, '$1<mark>$2</mark>').replace(/("unusual_image": )(true|false)/, (_, a, b) => `${a}<mark class="${b === 'true' ? 'faux' : ''}">${b}</mark>`)}</pre>` : `<img src="${f}" alt="${titre}">`;
    boite.showModal(); boite.scrollTop = 0; bulle.classList.remove('la');
  }
  let doigt = false; addEventListener('pointerdown', (ev) => { doigt = ev.pointerType === 'touch'; });
  addEventListener('pointermove', (ev) => { souris.x = ev.clientX; souris.y = ev.clientY; souris.vue = true; if (!boite.open) touche(ev.target); });
  addEventListener('click', (ev) => {
    const b = ev.target.closest('button'); if (boite.open) { if (ev.target === boite || b) boite.close(); return; }
    if (b?.dataset.pas) return va(+b.dataset.pas); if (b?.dataset.piece) return ouvre(b.dataset.piece, b.textContent.trim());
    if (b || ev.target.closest('#fiche, #frise, header')) return;
    souris.x = ev.clientX; souris.y = ev.clientY; const { poste, place } = touche(ev.target);
    if (poste?.dataset.piece) ouvre(poste.dataset.piece, poste.dataset.titre); else if (place) va(debut[+place.dataset.scene]); else if (PAS[n].outil !== 'carte' && !(doigt && poste)) va(n + 1); // a finger has no hover: the first touch explains
  });
  let roue = 0; // one movement of the wheel = one step, even if the wheel sends many events
  addEventListener('wheel', (ev) => {
    if (boite.open) return; ev.preventDefault();
    const t = performance.now(), neuf = t - roue > 170; if (Math.abs(ev.deltaY) < 3) return; roue = t;
    if (neuf && (arrive || t - t0 > duree * 0.55)) va(n + Math.sign(ev.deltaY));
  }, { passive: false });
  addEventListener('keydown', (ev) => {
    if (boite.open || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const saut = { ArrowRight: 1, ArrowDown: 1, PageDown: 1, ArrowLeft: -1, ArrowUp: -1, PageUp: -1, ' ': 1 }[ev.key];
    if (ev.key === ' ' && ev.target.tagName === 'BUTTON') return;
    if (saut) { ev.preventDefault(); va(n + saut); } else if (ev.key === 'Home') va(0); else if (ev.key === 'End') va(PAS.length - 1);
    else if (/^\d$/.test(ev.key) && debut[+ev.key] !== undefined) va(debut[+ev.key]);
    else if (ev.key.toLowerCase() === 'f') document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  });
  addEventListener('resize', () => { neuve = true; });
  if (calme) svg.pauseAnimations();
  tourne.setAttribute('transform', `rotate(${angle} ${RADIO})`);
  va(n, true); requestAnimationFrame(image);
})();
