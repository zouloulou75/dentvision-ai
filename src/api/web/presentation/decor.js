'use strict';
// Engraving tools, and the drawing of one DENTEX radiograph, in its own pixels. Teeth sit where they really are; no pixel of the radiograph is published.
(() => {
  const { taille: [W, H], dents } = window.DONNEES;
  let graine = 7; const hasard = () => ((graine = (graine * 16807) % 2147483647) - 1) / 2147483646;
  const toile = document.createElement('canvas').getContext('2d');
  // Outlines in a unit square: y = 0 is the biting edge, y = 1 the tip of the root.
  const FORMES = {
    incisive: 'M.12 .03C.3 -.01 .7 -.01 .88 .03C.96 .15 .86 .36 .78 .46C.74 .7 .62 .94 .5 1C.38 .94 .26 .7 .22 .46C.14 .36 .04 .15 .12 .03Z',
    canine: 'M.5 0C.7 .04 .92 .16 .9 .28C.88 .4 .78 .44 .76 .52C.74 .75 .62 .95 .5 1C.38 .95 .27 .75 .24 .52C.22 .44 .12 .4 .1 .28C.08 .16 .3 .04 .5 0Z',
    premolaire: 'M.08 .14C.1 .03 .3 0 .4 .06C.5 .1 .55 .02 .7 .03C.88 .02 .95 .1 .93 .22C.92 .36 .82 .42 .8 .5C.78 .72 .66 .92 .52 1C.38 .94 .24 .72 .2 .5C.18 .42 .07 .34 .08 .14Z',
    molaire: 'M.02 .13C.02 .02 .15 0 .25 .04C.35 .07 .4 .03 .5 .06C.6 .03 .68 .07 .75 .04C.88 0 .98 .03 .98 .14C1 .28 .93 .38 .9 .46C.92 .66 .88 .86 .8 .99C.72 .98 .66 .8 .6 .58C.55 .5 .45 .5 .4 .58C.36 .8 .28 .98 .2 .99C.1 .85 .08 .66 .1 .46C.06 .38 0 .28 .02 .13Z',
  };
  const NERFS = {
    incisive: 'M.44 .3C.46 .5 .48 .75 .5 .93M.56 .3C.54 .5 .52 .75 .5 .93M.44 .3L.56 .3', canine: 'M.45 .28C.46 .5 .48 .78 .5 .94M.55 .28C.54 .5 .52 .78 .5 .94',
    premolaire: 'M.42 .3C.45 .5 .49 .75 .52 .93M.6 .3C.57 .5 .54 .75 .52 .93M.42 .3L.6 .3', molaire: 'M.27 .3C.3 .25 .7 .25 .73 .3M.27 .3C.26 .5 .22 .75 .2 .92M.73 .3C.75 .5 .79 .75 .8 .92M.36 .4C.33 .55 .28 .75 .24 .9M.64 .4C.68 .55 .73 .75 .77 .9M.36 .4C.45 .36 .55 .36 .64 .4',
  };
  const COL = 'M.12 .42C.3 .5 .45 .44 .5 .43C.6 .44 .72 .5 .88 .42';
  const genre = (n) => { const k = n % 10; return k < 3 ? 'incisive' : k === 3 ? 'canine' : k < 6 ? 'premolaire' : 'molaire'; };
  const place = (d, f) => d.replace(/(-?[\d.]+) (-?[\d.]+)/g, (_, x, y) => f(+x, +y).map((v) => v.toFixed(1)).join(' '));
  const el = (nom, o, enfants = '') => `<${nom} ${Object.entries(o).map(([k, v]) => `${k}="${v}"`).join(' ')}>${enfants}</${nom}>`;
  const trait = (d, w = 3, o = {}) => el('path', { class: 'trait', d, style: `--w:${w}`, ...o });

  /** Engraver's shading: short strokes on the right side of a closed shape. */
  function hachures(chemin, [x1, y1, x2, y2], pas, part) {
    const p = new Path2D(chemin); let d = '';
    for (let y = y1; y < y2; y += pas) {
      let droite = null, gauche = null;
      for (let x = x2; x > x1; x -= 3) { const dedans = toile.isPointInPath(p, x, y); if (dedans && droite === null) droite = x; if (!dedans && droite !== null) { gauche = x; break; } }
      if (droite === null) continue;
      const l = (droite - (gauche ?? x1)) * part * (0.55 + hasard() * 0.6);
      d += `M${(droite - 2).toFixed(0)} ${y.toFixed(0)}l${(-l).toFixed(0)} ${(l * 0.1).toFixed(0)}`;
    }
    return d;
  }
  function dent(n, [x1, y1, x2, y2]) {
    const haut = n < 30, w = x2 - x1, h = y2 - y1, cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
    // the three impacted teeth lie on their side in the bone
    const angle = { 18: 205, 28: 150, 38: -72 }[n];
    const f = angle === undefined ? (x, y) => [x1 + x * w, haut ? y2 - y * h : y1 + y * h]
      : (x, y) => { const a = (angle * Math.PI) / 180, L = 215, l = 150, u = (x - 0.5) * l, v = (y - 0.42) * L; return [cx + u * Math.cos(a) - v * Math.sin(a), cy + u * Math.sin(a) + v * Math.cos(a)]; };
    const g = genre(n), d = place(FORMES[g], f), marge = angle === undefined ? 0 : 60;
    return el('g', { id: `dent-${n}` }, el('path', { class: 'dent', d }) + trait(hachures(d, [x1 - marge, y1 - marge, x2 + marge, y2 + marge], 9, 0.36), 2, { opacity: 0.75 })
      + trait(place(COL, f), 2.4) + trait(place(NERFS[g], f), 1.6, { opacity: 0.65 }));
  }
  /** Smooth line through points; "courbe" takes points measured on a 1400 px wide copy of the radiograph. */
  const courbe = (points, ferme) => lisse(points.map(([x, y]) => [(x * W) / 1400, (y * W) / 1400]), ferme);
  function lisse(p, ferme) {
    const n = p.length, at = (i) => (ferme ? p[(i + n) % n] : p[Math.max(0, Math.min(n - 1, i))]);
    let d = `M${p[0].map((v) => v.toFixed(0)).join(' ')}`;
    for (let i = 0; i < (ferme ? n : n - 1); i++) {
      const [a, b, c, e] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
      d += `C${(b[0] + (c[0] - a[0]) / 6).toFixed(0)} ${(b[1] + (c[1] - a[1]) / 6).toFixed(0)} ${(c[0] - (e[0] - b[0]) / 6).toFixed(0)} ${(c[1] - (e[1] - b[1]) / 6).toFixed(0)} ${c[0].toFixed(0)} ${c[1].toFixed(0)}`;
    }
    return d + (ferme ? 'Z' : '');
  }
  const mandibule = courbe([[176, 172], [196, 158], [214, 178], [236, 208], [276, 214], [312, 188], [334, 184], [350, 214], [362, 290], [378, 360], [400, 412], [470, 424], [560, 426], [640, 422], [705, 420], [770, 422], [850, 424], [940, 420], [1000, 404], [1022, 352],
    [1034, 288], [1046, 214], [1062, 184], [1084, 188], [1120, 214], [1160, 208], [1182, 178], [1200, 158], [1220, 172], [1204, 230], [1182, 300], [1174, 390], [1150, 452], [1090, 492], [975, 542], [860, 584], [705, 610], [540, 588], [415, 542], [285, 492], [232, 454], [212, 392], [204, 300], [184, 230]], true);
  const maxillaire = courbe([[402, 300], [400, 225], [404, 150], [388, 96], [440, 112], [560, 100], [640, 120], [668, 190], [698, 214], [728, 190], [756, 120], [840, 100], [955, 112], [1010, 96], [994, 150], [998, 225], [996, 300], [930, 312], [820, 300], [698, 296], [580, 300], [470, 312]], true);
  const sinus = [courbe([[420, 130], [520, 118], [620, 128], [650, 175], [610, 208], [500, 214], [426, 196]], true), courbe([[748, 175], [778, 128], [880, 118], [976, 130], [972, 196], [898, 214], [788, 208]], true)];
  const os = (d, boite, pas, part) => el('path', { d, class: 'plein', style: '--w:6' }) + trait(hachures(d, boite, pas, part), 1.8, { opacity: 0.42 });
  const k = W / 1400;
  let graduations = '';
  for (let x = 0; x <= W; x += 100) graduations += `M${x} -40v${x % 500 ? -14 : -30}`;
  for (let y = 0; y <= H; y += 100) graduations += `M-40 ${y}h${y % 500 ? -14 : -30}`;
  const points = Array.from({ length: 320 }, () => `M${(300 + hasard() * 800) * k | 0} ${(440 + hasard() * 135) * k | 0}l${6 + hasard() * 12 | 0} ${hasard() * 8 - 4 | 0}`).join('');
  window.GRAVURE = { el, trait, lisse, hachures, place, hasard, FORMES, NERFS, COL };
  window.RADIO_DEFS = `<clipPath id="film"><rect x="14" y="14" width="${W - 28}" height="${H - 28}" rx="26"/></clipPath><clipPath id="os"><path d="${mandibule}"/></clipPath><clipPath id="verre"><circle id="rond" r="0"/></clipPath>`;
  window.RADIO_SVG = `<g id="tourne"><g class="radio"><image href="captures/radio.webp" width="${W}" height="${H}" clip-path="url(#film)"/></g>
    <rect width="${W}" height="${H}" rx="34" class="trait" style="--w:5"/><g class="dessin">
    ${trait(graduations, 3, { opacity: 0.55 })}
    ${os(maxillaire, [800, 180, 2130, 670], 15, 0.12)}${sinus.map((d) => trait(d, 3, { 'stroke-dasharray': '14 10', opacity: 0.6 })).join('')}
    ${trait(courbe([[698, 30], [694, 120], [699, 214]]), 3.5)}${trait(courbe([[520, 236], [620, 226], [698, 220], [780, 226], [880, 238]]), 4)}
    ${os(mandibule, [360, 320, 2580, 1300], 15, 0.13)}<g clip-path="url(#os)">${trait(points, 2, { opacity: 0.35 })}</g>
    ${trait(courbe([[340, 330], [380, 420], [470, 500], [560, 520]]), 2.6, { 'stroke-dasharray': '12 10', opacity: 0.6 })}${trait(courbe([[1056, 330], [1016, 420], [926, 500], [836, 520]]), 2.6, { 'stroke-dasharray': '12 10', opacity: 0.6 })}
    ${Object.entries(dents).sort(([a], [b]) => a % 10 - b % 10).map(([n, b]) => dent(+n, b)).join('')}
    <text x="70" y="${H - 48}" font-size="58" font-weight="600">R</text><text x="${W - 108}" y="${H - 48}" font-size="58" font-weight="600">L</text></g>
    <g id="outil" visibility="hidden"><g clip-path="url(#verre)"><rect width="${W}" height="${H}" fill="#050d12"/><image id="verre-image" href="captures/radio.webp" width="${W}" height="${H}"/></g><circle id="anneau" fill="none" stroke="#b8e4d4"/></g></g>
    <text x="0" y="${H + 74}" font-size="38">Radio dessinée pour le site, d’après une image de DENTEX (CC BY-NC-SA 4.0). Les positions sont réelles.</text>`;
})();
