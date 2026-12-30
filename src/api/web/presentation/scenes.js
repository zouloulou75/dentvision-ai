'use strict';
// The story. Camera: c = point looked at, l = width seen (pixels of the radiograph), nuit = 1 shows the film, tour = rotation.
// outil = what the mouse does: lampe (shows the film under the drawing), loupe (magnifies), tourne (turns the radiograph), carte (click a place).
const RADIO = [1476, 658], HAUT = [1476, 1000]; // HAUT leaves room for the panel under the radiograph
const LIEU = { lancement: [-2200, 3200], donnees: [-2200, 658], essais_ml: [-2200, -1900], machine: [1476, -1900], portes: [5150, 690], suite: [5150, 3200] };
const vers = (lieu, dx = 0, dy = 0) => [LIEU[lieu][0] + dx, LIEU[lieu][1] + dy];
const centre = ([x, y, w, h]) => [x + w / 2, y + h / 2];
const pct = (v) => `${Math.round(v * 100)} %`, fr = (v, d = 3) => v.toFixed(d).replace('.', ',');
const NOMS = { Impacted: 'Dent incluse', Caries: 'Carie', 'Deep Caries': 'Carie profonde', 'Periapical Lesion': 'Lésion périapicale' };
const PLURIEL = { Impacted: 'Dents incluses', Caries: 'Caries', 'Deep Caries': 'Caries profondes', 'Periapical Lesion': 'Lésions périapicales' };
const { normale, envers } = DONNEES.reponses, carie = DONNEES.expert.find((a) => a.type === 'Caries').box, incluse = (n) => normale.find((d) => d.tooth === n);

// Boxes fixed on the upright radiograph
const CADRES = [
  ...normale.map((d) => ({ id: `d${d.tooth}`, box: d.box, classe: { 28: 'droite', 38: 'droite bas' }[d.tooth], texte: `Dent ${d.tooth}, incluse · confiance ${pct(d.confidence)}` })),
  { id: 'carie', box: carie, classe: 'manque', texte: 'Carie de la dent 17, manquée' },
];

// Panels shown under the radiograph
const barres = (titre, lignes) => `<div class="tableau"><p>${titre}</p>${lignes.map(([t, v, faible]) => `<div class="ligne"><span>${t}</span><i style="--v:${v}" class="${faible ? 'faible' : ''}"></i><b>${pct(v)}</b></div>`).join('')}</div>`;
const copie = (a) => { const r = DONNEES.angles[a / 10], n = {}; r.vu.forEach((d) => { n[d.type] = (n[d.type] || 0) + 1; });
  const dit = Object.entries(n).map(([t, k]) => `${k} ${(k > 1 ? PLURIEL : NOMS)[t].toLowerCase()}`).join(', ') || 'rien';
  return `<div><p>Réponse du VAE, radio tournée de ${a}°</p><b>${r.raisons.length ? 'Image signalée' : 'Image acceptée'}</b><div class="jauge ${r.raisons.length ? 'haute' : ''}" style="--v:${r.error}"><i></i><u></u></div><p class="dit">Erreur ${fr(r.error)}. YOLO, lui, répond : ${dit}.</p></div>`; };

const SCENES = [
  {
    nom: 'Ouverture', date: 'DentVision AI', classe: 'ouverture', surtitre: 'Projet MLOps et deep learning · TEK-UP 2026', titre: 'Que voit la machine dans cette bouche ?',
    chiffres: [],
    pas: [{ c: RADIO, l: 5050, outil: 'lampe', detail: 'Passez la souris ou le doigt sur le dessin : la radio est dessous.' }],
    bas: `<ul class="equipe"><li><img src="../equipe/alaa.jpg" alt=""><span><b>Alaa Eddine Zamouri</b>Équipe</span></li><li><img src="../equipe/molka.jpg" alt=""><span><b>Molka Cherni</b>Équipe</span></li><li><img src="../equipe/haythem.jpg" alt=""><span><b>Haythem Ghazouani</b>Encadrant MLOps</span></li><li><img src="../equipe/nadjib.jpg" alt=""><span><b>Nadjib Mohamed Mehdi Bendaoud</b>Encadrant deep learning</span></li></ul>`,
  },
  {
    nom: 'Le lancement', date: '24 nov.', surtitre: '24 novembre · le lancement', titre: 'Quatre anomalies à trouver.',
    chiffres: [['4', 'anomalies à reconnaître'], ['0,80', 'mAP50 visée au départ']],
    pas: [
      { nom: 'Les quatre', c: vers('lancement', -40, 20), l: 4750, detail: 'Le sujet est validé : aider à lire une radio panoramique. Survolez ou touchez chaque anomalie.' },
      { nom: 'La plus dure', c: vers('lancement', -560, -440), l: 2100, detail: 'Une carie est un petit détail dans une dent. C’est elle qui nous a donné le plus de mal.' },
    ],
  },
  {
    nom: 'Les données', date: '2 déc.', surtitre: '24 novembre au 2 décembre · les données', titre: 'Des radios annotées par des experts.',
    chiffres: [['677', 'radios pour apprendre et choisir'], ['46', 'radios pour la note finale'], ['3 521', 'anomalies annotées']],
    pas: [
      { nom: 'Toutes les radios', c: vers('donnees', 45, 20), l: 4950, detail: 'Chaque petit film représente une vraie radio de DENTEX, un jeu public. DVC garde chaque version.' },
      { nom: 'Les 46', c: vers('donnees', 1000, -330), l: 2300, detail: 'Ces 46 radios restent fermées jusqu’au 28 décembre. Aucun modèle ne les voit avant.' },
      { nom: 'Les anomalies', c: vers('donnees', -130, 560), l: 3050, detail: 'Il y a près de 14 fois plus de caries que de lésions périapicales. Un modèle apprend mal ce qu’il voit rarement.' },
    ],
    pieces: [['fichier', 'Contrôle des données', 'dentex_audit.md'], ['fichier', 'Pipeline DVC', 'dvc.yaml']],
  },
  {
    nom: 'Entraînements', date: '3 déc.', droite: true, surtitre: '3 décembre · les entraînements', titre: 'Cinq entraînements en un seul jour.',
    chiffres: [['0,474', 'meilleure mAP50 sur Dev'], ['9,4 M', 'paramètres à régler']],
    pas: [
      { nom: 'Les cinq', c: vers('essais_ml', 20, -20), l: 4750, detail: 'Chaque crête est un entraînement de YOLO. Plus elle monte, plus il trouve juste.' },
      { nom: 'Le sommet', c: vers('essais_ml', 425, 115), l: 2180, detail: 'yolo11s en 1024 pixels va le plus haut, mais de peu. Nous gardons l’époque 23 sur 33.', photo: { box: [-2200 + 490, -1900 + 200, 520, 325], src: 'captures/mlflow.webp', nom: 'MLflow, le 30 décembre' } },
    ],
    pieces: [['capture', 'Les essais dans MLflow', 'captures/mlflow.webp'], ['fichier', 'Courbe complète', 'results_yolo11s-1024.csv']],
  },
  {
    nom: 'Chaîne MLOps', date: '27 déc.', surtitre: '27 et 28 décembre · la chaîne MLOps', titre: 'Huit machines pour aller jusqu’au site.',
    chiffres: [['282', 'tests automatiques'], ['2 min 51', 'pour tester et mettre en ligne'], ['29', 'modifications fusionnées']],
    pas: [
      { nom: 'La chaîne', c: vers('machine', 20, 40), l: 4850, detail: 'Chaque dent est une version du projet. Survolez ou touchez une machine pour voir son rôle.' },
      { nom: 'Mise en ligne', c: vers('machine', 655, 420), l: 2150, detail: 'La nouvelle version démarre à côté de l’ancienne. Si elle répond bien, les visiteurs changent de porte.', photo: { box: [1476 + 640, -1900 - 20, 640, 400], src: 'captures/actions.webp', nom: 'GitHub Actions, le 30 décembre' } },
      { nom: 'Surveillance', c: vers('machine', -760, 420), l: 2150, detail: 'Grafana montre l’état du site. Si les nouvelles radios changent trop, Prefect relance l’entraînement.', photo: { box: [1476 - 775, -1900 + 118, 630, 394], src: 'captures/grafana.webp', nom: 'Grafana, le 30 décembre' } },
    ],
    pieces: [['capture', 'Grafana', 'captures/grafana.webp'], ['capture', 'GitHub Actions', 'captures/actions.webp'], ['capture', 'Prefect', 'captures/prefect.webp']],
  },
  {
    nom: 'YOLO', date: '28 déc.', surtitre: '28 décembre · YOLO passe l’examen', titre: 'Il trouve les dents incluses, mais manque la carie.',
    chiffres: [['90 %', 'des dents incluses retrouvées'], ['40 %', 'des caries retrouvées'], ['0,478', 'mAP50, 46 radios finales']],
    pas: [
      { nom: 'À vous', c: RADIO, l: 5050, nuit: 1, outil: 'loupe', detail: 'Un expert a noté trois dents incluses et une carie. Trouvez les dents couchées avec la loupe.' },
      { nom: 'Dent 38', c: centre(incluse(38).box), l: 1150, nuit: 1, cadres: ['d38'], detail: 'Couchée dans l’os, elle ne peut pas sortir. YOLO la reconnaît à sa forme et à sa position.' },
      { nom: 'Dents 18 et 28', c: [1476, 560], l: 2900, nuit: 1, cadres: ['d18', 'd28', 'd38'], detail: 'Deux autres dents incluses, en haut. YOLO est moins sûr de lui, mais il a raison.' },
      { nom: 'La carie', c: centre(carie), l: 950, nuit: 1, cadres: ['carie'], detail: 'L’expert a marqué une carie ici. YOLO ne signale rien.' },
      { nom: 'Second avis', c: HAUT, l: 5050, nuit: 1, cadres: ['d38'], detail: 'Un modèle plus simple mesure la région : taille, contraste, position. Ici, il confirme YOLO.', panneau: barres('Second avis sur la dent 38 (régression logistique)', Object.entries(DONNEES.avis).sort((a, b) => b[1] - a[1]).map(([k, v]) => [NOMS[k], v])) },
      { nom: 'La note', c: HAUT, l: 5050, nuit: 1, detail: 'Nous visions 0,80. Sur 46 radios jamais vues, nous obtenons 0,478. Les caries restent à améliorer.', panneau: barres('Anomalies retrouvées sur les 46 radios finales', [['Dents incluses', 0.9], ['Caries profondes', 0.5625], ['Caries', 0.396, 1], ['Lésions périapicales (9 cas)', 0.2765, 1]]) },
    ],
    pieces: [['page', 'Essayer avec une radio', '/app/'], ['fichier', 'Réponse de l’API', 'detect-endroit.json'], ['fichier', 'Évaluation finale', 'evaluation_benchmark_yolo11s-1024.json']],
  },
  {
    nom: 'VAE', date: '29 déc.', surtitre: '29 décembre · le VAE surveille l’image', titre: 'Et si la radio arrivait de travers ?',
    chiffres: [['98 %', 'des radios à l’envers signalées'], ['7 %', 'des radios normales signalées à tort']],
    pas: [
      { nom: 'À l’endroit', c: HAUT, l: 5050, nuit: 1, detail: 'Le VAE résume la radio en 32 nombres, puis la redessine. La copie est assez proche : image acceptée.', panneau: copie(0) },
      { nom: 'À vous de tourner', c: HAUT, l: 5050, nuit: 1, outil: 'tourne', detail: 'Glissez de gauche à droite. Ce sont les vraies réponses des modèles à la vraie radio, tous les 10 degrés.' },
      { nom: 'YOLO se trompe', c: RADIO.map((v, i) => centre(envers[0].box)[i]), l: 1500, nuit: 1, tour: 180, angle: 180, detail: 'À l’envers, il ne voit plus aucune des quatre anomalies et invente une lésion.', alerte: true },
      { nom: 'Le VAE prévient', c: HAUT, l: 5050, nuit: 1, tour: 180, tampon: 'Image signalée', detail: 'La copie est mauvaise, car il n’a appris que des radios à l’endroit. Le dentiste est averti.', panneau: copie(180) },
    ],
    pieces: [['page', 'Comprendre le VAE', '/deep-learning#vae'], ['fichier', 'Réponse de l’API', 'detect-envers.json']],
  },
  {
    nom: 'Les essais', date: '30 déc.', droite: true, surtitre: '29 et 30 décembre · les essais', titre: 'Trois idées testées, aucune adoptée.',
    chiffres: [['0,715', 'score de ResNet18, contre 0,556'], ['47 %', 'des lésions périapicales, contre 80 %']],
    pas: [
      { nom: 'Les trois portes', c: vers('portes'), l: 4850, detail: 'Pour entrer en service, un modèle doit passer une règle écrite avant l’essai.' },
      { nom: 'ResNet18', c: vers('portes', 0, -105), l: 2250, detail: 'Il retrouve 89 % des caries au lieu de 57 %, mais il oublie trop de lésions périapicales. La règle dit non.' },
    ],
    pieces: [['fichier', 'Les règles écrites avant', 'REGLES.md'], ['fichier', 'Résultats de ResNet18', 'essai-resnet18.json']],
  },
  {
    nom: 'La suite', date: 'Après', surtitre: 'Après le 30 décembre 2026', titre: 'Et maintenant ?',
    chiffres: [['3', 'réseaux en service'], ['1', 'site ouvert à tous'], ['36', 'jours, du 24 novembre au 30 décembre']],
    pas: [
      { nom: 'La suite', c: vers('suite', 0, 30), l: 4750, detail: 'Quatre directions pour continuer. Survolez ou touchez les panneaux.' },
      { nom: 'Tout le voyage', c: [1640, 420], l: 17700, outil: 'carte', detail: 'Voici tout le projet. Choisissez un lieu pour y retourner.' },
    ],
    pieces: [['page', 'Espace dentiste', '/app/'], ['page', 'Parcours MLOps', '/projet'], ['page', 'Deep learning', '/deep-learning']],
  },
];
