'use strict';
// Home page: the generic 3D dentition of dentition.js, with one example of each anomaly.
// A button turns the model towards its tooth. The colours come from the buttons.
const buttons = [...document.querySelectorAll('#anomalies button')];
const canvas = document.getElementById('gl');
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const findings = Object.fromEntries(buttons.map((b) => [b.dataset.tooth, {
  cls: b.dataset.name,
  color: getComputedStyle(b).getPropertyValue('--c').trim().match(/\w\w/g).map((v) => parseInt(v, 16) / 255),
}]));

try {
  const viewer = DentVisionDentition.createViewer(canvas, findings, { yaw: -85, pitch: 25, dist: 180, opening: 34, target: [0, 8, -30], fov: 30 });
  let turn = 0;

  function turnTo(yaw, duration) {
    const id = ++turn, from = viewer.state.yaw, start = performance.now();
    requestAnimationFrame(function step(now) {
      if (id !== turn) return; // another button was pressed
      const t = calm ? 1 : Math.min(1, Math.max(0, (now - start) / duration));
      viewer.state.yaw = from + (yaw - from) * (1 - (1 - t) ** 3);
      viewer.draw();
      if (t < 1) requestAnimationFrame(step);
    });
  }

  for (const button of buttons) {
    button.setAttribute('aria-pressed', 'false');
    button.onclick = () => {
      const tooth = Number(button.dataset.tooth);
      for (const other of buttons) other.setAttribute('aria-pressed', String(other === button));
      viewer.update(findings, tooth);
      turnTo([2, 3].includes(Math.floor(tooth / 10)) ? 48 : -48, 700);
    };
  }
  new ResizeObserver(() => {
    canvas.width = canvas.clientWidth * devicePixelRatio; canvas.height = canvas.clientHeight * devicePixelRatio;
    viewer.draw();
  }).observe(canvas);
  turnTo(-34, 1800); // the four examples are visible from here
} catch { // no WebGL2: the four definitions are enough
  canvas.hidden = true;
}
