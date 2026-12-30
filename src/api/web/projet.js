'use strict';

// Shared by projet.html and deep-learning.html. The report is readable without JS. The URL identifies a chapter, including
// when a visitor follows a link from the home page or uses the back button.
const chapters = [...document.querySelectorAll('.step')];
const chapterLinks = [...document.querySelectorAll('.index a')];
const results = document.querySelector('#resultats');
const mode = document.querySelector('#mode');
const present = document.querySelector('#present');
const pager = document.querySelector('.pager');
const previous = document.querySelector('#previous');
const next = document.querySelector('#next');
const position = document.querySelector('#position');
const pageLink = document.querySelector('.masthead nav [aria-current]');
// Absent on the deep learning page: the menu points to the results of the project
const resultsLink = document.querySelector(`.masthead a[href="${location.pathname}#resultats"]`);
let continuous = false;
let presenting = false;
let current = 0;

function render(moveFocus) {
  const atResults = location.hash === '#' + results.id;
  if (!atResults) {
    current = Math.max(0, chapters.findIndex(section => '#' + section.id === location.hash));
  }

  document.body.classList.toggle('presenting', presenting);
  document.body.classList.toggle('conclusion', presenting && atResults);
  const back = document.querySelector('#return-step');
  back.hidden = !presenting;
  back.hash = chapters[current].id;
  mode.hidden = presenting;
  mode.textContent = continuous ? 'Étape par étape' : 'Tout afficher';
  present.querySelector('span').textContent = presenting ? 'Quitter' : 'Présenter';
  pageLink.setAttribute('aria-current', atResults && resultsLink ? 'false' : 'page');
  resultsLink?.setAttribute('aria-current', atResults ? 'location' : 'false');
  chapters.forEach((section, i) => {
    section.hidden = !continuous && i !== current;
    chapterLinks[i].setAttribute('aria-current', i === current ? 'step' : 'false');
  });

  pager.hidden = continuous;
  previous.disabled = current === 0;
  next.querySelector('b').textContent = current === chapters.length - 1 ? 'Résultats' : 'Suivante';
  position.textContent = (current + 1) + ' / ' + chapters.length;

  const target = atResults ? results : chapters[current];
  if (moveFocus) target.querySelector('h2').focus({ preventScroll: true });
  if (location.hash === '#contenu') return;
  if (presenting || (!atResults && !continuous && window.innerWidth > 760)) {
    window.scrollTo(0, 0);
  } else if (location.hash || moveFocus) {
    target.scrollIntoView({ block: 'start' });
  }
}

function navigate(index) {
  if (index < 0 || index > chapters.length) return;
  const id = index === chapters.length ? results.id : chapters[index].id;
  if (location.hash === '#' + id) render(true);
  else location.hash = id;
}

present.hidden = false;
present.onclick = () => {
  presenting = !presenting;
  continuous = false;
  render(true);
};
mode.onclick = () => {
  continuous = !continuous;
  render(false);
};
previous.onclick = () => navigate(current - 1);
next.onclick = () => navigate(current + 1);
window.addEventListener('hashchange', () => render(true));
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && presenting) {
    present.click();
    return;
  }
  if (continuous || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
  if (event.target.closest('input, textarea, select, [contenteditable]')) return;

  event.preventDefault();
  if (location.hash === '#' + results.id) {
    if (event.key === 'ArrowLeft') navigate(current);
  } else {
    navigate(current + (event.key === 'ArrowLeft' ? -1 : 1));
  }
});
render(false);
