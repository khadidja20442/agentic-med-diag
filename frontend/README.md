# MedGraphRAG — Respira cinematic frontend

Full standalone HTML/CSS/JavaScript frontend, based on the previous cinematic version. No npm, external CDN, video or API key required.

## Run
Extract the ZIP, back up your existing frontend directory, and replace it with the extracted `frontend` folder. Open `index.html`, double-click `Start-Frontend.bat` on Windows, or run `python -m http.server 8000` inside `frontend` and visit http://localhost:8000. For VS Code, Live Server also works.

## UI
- Original user-selected medical lung artwork, no video compression.
- Home has no navbar or desktop scroll bar. Two glass buttons sit directly over the background. A discrete pause button is at the bottom left; Space also pauses/resumes when focus is not in an interactive control.
- Other pages use individual translucent navigation buttons with no visible full-width bar. They retain image upload/drag-drop/preview, image enlargement, study review tabs, graph placeholder, query draft and About page.
- Native View Transition API morphs the clicked navigation button into the destination heading, with an animated shared surface fallback in older browsers. Hover/press uses shape, light and scale transitions. Reduced-motion preference is respected.

## Edit the motion
- `assets/live-background.js`: `config` controls breathing period, amplitude, light speed, strength and frame rate. Breathing is a localized 2D approximation, not an anatomical simulation. Light paths approximate the lines in the artwork.
- `index.html`: SVG paths in `#paths` define flowing highlights.
- `style.css`: final section `RESPIRA` defines palette, transparent buttons, layout and transitions.
- `app.js`: routing and shared-element morph.
- `assets/media/hero-lungs.webp`: selected source image (1672 × 941).

## Backend
No clinical API was connected in the supplied frontend. This redesign does not create medical diagnoses, answers, or graph retrieval. Images stay local; the existing restrictive Content Security Policy is retained. Connect the actual backend separately when available.

## Validation
JavaScript syntax, asset references and ZIP integrity checked. Chromium inline-equivalent smoke test verified animation, pause, route transitions, image selection, review tabs, query draft and mobile horizontal layout. Direct localhost navigation was blocked by the sandbox's browser policy, so packaged file/HTTP loading was not tested directly here.
