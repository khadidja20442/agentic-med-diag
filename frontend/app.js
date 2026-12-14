(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const ease = 'cubic-bezier(.2,.78,.22,1)';
  const fileInput = $('file'), stage = $('stage'), dialog = $('viewer');
  let fileVersion = 0, current = null, dragDepth = 0, panelMotion, dialogMotion;

  function animate(el, frames, duration = 320) {
    if (reduced.matches || !el.animate) return null;
    return el.animate(frames, {duration, easing: ease});
  }
  const reveal = el => animate(el, [
    {opacity: 0, transform: 'translateY(9px) scale(.987)'},
    {opacity: 1, transform: 'translateY(0) scale(1)'}
  ]);
  function notify(message) { $('status').textContent = message; }

  // Hash routes work on a local file and on a static server.
  const pages = [...document.querySelectorAll('[data-page]')];
  const navigation = [...document.querySelectorAll('[data-nav]')];
  let activePage = null;
  let pageMotion;
  const background = window.medBackground;
  const motionToggle = $('motion-toggle');
  let motionPaused = reduced.matches;
  const homeMotion = $('home-motion');
  function syncMotion() {
    const isHome = activePage?.id === 'atlas';
    motionToggle.disabled = !isHome;
    motionToggle.setAttribute('aria-pressed', String(motionPaused));
    const label = motionPaused ? 'Play background animation' : 'Pause background animation';
    motionToggle.setAttribute('aria-label', label);
    motionToggle.title = label;
    homeMotion.setAttribute('aria-pressed', String(motionPaused));
    homeMotion.setAttribute('aria-label', label);
    homeMotion.title = label;
    homeMotion.firstElementChild.textContent = motionPaused ? '▷' : 'Ⅱ';
    $('motion-pause').hidden = motionPaused;
    $('motion-play').hidden = !motionPaused;
    background?.setRunning(isHome && !motionPaused && !document.hidden);
  }
  const toggleMotion = () => { motionPaused = !motionPaused; syncMotion(); };
  motionToggle.addEventListener('click', toggleMotion);
  homeMotion.addEventListener('click', toggleMotion);
  window.addEventListener('keydown', e => { if(e.code === 'Space' && activePage?.id === 'atlas' && !e.target.closest('a,button,input,textarea,select')) { e.preventDefault(); motionPaused = !motionPaused; syncMotion(); } });
  reduced.addEventListener('change', e => { motionPaused = e.matches; syncMotion(); });
  document.addEventListener('visibilitychange', syncMotion);

  history.scrollRestoration = 'manual';

  function showPage(moveFocus = false, nativeMorph = false) {
    const next = pages.find(page => '#' + page.id === location.hash) || pages[0];
    if (next === activePage) return;

    const previous = activePage;
    activePage = next;
    document.body.classList.toggle("is-home", next.id === "atlas");
    pageMotion?.cancel();
    pages.forEach(page => { page.hidden = page !== next; });
    navigation.forEach(link => {
      if (link.hash === '#' + next.id) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    });

    const title = $(next.getAttribute('aria-labelledby'));
    document.title = (next.id === 'atlas' ? 'Home' : title.textContent) + ' · MedGraphRAG';
    window.scrollTo(0, 0);
    if (moveFocus) title.focus({preventScroll:true});
    syncMotion();
    if (previous && !nativeMorph) pageMotion = reveal(next);
  }

  let transition = null;
  let navigationToken = 0;
  function transitionPage(link = null) {
    const destination = pages.find(page => '#' + page.id === location.hash) || pages[0];
    if (destination === activePage) return;
    const token = ++navigationToken;
    transition?.skipTransition?.();
    document.querySelectorAll('[data-morph-active]').forEach(el => {el.style.viewTransitionName='';el.removeAttribute('data-morph-active');});
    const heading = $(destination.getAttribute('aria-labelledby'));
    const setName = el => {if(el){el.style.viewTransitionName='route-morph';el.setAttribute('data-morph-active','');}};
    const clearName = el => {if(el){el.style.viewTransitionName='';el.removeAttribute('data-morph-active');}};
    if (reduced.matches) {showPage(true);return;}
    if (typeof document.startViewTransition === 'function') {
      setName(link);
      try {
        transition = document.startViewTransition(() => {
          if(token!==navigationToken)return;
          clearName(link);setName(heading);showPage(true,true);
        });
        transition.ready.catch(()=>{});
        transition.finished.catch(()=>{}).finally(()=>{if(token===navigationToken){clearName(heading);clearName(link);transition=null;}});
        return;
      } catch {clearName(link);clearName(heading);}
    }
    const origin=link?.getBoundingClientRect();
    showPage(true);
    if(origin && heading.animate){
      const target=heading.getBoundingClientRect();
      const ghost=document.createElement('div');ghost.className='morph-ghost';
      Object.assign(ghost.style,{left:origin.left+'px',top:origin.top+'px',width:origin.width+'px',height:origin.height+'px',borderRadius:'999px'});
      document.body.append(ghost);
      const motion=ghost.animate([{transform:'none',opacity:.85,borderRadius:'999px'},{transform:`translate(${target.left-origin.left}px,${target.top-origin.top}px) scale(${target.width/Math.max(1,origin.width)},${target.height/Math.max(1,origin.height)})`,opacity:0,borderRadius:'10px'}],{duration:520,easing:ease});
      motion.finished.then(()=>ghost.remove(),()=>ghost.remove());
    }
  }
  document.addEventListener('click', event => {
    const link = event.target.closest('a[href^="#"]');
    if (!link || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (!pages.some(page => link.hash === '#' + page.id)) return;
    if (link.hash === location.hash || '#'+activePage?.id === link.hash) {
      event.preventDefault();window.scrollTo({top:0,behavior:reduced.matches?'instant':'smooth'});return;
    }
    try {history.pushState(null, '', link.hash);} catch {return;}
    event.preventDefault();transitionPage(link);
  });
  window.addEventListener('hashchange', () => transitionPage());
  window.addEventListener('popstate', () => transitionPage());
  showPage();

  const question = $('question');
  const queryStatus = $('query-status');
  const copyQuestion = $('copy-question');
  const queryNote = 'Retrieve reference evidence using the local research API.';
  question.addEventListener('input', () => { copyQuestion.disabled = !question.value.trim(); queryStatus.textContent = queryNote; });
  $('clear-question').addEventListener('click', () => { question.value = ''; copyQuestion.disabled = true; queryStatus.textContent = queryNote; question.focus(); });
  copyQuestion.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(question.value.trim());
      queryStatus.textContent = 'Question copied. No clinical request was sent.';
    } catch {
      question.select();
      queryStatus.textContent = 'Question selected. Press Ctrl+C (or Command+C) to copy.';
    }
  });

  const tabs = [...document.querySelectorAll('[role="tab"]')];
  let activeTab = tabs[0];
  function placeLine() {
    const line = document.querySelector('.tab-line');
    line.style.transform = 'translateX(' + activeTab.offsetLeft + 'px)';
    line.style.width = activeTab.offsetWidth + 'px';
  }
  function selectTab(tab) {
    if (activeTab === tab) {
      animate(tab,[{transform:'translateY(1px)'},{transform:'translateY(0)'}],160);
      return;
    }
    activeTab = tab;
    panelMotion?.cancel();
    tabs.forEach(item => {
      const selected = item === tab;
      item.setAttribute('aria-selected', String(selected));
      item.tabIndex = selected ? 0 : -1;
      $(item.getAttribute('aria-controls')).hidden = !selected;
    });
    placeLine();
    panelMotion = reveal($(tab.getAttribute('aria-controls')));
  }
  tabs.forEach((tab,i) => {
    tab.addEventListener('click', () => selectTab(tab));
    tab.addEventListener('keydown', e => {
      const last = tabs.length - 1;
      const next = {ArrowRight:(i+1)%tabs.length, ArrowLeft:(i+last)%tabs.length, Home:0, End:last}[e.key];
      if (next === undefined) return;
      e.preventDefault(); tabs[next].focus();selectTab(tabs[next]);
    });
  });
  new ResizeObserver(placeLine).observe(document.querySelector('.tabs'));
  document.fonts?.ready.then(placeLine);placeLine();

  function setError(message) {
    $('error').textContent = message;
    if(message) animate(stage,[{transform:'translateX(-3px)'},{transform:'translateX(2px)'},{transform:'translateX(0)'}],220);
  }
  function showCurrent() {
    const loaded = Boolean(current);
    $('empty').hidden = loaded;
    $('loaded').hidden = !loaded; $('filebar').hidden = !loaded;
    stage.dataset.mode = loaded ? 'ready' : 'empty';
    $('study-state').textContent = loaded ? 'Image selected' : 'No image selected';
    $('review-source').textContent = loaded ? current.name : 'No image selected';
    $('review-image').hidden = !loaded;
    if (loaded) {
      $('review-image').src = current.url;
      $('preview').src = current.url;
      $('filename').textContent = current.name;
      $('dimensions').textContent = current.width + ' × ' + current.height + ' px';
    } else {
      $('preview').removeAttribute('src');
      $('review-image').removeAttribute('src');
      $('filename').textContent = ''; $('dimensions').textContent = '';
    }
    reveal(loaded ? $('loaded') : $('empty'));
    clearResults(); syncAnalysis();
  }
  async function selectFile(file) {
    const version = ++fileVersion;
    setError('');
    if(!file) return;
    if(!['image/png','image/jpeg','image/webp'].includes(file.type)) {
      setError('Choose a PNG, JPG or WebP image.');return;
    }
    const url = URL.createObjectURL(file);
    const img = new Image();
    try {
      await new Promise((ok,fail) => {img.onload=ok;img.onerror=fail;img.src=url;});
      if(version !== fileVersion){URL.revokeObjectURL(url);return;}
      if(!img.naturalWidth || !img.naturalHeight) throw new Error('empty image');
      const old = current;
      current = {file,url,name:file.name,width:img.naturalWidth,height:img.naturalHeight};
      showCurrent(); if(old) URL.revokeObjectURL(old.url);
      notify('Image ready for preview.'); $('enlarge').focus({preventScroll:true});
    } catch {
      URL.revokeObjectURL(url);
      if(version===fileVersion)setError('This image could not be opened. Try another file.');
    }
  }
  function openPicker(e) {
    animate(e.currentTarget,[{transform:'scale(.96)'},{transform:'scale(1)'}],200);
    fileInput.click();
  }
  $('choose').addEventListener('click',openPicker);
  $('replace').addEventListener('click',openPicker);
  fileInput.addEventListener('change',() => {
    const file=fileInput.files[0]; fileInput.value=''; if(file)selectFile(file);
  });
  $('remove').addEventListener('click',() => {
    ++fileVersion; const old=current; current=null; setError('');showCurrent();
    if(old) URL.revokeObjectURL(old.url); $('choose').focus({preventScroll:true});notify('Image removed.');
  });
  stage.addEventListener('dragenter',e=>{e.preventDefault();if(++dragDepth===1)stage.classList.add('drag');});
  stage.addEventListener('dragover',e=>{e.preventDefault();e.dataTransfer.dropEffect='copy';});
  stage.addEventListener('dragleave',e=>{e.preventDefault();if(--dragDepth<=0){dragDepth=0;stage.classList.remove('drag');}});
  stage.addEventListener('drop',e=>{
    e.preventDefault();stage.classList.remove('drag');dragDepth=0;
    if(e.dataTransfer.files.length!==1){setError('Choose one image at a time.');return;}
    selectFile(e.dataTransfer.files[0]);
  });

  function imageTransform() {
    const origin=$('preview').getBoundingClientRect(), end=$('full-image').getBoundingClientRect();
    const x=origin.left+origin.width/2-end.left-end.width/2;
    const y=origin.top+origin.height/2-end.top-end.height/2;
    const scale=Math.min(origin.width/end.width,origin.height/end.height);
    return 'translate('+x+'px,'+y+'px) scale('+Math.min(scale,1)+')';
  }
  let closing=false;
  $('enlarge').addEventListener('click',()=>{
    if(!current || dialog.open) return;
    $('full-image').src=current.url; $('viewer-title').textContent=current.name;
    dialog.showModal();$('close-view').focus({preventScroll:true});
    dialogMotion=animate($('full-image'),[{transform:imageTransform(),opacity:.45},{transform:'none',opacity:1}],370);
  });
  function closeViewer() {
    if(!dialog.open || closing)return;
    closing=true;dialogMotion?.cancel();
    const motion=animate($('full-image'),[{opacity:1,transform:'none'},{opacity:0,transform:imageTransform()}],210);
    const finish=()=>{dialog.close();closing=false;$('full-image').removeAttribute('src');$('enlarge').focus({preventScroll:true});};
    if(motion)motion.finished.then(finish,finish);else finish();
  }

  // Integration: same-origin API, no medical data persisted by the browser.
  let apiMode = null, analyzing = false, requestVersion = 0;
  const analyzeButton = $('analyze-study'), replayButton = $('replay-study'), archiveSelect = $('archive-study');
  const paneDescription = $('pane-description'), paneFindings = $('pane-findings'), graphResults = $('graph-results');
  const initial = [paneDescription.innerHTML,paneFindings.innerHTML,graphResults.innerHTML];
  function syncAnalysis(){analyzeButton.disabled = analyzing || apiMode !== 'live' || !current; replayButton.disabled = analyzing || !archiveSelect.value;}
  function clearResults(){++requestVersion; paneDescription.innerHTML=initial[0];paneFindings.innerHTML=initial[1];graphResults.innerHTML=initial[2];$('analysis-status').textContent='';}
  function add(parent, tag, value, cls){const el=document.createElement(tag); if(cls)el.className=cls;el.textContent=value;parent.append(el);return el;}
  async function api(path,options){const res=await fetch(path,options);const body=await res.json();if(!res.ok)throw new Error(typeof body.detail==='string'?body.detail:'Request failed');return body;}
  function evidenceList(parent, evidence){if(!evidence.length){add(parent,'p','No matching reference evidence.');return;}for(const e of evidence){const block=add(parent,'div','','evidence-item');add(block,'strong',`${e.evidence_id} · Study ${e.study_id} · ${e.label}`);add(block,'p',e.quote);}}
  function renderResult(d){paneDescription.replaceChildren();add(paneDescription,'h4',d.report_kind);add(paneDescription,'p',d.warning);add(paneDescription,'pre',d.report,'report-text');if(d.historical_graphrag_report){add(paneDescription,'h4','Previously generated GraphRAG report (historical)');add(paneDescription,'pre',d.historical_graphrag_report,'report-text');}add(paneDescription,'p',`Mode: ${d.mode} · learned ranking: ${d.graph_learning_used?'enabled':'not enabled'}`);
    paneFindings.replaceChildren();add(paneFindings,'h4','OR candidate findings — not diagnoses');for(const [name,value] of Object.entries(d.or_vector)){add(paneFindings,'p',`${name}: ${value?'candidate detected':'not predicted'}`,value?'candidate-positive':'');}add(paneFindings,'h4','Reference examples');evidenceList(paneFindings,d.evidence);
    graphResults.replaceChildren();add(graphResults,'h3','Study evidence graph');add(graphResults,'p','Predictions and reference examples are separate from confirmed clinical facts.');const nodeMap=Object.fromEntries(d.graph.nodes.map(n=>[n.id,n]));const list=add(graphResults,'div','','graph-links');for(const edge of d.graph.edges){const item=add(list,'div','','evidence-item');add(item,'strong',`${nodeMap[edge.source].label} → ${nodeMap[edge.target].label}`);add(item,'p',edge.type);if(nodeMap[edge.target].quote)add(item,'p',nodeMap[edge.target].quote);}if(!d.graph.edges.length)add(list,'p','No positive prediction links.');}
  async function runAnalysis(replayMode){const token=++requestVersion;analyzing=true;syncAnalysis();$('analysis-status').textContent='Processing research request…';try{let result;if(replayMode){result=await api('/api/studies/'+encodeURIComponent(archiveSelect.value));}else{const form=new FormData();form.append('file',current.file);result=await api('/api/analyze',{method:'POST',body:form});}if(token!==requestVersion)return;if(replayMode){if(current){URL.revokeObjectURL(current.url);current=null;showCurrent();} $('review-source').textContent='Archived study '+result.study_id+' (no image loaded)';}renderResult(result);$('analysis-status').textContent='Research results ready.';location.hash='review';}catch(e){if(token===requestVersion)$('analysis-status').textContent=e.message;}finally{analyzing=false;syncAnalysis();}}
  analyzeButton.addEventListener('click',()=>runAnalysis(false));replayButton.addEventListener('click',()=>runAnalysis(true));archiveSelect.addEventListener('change',syncAnalysis);
  $('ask-question').addEventListener('click',async()=>{const btn=$('ask-question');btn.disabled=true;const q=question.value.trim();queryStatus.textContent='Retrieving reference evidence…';$('query-result').replaceChildren();try{const d=await api('/api/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});if(question.value.trim()!==q)return;add($('query-result'),'p',d.answer);evidenceList($('query-result'),d.evidence);queryStatus.textContent=d.warning;}catch(e){queryStatus.textContent=e.message;}finally{btn.disabled=!question.value.trim();}});
  question.addEventListener('input',()=>{$('ask-question').disabled=!apiMode||!question.value.trim();$('query-result').replaceChildren();});$('clear-question').addEventListener('click',()=>{$('ask-question').disabled=true;$('query-result').replaceChildren();});
  (async()=>{try{const h=await api('/api/health');apiMode=h.mode;$('analysis-status').textContent=apiMode==='live'?'Live GPU mode.':'Replay mode: select an archived study; upload is preview only.';$('ask-question').disabled=!question.value.trim();syncAnalysis();try{const d=await api('/api/studies');for(const sid of d.study_ids){const opt=document.createElement('option');opt.value=sid;opt.textContent='Study '+sid;archiveSelect.append(opt);}}catch(e){archiveSelect.options[0].textContent='No archived studies configured';}}catch(e){$('analysis-status').textContent='API unavailable. Start the backend; file preview still works.';queryStatus.textContent='API unavailable.';}})();

  $('close-view').addEventListener('click',closeViewer);
  dialog.addEventListener('cancel',e=>{e.preventDefault();closeViewer();});
  dialog.addEventListener('click',e=>{if(e.target===dialog)closeViewer();});
})();
