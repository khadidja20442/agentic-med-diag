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
    if(typeof analyzing!=='undefined'&&analyzing)return;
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

  // Same-origin research API. Archive and fresh analysis are separate workflows.
  let apiMode = null, kaggleReady=false, localReady=false, localMissing=[], analyzing = false, requestVersion = 0, archiveIds = [], reviewBlobUrl = null, reviewExport = null;
  const analyzeButton = $('analyze-study'), replayButton = $('replay-study'), archiveSelect = $('archive-study');
  const paneDescription = $('pane-description'), paneFindings = $('pane-findings'), graphResults = $('graph-results');
  const initial = [paneDescription.innerHTML,paneFindings.innerHTML,graphResults.innerHTML];
  const modeSelect=$('execution-mode');
  const chosenMode=()=>apiMode==='unified'?(modeSelect.querySelector('input:checked')?.value||'local'):apiMode;
  const canAnalyze=()=>chosenMode()==='live'||(chosenMode()==='kaggle'&&kaggleReady)||(chosenMode()==='local'&&localReady);
  function syncAnalysis(){analyzeButton.disabled=analyzing||!canAnalyze()||!current;replayButton.disabled=analyzing||!apiMode||!archiveSelect.value;$('import-kaggle').disabled=analyzing;modeSelect.disabled=analyzing;$('refresh-runtime').disabled=analyzing;$('choose').disabled=analyzing;$('replace').disabled=analyzing;$('remove').disabled=analyzing;}
  function modeMessage(){
    if(chosenMode()==='local')return localReady?'Local CPU: DenseNet121, evidence retrieval and R-GCN. No MedGemma or OR fusion.':'Local CPU not ready: '+localMissing.join(', ');
    if(chosenMode()==='kaggle')return kaggleReady?'Kaggle GPU: full pipeline. A private research job may queue.':'Kaggle access probe not yet passed. Local CPU is still available if configured.';
    return apiMode==='live'?'Select an image and run live analysis.':apiMode==='replay'?'Open a saved study or import a GPU result.':'Start the local application.';
  }
  function refreshModeText(){if(apiMode==='unified')$('live-mode').textContent=chosenMode()==='local'?(localReady?'Local CPU · classification ready':'Local CPU · setup required'):(kaggleReady?'Kaggle GPU · probe passed':'Kaggle GPU · probe required');$('analysis-status').textContent=modeMessage();syncAnalysis();}
  modeSelect.addEventListener('change',refreshModeText);
  $('refresh-runtime').addEventListener('click',async()=>{try{const h=await api('/api/health');if(h.mode!==apiMode)throw new Error('Backend mode changed; reload this page.');kaggleReady=Boolean(h.kaggle_ready);localReady=Boolean(h.local_cpu?.ready);localMissing=h.local_cpu?.missing||[];refreshModeText();}catch(e){$('analysis-status').textContent=e.message;}});

  function clearResults(){++requestVersion;releaseReview();paneDescription.innerHTML=initial[0];paneFindings.innerHTML=initial[1];graphResults.innerHTML=initial[2];$('result-mode').textContent='No result selected';$('analysis-status').textContent=modeMessage();}
  function releaseReview(){if(reviewBlobUrl)URL.revokeObjectURL(reviewBlobUrl);reviewBlobUrl=null;reviewExport=null;$('download-result').disabled=true;}
  $('download-result').addEventListener('click',()=>{if(!reviewExport)return;const url=URL.createObjectURL(new Blob([JSON.stringify(reviewExport,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='medgraphrag-result.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
  $('clear-review').addEventListener('click',()=>{clearResults();$('review-image').hidden=true;$('review-image').removeAttribute('src');$('review-source').textContent='No result selected';location.hash='room';});
  function add(parent, tag, value, cls){const el=document.createElement(tag); if(cls)el.className=cls;el.textContent=value;parent.append(el);return el;}
  const endpoint=path=>new URL(path.replace(/^\/+/,''),location.href).href;
  async function api(path,options){const res=await fetch(endpoint(path),options);let body;try{body=await res.json();}catch{throw new Error('API returned an invalid response. Check server logs.');}if(!res.ok)throw new Error(typeof body.detail==='string'?body.detail:'Request failed');return body;}
  function evidenceList(parent, evidence){if(!evidence.length){add(parent,'p','No matching reference evidence.');return;}for(const e of evidence){const block=add(parent,'div','','evidence-item');add(block,'strong',`${e.evidence_id} · Study ${e.study_id} · ${e.label}`);if(e.relation)add(block,'p',`${e.head} — ${e.relation} → ${e.tail}`);add(block,'p',e.quote);}}
  const nice=k=>({cardiomegaly:'Cardiomegaly',effusion:'Effusion',atelectasis:'Atelectasis',opacity:'Opacity',granuloma:'Granuloma',nodule:'Nodule',scoliosis:'Scoliosis',device:'Device',emphysema:'Emphysema'}[k]||k);
  function renderReport(parent,report){const parts=String(report||'').split(/(?:^|\n)\s*(?:\*\*)?(FINDINGS|IMPRESSION)(?:\*\*)?\s*:?\s*/i);if(parts.length>1){if(parts[0].trim())add(parent,'pre',parts[0].trim(),'report-text');for(let i=1;i<parts.length;i+=2){add(parent,'h4',parts[i][0].toUpperCase()+parts[i].slice(1).toLowerCase());add(parent,'pre',(parts[i+1]||'').trim()||'Not provided by the model.','report-text');}}else add(parent,'pre',report||'No generated report available.','report-text');}
  function renderModels(d){const wrap=add(paneFindings,'div','','model-table-wrap'),table=add(wrap,'table','','model-table'),head=add(table,'thead',''),tr=add(head,'tr','');for(const h of ['Finding','DenseNet121','MedGemma','OR fusion']){const th=add(tr,'th',h);th.scope='col';}const tb=add(table,'tbody','');for(const [label,v] of Object.entries(d.candidate_vector||d.or_vector)){const row=add(tb,'tr','');const th=add(row,'th',nice(label));th.scope='row';for(const value of [d.predictions?.dense?.[label],d.predictions?.med?.[label],d.mode==='local'?undefined:v]){add(row,'td',value===undefined?'—':value?'1 · Candidate':'0 · Not predicted',value===undefined?'':value?'positive':'negative');}}add(paneFindings,'p',d.mode==='local'?'1 = DenseNet candidate; 0 = below threshold, not confirmed absence. — = model not run.':'1 = candidate; 0 = not predicted, not confirmed absence. — = individual saved output unavailable. MedGemma labels are extracted from its image-only draft.','result-notice');}
  function renderGraph(d){graphResults.replaceChildren();add(graphResults,'h3','Study evidence graph');add(graphResults,'p','Select a node to inspect its evidence. Predictions and reference examples are not confirmed facts.');
    const colors={study:'#e8bd76',prediction:'#e79cae',reference:'#85b5df'},toolbar=add(graphResults,'div','','graph-toolbar');const zoomOut=add(toolbar,'button','− Zoom');const zoomIn=add(toolbar,'button','+ Zoom');const reset=add(toolbar,'button','Reset');const layout=add(graphResults,'div','','graph-layout'),ns='http://www.w3.org/2000/svg';
    const svgEl=(name,attrs,parent)=>{const e=document.createElementNS(ns,name);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(parent)parent.append(e);return e;};const svg=svgEl('svg',{class:'interactive-graph',viewBox:'0 0 1000 650',role:'group','aria-label':'Interactive study evidence graph'},layout);const details=add(layout,'div','','graph-detail');const legend=add(graphResults,'div','','graph-legend');for(const [kind,color] of Object.entries(colors)){const el=add(legend,'span',kind);el.style.setProperty('--node-color',color);}
    const positions=new Map([['study',[500,325]]]),preds=d.graph.nodes.filter(n=>n.kind==='prediction'),nodeMap=new Map(d.graph.nodes.map(n=>[n.id,n]));
    preds.forEach((n,i)=>{const a=-Math.PI/2+2*Math.PI*i/Math.max(1,preds.length),x=500+205*Math.cos(a),y=325+155*Math.sin(a);positions.set(n.id,[x,y]);const refs=d.graph.edges.filter(e=>e.source===n.id&&nodeMap.get(e.target)?.kind==='reference');refs.forEach((e,j)=>{const b=a+(j-(refs.length-1)/2)*.19;positions.set(e.target,[500+405*Math.cos(b),325+270*Math.sin(b)]);});});
    const layer=svgEl('g',{},svg);for(const e of d.graph.edges){const p=positions.get(e.source),q=positions.get(e.target);if(p&&q)svgEl('line',{x1:p[0],y1:p[1],x2:q[0],y2:q[1],stroke:'#7696b6','stroke-opacity':'.55','stroke-width':2,'stroke-dasharray':e.type==='RETRIEVED_EXAMPLE'?'5 5':'none'},layer);}
    let selected=null;function showNode(n,g){selected?.classList.remove('selected');selected=g;g?.classList.add('selected');details.replaceChildren();add(details,'h4',n.kind==='study'?(d.mode!=='replay'?'Current upload':'Study '+d.study_id):n.label);add(details,'p',n.kind==='study'?'Source study':n.kind==='prediction'?(d.mode==='local'?'DenseNet candidate finding':'OR candidate finding'):'Other-study reference example');if(n.quote)add(details,'p',n.quote);for(const e of d.graph.edges.filter(e=>e.source===n.id||e.target===n.id)){add(details,'p',`${nodeMap.get(e.source)?.label||e.source} → ${nodeMap.get(e.target)?.label||e.target} · ${e.type}`,'result-notice');}}
    for(const n of d.graph.nodes){const p=positions.get(n.id);if(!p)continue;const g=svgEl('g',{class:'node',tabindex:0,role:'button','aria-label':`${n.kind}: ${n.label}`,transform:`translate(${p[0]} ${p[1]})`},layer);svgEl('circle',{r:n.kind==='study'?30:n.kind==='prediction'?19:12,fill:colors[n.kind]||'#aaa',stroke:'#102132','stroke-width':2},g);const txt=svgEl('text',{y:n.kind==='study'?48:32,'text-anchor':'middle',fill:'#f6f1e9','font-size':n.kind==='reference'?12:15},g);txt.textContent=n.kind==='study'?(d.mode!=='replay'?'New X-ray':'Study '+d.study_id):n.label;g.addEventListener('click',e=>{e.stopPropagation();showNode(n,g);});g.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();showNode(n,g);}});if(n.kind==='study')showNode(n,g);}
    if(!preds.length)add(details,'p','No positive candidates; there are no prediction or retrieval edges for this result.');let view=[0,0,1000,650],drag=null;const apply=()=>svg.setAttribute('viewBox',view.join(' '));function zoom(f){const [x,y,w,h]=view;const nw=Math.max(250,Math.min(2200,w*f)),nh=nw*.65;view=[x+(w-nw)/2,y+(h-nh)/2,nw,nh];apply();}zoomOut.onclick=()=>zoom(1.25);zoomIn.onclick=()=>zoom(.8);reset.onclick=()=>{view=[0,0,1000,650];apply();};svg.addEventListener('wheel',e=>{e.preventDefault();zoom(e.deltaY>0?1.15:.87);},{passive:false});svg.addEventListener('pointerdown',e=>{if(e.target.closest('.node'))return;drag={x:e.clientX,y:e.clientY};svg.setPointerCapture(e.pointerId);});svg.addEventListener('pointermove',e=>{if(!drag)return;const r=svg.getBoundingClientRect(),scale=Math.max(view[2]/r.width,view[3]/r.height);view[0]-=(e.clientX-drag.x)*scale;view[1]-=(e.clientY-drag.y)*scale;drag={x:e.clientX,y:e.clientY};apply();});for(const type of ['pointerup','pointercancel','lostpointercapture'])svg.addEventListener(type,()=>drag=null);
  }
  function renderResult(d){paneDescription.replaceChildren();$('result-mode').textContent=d.imported_kaggle?'Imported Kaggle GPU result':d.mode==='local'?'New image · Local CPU classification':d.mode==='live'?(d.vision_backend==='gguf'?'New image · CPU GGUF research draft':(apiMode==='kaggle'||(apiMode==='unified'&&d.vision_backend==='gpu'))?'New image · Kaggle GPU research draft':'New image · GPU research draft'):`Archived study ${d.study_id} · saved predictions`;const summary=add(paneDescription,'div','','result-summary');add(summary,'h4',d.imported_kaggle?'Imported GPU research report':d.mode==='local'?'Local classification summary':d.mode==='live'?'Graph-grounded research report':'Saved study summary');add(summary,'p',d.warning,'result-notice');const positives=Object.entries(d.candidate_vector||d.or_vector).filter(([,v])=>v).map(([k])=>nice(k));add(summary,'p',`${d.mode==='local'?'DenseNet':'OR'} candidates: ${positives.join(', ')||'None predicted'}.`);if(d.mode==='live'){renderReport(summary,d.report);if(d.citation_check?.missing)add(summary,'p','Retrieved examples are available but no explicit evidence identifiers were generated.','result-notice');if(d.citation_check?.unknown?.length)add(summary,'p','Warning: unsupported citation identifiers: '+d.citation_check.unknown.join(', '),'result-notice');if(d.predictions?.image_only_report){const detail=add(summary,'details','');add(detail,'summary','MedGemma image-only draft');renderReport(detail,d.predictions.image_only_report);}}else if(d.mode==='local'){add(summary,'p',d.report,'report-text');}else if(d.report_kind?.startsWith('Saved OR predictions')){add(summary,'p','No generated radiology report is available for this archived study. The Findings tab shows the saved model outputs.','result-notice');}else{add(summary,'h4','Previously generated report');renderReport(summary,d.report);}if(d.historical_graphrag_report){add(summary,'h4','Historical GraphRAG draft');renderReport(summary,d.historical_graphrag_report);}add(summary,'p',`Learned ranking: ${d.graph_learning_used?'available':'disabled'} · Evidence: ${d.evidence_source==='train_radgraph_relation'?'training-only RadGraph relations':'community source excerpts'}`,'result-notice');
    paneFindings.replaceChildren();add(paneFindings,'h4','Model comparison');renderModels(d);add(paneFindings,'h4','Retrieved reference examples');evidenceList(paneFindings,d.evidence);renderGraph(d);selectTab($('tab-description'));}
  async function runAnalysis(replayMode){if(analyzing||(!replayMode&&(!canAnalyze()||!current))||(replayMode&&!archiveSelect.value))return;const execution=chosenMode();if(!replayMode&&execution==='kaggle'&&!window.confirm('Submit this de-identified research image to a private Kaggle dataset and run one GPU job? This consumes Kaggle quota and stores private input/output on Kaggle. Do not submit identifiable patient data.'))return;const status=$(replayMode?'archive-status':'analysis-status');const sid=archiveSelect.value;const image=current;const token=++requestVersion;analyzing=true;syncAnalysis();status.textContent=replayMode?'Retrieving saved results…':execution==='local'?'Running DenseNet121 on CPU and graph retrieval…':'Running live models and graph retrieval…';try{let result;if(replayMode){result=await api('/api/studies/'+encodeURIComponent(sid));}else{const form=new FormData();form.append('file',image.file);if(apiMode==='unified')form.append('execution',execution);result=await api('/api/analyze',{method:'POST',body:form});if(execution==='kaggle'){const job=result.job;if(!job)throw new Error('No Kaggle job ID received.');status.textContent='Private job '+job.slice(0,8)+' submitted.';while(true){await new Promise(r=>setTimeout(r,4000));const d=await api('/api/jobs/'+encodeURIComponent(job));if(token===requestVersion)status.textContent=d.message||d.status;if(d.status==='error')throw new Error(d.message);if(d.status==='complete'){result=d.result;break;}}const bytes=await image.file.arrayBuffer();const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');if(result.image_sha256!==hash||result.vision_backend!=='gpu'||result.mode!=='live')throw new Error('GPU result did not match selected image.');validateKaggleResult(result);}else if(execution==='local'){const bytes=await image.file.arrayBuffer();const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');if(result.mode!=='local'||result.image_sha256!==hash)throw new Error('Local result did not match selected image.');}}if(token!==requestVersion)return;releaseReview();reviewExport=result;$('download-result').disabled=false;const reviewImage=$('review-image');reviewImage.onerror=null;if(replayMode){$('review-source').textContent='Archived study '+result.study_id+(result.archive_image_available?' · original image':' · original image unavailable');reviewImage.hidden=!result.archive_image_available;reviewImage.removeAttribute('src');if(result.archive_image_available){reviewImage.onerror=()=>{reviewImage.hidden=true;$('review-source').textContent='Archived study '+result.study_id+' · image could not be loaded';};reviewImage.src=endpoint('/api/studies/'+encodeURIComponent(result.study_id)+'/image');}}else{$('review-source').textContent=image.name;reviewImage.src=image.url;reviewImage.hidden=false;}renderResult(result);status.textContent='Research results ready.';location.hash='review';}catch(e){if(token===requestVersion)status.textContent=e.message;}finally{analyzing=false;syncAnalysis();}}
  function validateKaggleResult(d){
  const labels=['cardiomegaly','effusion','atelectasis','opacity','granuloma','nodule','scoliosis','device','emphysema'];
  const fail=()=>{throw new Error('Invalid or incompatible MedGraphRAG live result JSON.');};
  const str=(v,max=20000)=>typeof v==='string'&&v.length>0&&v.length<=max;
  const vector=v=>v&&typeof v==='object'&&Object.keys(v).length===labels.length&&labels.every(k=>v[k]===0||v[k]===1);
  if(!d||d.mode!=='live'||d.vision_backend==='gguf'||!str(d.study_id,200)||!str(d.report)||!vector(d.or_vector)||!vector(d.predictions?.dense)||!vector(d.predictions?.med)||!vector(d.predictions?.or_vector)||typeof d.graph_learning_used!=='boolean')fail();
  if(!labels.every(k=>d.or_vector[k]===(d.predictions.dense[k]|d.predictions.med[k])&&d.or_vector[k]===d.predictions.or_vector[k]))fail();
  if(!Array.isArray(d.evidence)||d.evidence.length>100||!d.evidence.every(e=>e&&str(e.evidence_id,100)&&str(e.study_id,100)&&labels.includes(e.label)&&d.or_vector[e.label]===1&&str(e.quote)))fail();
  const ev=new Map(d.evidence.map(e=>[e.evidence_id,e]));
  if(ev.size!==d.evidence.length)fail();
  const g=d.graph;
  if(!Array.isArray(g?.nodes)||!Array.isArray(g?.edges)||g.nodes.length!==1+labels.filter(k=>d.or_vector[k]).length+ev.size||g.edges.length!==g.nodes.length-1)fail();
  if(!g.nodes.every(n=>n&&str(n.id,200)&&str(n.label,300)&&((n.id==='study'&&n.kind==='study')||(n.kind==='prediction'&&labels.includes(n.id)&&d.or_vector[n.id]===1)||(n.kind==='reference'&&ev.has(n.id)&&n.quote===ev.get(n.id).quote))))fail();
  const ids=new Set(g.nodes.map(n=>n.id));if(ids.size!==g.nodes.length||!ids.has('study')||!labels.every(k=>!d.or_vector[k]||ids.has(k))||![...ev.keys()].every(k=>ids.has(k)))fail();
  const edgeKeys=new Set();
  for(const e of g.edges){
    if(!e||!ids.has(e.source)||!ids.has(e.target)||!((e.source==='study'&&labels.includes(e.target)&&d.or_vector[e.target]===1&&e.type==='MODEL_PREDICTS')||(ev.has(e.target)&&ev.get(e.target).label===e.source&&e.type==='RETRIEVED_EXAMPLE')))fail();
    edgeKeys.add(e.source+'|'+e.target);
  }
  if(edgeKeys.size!==g.edges.length)fail();
  const cited=[...d.report.matchAll(/\[(E\d+)\]/g)].map(m=>m[1]);
  return {...d,imported_kaggle:true,warning:'Imported research output, not a new local inference or a clinical diagnosis. Reference examples are from other studies. File provenance is not authenticated.',citation_check:{citations:[...new Set(cited)],unknown:[...new Set(cited.filter(k=>!ev.has(k)))],missing:ev.size>0&&cited.length===0}};
}
  async function readPackage(data){
    if(data?.schema!=='medgraphrag.kaggle.v1')return {result:validateKaggleResult(data),blob:null,name:null};
    const r=validateKaggleResult(data.result),i=data.image;
    if(r.vision_backend!=='gpu'||!i||typeof i.name!=='string'||i.name.length>255||!['image/png','image/jpeg','image/webp'].includes(i.mime)||i.mime!==r.image_mime||typeof i.base64!=='string'||i.base64.length>14*1024*1024||!/^([0-9a-f]{64})$/.test(i.sha256)||i.sha256!==r.image_sha256)throw new Error('Invalid image package metadata.');
    const bytes=Uint8Array.from(atob(i.base64),c=>c.charCodeAt(0));
    if(!bytes.length||bytes.length>10*1024*1024)throw new Error('Invalid source image size.');
    if(!globalThis.crypto?.subtle)throw new Error('Open the local localhost interface to verify image integrity.');
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
    if(hash!==i.sha256)throw new Error('Image integrity check failed.');
    const blob=new Blob([bytes],{type:i.mime});
    const bitmap=await createImageBitmap(blob);
    const valid=bitmap.width*bitmap.height<=20000000;bitmap.close();
    if(!valid)throw new Error('Image dimensions exceed supported limit.');
    return {result:r,blob,name:i.name};
  }
  const importInput=$('kaggle-json');
  $('import-kaggle').addEventListener('click',()=>importInput.click());
  importInput.addEventListener('change',async()=>{
    const file=importInput.files[0];importInput.value='';
    if(!file||analyzing)return;
    const status=$('import-status'),token=++requestVersion;
    analyzing=true;syncAnalysis();status.textContent='Reading local JSON…';
    try{
      if(file.size>16*1024*1024)throw new Error('Result package exceeds 16 MB.');
      const data=JSON.parse(await file.text());
      const {result,blob,name}=await readPackage(data);
      if(token!==requestVersion)return;
      releaseReview();reviewExport=data;$('download-result').disabled=false;
      const img=$('review-image');img.onerror=null;img.hidden=true;img.removeAttribute('src');
      if(blob){reviewBlobUrl=URL.createObjectURL(blob);img.src=reviewBlobUrl;img.hidden=false;}
      $('review-source').textContent=blob?name+' · image bytes match package digest (not authenticated)':'Imported result: '+file.name+' · original image not verified or included.';
      renderResult(result);status.textContent='Imported saved GPU output. No new inference was run.';
      location.hash='review';
    }catch(e){if(token===requestVersion)status.textContent=e.message;}
    finally{analyzing=false;syncAnalysis();}
  });
  analyzeButton.addEventListener('click',()=>runAnalysis(false));replayButton.addEventListener('click',()=>runAnalysis(true));archiveSelect.addEventListener('change',syncAnalysis);
  function filterArchive(){const selected=archiveSelect.value,q=$('archive-search').value.trim();archiveSelect.replaceChildren(new Option('Choose a study',''));const filtered=archiveIds.filter(id=>String(id).includes(q));for(const sid of filtered)archiveSelect.add(new Option('Study '+sid,sid));if(filtered.map(String).includes(selected))archiveSelect.value=selected;$('archive-status').textContent=`${filtered.length} saved studies available`;syncAnalysis();}
  $('archive-search').addEventListener('input',filterArchive);
  $('ask-question').addEventListener('click',async()=>{const btn=$('ask-question');btn.disabled=true;const q=question.value.trim();queryStatus.textContent='Retrieving reference evidence…';$('query-result').replaceChildren();try{const d=await api('/api/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});if(question.value.trim()!==q)return;add($('query-result'),'p',d.answer);evidenceList($('query-result'),d.evidence);queryStatus.textContent=d.warning;}catch(e){queryStatus.textContent=e.message;}finally{btn.disabled=!question.value.trim();}});
  question.addEventListener('input',()=>{$('ask-question').disabled=!apiMode||!question.value.trim();$('query-result').replaceChildren();});$('clear-question').addEventListener('click',()=>{$('ask-question').disabled=true;$('query-result').replaceChildren();});
  (async()=>{try{const h=await api('/api/health');apiMode=h.mode;kaggleReady=Boolean(h.kaggle_ready);localReady=Boolean(h.local_cpu?.ready);localMissing=h.local_cpu?.missing||[];$('execution-options').hidden=apiMode!=='unified';$('live-mode').textContent=apiMode==='kaggle'?(kaggleReady?'Kaggle GPU · research jobs':'Kaggle GPU · access probe required'):apiMode==='live'?(h.vision_backend==='gguf'?'Live CPU · GGUF session':'Live GPU session'):'Local replay session';$('analysis-status').textContent=apiMode==='kaggle'?(kaggleReady?'Choose a de-identified image; GPU queue and model loading are remote.':'Run the Kaggle access probe before starting this launcher.'):apiMode==='live'?'Choose an image to analyze.':'Run GPU analysis in your private Kaggle notebook, then import its result package.';$('ask-question').disabled=!question.value.trim();if(apiMode==='unified')refreshModeText();syncAnalysis();try{const d=await api('/api/studies');archiveIds=d.study_ids;filterArchive();}catch(e){$('archive-status').textContent=e.message;}}catch(e){$('live-mode').textContent='API unavailable';$('analysis-status').textContent='Start the backend for archive and query; local result import still works.';$('archive-status').textContent='API unavailable.';queryStatus.textContent='API unavailable.';}})();
  $('close-view').addEventListener('click',closeViewer);
  dialog.addEventListener('cancel',e=>{e.preventDefault();closeViewer();});
  dialog.addEventListener('click',e=>{if(e.target===dialog)closeViewer();});
})();
