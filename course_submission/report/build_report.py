"""Build the MedGraphRAG technical report from checked-in results and project images."""
from pathlib import Path
import json, math
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.utils import ImageReader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMG = ROOT / "docs/medgraphrag/images"
R = json.loads((HERE.parent / "results/experiment.json").read_text())
L = json.loads((HERE.parent / "results/lexical.json").read_text())
T, P = R["metrics"]["test"], R["profiles"]
W,H=A4; M=42; G=20; FULL=W-2*M; CW=(FULL-G)/2; X2=M+CW+G
NAVY=colors.HexColor("#081329"); GOLD=colors.HexColor("#efc572")
ROSE=colors.HexColor("#e9a8c0"); INK=colors.HexColor("#162338")
MUTED=colors.HexColor("#4b5b6f"); GOLD_D=colors.HexColor("#785219")
RULE=colors.HexColor("#d8c7a7"); LIGHT=colors.HexColor("#fbf6eb")
PINK=colors.HexColor("#f9e8ef"); PANEL=colors.HexColor("#eaf0f9")
CREAM=colors.HexColor("#f8f4ec"); BLUE=colors.HexColor("#314c75")
c=canvas.Canvas(str(HERE/"MedGraphRAG_RADAR_Report.pdf"), pagesize=A4, pageCompression=1)
c.setTitle("MedGraphRAG: Multimodal Chest X-ray Research with Knowledge Graphs and Graph Learning")
c.setAuthor("ZIATI Ikhlasse and Khadidja Cherifi")
styles = {
 "body": ParagraphStyle("body",fontName="Times-Roman",fontSize=11.2,leading=14.2,textColor=INK),
 "lead": ParagraphStyle("lead",fontName="Times-Roman",fontSize=11.7,leading=15.2,textColor=INK),
 "head": ParagraphStyle("head",fontName="Helvetica-Bold",fontSize=10.8,leading=13.4,textColor=GOLD_D),
 "caption": ParagraphStyle("caption",fontName="Helvetica",fontSize=8.4,leading=11,textColor=MUTED),
 "small": ParagraphStyle("small",fontName="Times-Roman",fontSize=10.4,leading=13.2,textColor=INK),
 "eq": ParagraphStyle("eq",fontName="Times-Roman",fontSize=11.2,leading=15,textColor=NAVY,alignment=1)
}

def para(s,x,y,w,style="body",gap=7):
    p=Paragraph(s,styles[style]); _,h=p.wrap(w,H)
    p.drawOn(c,x,y-h)
    return y-h-gap

def title(y,s,x=M,w=FULL):
    return para(s,x,y,w,"head",5)

def col(x,y,blocks):
    for style,s in blocks:
        y=para(s,x,y,CW,style,5 if style=="head" else 7)
    return y

def check(n,*ys):
    bottom=min(ys)
    if bottom < 52: raise RuntimeError(f"Page {n} overflows: {bottom:.1f}")
    print(f"Page {n}: body bottom = {bottom:.1f} pt")
    c.showPage()

def page(n,heading,sub=None,first=False):
    dense=n in (6,7,8)
    styles["body"].fontSize=10.6 if dense else 11.2
    styles["body"].leading=13.3 if dense else 14.2
    styles["lead"].fontSize=11.2 if dense else 11.7
    styles["lead"].leading=14.3 if dense else 15.2
    band=138 if first else 78
    c.setFillColor(NAVY);c.rect(0,H-band,W,band,fill=1,stroke=0)
    c.setFillColor(GOLD);c.rect(0,H-band-2,W,2,fill=1,stroke=0)
    c.setFillColor(ROSE);c.rect(W-48,H-band-2,48,2,fill=1,stroke=0)
    c.setFont("Helvetica",8.2);c.setFillColor(CREAM)
    c.drawString(M,H-23,"MEDGRAPHRAG  /  GENERATIVE AI  /  5TH-YEAR ENGINEERING")
    c.drawRightString(W-M,H-23,"ACADEMIC YEAR 2026")
    if first:
        c.setFillColor(GOLD);c.setFont("Helvetica-Bold",27)
        c.drawCentredString(W/2,H-58,"MedGraphRAG")
        c.setFont("Helvetica-Bold",14);c.setFillColor(CREAM)
        c.drawCentredString(W/2,H-79,"Multimodal Chest X-ray Research with")
        c.drawCentredString(W/2,H-96,"Knowledge Graphs and Graph Learning")
        c.setFont("Times-Roman",11);c.drawCentredString(W/2,H-116,"ZIATI Ikhlasse  •  Khadidja Cherifi")
        c.setFont("Helvetica",8.5);c.setFillColor(ROSE)
        c.drawCentredString(W/2,H-130,"Generative AI mini-project  |  RADAR (ACL 2025) as reference paper")
    else:
        c.setFillColor(GOLD);c.setFont("Helvetica-Bold",20)
        c.drawString(M,H-48,heading)
        c.setFillColor(CREAM);c.setFont("Helvetica",9.8)
        c.drawString(M,H-64,sub or "")
    c.setStrokeColor(GOLD);c.setLineWidth(.8);c.line(M,38,W-M,38)
    c.setFillColor(MUTED);c.setFont("Helvetica",8)
    c.drawString(M,24,"MedGraphRAG • Course technical report • Research prototype")
    c.drawRightString(W-M,24,f"{n} / 8")
    return H-band-15

def table(rows,widths,y,x=M):
    data=[]
    for i,row in enumerate(rows):
        st=ParagraphStyle("cell",fontName="Helvetica-Bold" if i==0 else "Helvetica",
                          fontSize=8.7,leading=11.2,textColor=GOLD if i==0 else INK)
        data.append([Paragraph(str(v),st) for v in row])
    t=Table(data,colWidths=widths,hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),NAVY),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,LIGHT]),
        ("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),5.2),
        ("BOTTOMPADDING",(0,0),(-1,-1),5.2),("LEFTPADDING",(0,0),(-1,-1),7),
        ("RIGHTPADDING",(0,0),(-1,-1),7),("LINEBELOW",(0,-1),(-1,-1),.7,RULE)]))
    _,h=t.wrap(FULL,H);t.drawOn(c,x,y-h);return y-h-8

def cap(y,s,x=M,w=FULL):
    return para(s,x,y,w,"caption",11)

def box(x,y,w,h,a,b,fill=LIGHT,border=RULE):
    c.setFillColor(fill);c.setStrokeColor(border);c.setLineWidth(.8)
    c.roundRect(x,y-h,w,h,5,fill=1,stroke=1)
    c.setFont("Helvetica-Bold",9.1);c.setFillColor(NAVY)
    c.drawCentredString(x+w/2,y-14,a)
    c.setFont("Helvetica",8.2); c.setFillColor(MUTED)
    for i,line in enumerate(b.split("\n")):c.drawCentredString(x+w/2,y-26-i*10,line)

def arrow(x1,y1,x2,y2,color=BLUE):
    c.setStrokeColor(color);c.setLineWidth(1);c.line(x1,y1,x2,y2)
    a=math.atan2(y2-y1,x2-x1);d=5
    c.line(x2,y2,x2-d*math.cos(a-.55),y2-d*math.sin(a-.55))
    c.line(x2,y2,x2-d*math.cos(a+.55),y2-d*math.sin(a+.55))

def figure(path,x,y,w,max_h=None):
    im=ImageReader(str(path)); iw,ih=im.getSize(); h=w*ih/iw
    if max_h and h>max_h:
        h=max_h; w0=h*iw/ih;x+=(w-w0)/2;w=w0
    c.drawImage(im,x,y-h,w,h,mask="auto")
    return y-h-6

def flow(y):
    # Offline and online paths are intentionally separate until candidate retrieval.
    bw=(FULL-17)/2; left=M; right=M+bw+17
    c.setFont("Helvetica-Bold",9);c.setFillColor(GOLD_D)
    c.drawString(left,y-9,"OFFLINE: REFERENCE KNOWLEDGE")
    c.drawString(right,y-9,"ONLINE: CURRENT STUDY")
    top=y-17;h=35;vg=9
    box(left,top,bw,h,"IU X-ray reference reports","Study IDs + findings / impression",PANEL)
    box(right,top,bw,h,"Chest X-ray","Current image only",LIGHT)
    y2=top-h-vg
    arrow(left+bw/2,top-h,left+bw/2,y2)
    arrow(right+bw/2,top-h,right+bw/2,y2)
    box(left,y2,bw,h,"RadGraph extraction","Observations, anatomy, typed relations",PANEL)
    box(right,y2,bw,h,"DenseNet121 + MedGemma","Classifier + VLM label extraction",LIGHT)
    y3=y2-h-vg
    arrow(left+bw/2,y2-h,left+bw/2,y3);arrow(right+bw/2,y2-h,right+bw/2,y3)
    box(left,y3,bw,h,"Knowledge graph + R-GCN","Train-only evidence + learned embeddings",PANEL)
    box(right,y3,bw,h,"Candidate fusion","Nine-label vector; OR / local CPU expert",PINK)
    y4=y3-h-11;mid=M+FULL/2
    arrow(left+bw/2,y3-h,mid-110,y4)
    arrow(right+bw/2,y3-h,mid+110,y4)
    box(M+53,y4,FULL-106,35,"GraphRAG retrieval and ranking","BM25 + R-GCN bonus • source-linked examples",LIGHT)
    y5=y4-35-9
    arrow(mid,y4-35,mid,y5)
    box(M+53,y5,FULL-106,35,"Study review / optional research draft","Image, candidate findings, evidence graph, provenance",PINK)
    return y5-35-8

# 1. Problem and paper summary
y=page(1,"",first=True)
y=para("<b>Abstract.</b> MedGraphRAG connects chest X-ray predictions to structured knowledge extracted from radiology reports. The project integrates DenseNet121, MedGemma, RadGraph, a relation-aware knowledge graph, GraphRAG retrieval and a trained relational graph neural network. We evaluate image classification, concept-link prediction and a separate RADAR-inspired retrieval proxy on real IU X-ray artifacts. The study shows how explicit provenance and graph learning support evidence exploration, while demonstrating that supplementary information must be gated and that equivalent retrieval can be accelerated. This is a research prototype, not a clinically validated diagnostic system.",M,y,FULL,"lead",9)
y=title(y,"1. Problem, objectives and reference paper")
y=flow(y)
y=cap(y,"Fig. 1. Overall MedGraphRAG architecture (self-drawn from the implemented workflow). Reference knowledge is prepared from training studies; current-image predictions query it. The second MedGemma generation is available in the multimodal GPU workflow, not in every execution mode.")
a=col(M,y,[("head","What problem are we solving?"),("body","A vision model can predict or describe an X-ray but may miss observations, confuse negation or generate unsupported details. Our aim is to keep visual predictions separate from retrieved knowledge, so a reviewer can trace how candidate findings and source passages influence the draft."),
("head","Project objectives"),("body","Build a report-derived knowledge graph; combine image classification with a vision-language model; learn concept relations rather than retrieve only by text; and expose predictions, source examples and model status in an application.")])
b=col(X2,y,[("head","RADAR as our scientific reference"),("body","RADAR [1] first generates preliminary findings, keeps observations that agree with an expert classifier, retrieves complementary findings using similarity of normalized observation profiles, and conditions a second report decoder on both image and knowledge. Its central lesson is selective knowledge injection."),
("body","Our MedGraphRAG system uses the same general motivation but a different expert, VLM and graph store. We independently implement an observation-level RADAR proxy for controlled experiments rather than claim reproduction of the original BLIP-3 training.")])
check(1,a,b)

# 2. Dataset and graph construction
y=page(2,"2. Reimplementation details","2.1  |  Data preparation and the text knowledge graph")
y=para("IU X-ray pairs reports and images by <b>study ID</b>. NIH ChestX-ray14 and CheXpert also support DenseNet121 training. The controlled graph and reference index use only IU training studies; held-out studies are reserved for evaluation.",M,y,FULL,"body")
w1=160;w2=112
y=table([["Dataset / artifact","Scale","Engineering role"],["IU X-ray export","3,851 rows inspected; 3,826 reports","Text graph, vision evaluation and study alignment"],["IU image study split","2,579 train / 556 val / 554 test","Train evidence, select thresholds, evaluate held-out studies"],["NIH + CheXpert","Additional vision data","Support the existing DenseNet121 training"],["RadGraph train corpus","2,564 available reports","24,606 relation instances from training studies"]],[w1,w2,FULL-w1-w2],y)
y=cap(y,"Table 1. Actual dataset inventory and study boundaries. Not every inspected study had a report; not every image was part of the final matched fusion evaluation.")
y=title(y,"Text pipeline: transform reports into typed facts")
# Example graph and schema: illustration clearly not patient record.
h=88; c.setFillColor(PANEL);c.roundRect(M,y-h,FULL,h,6,fill=1,stroke=0)
c.setFillColor(NAVY);c.setFont("Helvetica-Bold",10);c.drawString(M+12,y-15,'Illustrative phrase: “Mild opacity in the right lung.”')
yy=y-28; bx=M+16; bww=119
box(bx,yy,bww,40,"mild","Modifier",LIGHT)
box(bx+183,yy,bww,40,"opacity","Observation",PINK)
box(bx+366,yy,bww,40,"right lung","Anatomy",LIGHT)
arrow(bx+bww,yy-20,bx+183,yy-20);arrow(bx+183+bww,yy-20,bx+366,yy-20)
c.setFont("Helvetica",8);c.setFillColor(NAVY);c.drawCentredString(bx+151,yy-13,"modify");c.drawCentredString(bx+334,yy-13,"located_at")
y-=h+7;y=cap(y,"Fig. 2. Example entity-relation representation; the phrase is illustrative, not a new clinical finding.")
a=col(M,y,[("head","1) Export and annotate"),("body","The text loader exports FINDINGS and IMPRESSION by study. RadGraph extracts observations, anatomy, assertion states (present, absent or uncertain), and typed relations (located_at, modify, suggestive_of). Study IDs preserve provenance."),
("head","2) Construct and enrich the graph"),("body","Agentic-Med-Diag supplies graph infrastructure. Our extensions add IU ingestion, RadGraph annotations and weighted Leiden communities. Neo4j stores relationships; Qdrant supports upstream retrieval. The archive contains 67,068 entity mentions, 36,586 relation instances and 658 communities."),
("head","Why separate the concept graph?"),("body","Multiple reports may repeat the same phrase. The learning graph collapses normalized concepts into unique triples and uses only reference training studies. This gives R-GCN a tractable, split-aware graph.")])
b=col(X2,y,[("head","3) Preserve evidence provenance"),("body","From RadGraph annotations, the index accepts an affirmative observation and its source sentence when both relation endpoints occur in that sentence. Records retain study ID, fact ID, relation, quote and finding labels."),
("body","The train-only index contains 2,362 excerpts from 727 studies (2,564 reports inspected). Its annotations are unreviewed. The historic community archive contains 647 accepted and 11 pending files; pending drafts are not approved evidence."),
("head","Data isolation and graph views"),("body","The 8,229-node / 62,592-link unified export is an overlay joined to held-out visual predictions, not an R-GCN training graph or retrieval bank. Private datasets, weights and reports stay outside the public repository."),
("body","Implementation: extensions/text_loader, medgraph_app/live_evidence.py, medgraph_app/real_data.py and the original graph storage modules [2,3].")])
check(2,a,b)

# 3. Vision and graph learning
y=page(3,"2. Reimplementation details","2.2  |  Vision models, fusion and relational graph learning")
y=title(y,"Visual branch: from pixels to candidate findings")
y=table([["Component","Input → output","Implementation"],["DenseNet121","X-ray → nine probabilities → binary vector","Existing stage1_best.pth; validation thresholds"],["MedGemma 4B","X-ray → image-only text → nine binary labels","google/medgemma-4b-it; negation-aware rule extraction"],["OR fusion","Two vectors [9] → one vector [9]","Select if either model selects (not clinical confirmation)"],["Optional report","Image + candidates + source examples → text","MedGemma live GPU; no new GPU decoding in course CPU proxy"]],[124,192,FULL-316],y)
y=cap(y,"Table 2. The first two models have different roles: DenseNet classifies, MedGemma generates text. Fusion connects both to a common observation vocabulary.")
a=col(M,y,[("head","DenseNet classification"),("body","For study X, DenseNet predicts p<sub>i</sub> = sigmoid(logit<sub>i</sub>), i=1,…,9. A validation threshold t<sub>i</sub> gives d<sub>i</sub>=1[p<sub>i</sub>≥t<sub>i</sub>]. The existing checkpoint was trained with NIH, CheXpert and IU data; we reuse its saved thresholds and scores rather than claim new training."),
("head","MedGemma and label fusion"),("body","MedGemma is the visual-language generator. Its image-only draft is parsed for the same nine findings: cardiomegaly, effusion, atelectasis, opacity, granuloma, nodule, scoliosis, device and emphysema. The extractor limits selection when nearby terms are negated or uncertain."),
("eq","y<sub>OR,i</sub> = OR(d<sub>i</sub>,m<sub>i</sub>)    ;    y<sub>AND,i</sub> = AND(d<sub>i</sub>,m<sub>i</sub>)"),
("body","OR prioritizes coverage; AND requires agreement but may discard true candidates. A zero means not selected by the models, not proof that a finding is absent.")])
b=col(X2,y,[("head","Graph learning is not graph retrieval"),("body","GraphRAG searches a fixed store for relevant facts. Graph learning trains parameters using graph structure. We use a relational graph convolution network (R-GCN) that aggregates neighboring concept embeddings with different weights for each relation and reverse direction, then adds a self projection."),
("eq","z<sub>v</sub> = norm(ReLU(W<sub>0</sub>x<sub>v</sub> + ∑<sub>u,r</sub>x<sub>u</sub>W<sub>r</sub> / max(1,deg(v))))"),
("body","This yields a 48-dimensional vector per concept (1,679 × 48). DistMult computes a score for a triple (h,r,t) by multiplying the head, relation and tail components and summing."),
("eq","s(h,r,t) = 10 ∑<sub>j=1</sub><super>48</super> z<sub>h,j</sub> e<sub>r,j</sub> z<sub>t,j</sub>"),
("body","Binary cross-entropy with logits distinguishes masked positive edges from corrupted unknown triples. During training, 20% of fit edges are randomly hidden from message passing each epoch for scoring. The best validation AUC selects weights.")])
y=min(a,b)-3
y=table([["Graph training setting","Value"],["Unique directed triples / split","3,941 = 3,151 fit + 397 val + 393 test"],["Embedding size / optimizer / seed","48 • Adam LR .015 • weight decay .0001 • seed 42"],["Epochs / model selection","60 • best validation AUC at epoch 45"],["Negative examples","Corrupt head or tail; exclude known triples; unknown ≠ proven false"]],[180,FULL-180],y)
y=cap(y,"Table 3. Training graph uses training reports only; edge holdout is a transductive link-prediction task, separate from image/test report assessment. See medgraph_app/graph_learning.py [3].")
check(3,y)

# 4. Retrieval and integrated application
y=page(4,"2. Reimplementation details","2.3  |  GraphRAG retrieval, generation and application")
a=col(M,y,[("head","Candidate-driven retrieval"),("body","The active study passes model-selected findings to medgraph_app/core.py. For each candidate, the index retains only other-study excerpts that affirm the same supported label. A lexical BM25 score ranks the reference snippets."),
("eq","BM25(q,D) = ∑<sub>w in q</sub> IDF(w) · tf-weight(w,D)"),
("body","BM25 uses k<sub>1</sub>=1.5 and b=.75. The learned R-GCN embeddings add a bounded bonus if the candidate and an evidence endpoint have known concept vectors."),
("eq","score = BM25 + .15 × max(0, cosine)"),
("body","Return at most three different reference studies per supported candidate. Keep reference IDs and quotes attached to the result. If an embedding is unavailable, keep lexical ranking.")])
b=col(X2,y,[("head","Generation and graph output"),("body","The optional multimodal generator receives the image, candidate vector and selected source examples. Its prompt requests FINDINGS and IMPRESSION, states the candidates are unverified, and instructs it to cite only supplied evidence IDs. A citation checker detects unknown IDs; it does not validate medical facts."),
("head","Three distinct execution modes"),("body","The local CPU path runs actual DenseNet inference, retrieval and graph ranking. The archive shows saved image-model components separately; it never presents saved predictions as new inference. The GPU workflow supports MedGemma decoding when hardware and model access are available. GPU integration has not been fully rerun end to end."),
("body","The FastAPI backend returns study results and graphs to the HTML/CSS/JavaScript frontend: Reading Room, Archive, Study Review, Knowledge Graph and Clinical Query.")])
y=min(a,b)-5
# Two authentic project visuals at aligned widths.
fig_y=y; h1=166; h2=166
v1=figure(IMG/"home-interface.jpg",M,fig_y,CW,h1)
v2=figure(IMG/"study-1088.png",X2,fig_y,CW,h2)
v1=cap(v1,"Fig. 3. Actual MedGraphRAG home page with its project identity and system entry.",M,CW)
v2=cap(v2,"Fig. 4. Saved study 1088: two selected candidate labels and six retrieved reference studies.",X2,CW)
y=min(v1,v2)-5
y=title(y,"Example: the complete study-level evidence path")
y=para("For archived study 1088, fusion selected atelectasis and nodule. The displayed graph connects the current study to candidates and then to three other-study references per candidate (2095, 3799, 2046 and 820, 1880, 729). These are related examples, not proof that either condition exists in the current study. This distinction is encoded in the graph edge types MODEL_PREDICTS and RETRIEVED_EXAMPLE and preserved in the study review. The interface exposes the model outputs, reference provenance and execution status instead of showing only a final text.",M,y,FULL,"body")
y=para("<b>Technology stack.</b> Python/PyTorch for modelling; Neo4j and RadGraph for structured knowledge; BM25 and R-GCN for retrieval; FastAPI/Uvicorn for inference endpoints; HTML/CSS/JavaScript for the interface. The repository and private artifacts have separate roles, so research data and weights are not committed to GitHub.",M,y,FULL,"body")
check(4,y)

# 5. Quantitative benchmark and paper comparison
y=page(5,"3. Benchmark reproduction","Project evaluation first; RADAR used as a reference protocol")
y=title(y,"3.1  Actual MedGraphRAG results")
y=table([["Experiment / task","Evaluation cohort","Measure","Value"],
["DenseNet121 full test","554 held-out IU studies","Macro F1 / mean AUROC","0.5452 / 0.8636"],
["R-GCN frequency baseline","393 held-out concept triples","ROC-AUC","0.7325"],
["R-GCN + DistMult","Same concept triples","ROC-AUC / AP","0.8739 / 0.8705"],
["Evidence retrieval audit","286 OR-positive queries","Nonempty retrieval","255/286 (89.16%)"]],[177,128,120,FULL-425],y)
y=cap(y,"Table 4. Previously recorded project measurements [2,3]. Link prediction and retrieval coverage are different from image classification or report factuality.")
rows=[["Matched 131-study ablation","Macro F1","Micro F1","Precision","Recall"]]
for key,name in [("densenet","DenseNet"),("medgemma","MedGemma label extraction"),("agreement","Agreement (AND / PF only)"),("or","Project OR fusion"),("radar_proxy","PF + SF (RADAR proxy)"),("gated","Candidate-restricted SF")]:
    m=T[key];rows.append([name]+[f"{m[k]:.4f}" for k in ["macro_f1","micro_f1","precision","recall"]])
y=table(rows,[188,80,80,80,FULL-428],y)
y=cap(y,"Table 5. Newly calculated nine-label metrics using cached visual outputs, known-label masks and identical study IDs. OR vs DenseNet delta is not statistically established.")
y=title(y,"3.2  RADAR comparison (different evaluation protocols)")
loc=L["methods"]["M15"]
y=table([["Measure","RADAR backbone (paper)","RADAR (paper)","Project evidence"],
["BLEU-4","0.112","0.116",f"MedGemma 1.5: {loc['bleu4']:.4f}"],
["ROUGE-L","0.275","0.276",f"MedGemma 1.5: {loc['rouge_l']:.4f}"],
["RadGraph F1","0.236","0.237","Not measured"],
["RadCliQ0 (lower better)","2.79","2.78","Not measured"],
["14-label macro / micro F1","0.269 / 0.514","0.325 / 0.546","Not comparable: nine labels"]],[155,116,100,FULL-371],y)
y=cap(y,"Table 6. RADAR Table 2 [1]: 3,199 frontal IU studies; our 42-study saved lexical cohort includes different views and reference sections with a local scorer. This is not a head-to-head benchmark.")
a=col(M,y,[("head","Metrics and ablations"),("body","F1 = 2TP/(2TP+FP+FN); macro F1 averages over labels, micro F1 pools known decisions. AUC measures ranking; average precision emphasizes positive triples. The PF-only ablation shows how strict agreement loses candidates; PF+SF tests whether stored knowledge recovers some.")])
b=col(X2,y,[("head","Why the gap cannot be read as superiority"),("body","RADAR trains BLIP-3 with MIMIC-CXR and evaluates 14 CheXpert labels; our visual models, label vocabulary, training corpus, report scorer, cohort and hardware differ. A faithful numerical comparison would require common data, generation and scoring.")])
check(5,a,b)

# 6. Failure analysis
y=page(6,"4. Critical analysis","Where the system succeeds, what fails and why")
y=title(y,"Strengths and weaknesses observed in the experiments")
y=table([["Component","Positive evidence","Limitation / consequence"],
["Vision","DenseNet mean AUROC .8636 on 554 studies","Threshold calibration and rare-label recall remain important"],
["Graph learning","R-GCN AUC .8739 vs frequency .7325","Unknown negative edges; not a clinical correctness measure"],
["GraphRAG","255/286 candidate queries had evidence","31 queries returned none; relevance was not expert-validated"],
["Final report","Source IDs exposed in the interface","Archived macro F1 image+OR .519; GraphRAG .485"]],[107,183,FULL-290],y)
y=cap(y,"Table 7. The measured benefits are task-specific. The historical generated-report result uses a separate saved snapshot and does not establish a causal benefit from graph augmentation.")
y=title(y,"Failure cases on real held-out study artifacts")
# compare PF only and PF+SF as paired counts, no invented example.
y=table([["Condition","TP","FP","FN","Interpretation"],
["PF only (DenseNet AND MedGemma)","3","0","64","Precision is high but almost all known positives are missed."],
["PF + supplementary retrieval","15","22","52","Some missing findings recovered; retrieved profiles introduce false positives."],
["Candidate restriction","14","21","53","One scoliosis FP removed, but one reference-positive opacity also removed."]],[186,42,42,42,FULL-312],y)
y=cap(y,"Table 8. Concrete failure counts from the same 131-study cached cohort. The identified opacity and scoliosis cases illustrate that a stricter gate can increase or decrease quality.")
a=col(M,y,[("head","Grounding and hallucination risks"),("body","A retrieved reference describes a different patient. Even a semantically related quote may be unsuitable for the current image; a source citation alone cannot make a generated finding true. The interface clearly labels the evidence as reference examples and does not label model candidates as confirmed disease."),
("body","Strict lexical extraction can miss paraphrases and uncertain descriptions. In the 131 matched studies, MedGemma-derived labels have low recall (.0597); AND yields only .0448. The historical 131-study report evaluation also has nodule F1 equal to zero across methods."),
("head","Graph-specific limitations"),("body","R-GCN learns automatically extracted relations. DistMult is symmetric in head and tail, limiting direction discrimination. Sampled negatives are unknown links, not proven false facts. Transductive edge prediction does not establish generalization to new concepts.")])
b=col(X2,y,[("head","Latency and memory bottlenecks"),("body","The full pipeline may require two generation passes alongside image encoding and retrieval. CPU mode avoids heavy MedGemma inference. Earlier generation used a Tesla T4; this course run did not measure full GPU latency or peak VRAM."),
("body","The controlled observation-profile retrieval experiment exposes redundant ranking work when many studies share identical nine-label vectors. Section 5 measures CPU latency and traced allocation for that stage only. A value of zero VRAM means no GPU was used for this stage."),
("head","Threats to validity"),("body","The matched 131-study sample is smaller than the 554-study IU test set. Rare labels and relations have unequal prevalence and missingness; unknown labels must not be scored as negative. The historical community graph was not fully reviewed. An external, clinical expert-reviewed evaluation and a frozen, paired report-generation benchmark remain necessary.")])
check(6,a,b)

# 7. Engineering amelioration
y=page(7,"5. Proposed amelioration and proof","A graph-learning extension and experimentally tested retrieval optimization")
y=para("<b>Engineering target.</b> Retrieve relevant knowledge efficiently. MedGraphRAG adds an R-GCN relation signal; the independent RADAR-style proxy tests knowledge selection and redundant computation. These are separate components: CPU KL timings do not measure the live BM25/R-GCN endpoint.",M,y,FULL,"body")
y=title(y,"5.1  Relation-aware learning extension")
y=para("On 393 held-out concept triples, R-GCN + DistMult reaches AUC 0.8739 versus 0.7325 for the relation-frequency baseline (+0.1414); AP is 0.8705. This validates graph-link ranking within the training-report concept graph, but not an improvement in generated clinical reports. The retrieval score uses the optional R-GCN bonus described in Section 2.3.",M,y,FULL,"body")
y=title(y,"5.2  Exact retrieval deduplication and validation-calibrated routing")
y=para("For the independent RADAR-inspired experiment, create preliminary findings PF = AND(d,m). Normalize the train label profiles and query expert vectors using epsilon=.05; retrieve top K=2 by negative KL divergence: s(q,p)=−∑<sub>j</sub>q<sub>j</sub>log(q<sub>j</sub>/p<sub>j</sub>). Supplementary findings SF are known positive retrieved labels not in PF. The proxy predicts OR(PF,SF). A bounded candidate gate instead intersects SF with current-image candidates.",M,y,FULL,"body")
y=para("Group identical binary expert vectors, rank once per profile, then scatter the exact neighbors. Validation selects a rule per class (OR, AND, individual model or gated retrieval); skip retrieval if no rule requires it. Validation uses 155 studies; the 131-study test split remains unchanged.",M,y,FULL,"body")
rows=[["Method (131 test)","Macro F1","Micro F1","CPU ms/study","Peak MiB","VRAM MiB"]]
for key,name in [("radar_proxy","Baseline PF + SF"),("deduplicated_kl","Exact deduplicated KL"),("gated","Candidate gate"),("calibrated_gate","Calibrated route"),("or","Existing OR")]:
    m,p=T[key],P[key];rows.append([name,f"{m['macro_f1']:.4f}",f"{m['micro_f1']:.4f}",f"{p['median_ms_per_study']:.6f}",f"{p['python_peak_mib']:.4f}",str(p['vram_mib'])])
y=table(rows,[142,67,67,91,75,FULL-442],y)
y=cap(y,"Table 9. Fresh, exact paired evaluation; 30 latency repeats (median batched time / 131), Python traced peak allocation and CPU-only VRAM. Excludes image encoding, LLM inference, index creation and data loading.")
# 2 mini comparison charts side by side with readable labels.
h=112; c.setFillColor(LIGHT);c.roundRect(M,y-h,FULL,h,5,fill=1,stroke=0)
for j,(name,unit,v0,v1,pct) in enumerate([("Retrieval CPU time","ms/study",P["radar_proxy"]["median_ms_per_study"],P["deduplicated_kl"]["median_ms_per_study"],"62.3% lower"),("Traced peak allocation","MiB",P["radar_proxy"]["python_peak_mib"],P["deduplicated_kl"]["python_peak_mib"],"72.4% lower")]):
    x=M+13+j*(FULL/2); c.setFillColor(NAVY);c.setFont("Helvetica-Bold",9.6);c.drawString(x,y-17,name)
    scale=138/v0
    for k,(label,val,color) in enumerate([("Before",v0,ROSE),("After",v1,GOLD)]):
        by=y-44-k*24;c.setFillColor(INK);c.setFont("Helvetica",8.4);c.drawString(x,by+3,label)
        c.setFillColor(color);c.roundRect(x+43,by,scale*val,13,2,fill=1,stroke=0)
        c.setFillColor(NAVY);c.setFont("Helvetica-Bold",8.1);c.drawString(x+48+scale*val,by+3,f"{val:.4f}" if j==0 else f"{val:.2f}")
    c.setFillColor(GOLD_D);c.setFont("Helvetica-Bold",10);c.drawString(x,y-99,pct+" • "+unit)
y-=h+7
y=cap(y,"Fig. 5. Original and deduplicated top-K computations. Ranking only 36 distinct expert profiles instead of 131 returned identical neighbor IDs and prediction vectors.")
a=col(M,y,[("head","Quality effect"),("body","PF+SF improves macro F1 over agreement by 0.1649 (95% paired CI [0.0423, 0.2674]). The calibrated route reaches .5421 vs .1982, but validation chooses existing OR for all classes. It therefore does not outperform the project's OR; it only improves the proxy and avoids unnecessary retrieval.")])
b=col(X2,y,[("head","Reproducibility and proof"),("body","The deduplicated method preserves .1982 macro F1 and .2885 micro F1 exactly. It reduces runtime and allocation without a new model or test-set tuning. Six deterministic tests verify ranking/output equivalence, label masks and policy behavior. All result rows are exported to metrics.csv.")])
check(7,a,b)

# 8. Wrap-up, contribution division, and references
y=page(8,"6. Conclusion and division of work","Engineering takeaways, reproducibility and individual responsibilities")
y=para("MedGraphRAG brings together three complementary capabilities: image models propose observations, a clinical knowledge graph provides traceable reference relations, and graph learning learns concept embeddings for relation-aware retrieval. The application exposes these intermediate results through a study-level evidence graph. The experiments show that a learned graph signal improves link ranking, while indiscriminate knowledge injection does not necessarily improve report quality. The validation-controlled routing and exact retrieval optimization strengthen the engineering design without making unverified clinical claims.",M,y,FULL,"lead",9)
y=title(y,"6.1  Verified team work and Git commit evidence")
y=table([["Contributor","Selected commit IDs","Project contribution"],
["Ikhlasse Ziati<br/>@ikhlasse07","a87c08ea · 0db54b84<br/>fbb37589 · bc633f48","Imported RadGraph annotations; weighted Leiden communities; text GraphRAG pipeline/QA; integrated research pipeline and frontend."],
["Khadidja Cherifi<br/>@khadidja20442","ba732199 · 267bbf5a<br/>510ee7d1 · eba9b867","DenseNet and MedGemma OR notebooks; validation generation; GraphRAG and evaluation notebooks."]],[110,144,FULL-254],y)
y=cap(y,"Table 10. Actual Git history in the team repository. The course evaluation package was prepared with assistant support; each member should independently review the code and verify the division before the oral defense.")
y=title(y,"6.2  Reproduce and execute the project")
a=col(M,y,[("head","Application"),("body","Clone the integrated repository, switch to main, install the pinned application dependencies and place the authorized private artifact bundle in data/medgraph. On Windows run the existing launcher:<br/><font face='Courier' size='9'>.\\Start-MedGraph.ps1</font><br/>Open http://127.0.0.1:8000. The local CPU route works with the supplied checkpoint and train evidence index; live GPU generation has additional model-access and runtime prerequisites."),
("head","Course experiment and numerical tables"),("body","From <b>course_submission</b>, install requirements.txt in Python 3.12.16. Put the five original private artifacts listed in README into one directory. Run:<br/><font face='Courier' size='9'>python -m unittest discover -s tests -v<br/>python run_all.py --data PATH</font>"),
("body","Seed 42; top-K retrieval 2; smoothing 0.05; 30 profiling repeats and 2,000 paired bootstrap resamples. NumPy 2.3.5, PyYAML 6.0.3, psutil 7.2.2; Linux x86_64, 9 logical CPUs and 9.73 GiB available RAM. GPU report decoding was not rerun."),
("head","Next work"),("body","Reproduce RADAR with its original BLIP-3 models and 14-label scoring if exact numerical fidelity is required. Evaluate the graph-augmented generator with and without learned ranking on an identical test cohort; measure full GPU latency/peak VRAM and obtain expert review.")])
b=col(X2,y,[("head","References"),("body","[1] W. Hou, Y. Cheng, K. Xu, H. Li, Y. Hu, W. Li, and J. Liu. RADAR: Enhancing Radiology Report Generation with Supplementary Knowledge Injection. <i>ACL</i>, 2025, pp. 26366–26381. <link href='https://aclanthology.org/2025.acl-long.1279/' color='#785219'>Paper</link>."),
("body","[2] MedGraphRAG team. <i>Agentic-Med-Diag fork: project integration and architecture.</i> <link href='https://github.com/khadidja20442/agentic-med-diag' color='#785219'>GitHub repository</link>, Dec. 2026."),
("body","[3] MedGraphRAG team. <i>Real data results, graph_learning.py and live evidence.</i> <link href='https://github.com/khadidja20442/agentic-med-diag/blob/main/REAL_DATA_RESULTS.md' color='#785219'>Experiment provenance</link>; <link href='https://github.com/khadidja20442/agentic-med-diag/blob/main/LIVE_GPU_GUIDE.md' color='#785219'>live workflow</link>."),
("body","[4] MedGraphRAG team. <i>Evaluation GraphRAG notebook</i>, commit eba9b867. <link href='https://github.com/khadidja20442/agentic-med-diag/blob/eba9b867683221bd2711a7e6989de917f969c7fb/notebooks/evaluation_graphrag.ipynb' color='#785219'>Historical evaluation</link>."),
("body","[5] D. Demner-Fushman et al. Preparing a collection of radiology examinations for distribution and retrieval. <i>Journal of the American Medical Informatics Association</i>, 2016."),
("body","[6] MedGraphRAG team. <i>Course submission:</i> source code, YAML config, CSV results, independent RADAR proxy and defense notebook. <link href='https://github.com/khadidja20442/agentic-med-diag/tree/main/course_submission' color='#785219'>Reproduction package</link>."),
("head","Research use only"),("body","The software is an educational prototype, not a clinically validated diagnostic device. Model outputs and retrieved references require professional validation; they do not replace medical judgment.")])
check(8,a,b)
c.save()
