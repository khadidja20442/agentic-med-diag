"""Build the six-page academic report from the checked-in evaluation results."""
from pathlib import Path
import json
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle

HERE=Path(__file__).resolve().parent
R=json.loads((HERE.parent/'results/experiment.json').read_text())
L=json.loads((HERE.parent/'results/lexical.json').read_text())
T=R['metrics']['test']; PROF=R['profiles']
W,H=A4; M=43; G=19; CW=(W-2*M-G)/2
NAVY=colors.HexColor('#081329'); GOLD=colors.HexColor('#efc572'); ROSE=colors.HexColor('#e9a8c0')
BLUE=colors.HexColor('#805923'); MUTED=colors.HexColor('#526477'); LINE=colors.HexColor('#d9c7a6')
LIGHT=colors.HexColor('#fbf6eb'); INK=colors.HexColor('#182635'); CREAM=colors.HexColor('#f8f4ec')
c=canvas.Canvas(str(HERE/'MedGraphRAG_RADAR_Report.pdf'),pagesize=A4,pageCompression=1)
c.setTitle('MedGraphRAG: RADAR-inspired Reproduction and Engineering Extension')
c.setAuthor('ZIATI Ikhlasse and Khadidja Cherifi')
styles={
    'body':ParagraphStyle('body',fontName='Times-Roman',fontSize=10.5,leading=13.5,textColor=INK,spaceAfter=6),
    'head':ParagraphStyle('head',fontName='Helvetica-Bold',fontSize=10.4,leading=13,textColor=BLUE,spaceBefore=6,spaceAfter=4),
    'caption':ParagraphStyle('caption',fontName='Helvetica',fontSize=8.5,leading=11,textColor=MUTED),
    'abstract':ParagraphStyle('abstract',fontName='Times-Roman',fontSize=11,leading=14,textColor=INK),
    'small':ParagraphStyle('small',fontName='Helvetica',fontSize=8.6,leading=11,textColor=INK)
}

def para(s,x,y,w,style='body',gap=7):
    p=Paragraph(s,styles[style]); _,h=p.wrap(w,H)
    p.drawOn(c,x,y-h);return y-h-gap

def col(x,y,blocks):
    for style,s in blocks:
        y=para(s,x,y,CW,style,6)
    if y<50: raise RuntimeError(f'Column overflow at {y}')
    return y

def page(n,title):
    band_height=134 if n==1 else 73
    c.setFillColor(NAVY);c.rect(0,H-band_height,W,band_height,fill=1,stroke=0)
    c.setFillColor(GOLD);c.rect(0,H-band_height-2,W,2,fill=1,stroke=0)
    c.setFillColor(ROSE);c.rect(W-36,H-band_height-2,36,2,fill=1,stroke=0)
    c.setFont('Helvetica',8.5);c.setFillColor(CREAM)
    c.drawString(M,H-28,'MEDGRAPHRAG  /  GENERATIVE AI  /  5TH-YEAR ENGINEERING')
    c.drawRightString(W-M,H-28,'ACADEMIC YEAR 2026')
    c.setLineWidth(.8);c.setStrokeColor(GOLD);c.line(M,38,W-M,38)
    c.setFillColor(MUTED)
    c.drawString(M,24,'RADAR-inspired reproduction & extension  •  Research prototype')
    c.drawRightString(W-M,24,f'{n} / 6')
    if title:
        c.setFillColor(GOLD);c.setFont('Helvetica-Bold',20);c.drawString(M,H-62,title)
    return H-81

def table(rows,widths,x,y):
    data=[]
    for i,row in enumerate(rows):
        st=ParagraphStyle('cell',fontName='Helvetica-Bold' if i==0 else 'Helvetica',fontSize=8.4,leading=10.5,textColor=GOLD if i==0 else INK)
        data.append([Paragraph(str(v),st) for v in row])
    t=Table(data,colWidths=widths,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LIGHT]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,-1),(-1,-1),.5,LINE)]))
    _,h=t.wrap(W-2*M,H);t.drawOn(c,x,y-h);return y-h-9

def diagram(y):
    x=M; width=W-2*M; gap=12; bw=(width-3*gap)/4; h=52
    nodes=[('Image + context','DenseNet / MedGemma'),('PF agreement','Intersect observations'),('SF retrieval','Train-only KL top-2'),('Decision / output','Calibrated label gate')]
    for i,(a,b) in enumerate(nodes):
        xx=x+i*(bw+gap)
        c.setFillColor(LIGHT if i!=3 else colors.HexColor('#f9e8ef'));c.setStrokeColor(colors.HexColor('#b38b49'));c.roundRect(xx,y-h,bw,h,5,fill=1,stroke=1)
        c.setFillColor(NAVY);c.setFont('Helvetica-Bold',9);c.drawCentredString(xx+bw/2,y-17,a)
        c.setFont('Helvetica',7.8);c.drawCentredString(xx+bw/2,y-34,b)
        if i<3:
            x1=xx+bw+1;x2=xx+bw+gap-1;yy=y-h/2
            c.setStrokeColor(BLUE);c.line(x1,yy,x2,yy);c.line(x2-3,yy+3,x2,yy);c.line(x2-3,yy-3,x2,yy)
    y-=h+10
    return para('Fig. 1. Self-drawn adaptation of RADAR: cached current-image predictions feed an agreement stage, a training-only supplementary retrieval stage and a validation-selected gate. RADAR adds a learned second-stage decoder; this experiment outputs a label vector instead.',M,y,width,'caption',12)

# 1 — problem and paper
y=page(1,None)
c.setFillColor(GOLD);c.setFont('Helvetica-Bold',23)
c.drawCentredString(W/2,H-65,'MedGraphRAG')
c.setFillColor(CREAM);c.setFont('Helvetica-Bold',15);c.drawCentredString(W/2,H-86,'RADAR-inspired Reproduction and Engineering Extension')
c.setFont('Times-Roman',11);c.drawCentredString(W/2,H-108,'ZIATI Ikhlasse  •  Khadidja Cherifi')
c.setFillColor(ROSE);c.setFont('Helvetica',9);c.drawCentredString(W/2,H-123,'Generative AI mini-project  |  Fifth-year engineering')
y=H-145
y=para('<b>Abstract.</b> Radiology report generation requires both image-grounded findings and relevant domain knowledge. We study RADAR [1] alongside MedGraphRAG, adapting its observation agreement and supplementary retrieval to a nine-label IU X-ray proxy. Using real cached predictions (155 validation, 131 test studies) and a 2,579-study training bank, we measure the effects of retrieval and validation-calibrated routing. The proxy improves from 0.0333 to 0.1982 macro F1 when adding retrieval; calibration selects OR fusion, reaching 0.5421 without retrieval at test time. Separate lexical scoring of 42 saved MedGemma descriptions and historical graph-learning results contextualize performance. Results are not directly comparable to RADAR’s 14-label report evaluation.',M,y,W-2*M,'abstract',12)
y=para('1. Problem and paper summary',M,y,W-2*M,'head',8)
y=diagram(y)
col(M,y,[('head','Problem formulation'),('body','Given an image X and optional clinical context C, the objective is to generate a relevant report Y. An unconstrained vision-language model can omit findings or add unsupported ones. RADAR [1, §§3.1–3.3] uses an expert classifier to identify reliable elements of an initial report and retrieves additional knowledge from the training database.'),('head','Mathematical formulation'),('body','A decoder approximates the sequence that maximizes the product of conditional token probabilities: Y* = argmax<sub>Y</sub> ∏<sub>t</sub> p(y<sub>t</sub> | X, C, y&lt;t). The expert estimates p<sub>i</sub> = sigmoid(MLP([h<sub>v</sub>; h<sub>t</sub>])). Weighted binary cross-entropy penalizes classification errors; RADAR weights positives by log(1 + N / n<sub>i</sub>).')])
col(M+CW+G,y,[('head','Two-stage knowledge injection'),('body','Preliminary findings PF retain observations agreed on by the expert and initial report: O<sub>PF</sub> = O<sub>I</sub> ∩ O<sub>R</sub>. Supplementary knowledge ranks examples by negative KL divergence: s(q,p) = −∑<sub>j</sub> q<sub>j</sub> log(q<sub>j</sub>/p<sub>j</sub>). Top-K reports supply positive observations not already in PF.'),('body','The original paper then conditions the final decoder on PF, supplementary findings and C. In our observation-level reproduction, a binary label vector stands in for the final output. This isolates the retrieval and gating mechanism but does not reproduce the original decoder, loss optimization or linguistic generation.')])
c.showPage()

# 2 — implementation
y=page(2,'2. Reimplementation details')
y=table([['Component','RADAR [1]','MedGraphRAG adaptation'],
         ['Backbone','BLIP-3: SigLIP + Perceiver + Phi-3-mini','Saved MedGemma 4B predictions; existing DenseNet121 expert'],
         ['Expert','SwinV2 + BioClinicalBERT','DenseNet121 binary threshold outputs; no new expert training'],
         ['Knowledge bank','MIMIC-CXR train retrieval','2,579 IU train label profiles; missing-label prevalence'],
         ['PF / SF','Structured report sentences; top-2 KL neighbors','9-label agreement + positive supplement; K=2'],
         ['Generation','Two-stage LoRA; beam width 5','Cached vectors; no second decoder rerun'],
         ['Evaluation','3,199 frontal IU studies, 14-label CheXpert','155 validation / 131 test; nine masked labels']], [110,188,211],M,y)
y=para('Table 1. Component mapping and explicit deviations. The adaptation is independent code; it does not copy RADAR’s official implementation.',M,y,W-2*M,'caption',12)
col(M,y,[('head','Data and split integrity'),('body','The original IU split contains 2,579 training, 556 validation and 554 test studies. The saved fusion CSV has 155 validation and 131 test rows. The evaluator checks global IDs, split membership, completeness of the split partition, duplicates and saved OR consistency. No test or validation label profile enters the retrieval bank.'),('body','The project uses nine observations: cardiomegaly, effusion, atelectasis, opacity, granuloma, nodule, scoliosis, device and emphysema. Unknown labels (M=0) are ignored in evaluation. For the train retrieval profile, unknown labels receive the smoothed training prevalence, never a test-derived value.'),('head','From mathematics to code'),('body','<b>model.py</b> builds the probability bank with input shape [2579, 9]. With epsilon=0.05, each row is normalized to sum to one. Given a batch B, q log(p)<sup>T</sup> produces [B, 2579] retrieval scores. The discarded q log(q) term is constant for a query. Scores are rounded to 12 decimal places for stable tie-breaking. Stable ranking selects K=2, matching the paper’s K.'),('body','PF = expert AND VLM. SF = union of known positive labels of the two retrieved training studies, excluding PF. The proxy is PF OR SF. Sections 3.1 and 3.2 of [1] map directly to <i>stages</i>.')])
col(M+CW+G,y,[('head','Compute and reproducibility'),('body','New evaluation: Python 3.12.16, NumPy 2.3.5, PyYAML 6.0.3 and psutil 7.2.2; Linux x86_64, 9 logical CPUs, 9.73 GiB available RAM. A single BLAS thread, seed 42, 30 timing repeats and 2,000 paired bootstrap resamples are configured. The CPU proxy avoids GPU training. Saved MedGemma text generation used a Tesla T4, bfloat16, greedy decoding, maximum 400 new tokens.'),('head','Existing graph-learning component'),('body','The team’s graph learning uses a 48-dimensional relational graph convolution encoder, a DistMult decoder, binary cross-entropy over positive and sampled unknown triples, Adam (LR 0.015, weight decay 0.0001), 60 epochs and seed 42. It is not a module of RADAR. Its training-only concept graph contains 1,679 nodes and 3,941 triples. [2]'),('head','Reproducible entry points'),('body','The independent course_submission package contains model.py, baseline_eval.py, amelioration.py, report_metrics.py, a YAML configuration and notebook. The CLI hashes the private source artifacts and writes aggregate CSV/JSON; the raw files and weights are deliberately excluded. Six deterministic software tests pass.')])
c.showPage()

# 3 — benchmarks
y=page(3,'3. Benchmark reproduction')
y=table([['Metric','RADAR backbone','RADAR [1]','Local comparison'],
 ['BLEU-4','.112','.116','MedGemma 1.5: .0524'],
 ['ROUGE-L','.275','.276','MedGemma 1.5: .1873'],
 ['RadGraph F1','.236','.237','Not measured'],
 ['RadCliQ0 (lower better)','2.79','2.78','Not measured'],
 ['14-label macro F1','.269','.325','Not comparable: 9-label'],
 ['14-label micro F1','.514','.546','Not comparable: 9-label']], [152,107,92,158],M,y)
y=para('Table 2. Published RADAR IU results versus available local lexical proxy scores. RADAR uses 3,199 frontal studies; local scores use 42 paired saved descriptions with a different tokenizer, views and reference sections. No direct superiority claim is valid.',M,y,W-2*M,'caption',12)
rows=[['Method (n=131)','Macro F1','Micro F1','Precision','Recall']]
for key,name in [('densenet','DenseNet'),('medgemma','MedGemma'),('agreement','PF only (AND)'),('radar_proxy','PF + SF (KL top-2)'),('gated','Candidate gate'),('or','Project OR'),('calibrated_gate','Calibrated gate')]:
    a=T[key];rows.append([name]+[f'{a[k]:.4f}' for k in ['macro_f1','micro_f1','precision','recall']])
y=table(rows,[177,83,83,83,83],M,y)
y=para('Table 3. Fresh, masked nine-label CPU ablation. All rows use the same 131 cached test studies; macro F1 averages label F1 values and micro F1 pools known-label counts.',M,y,W-2*M,'caption',8)
col(M,y,[('head','Benchmark interpretation'),('body','RADAR improves its own reported IU backbone macro F1 by 0.056. The local proxy adds 0.1649 over PF-only, with paired 95% bootstrap CI [+0.0423, +0.2674]. The weak MedGemma label extraction limits agreement. No original RADAR weights or training were run.'),('body','For lexical scoring, MedGemma 4B scored BLEU-4 .0199 and ROUGE-L .1419; MedGemma 1.5 scored .0524 and .1873. Both arms use the same frozen 42 studies and train-independent scoring, with findings plus impression as available in RadGraph. The scores are not the paper’s official evaluator.')])
col(M+CW+G,y,[('head','Metrics and scaling gap'),('body','For a label, F1 = 2TP/(2TP+FP+FN). Only known entries contribute. BLEU-4 uses clipped, corpus-level n-gram precision and a brevity penalty; ROUGE-L uses longest common subsequence F1 averaged over reports.'),('body','RADAR trained on 162,955 MIMIC-CXR samples, while our retrieval bank has 2,579 IU training profiles; local experts, visual inputs, label sets and outputs differ. Hardware and dataset limitations justify a controlled proxy rather than numerical replication.'),('body','Existing R-GCN AUC = .8739 versus .7325 frequency baseline on 393 held-out triples [2]; this supports graph-link ranking, not report correctness.')])
c.showPage()

# 4 — critical analysis
y=page(4,'4. Critical analysis')
y=para('Ablation findings',M,y,W-2*M,'head',6)
y=table([['Finding','Evidence','Interpretation'],['Agreement bottleneck','3 TP / 64 FN, PF-only','High precision, very low recall'],
 ['Supplementary retrieval','15 TP / 22 FP / 52 FN','Other-study knowledge recovers and introduces findings'],
 ['Historical generation','Image+OR .519 → GraphRAG .485 macro F1','More context did not guarantee better report accuracy'],
 ['Graph learning','AUC .7325 → .8739','Useful link ranking; not clinical or generation accuracy']],[136,186,187],M,y)
y=para('Table 4. Actual failure evidence (fresh CPU ablation) and clearly separated historical results [2, 3].',M,y,W-2*M,'caption',10)
col(M,y,[('head','Strengths'),('body','The paper separates evidence extraction and augmentation, creating an interpretable intermediate representation. This permits targeted ablation of agreement, retrieval and output routing. Our training-only bank provides a controlled test of this principle. The existing R-GCN supports a second, complementary retrieval signal, while source evidence remains traceable.'),('head','Failure mode 1: false negatives'),('body','The saved VLM has macro F1 .0611, while DenseNet has .5341. Their intersection has recall .0448. Requiring both sources to predict a rare observation discards many usable candidates. In the historical report evaluation, nodule F1 was zero for every evaluated method [3]. This indicates poor performance on at least one rare finding, not evidence that all nodules are absent.'),('head','Failure mode 2: negative transfer'),('body','A retrieved example can describe a finding absent in the current image. Actual test evidence: one incorrect scoliosis candidate was removed by a current-image candidate gate; however, the same gate removed a reference-positive opacity candidate. The two events expose the sensitivity–precision trade-off.'),('body','The comparison uses only observed reference labels, which are imperfect; reference-positive and -negative do not establish independent clinical truth.')])
col(M+CW+G,y,[('head','Historical generation weakness'),('body','In the archived 131-study Kaggle notebook [3], macro F1 decreased from .519 for image+OR to .485 for GraphRAG. The paired 95% interval for the delta was approximately [−.097, +.024]. An improvement is not established. This historical snapshot may have used mixed-corpus retrieval, so it is not interchangeable with the split-safe CPU experiment.'),('head','Compute and design bottlenecks'),('body','The KL proxy repeats ranking for identical binary queries, creating redundant CPU work. The complete MedGemma decoding path requires image loading, a vision encoder and autoregressive generation, unlike the CPU proxy. Full end-to-end execution time and GPU peak allocation were not recorded in this run. The proxy profile must not be presented as a GPU latency measurement.'),('body','The training graph uses transductive edge holdouts and sampled unknown negatives, not confirmed false medical relations; DistMult cannot fully distinguish inverse directed relations. RadGraph annotations and community summaries are not uniformly clinically reviewed.'),('head','Threats to validity'),('body','Masking excludes unknown labels but could alter the effective evaluation distribution. The small, selected holdout may not represent all 554 IU test studies. The 42-case lexical cohort is distinct and can include lateral views. A single aggregate F1 cannot establish factual or clinical safety. Repeat on a larger frozen cohort with expert review and standard 14-label/RadGraph metrics.')])
c.showPage()

# 5 — engineering amelioration
y=page(5,'5. Proposed amelioration and proof')
y=para('Validation-calibrated evidence routing',M,y,W-2*M,'head',6)
y=para('Rather than blindly injecting supplementary labels, first restrict them to findings proposed by at least one current-image model. For each label, select among the gated retriever, OR, DenseNet, MedGemma and agreement by maximizing masked F1 on the <b>155 validation studies only</b>. Fix the rule before test scoring. At inference, skip retrieval entirely if no selected rule requires it. Separately, deduplicate identical expert profiles before KL ranking, then scatter the exact neighbor IDs back to the original batch.',M,y,W-2*M,'body',11)
def vals(key):
    a=T[key];b=PROF[key];return [f'{a["macro_f1"]:.4f}',f'{a["micro_f1"]:.4f}',f'{b["median_ms_per_study"]:.6f}',f'{b["python_peak_mib"]:.4f}',str(b['vram_mib'])]
y=table([['Method','Macro F1','Micro F1','CPU ms/study','Peak alloc. MiB','VRAM MiB'],
 ['Before: PF + SF']+vals('radar_proxy'),['Deduplicated KL']+vals('deduplicated_kl'),['Direct gate']+vals('gated'),['After: calibrated']+vals('calibrated_gate'),['Existing OR']+vals('or')],[127,68,68,92,88,66],M,y)
y=para('Table 5. Fresh paired test results. CPU timing is median batch time divided by 131, not single-request end-to-end latency; peak allocation is tracemalloc (not process RSS). VRAM=0 for this cached-vector CPU stage. Image and LLM latency/VRAM were not measured.',M,y,W-2*M,'caption',12)
# comparison chart
chart_h=96; x=M; cw=W-2*M
c.setFillColor(LIGHT);c.roundRect(x,y-chart_h,cw,chart_h,5,fill=1,stroke=0)
c.setFont('Helvetica-Bold',9);c.setFillColor(NAVY);c.drawString(x+12,y-15,'Macro F1 on the identical 131-study test cohort')
for i,(name,key) in enumerate([('PF + SF','radar_proxy'),('Calibrated gate','calibrated_gate')]):
    yy=y-35-i*26;c.setFont('Helvetica',9);c.setFillColor(INK);c.drawString(x+12,yy,name)
    bx=x+115;barw=330*T[key]['macro_f1'];c.setFillColor(ROSE if i==0 else GOLD);c.roundRect(bx,yy-4,barw,13,2,fill=1,stroke=0)
    c.setFillColor(NAVY);c.setFont('Helvetica-Bold',9);c.drawString(bx+barw+7,yy,f'{T[key]["macro_f1"]:.4f}')
y-=chart_h+9
y=para('Fig. 2. The calibrated routing improves the paper-inspired proxy, but returns exactly the existing OR vector in this cohort.',M,y,W-2*M,'caption',10)
col(M,y,[('head','Measured effect'),('body','The validation-selected route is OR for every class. Compared with PF+SF, test macro F1 increases by +0.3438 (paired 95% CI [+0.1844, +0.4977]), micro F1 by +0.3156 and recall from .2239 to .6716. True positives rise from 15 to 45; false positives also rise from 22 to 37. This is a trade-off, not evidence of fewer hallucinations.'),('body','The direct gate is worse than the proxy (.1912 vs .1982). Relative to the existing OR, the calibrated method has zero quality gain. Its contribution is a validation-controlled decision to bypass an ineffective retrieval stage, not a novel clinically superior classifier.')])
col(M+CW+G,y,[('head','Efficiency and verification'),('body',f'The proxy takes {PROF["radar_proxy"]["median_ms_per_study"]:.5f} ms/study and the calibrated route {PROF["calibrated_gate"]["median_ms_per_study"]:.6f} ms/study on the measured cached-vector CPU batch. Avoiding ranking cuts allocation from {PROF["radar_proxy"]["python_peak_mib"]:.3f} MiB to {PROF["calibrated_gate"]["python_peak_mib"]:.3f} MiB. OR itself is still cheaper.'),('body','Exact deduplicated KL ranks only 36 distinct test profiles instead of 131. All top-2 neighbor IDs and output labels match. Median latency decreases 62.3% (0.06758 to 0.02549 ms/study) and peak allocation decreases 72.4% (7.749 to 2.136 MiB) without F1 loss. Six tests verify behavior.'),('body','Future work: train an evidence reranker on graph relations, measure paired report regeneration with a frozen VLM and report the full latency/VRAM and standard clinical metrics.')])
c.showPage()

# 6 — conclusion / division
y=page(6,'6. Conclusion and division of work')
y=para('This work demonstrates that retrieval must earn its place in the system. A paper-inspired observation agreement stage was reproduced modularly, and training-only KL retrieval improved that stage substantially. In the real cached-vision experiment, validation-calibrated routing improved the proxy and selected existing OR fusion. Exact KL deduplication reduced CPU retrieval time by 62.3% without changing any output. Historical graph learning shows a promising link-prediction signal, but its benefit to generated reports remains unproven. Full RADAR reproduction and full GPU report evaluation remain outside the present evidence.',M,y,W-2*M,'body',14)
y=para('Team contribution evidence (Git history on main)',M,y,W-2*M,'head',6)
y=table([['Contributor','Verified commit(s)','Responsibility evidenced in repository'],
 ['Ikhlasse<br/>@ikhlasse07','a87c08ea · 0db54b84<br/>fbb37589 · bc633f48','Imported RadGraph annotations; weighted Leiden communities; text GraphRAG and QA; integrated research pipeline and frontend.'],
 ['Khadidja<br/>@khadidja20442','ba732199 · 267bbf5a<br/>510ee7d1 · eba9b867','MedGemma + DenseNet OR notebooks; validation generation; added GraphRAG and evaluation notebooks.']],[108,151,250],M,y)
y=para('Table 6. Selected commits, verified in the project repository. The course submission package was prepared with assistant support; both members should independently review the code, verify this division and explain their own contributions during the defense.',M,y,W-2*M,'caption',13)
col(M,y,[('head','Reproduce and defend'),('body','From course_submission, create a Python virtual environment and install requirements.txt. Place the original private artifacts in one data folder. Run:<br/><font face="Courier" size="8.5">python -m unittest discover -s tests -v<br/>python run_all.py --data PATH</font>'),('body','The single command reproduces observation metrics, lexical proxies, profile data and the combined CSV. Paper and historical rows have separate provenance. The dashboard and live GPU instructions remain in the original repository.'),('head','Scope of remaining work'),('body','For exact fidelity: train/restore RADAR’s original model, reproduce its preprocessing and 14-label scorer on the same 3,199 frontal studies. For a graph-based improvement claim: train-only evidence, paired report decoding, full GPU memory and latency profiling, and clinical assessment. Neither requirement is claimed complete in this report.')])
col(M+CW+G,y,[('head','References'),('body','[1] W. Hou, Y. Cheng, K. Xu, H. Li, Y. Hu, W. Li, and J. Liu, “RADAR: Enhancing Radiology Report Generation with Supplementary Knowledge Injection,” Proceedings of ACL, 2025, pp. 26366–26381. <link href="https://aclanthology.org/2025.acl-long.1279/" color="#805923">ACL Anthology</link>.'),('body','[2] MedGraphRAG project, REAL_DATA_RESULTS.md and medgraph_app/graph_learning.py, main snapshot 68a7d71, Dec. 2026. <link href="https://github.com/khadidja20442/agentic-med-diag/blob/68a7d71c7ded2e751dc8416bae59f08b0708e548/REAL_DATA_RESULTS.md" color="#805923">Repository results</link>.'),('body','[3] MedGraphRAG project, notebooks/evaluation_graphrag.ipynb, commit eba9b867. <link href="https://github.com/khadidja20442/agentic-med-diag/blob/eba9b867683221bd2711a7e6989de917f969c7fb/notebooks/evaluation_graphrag.ipynb" color="#805923">Historical evaluation</link>.'),('body','[4] D. Demner-Fushman et al., “Preparing a collection of radiology examinations for distribution and retrieval,” Journal of the American Medical Informatics Association, 2016.'),('head','Research use only'),('body','MedGraphRAG is an educational research prototype, not a clinically validated diagnostic device. Results do not replace professional medical judgment.')])
c.showPage();c.save()
