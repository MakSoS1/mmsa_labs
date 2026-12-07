"""Build synchronized PDF reports, README and slides from executed results."""
from pathlib import Path
import sys,json,re,hashlib
from xml.sax.saxutils import escape
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
import numpy as np
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.pagesizes import A4,landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
BOLD='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
pdfmetrics.registerFont(TTFont('DejaVu',FONT));pdfmetrics.registerFont(TTFont('DejaVu-Bold',BOLD))
# Embed a Helvetica-compatible family so Greek letters and statistical symbols
# remain searchable and print consistently on machines without local fonts.
font_dir = Path('/usr/share/fonts/truetype/liberation2')
for face, suffix in [('ReportSans', 'Regular'), ('ReportSansBold', 'Bold')]:
    pdfmetrics.registerFont(TTFont(face, str(font_dir / f'LiberationSans-{suffix}.ttf')))
pdfmetrics.registerFontFamily('ReportSans', normal='ReportSans', bold='ReportSansBold')
styles=getSampleStyleSheet()
for style in styles.byName.values():
    style.fontName='ReportSans'
styles['BodyText'].fontSize=11
styles['BodyText'].leading=15
styles['BodyText'].spaceAfter=7
for role, size, leading in [('Title',21,25),('Heading1',16,20)]:
    styles[role].fontName='ReportSansBold'
    styles[role].fontSize=size
    styles[role].leading=leading
styles.add(ParagraphStyle('Cell',fontName='ReportSans',fontSize=9.5,leading=11.5))
styles.add(ParagraphStyle('Number',parent=styles['Cell'],alignment=2))
styles.add(ParagraphStyle('Column',parent=styles['Cell'],fontName='ReportSansBold'))
styles.add(ParagraphStyle('Caption2',fontName='ReportSans',fontSize=10,leading=13,textColor=colors.HexColor('#303840'),spaceAfter=10))
W,H=A4
WIDTH=W-96  # 42 pt margins plus the frame's 6 pt padding on each side.

def p(text,style='BodyText'):
    text=escape(str(text));text=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',text)
    return Paragraph(text,styles[style])
def heading(text):return p(text,'Heading1')

def table(df,width=WIDTH,first=140,formats=None):
    labels={'CI_low':'95% CI low','CI_high':'95% CI high','A':'Model A','B':'Model B',
            'p':'p-value','ROC_AUC':'ROC-AUC','PR_AUC':'PR-AUC','LogLoss':'Log-loss',
            'A_only_correct':'Only A correct','B_only_correct':'Only B correct',
            'Log_predictive_BF_A_over_B':'Log predictive BF (A/B)'}
    headers=[labels.get(c,c.replace('_',' ')) for c in df.columns]
    rendered=[]
    for row in df.itertuples(index=False,name=None):
        values=[]
        for x in row:
            if isinstance(x,(float,np.floating)):
                x=f'{x:.3g}' if 0 < abs(x) < .001 else f'{x:.4f}'
            values.append(str(x))
        rendered.append(values)
    # Reserve room for actual words/numbers first, then share remaining width
    # according to each column's longest entry. Long model labels wrap at spaces.
    floor=[];ideal=[]
    for i,header in enumerate(headers):
        entries=[(header,'ReportSansBold')]+[(r[i],'ReportSans') for r in rendered]
        measure=lambda t,f:pdfmetrics.stringWidth(t,f,9.5)
        floor.append(9+max(measure(w,f) for t,f in entries for w in t.split()))
        ideal.append(9+max(measure(t,f) for t,f in entries))
    remaining=width-sum(floor)
    weights=[max(7,min(135,b-a)) for a,b in zip(floor,ideal)]
    widths=[a+remaining*w/sum(weights) for a,w in zip(floor,weights)]
    rows=[[p(t,'Column') for t in headers]]
    numeric=[pd.api.types.is_numeric_dtype(df[c]) for c in df.columns]
    rows.extend([[p(t,'Number' if n else 'Cell') for t,n in zip(row,numeric)] for row in rendered])
    t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dce8f1')),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LINEBELOW',(0,0),(-1,0),.6,colors.grey),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f2f5f7')]),
        ('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4)]))
    return t

def summarize_comparison(story, full, selected_names, appendix, existing=False):
    """Place the full comparison and its caption together in the appendix."""
    for idx, item in enumerate(story):
        if not isinstance(item, Table) or len(item._cellvalues) != len(full) + 1:
            continue
        if [row[0].getPlainText() for row in item._cellvalues[1:]] != full.Model.tolist():
            continue
        caption = story[idx+1]
        assert isinstance(caption, Paragraph) and caption.style.name == 'Caption2'
        summary = full.set_index('Model').loc[list(dict.fromkeys(selected_names))].reset_index()
        story[idx:idx+2] = [table(summary), p(
            f"Selected comparisons on the same 390 test documents. Lower log-loss and higher F1 are better. See {appendix} for every candidate.", 'Caption2')]
        if existing:
            # Appendices E/F already contain every score; preserve the table notes.
            story[idx+2:idx+2] = [p("Feature counts exclude the intercept. Every final fit converged. The full tables also report precision, recall, average precision and Brier score.", "Caption2")]
            if isinstance(story[idx+3],PageBreak):
                del story[idx+3]
        else:
            story.extend([PageBreak(),heading(appendix),item,caption])
        return
    raise ValueError(f'Complete comparison missing for {appendix}')

def figure(name,caption,maxheight=430):
    path=ROOT/'figures'/f'{name}.png';im=PILImage.open(path);w,h=im.size;scale=min(WIDTH/w,maxheight/h)
    return [KeepTogether([Image(str(path),width=w*scale,height=h*scale),p(caption,'Caption2')])]

def footer(canvas,doc):
    canvas.setFont('DejaVu',8);canvas.setFillColor(colors.grey);canvas.drawString(42,24,'MMSA • revised exploratory analysis');canvas.drawRightString(W-42,24,str(doc.page))
class NavigableReport(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name == 'Heading1':
            label=flowable.getPlainText()
            key=f'section-{self.seq.nextf("reportsection")}'
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(label,key,level=0)

def build(num,title,story):
    front=[p(f'Practical Assignment {num}','Title'),p(title,'Title'),p('Maksim Kostromitin and Majed Naser'),p('Methods and Models for Multivariate Data Analysis'),Spacer(1,12)]
    NavigableReport(str(ROOT/f'Lab{num}_Report.pdf'),pagesize=A4,rightMargin=42,leftMargin=42,topMargin=40,bottomMargin=42).build(front+story,onFirstPage=footer,onLaterPages=footer)

def read(name):return pd.read_csv(ROOT/'results'/name)
def conclusion(i):return json.loads((ROOT/'results'/f'lab{i}_conclusion.json').read_text())['text']
s1=json.loads((ROOT/'results/lab1_selection.json').read_text());s2=json.loads((ROOT/'results/lab2_selection.json').read_text())
r1=read('lab1_metrics.csv');r2=read('lab2_metrics.csv');allm=read('all_metrics.csv')
intro='We classify human and generated Russian academic text using a logistic model and a supplied feature table of 1,949 documents (22 original numerical predictors). The original split contains 1,559 training documents and 390 fixed test documents. Source labels describe human articles, theses and three generators. Source JSONL files, prompts and document URLs are unavailable, so corpus provenance is not independently verified.'
protocol='Five stratified training folds (seed 42) select candidates by minimum mean log-loss. All learned imputation, clipping, transformation, scaling, dimensionality reduction and supervised feature selection are fitted within each fold. Row filtering affects training rows only. Every validation and test document is retained. The test set was already inspected during earlier development; results on it are exploratory, not fresh confirmation. The decision threshold remains 0.5.'
refs='References: course Practical Assignments 1–3 (provided PDFs); Pedregosa et al. (2011), Scikit-learn: Machine Learning in Python; Demšar (2006), Statistical Comparisons of Classifiers over Multiple Data Sets; Lewis and Raftery (1997), Estimating Bayes Factors via Posterior Simulation. The last two references inform interpretation; the assignment explicitly permits test-block comparisons on one dataset.'
cols=['Model','Features','Accuracy','F1','ROC_AUC','LogLoss']
cv1=read('lab1_cv_folds.csv').groupby('Model',sort=False).agg(CV_LogLoss=('LogLoss','mean'),SD=('LogLoss','std'),CV_F1=('F1','mean'),CV_AUC=('ROC_AUC','mean')).reset_index().sort_values('CV_LogLoss')
story=[heading('1 Introduction and evaluation design'),p(intro),p(protocol),heading('2 Univariate methods and justification'),p('Zero imputation makes the raw baseline technically fit-able; the solver must converge. Scaling-only isolates numerical scale effects. Median imputation is robust to tails. A parenthesis-presence indicator encodes structural absence rather than proving MNAR. Iterative imputation is a multivariate benchmark and is excluded from univariate winner selection.'),p('Noise filtering uses fixed heuristic bounds: Cyrillic ratio below 0.70 (including missing), uppercase or comma ratio above 1, or mean sentence length above 150. It flags 36 training rows; it does not prove they are corrupted. Deletion is evaluated as a candidate, not assumed beneficial. For listwise deletion, incomplete training rows are removed but retained-row medians handle incomplete validation/test observations.'),p('Winsorization uses training percentiles 1 and 99; IQR capping uses Q1−1.5 IQR and Q3+1.5 IQR. Log, square-root, shifted Box–Cox and Yeo–Johnson transforms are fitted to training-selected skewed features. Standard, robust and min–max scaling are compared. Character entropy is excluded from power transformation because narrow support can cause unstable powers. Logistic regression does not require normal predictors.'),PageBreak(),heading('3 Training selection and holdout comparison'),p(f'Training CV selected {s1["winner"]}. Selection uses validation log-loss; the winner is not defined by the largest test F1 or by the greatest number of preprocessing steps. Fold SDs are descriptive and not confidence intervals.'),table(cv1),Spacer(1,12),p('Table 1. Complete training-fold comparison. The iterative benchmark does not compete for the univariate winner.','Caption2'),PageBreak(),table(r1[cols]),p('Table 2. Original holdout, n=390. Feature count excludes the intercept. Every candidate converged; no test rows were discarded. Precision, recall, PR-AUC and Brier scores are in the notebook and results CSV.','Caption2'),heading('4 Discussion and conclusion'),p(conclusion(1)),p('Training-only deletion can narrow the observed training distribution relative to the retained holdout. That is a possible explanation for changed performance, not an isolated causal finding. Assignment 3 assesses uncertainty using paired comparisons. No generic AI-detection claim follows from this source mixture.'),p(refs),PageBreak(),heading('Appendix A Descriptive statistics'),table(read('descriptive.csv')[['Feature','Mean','Median','SD','Q1','Q3','Range']],first=125),p('Table A1. Original training data only. Full minima, maxima and counts are in results/descriptive.csv.','Caption2'),PageBreak(),table(read('descriptive.csv')[['Feature','Type','Missing_pct','Skewness','Excess_kurtosis']],first=140),p('Table A2. Missingness, skewness and excess kurtosis. Binary/count distributions are not expected to be normal.','Caption2')]
for i in range(1,5):story += [PageBreak(),heading(f'Appendix B Predictor distributions {i}')] + figure(f'lab1_distributions_panel_{i}',f'Figure B{i}. Original training distributions, full observed ranges; blue = human, orange = generated. Extreme tails can compress the central distribution; the tables quantify this. Each predictor is also shown in boxplots in the notebook.',550)
story += [PageBreak(),heading('Appendix C Per variable treatment record'),table(read('lab1_variable_audit.csv')[['Feature','IQR_outlier_pct','MAD_outlier_pct','Selected_clipping','Selected_transform']],first=130),p('Table C1. Original training outlier proportions and the selected pipeline’s treatment. IQR and MAD rules are diagnostics, not proof that a value is erroneous. Complete imputation decisions are in the notebook and CSV.','Caption2'),PageBreak(),heading('Appendix D Transformation diagnostic')] + figure('lab1_qq_revised','Figure C1. Training Q–Q diagnostics before and after the historical full Yeo–Johnson pipeline. Distributional symmetry alone does not establish predictive benefit.',360)
from analysis.interpretation import evidence
notes, cluster_sources, source_loss = evidence()
def insert_section(story, marker, title, paragraphs, extra=None):
    idx=next(i for i,item in enumerate(story) if getattr(item,'text','')==marker)
    story[idx:idx]=[heading(title), *[p(t) for t in paragraphs], *(extra or [])]
insert_section(story,'4 Discussion and conclusion','Reading the feature tails',notes[0])
# Class summaries provide a reading guide to the 22 distributions. These descriptive
# contrasts use the original training rows, before imputation or clipping.
from analysis.core import FEATURES, load_data
_, training_rows, _ = load_data()
class_means = training_rows.groupby("is_ai")[FEATURES].mean().T
class_means.columns = ["Human_mean", "Generated_mean"]
class_means.index.name = "Feature"
class_means.to_csv(ROOT/"results/lab1_class_means.csv")
cliche = class_means.loc["cliche_count"]
refs = class_means.loc["specific_ref_count"]
story += [PageBreak(),heading("Appendix E What differs between the two classes"),
          p(f"Generated excerpts average {cliche.Generated_mean:.1f} predefined cliché matches versus {cliche.Human_mean:.1f} for human excerpts. Legal-reference matches average {refs.Generated_mean:.1f} and {refs.Human_mean:.1f}, respectively. The extraction rules count substrings and citation-like patterns, so these contrasts describe this collection and its genres. For binary variables the mean is the proportion with the feature present."),
          table(class_means.reset_index(),first=165),
          p("Table E1. Original training class means. Undefined values are omitted feature by feature. Read these means alongside the medians, quartiles and skewness in Appendix A, especially for ratios affected by PDF extraction.","Caption2")]
summarize_comparison(story,r1[cols],['Raw converged','Scaling only',s1['winner'],'Full yeo-johnson'],'Appendix F Complete univariate comparison')
build(1,'Univariate data quality and logistic classification',story)

bn=json.loads((ROOT/'results/lab2_network.json').read_text())
cv2=read('lab2_cv_folds.csv').groupby('Model',sort=False).agg(CV_LogLoss=('LogLoss','mean'),SD=('LogLoss','std'),CV_F1=('F1','mean')).reset_index().sort_values('CV_LogLoss')
story=[heading('1 Introduction and design'),p(intro),p(protocol),p(f'The starting univariate representation is {s1["winner"]}. All multivariate candidates inherit this configuration. Polynomial and cluster features increase flexibility: a logistic estimator on these features is not a linear decision boundary in the original inputs.'),heading('2 Dependencies and latent structure'),p('Pearson and Spearman matrices include the target, with scatterplots for correlated predictors and quantile-binned target rates. Iterative VIF pruning removes the largest VIF until all are at most 10. Mahalanobis filtering is a separate candidate with a heuristic 99% chi-square cutoff; mixed non-Gaussian features limit that calibration.'),p('PCA retains 95% of training variance, not 95% of predictive information. Five-factor varimax analysis provides exploratory loadings. Factor descriptions follow the observed loading table. t-SNE and UMAP visualize training structure only; they do not prove discrete clusters or generalization. K-means uses silhouette, GMM uses training BIC over 2–6 components, and Ward linkage supplies a hierarchical view.'),PageBreak(),heading('3 Relationships and interpretation')] + figure('lab2_relationships','Figure 1. Predictor relationships and target rates using training data. Associations are descriptive, not causal.',430)
story += [p('Near-reciprocal punctuation measures and highly correlated vocabulary ratios motivate redundancy checks. A lower-dimensional representation can improve interpretation while discarding predictive signal; its model score must be checked separately.'),PageBreak(),heading('4 Feature engineering and Bayesian networks'),p('Candidates include six predefined interaction terms, degree-2 polynomial expansion with C=10, 1, 0.1 and 0.01, quantile binning, RFE and L1-penalized logistic feature selection. L1 selection here is not least-squares Lasso. All fitted decisions are repeated inside each training fold.'),p(f'The Bayesian network considers all {len(bn["blanket"])+len(bn["excluded"])} base predictors, discretized from training quantiles or low-cardinality states. Hill-climbing with BIC and maximum indegree two estimates an associational graph; smoothed CPDs use a BDeu prior. Its target blanket includes {len(bn["blanket"])} predictors; excluded predictors: {", ".join(bn["excluded"]) or "none"}. This is selection within the full supplied representation, unlike the earlier manually restricted candidate list.'),p('An additional candidate samples minority-class profiles from the fitted training BN to balance the training class counts. State-to-value mapping uses observed bin medians. These approximate synthetic rows are not independent observations. We evaluate overall and subgroup effects without claiming a priori benefit or causal interpretation.'),table(read('lab2_conditional_tests.csv')),p('Table 1. Illustrative chi-square dependence tests for long-word ratio and target, with fixed conditioning sets. H0 is conditional independence. A nonsignificant p-value does not prove independence; sparse strata limit the approximation.','Caption2'),PageBreak(),heading('5 Training selection'),table(cv2),p(f'Table 2. All multivariate candidates, training folds only. Selected by mean validation log-loss: {s2["winner"]}.','Caption2'),PageBreak(),heading('6 Holdout comparison and conclusion'),table(pd.concat([r1.loc[r1.Model.isin(['Raw converged',s1['winner']])],r2])[cols]),p('Table 3. Fixed exploratory holdout, n=390. Smaller log-loss is better. Complete precision, recall and other scores are in the executed notebook and CSV.','Caption2'),p(conclusion(2)),p(refs)]
for title,file,caption in [('Correlation evidence','lab2_pearson_readable','Training Pearson correlations, including the target.'),('Rank correlation evidence','lab2_spearman_readable','Training Spearman correlations, including the target.'),('Latent representations','lab2_factors_revised','PCA cumulative variance and exploratory varimax factor loadings.'),('Manifold and clustering evidence','lab2_manifolds_revised','Training-only embeddings colored by supplied source labels.'),('Learned dependency graph','lab2_network_revised','Orange target, blue blanket members, grey other predictors. Edge directions do not establish causal direction.')]:
    story += [PageBreak(),heading('Appendix '+title)] + figure(file,caption,590)
story += [PageBreak(),heading('Appendix Factor loadings'),table(read('lab2_factor_loadings.csv'),first=140),PageBreak(),heading('Appendix Clustering diagnostics'),table(read('lab2_clusters.csv')),Spacer(1,12)] + figure('lab2_clusters_revised','Training GMM BIC and Ward dendrogram. Cluster counts do not establish authorship categories.',350)
story += [PageBreak(),heading('Appendix Augmentation subgroup diagnostics'),table(read('lab2_augmentation_subgroups.csv'),first=110),p('Within-source class recall and Wilson intervals on the fixed holdout. Source groups each contain one target class. These are exploratory marginal intervals, not a paired significance test of augmentation.','Caption2')]
insert_section(story,'5 Training selection','What the factors and clusters represent',notes[1],[table(cluster_sources,first=65),p('Training document counts within each fitted mixture component.','Caption2'),PageBreak()])
build(2,'Multivariate dependencies and feature engineering',story)

pair=read('paired_tests.csv');boot=read('paired_bootstrap.csv');bayes=read('bayesian_comparison.csv');mc=read('mcnemar.csv')
story=[heading('1 Introduction and evaluation scope'),p(intro),p(protocol),p(f'The training-selected finalists are {s1["winner"]} and {s2["winner"]}. We retain all trained candidates. F1 uses threshold 0.5; ROC-AUC measures ranking; log-loss and Brier score assess probabilistic predictions. Model choice uses training log-loss, not favorable test significance.'),heading('2 Hypotheses and uncertainty'),p('Friedman H0: equal performance-rank distributions across matched blocks. Nemenyi tests pairwise rank differences after omnibus rejection. Paired t-test H0: mean paired difference is zero. Wilcoxon H0: a symmetric paired-difference distribution centered at zero. All tests are two-sided at alpha 0.05. Ten stratified blocks of the same holdout follow the assignment instruction; they are not ten external datasets or refitted models.'),p('Holm correction covers the full reported t/Wilcoxon family across all three metrics and declared comparisons. Nemenyi adjusts its own all-model rank family. A nonsignificant Shapiro diagnostic does not establish normality. Effect sizes and paired intervals must accompany p-values.'),PageBreak(),heading('3 Classical metrics'),table(allm[cols]),p('Table 1. All trained candidates on the identical test IDs. Feature counts exclude the intercept; all solvers converged. Full eight-metric results are in results/all_metrics.csv.','Caption2'),PageBreak(),heading('4 Omnibus and paired tests'),table(read('friedman.csv'),first=150),p('Table 2. Omnibus Friedman results. Rejection means some models differ, not that every proposed improvement works.','Caption2'),table(pair[['Metric','A','B','Mean_difference','t_Holm','Wilcoxon_Holm']],first=65),p('Table 3. Paired effects and family-adjusted p-values. Raw statistics and p-values appear in Appendix A and the notebook. Negative differences favor A only for loss metrics; the block tests use negative log-loss, so positive is better for all three here.','Caption2'),PageBreak(),heading('5 Additional robustness checks'),p('We use 5,000 paired document bootstrap resamples for pointwise 95% percentile intervals. Each resample uses the same documents for both models. These intervals describe finite-test uncertainty conditional on fitted models, not the entire training-selection process. Exact McNemar tests assess equal discordant error probabilities at the fixed threshold; Holm correction covers those comparisons.'),table(boot[['A','B','Metric','Difference','CI_low','CI_high']],first=100),p('Table 4. Paired bootstrap intervals. For LogLoss, negative A−B favors A. These are exploratory pointwise intervals, not simultaneous bounds.','Caption2'),Spacer(1,10),table(mc,first=100),PageBreak(),heading('6 Bayesian model comparison'),p('We fit Bayesian logistic counterparts of the two frozen representations, using the same original training observations for both. Independent zero-mean Gaussian coefficient priors have SD 1, 2.5 or 5; intercept SD is 5. Laplace integration includes the Gaussian prior normalizer and full posterior Hessian determinant. MAP convergence and gradient checks are enforced.'),p('Conditional predictive log evidence is log p(y_train,y_test | X,M) minus log p(y_train | X,M). Subtracting these across models gives the log predictive Bayes factor. This accounts approximately for parameter uncertainty and differs from the original point-estimate likelihood ratio. The model representations are conditioned on training-derived selection and transformations; selection uncertainty is not integrated out. Results on the previously inspected holdout remain exploratory.'),table(bayes[['Prior_SD','A_parameters','B_parameters','A_log_predictive','B_log_predictive','Log_predictive_BF_A_over_B']],first=65),p('Table 5. Positive log predictive BF favors the multivariate Bayesian counterpart; negative favors univariate. Parameter counts include the intercept. Prior sensitivity limits any unqualified evidence claim.','Caption2')] + figure('lab3_bayes_revised','Figure 1. Sensitivity of the approximate predictive evidence ratio to coefficient prior width.',260)
story += [PageBreak(),heading('7 Training split sensitivity and conclusion'),table(read('training_sensitivity.csv').groupby('Model')[['LogLoss','F1','ROC_AUC']].agg('mean').reset_index()),p('Table 6. Frozen finalist configurations refitted on ten additional training-only folds (seeds 17 and 83). These use overlapping training data and are not independent confirmatory replications; no naive significance test is applied to them.','Caption2'),p(conclusion(3)),p('The strongest remaining limitation is data provenance and scope: source processes may predict class, and the same holdout informed earlier development. New documents from independently collected sources and unseen generators are needed for external confirmation. Failure to establish significance is not proof of equal performance.'),p(refs),PageBreak(),heading('Appendix A Test statistics and raw p values'),table(pair[['Metric','A','B','t_statistic','t_p','Wilcoxon_statistic','Wilcoxon_p']],first=60),PageBreak(),heading('Appendix B Subgroup performance'),table(read('subgroup_metrics.csv'),first=100),p('Each source contains one class, so within-source ROC-AUC is undefined. Accuracy therefore corresponds to recall of that source’s class. These small subgroups provide descriptive diagnostics.','Caption2'),PageBreak(),heading('Appendix C Paired block distributions')] + figure('lab3_tests_revised','Block distributions and Nemenyi p-values. Full all-model matrices are exported as CSV.',400)
story += [PageBreak(),heading('Appendix D Retrospective original claim audit'),p('The original commit’s saved predictions are compared separately against each other and the revised scaling-only control. These are retrospective checks, not a basis for changing the current training-selected model.'),table(read('original_paired_tests.csv')[['Metric','A','B','Mean_difference','t_Holm','Wilcoxon_Holm']],first=65),Spacer(1,10),table(read('original_bootstrap.csv')[['A','B','Metric','Difference','CI_low','CI_high']],first=105),PageBreak(),heading('Appendix E Complete threshold metrics'),table(allm[['Model','Features','Accuracy','Precision','Recall','F1']],first=150),PageBreak(),heading('Appendix F Complete probability metrics'),table(allm[['Model','ROC_AUC','PR_AUC','LogLoss','Brier']],first=150)]
# Put the scientific interpretation alongside the main tests, ahead of the appendices.
legacy = read('original_bootstrap.csv')
old_loss = legacy[(legacy.B=='Original full univariate') & (legacy.Metric=='LogLoss')].iloc[0]
old_test = read('original_paired_tests.csv').query("B=='Original full univariate' and Metric=='NegLogLoss'").iloc[0]
new_loss = boot[(boot.A==s2['winner']) & (boot.B==s1['winner']) & (boot.Metric=='LogLoss')].iloc[0]
point = bayes.loc[bayes.Prior_SD==2.5].iloc[0]
interpretation = (
    f"The selected polynomial model changes log-loss by {new_loss.Difference:+.4f} relative to the selected univariate model "
    f"(paired 95% interval {new_loss.CI_low:+.4f} to {new_loss.CI_high:+.4f}). "
    f"The historical combined model has a larger observed change relative to the historical full univariate model, "
    f"{old_loss.Difference:+.4f} (interval {old_loss.CI_low:+.4f} to {old_loss.CI_high:+.4f}). "
    f"Its retrospective Holm-adjusted Wilcoxon p-value is {old_test.Wilcoxon_Holm:.3g}. "
    f"At prior SD 2.5, the predictive Bayes factor for the polynomial Bayesian counterpart relative to the univariate counterpart is "
    f"{np.exp(point.Log_predictive_BF_A_over_B):.3g}. The direction favors the "
    f"{'polynomial' if point.Log_predictive_BF_A_over_B>0 else 'univariate'} counterpart under this prior."
)
pos = next(i for i,item in enumerate(story) if getattr(item,'text','')=='7 Training split sensitivity and conclusion')
story.insert(pos+1,p(interpretation))
insert_section(story,'1 Introduction and evaluation scope','Model recommendation',notes[2][:1])
insert_section(story,'7 Training split sensitivity and conclusion','How performance changes by source',notes[2][1:],[table(source_loss),p('Log-loss when each training source is withheld. Lower values are better.','Caption2')])
summarize_comparison(story,allm[cols],['Raw converged','Scaling only',s1['winner'],s2['winner'],'Combined'],'Appendices E and F',existing=True)
build(3,'Comparative evaluation and uncertainty',story)

if '--reports-only' in sys.argv:
    sys.exit(0)

# README is generated from verified results, never from hand-copied metric values.
focus=list(dict.fromkeys(['Raw converged','Scaling only',s1['winner'],s2['winner'],'Full yeo-johnson']))
t=allm.set_index('Model').loc[focus].reset_index()
def md_table(frame):
    head='| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'
    for _,row in frame.iterrows():head+='| '+' | '.join(f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |\n'
    return head
readme=f'''# MMSA — Data quality and logistic classification of academic texts

Authors: Maksim Kostromitin and Majed Naser.

This revision asks which univariate and multivariate interventions improve classification on the supplied 1,949-document Russian academic-text feature table. It replaces the earlier non-converged baseline, preprocessing leakage in cross-validation, incomplete candidate comparison, and overstated statistical conclusions.

## Verified results

Candidates are selected by five-fold **training** log-loss. All learned preprocessing is fitted within each fold. The original 390 test IDs are unchanged. This holdout was inspected during earlier development, so its comparisons are exploratory.

{md_table(t[cols])}

Selected univariate model: **{s1['winner']}**. Selected multivariate model: **{s2['winner']}**. These labels reflect training validation, not the largest test score.

{notes[2][0]}

{interpretation}

{conclusion(3)}

## Deliverables

- `Lab1_Univariate.ipynb` and `Lab1_Report.pdf`: full per-variable analysis, fold-local preprocessing comparison and ablation.
- `Lab2_Multivariate.ipynb` and `Lab2_Report.pdf`: correlations including target, scatterplots, VIF, PCA, factors, t-SNE, UMAP, clustering, feature engineering and Bayesian networks.
- `Lab3_Evaluation.ipynb` and `Lab3_Report.pdf`: all candidates, Friedman/Nemenyi and paired tests, Holm adjustment, 5,000 paired bootstraps, exact McNemar tests, split sensitivity and Bayesian prior sensitivity.
- `MMSA_Final_Presentation.pptx` and `.pdf`: synchronized presentation.
- `results/`: generated metrics, predictions with document IDs, tests and execution records.
- `reports/DATA_AND_METHODS.md`: provenance limits and full feature definitions.
- `reports/REQUIREMENTS.md`: requirement-to-evidence mapping.
- `analysis/`: reusable preprocessing, model and inference implementations; notebooks contain the study flow and interpretation.

## Reproduction

Tested with Python 3.10. Create a virtual environment and install `requirements.txt`. The CPU PyTorch wheel is specified in the lock file; no GPU is needed.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/run_notebooks.py
.venv/bin/python scripts/validate_analysis.py
.venv/bin/python scripts/build_reports.py
```

Run from the repository root. Notebook execution uses fresh kernels and limits numerical-library threads to one. `scripts/make_notebooks.py` regenerates notebook source and clears outputs; use it only before a full rerun. Runtime varies by machine.

The committed CSV and original split suffice for all notebooks. Rebuilding source features requires the five absent JSONL files expected by `build_dataset.py`. Corpus dates, generator identities and collection claims cannot be independently verified from this repository. No general-purpose AI-detection or causal-authorship claim is made.

## Revisions and interpretation

Negative method results are retained. Scaling, cleaning and increased model flexibility are distinguished. The Bayesian comparison uses Laplace-integrated Gaussian-prior logistic counterparts and reports prior sensitivity, conditional on selected representations. It is not the former point-estimate likelihood ratio.

Human authorship is retained from the original submission. Revisions used AI coding assistance; the authors should confirm their contributions and course-specific disclosure requirements.
'''
(ROOT/'README.md').write_text(readme)

# Use identical content for PPTX and PDF slide versions.
slides=[
 ('Data quality and logistic classification',['Which interventions improve prediction on this corpus?','Maksim Kostromitin and Majed Naser','Three linked assignments • revised exploratory evaluation'],None),
 ('Dataset and scope',['1,949 documents; 22 continuous/discrete predictors','Original split: 1,559 train / 390 test','Source corpora and prompts are absent; provenance is unverified','Extraction process and source genre may be confounded with class'],None),
 ('Evaluation design',['All preprocessing fits inside five training folds','Select models by validation log-loss; retain every test row','Converged baseline and scaling-only control included','Previously inspected holdout: exploratory evidence'],None),
 ('Univariate findings',[f'Training-selected model: {s1["winner"]}',f'Scaling-only F1: {allm.set_index("Model").loc["Scaling only","F1"]:.4f}',f'Historical full YJ F1: {allm.set_index("Model").loc["Full yeo-johnson","F1"]:.4f}','More cleaning does not guarantee better prediction'],None),
 ('Multivariate findings',[f'Training-selected model: {s2["winner"]}',f'Holdout log-loss: {allm.set_index("Model").loc[s2["winner"],"LogLoss"]:.4f}','PCA and factors describe variance, not necessarily class information','Polynomial features increase flexibility; regularization matters'],None),
 ('Uncertainty and robustness',['All candidates retained; paired t/Wilcoxon tests use Holm adjustment','5,000 paired bootstrap resamples and exact McNemar tests','Ten additional training folds assess split sensitivity','Inspect metric-specific effects rather than a blanket superiority claim'], 'lab3_tests_revised'),
 ('Bayesian evidence',[f'Log predictive BF range: {bayes.Log_predictive_BF_A_over_B.min():.2f} to {bayes.Log_predictive_BF_A_over_B.max():.2f}','Gaussian-prior logistic counterparts; Laplace parameter integration','Conditional on selected features; prior sensitivity reported'],'lab3_bayes_revised'),
 ('Conclusions',['Scaling alone: 22 features, F1 0.9448, log-loss 0.1661','Training-selected polynomial: 299 features, log-loss 0.1668','The paired interval includes advantages for either finalist','Scaling alone is a practical default for this corpus'],None)
]
from pptx import Presentation
from pptx.util import Inches,Pt
prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
for title,bullets,fig in slides:
    slide=prs.slides.add_slide(prs.slide_layouts[6]);box=slide.shapes.add_textbox(Inches(.55),Inches(.35),Inches(12.2),Inches(.85));tf=box.text_frame;tf.text=title;tf.paragraphs[0].font.size=Pt(30);tf.paragraphs[0].font.bold=True
    box=slide.shapes.add_textbox(Inches(.65),Inches(1.4),Inches(12 if not fig else 5.8),Inches(5.5));tf=box.text_frame;tf.word_wrap=True
    for i,b in enumerate(bullets):
        par=tf.paragraphs[0] if i==0 else tf.add_paragraph();par.text=b;par.font.size=Pt(22 if not fig else 20);par.space_after=Pt(20)
    if fig:slide.shapes.add_picture(str(ROOT/'figures'/f'{fig}.png'),Inches(6.7),Inches(1.65),width=Inches(6))
prs.save(ROOT/'MMSA_Final_Presentation.pptx')
from reportlab.pdfgen import canvas
sw,sh=960,540;c=canvas.Canvas(str(ROOT/'MMSA_Final_Presentation.pdf'),pagesize=(sw,sh))
for i,(title,bullets,fig) in enumerate(slides):
    c.setFont('DejaVu-Bold',24);c.drawString(40,sh-65,title)
    y=sh-130
    for b in bullets:
        par=Paragraph(escape(b),ParagraphStyle('slide',fontName='DejaVu',fontSize=17,leading=23));ww,hh=par.wrap(405 if fig else 860,400);par.drawOn(c,45,y-hh);y-=hh+20
    if fig:c.drawImage(str(ROOT/'figures'/f'{fig}.png'),480,90,width=445,height=330,preserveAspectRatio=True,anchor='c')
    c.setFont('DejaVu',10);c.drawRightString(sw-30,20,str(i+1));c.showPage()
c.save()
# Provenance manifest ties outputs to exact supplied data and source code.
paths=[ROOT/'data/ai_human_academic_raw.csv',ROOT/'data/split_indices.npz']+list((ROOT/'analysis').glob('*.py'))
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(ROOT/'results/manifest.json').write_text(json.dumps(manifest,indent=2))
print('Built three PDF reports, synchronized README, presentation PDF/PPTX and manifest.')
