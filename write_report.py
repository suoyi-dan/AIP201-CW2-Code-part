"""Build the English IEEE manuscript from completed experiment evidence."""
import collections
import json
from pathlib import Path
import re
import shutil

import numpy as np

from cw2.data import read_manifest

ROOT = Path(__file__).resolve().parent


def escaped(text):
    return text.replace('_', r'\_').replace('&', r'\&')


def main():
    results = ROOT / 'results'
    scratch = json.loads((results/'scratch_aggregate.json').read_text())
    frozen = json.loads((results/'frozen_aggregate.json').read_text())
    deleted_scratch = json.loads((results/'retention_sensitivity/scratch_aggregate.json').read_text())
    deleted_frozen = json.loads((results/'retention_sensitivity/frozen_aggregate.json').read_text())
    paired = json.loads((results/'paired_statistics.json').read_text())
    audit = read_manifest(results/'error_review'/'audit_20_cases.csv')
    assert len(audit) >= 15 and all(row['failure_category'] != 'pending_visual_review' for row in audit)
    category_counts = collections.Counter(row['failure_category'] for row in audit)
    dominant, dominant_n = category_counts.most_common(1)[0]
    benchmark = json.loads((results/'performance.json').read_text())
    features = json.loads((results/'frozen_feature_audit'/'prototype_summary.json').read_text())
    subgroup = json.loads((results/'subgroup_diagnostics_seed42.json').read_text())
    runs = read_manifest(results/'run_summary.csv')
    run42 = {row['method']:row for row in runs if row['seed']=='42'}
    gain = (frozen['accuracy_mean'] - scratch['accuracy_mean'])*100
    ratio = scratch['training_seconds_mean']/frozen['training_seconds_mean']
    p = paired['exact_mcnemar_two_sided_p']
    if p > 0:
        mantissa, exponent = f'{p:.2e}'.split('e')
        ptext = rf'p={mantissa}\times10^{{{int(exponent)}}}'
    else:
        ptext = r'p<10^{-300}'
    ci = np.array(paired['full_test_gain_cluster_bootstrap_95ci'])*100
    error_description = (results/'error_review'/'interpretation_en.txt').read_text(encoding='utf-8')
    # The test direction is reported from actual measurements, never assumed.
    direction = 'higher' if gain >= 0 else 'lower'
    abstract = (
        'Pet-breed classification tests whether a small labelled dataset can support fine-grained visual recognition. '
        'I compare a randomly initialized, fully trained ResNet-18 with an ImageNet-pretrained ResNet-18 whose frozen backbone feeds a linear classifier. '
        'Both use the same audited Oxford-IIIT Pet split, image transformations and 37-class architecture. '
        f"Across three training seeds, test accuracy is {scratch['accuracy_mean']*100:.2f}% for scratch learning and {frozen['accuracy_mean']*100:.2f}% for frozen features. "
        f'The frozen strategy has {abs(gain):.2f} percentage points {direction} mean accuracy while updating 18,981 parameters. '
        'A paired test on unique photographs, photo-group bootstrap and duplicate sensitivity analysis quantify the comparison. '
        'I audit twenty errors using images, class contributions and training-derived feature prototypes. '
        'The findings connect representation reuse to practical training cost and motivate targeted improvements for visually ambiguous examples.'
    )
    assert len(abstract.split()) <= 150, len(abstract.split())
    metadata = ROOT/'data_metadata'
    counts = read_manifest(metadata/'class_counts.csv')
    ranges = {split:(min(int(r[split]) for r in counts),max(int(r[split]) for r in counts))
              for split in ('train','val','test')}
    table_rows = []
    for name, aggregate in [('Scratch',scratch),('Frozen',frozen)]:
        table_rows.append(name + ' & ' +
            f"${aggregate['accuracy_mean']*100:.2f}\\pm{aggregate['accuracy_std']*100:.2f}$ & " +
            f"${aggregate['macro_f1_mean']*100:.2f}\\pm{aggregate['macro_f1_std']*100:.2f}$ & " +
            f"{aggregate['training_seconds_mean']/60:.1f} \\\\")
    subgroup_rows=[]
    for name, aggregate in [('Scratch',scratch),('Frozen',frozen)]:
        subgroup_rows.append(f"{name} & {aggregate['cat_accuracy_mean']*100:.2f} & {aggregate['dog_accuracy_mean']*100:.2f} & {aggregate['unique_accuracy_mean']*100:.2f} \\\\")
    text = r'''\documentclass[journal]{IEEEtran}
\usepackage[T1]{fontenc}
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{url}
\urlstyle{same}
\usepackage[expansion=false]{microtype}
\usepackage{multirow}
\usepackage{graphicx}
\usepackage{textcomp}
\usepackage{xcolor}
\usepackage{booktabs}
\usepackage{subcaption}
\hyphenation{op-tical net-works semi-conduc-tor}
\raggedbottom
\setlength{\parskip}{0pt}
\setlength{\textfloatsep}{10pt}
\setlength{\floatsep}{10pt}
\setlength{\intextsep}{10pt}
\setlength{\dbltextfloatsep}{12pt}
\setlength{\emergencystretch}{1em}
\begin{document}
\title{Learning or Reusing Pet-Breed Features:\\A Matched-Architecture Study}
\author{Student ID: 2472579}
\markboth{AIP201TC Deep Learning, Coursework 2, December 2026}{Pet-Breed Classification}
\maketitle
\begin{abstract}
@@ABSTRACT@@
\end{abstract}
\IEEEpeerreviewmaketitle
\setlength{\abovedisplayskip}{5pt}
\setlength{\belowdisplayskip}{5pt}
\setlength{\abovedisplayshortskip}{4pt}
\setlength{\belowdisplayshortskip}{4pt}
\setlength{\jot}{1pt}

\section{Introduction}
Fine-grained pet recognition requires distinguishing breeds with similar faces, coats and body shapes despite changes in pose and background. In Track A, I map one RGB image to one of 37 Oxford-IIIT Pet breed labels. This task connects hierarchical visual representation learning to practical image organization and assisted pet-catalogue annotation. It is a closed-set image classification task: the output names an image category rather than verifying pedigree.

Parkhi \emph{et al.} introduced the benchmark and compared hierarchical species-then-breed recognition with direct breed prediction~\cite{parkhi2012}. I use direct 37-way prediction and retain species for subgroup auditing, so that a separate species model cannot conceal breed errors. He \emph{et al.} showed how residual mappings support deeper image-recognition networks~\cite{he2016}; this motivates a standard residual backbone rather than extending my CW1 two-convolution network by adding unrelated modules. Yosinski \emph{et al.} studied the balance between general and task-specific transferred features~\cite{yosinski2014}. I operationalize that question by comparing full learning from random initialization with a frozen pretrained representation and a lightweight head. Zhou \emph{et al.} connected global average pooling to class-specific localization~\cite{zhou2016}; this motivates a common pooling/linear structure that also exposes spatial score contributions.

My contribution is an audited, matched-architecture comparison under approximately 80 labelled training images per breed. I connect test performance to trainable parameter count, local training cost and concrete errors. I do not introduce a new architecture: keeping the residual architecture fixed makes the two learning strategies easier to interpret, while data auditing and photo-aware statistics make the evidence traceable.

\section{Data Processing}
\subsection{Raw archives and labels}
I process the supplied \textnormal{images.tar.gz} (791,918,971 bytes) and \textnormal{annotations.tar.gz} (19,173,078 bytes), totalling 773.52 MiB. The archives contain 7,390 image files with JPG suffixes: 7,380 JPEG, six GIF and four PNG; the official classification list labels 7,349 images. I validate tar member paths before reading, ignore AppleDouble metadata and parse \textnormal{list.txt}, \textnormal{trainval.txt} and \textnormal{test.txt}. Official class IDs 1--37 become labels 0--36; species IDs map to cat/dog. Labels and file membership are cross-checked rather than inferred from filename prefixes. Head boxes and segmentation masks are not model inputs.

I verify and decode every image. EXIF orientations 2--8 are applied; invalid orientation 0 is ignored. Transparency is composited on white and images are converted to RGB. Format/channel repairs use lossless PNG and canonical RGB hashes; ordinary JPEG bytes are preserved. Pixel SHA256 detects exact copies. A 64-bit perceptual-hash distance of at most six proposes near-duplicate candidates, which are then visually reviewed rather than automatically deleted.

\subsection{Leakage control and retained additions}
The selected keep-11 version removes 30 pixel-identical files absent from the official lists. The remaining eleven candidates have human-review-confirmed labels, not additional official annotations. Eight independent images enter training; three same-source variants remain quarantined. I also evaluate deleting all eleven candidates, keeping validation/test membership fixed (Section~\ref{subsec:retention}). From the official train/validation pool, I exclude 24 photographs sharing content with test and 12 redundant pool versions. Related series are kept together. The official 3,669-image test membership is preserved, including eight within-test redundant versions; a separate 3,661-image unique-photo manifest supports sensitivity analysis.

Using split seed 42, I allocate the cleaned official training pool approximately 80:20 by breed with whole related groups, then add the eight reviewed training images. All models and training seeds reuse this frozen split. Table~\ref{tab:data} reports every subset; the complete 37-class counts and reviewed decisions accompany the code. The training max/min class-count ratio is @@IMBALANCE@@, so I retain unweighted cross entropy and report macro-F1 alongside accuracy rather than duplicating minority examples.
\begin{table}[t]
\caption{Processed active data. Three quarantined images are excluded. The last column gives minimum--maximum images per breed.}
\label{tab:data}\centering
\begin{tabular}{lrrrr}\toprule
Split & Total & Cats & Dogs & Per breed\\\midrule
Train & 2,922 & 945 & 1,977 & @@TRAINRANGE@@\\
Validation & 730 & 235 & 495 & @@VALRANGE@@\\
Test & 3,669 & 1,183 & 2,486 & @@TESTRANGE@@\\\bottomrule
\end{tabular}
\end{table}

\subsection{Tensor pipeline}
My custom PyTorch Dataset reads only \textnormal{manifest\_\allowbreak clean.csv}, loads a PIL image and returns a float32 3 by 224 by 224 tensor and integer label. Training uses random resized crop (scale 0.5 to 1, aspect ratio 0.75 to approximately 1.333, bicubic interpolation), horizontal flip with probability 0.5, and antialiasing. Evaluation resizes the short side to 256 using bilinear interpolation and center-crops 224. Pixels are divided by 255 and normalized with mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225) for both methods. Evaluation and single-image inference call the same deterministic transform. Augmentation changes views online, not the number of independent examples.

\section{Models and Experimental Setup}
\subsection{Randomly initialized residual baseline}
I implement the standard ResNet-18 structure explicitly using PyTorch modules: a 7 by 7 convolution (3 to 64 channels, stride two, padding three), BatchNorm, ReLU and 3 by 3 max pooling (stride two, padding one), followed by four two-block stages (Table~\ref{tab:architecture}). Each BasicBlock computes two bias-free 3 by 3 convolutions with BatchNorm, ReLU between them, and ReLU after residual addition. The first block of stages 2--4 downsamples with stride two and uses a bias-free 1 by 1 projection plus BatchNorm on its shortcut. Other convolutions use stride one and padding one. BatchNorm uses a numerical-stability constant of 0.00001 and momentum 0.1. Convolutions use Kaiming-normal initialization; normalization scales/biases start at one/zero. No pretrained weights enter this route.

The final feature map is averaged spatially into 512 values and classified by a biased 512-to-37 linear layer. The architecture has 17 main-path convolutions and one classifier (the conventional 18-layer count excludes three shortcut projections). It contains 11,195,493 parameters. Pooling reduces the head to 18,981 parameters, versus 928,293 for a direct flattened 512 by 7 by 7 classifier. Residual connections provide a direct information/gradient path; pooling limits head capacity while allowing spatial auditing. This is structurally distinct from my CW1 MLP and two-layer 16/32-channel CNN.
\begin{table}[t]
\caption{Residual feature extractor, shared by both strategies. Output excludes batch dimension. Each stage contains two BasicBlocks.}
\label{tab:architecture}\centering
\begin{tabular}{lrrr}\toprule
Stage & Channels & First stride & Output\\\midrule
Stem + pool & 64 & 2, 2 & $64\times56\times56$\\
1 & 64 & 1 & $64\times56\times56$\\
2 & 128 & 2 & $128\times28\times28$\\
3 & 256 & 2 & $256\times14\times14$\\
4 & 512 & 2 & $512\times7\times7$\\
Average pool + linear & 512 & -- & 37 logits\\\bottomrule
\end{tabular}
\end{table}

\subsection{Frozen pretrained features}
I load the official ResNet-18 checkpoint with ImageNet-1K V1 weights~\cite{torchvision}. I use torchvision 0.22.0 and the file \textnormal{resnet18-\allowbreak f37072fd.pth}; its complete SHA256 is recorded with the experiments. I transfer all backbone tensors into the same explicit architecture, discard the original 1,000-way classifier and randomly initialize the same 512-to-37 head. Features come from layer4; global average pooling is the only aggregation. The backbone parameters and BatchNorm running statistics remain frozen in evaluation mode, leaving 18,981 trainable parameters. This linear probe tests whether the transferred representation separates pet breeds without a nonlinear adaptation module.

\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{figures/learning_and_retention.pdf}
\caption{Learning and retention sensitivity. (a,b) Keep-11 validation loss and accuracy: three-seed mean and sample SD over all 60 scratch/30 frozen epochs. (c,d) Full-test accuracy for keep/delete versions: circles/squares/triangles pair seeds 42/43/44; black diamonds, error bars and labels report mean and sample SD. Vertical ranges differ. SD describes training randomness on the fixed split.}
\label{fig:learning}
\end{figure*}

\subsection{Training, selection and measurements}
Both methods use Adam with the following settings:
\begin{IEEEeqnarray}{l}
(\beta_1,\beta_2) = (0.9,0.999), \label{eq:adamdecay}\\
(\epsilon_{\mathrm{Adam}},\eta,\lambda) = (10^{-8},10^{-3},10^{-4}). \label{eq:trainingrates}
\end{IEEEeqnarray}
The second row gives numerical stability, learning rate and weight decay. Batch size is 32; the loss is cross entropy on logits. I train scratch for 60 epochs and frozen for 30, without a scheduler. The minimum-validation-loss checkpoint is selected, with earlier epochs winning exact ties. Runs use training seeds 42, 43 and 44; Python, NumPy, torch and fresh DataLoader generators are seeded, cuDNN deterministic mode is enabled, and benchmarking is disabled. Loaders use zero workers, two CPU threads, and shuffle training only. Hardware is one RTX 4090 D with PyTorch 2.7.0+cu126, torchvision 0.22.0+cu126 and Python 3.13. An eight-image engineering check is excluded.

I fix configurations using validation evidence before test evaluation. Architecture, split, transforms, head and loss are matched; initialization source, trainable scope and epoch budget differ. Thus the comparison concerns the complete learning strategies and does not isolate pretraining alone. Test metrics and feature audits use CPU evaluation; GPU timings are measured separately after training. Reported training time includes epoch training and validation, with CUDA synchronization; it excludes upstream ImageNet training and initial setup. Accuracy is the fraction of correct labels; macro-F1 is the arithmetic mean of 37 class F1 scores. Mean and sample standard deviation describe three seeds on one fixed split, not three independent datasets.

\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{figures/breed_comparison.pdf}
\caption{Seed-42 test accuracy for all 37 breeds. Blue circles denote cats; orange triangles denote dogs. Points above the dashed equality line favor frozen features. Breed comparisons are descriptive.}
\label{fig:breeds}
\end{figure}

\section{Results and Discussion}
\subsection{Performance and uncertainty}
\begin{table}[t]
\caption{Full-test results (3,669 images), mean and sample SD over three seeds. F1 and accuracy are percentages. Time is mean local training plus validation in minutes.}
\label{tab:main}\centering
\begin{tabular}{lrrr}\toprule
Strategy & Accuracy & Macro-F1 & Time\\\midrule
@@RESULTROWS@@
\bottomrule\end{tabular}
\end{table}
\emph{@@KEYFINDING@@} Table~\ref{tab:main} shows the magnitude and training variability of this comparison. The frozen backbone carries external visual knowledge while fitting a small linear boundary; scratch learning must estimate every convolutional representation from 2,922 training images. Its larger trainable capacity does not by itself guarantee better generalization. Figure~\ref{fig:learning} shows validation learning over the complete budgets; seed-42 best validation epochs are @@SCRATCHEPOCH@@ (scratch) and @@FROZENEPOCH@@ (frozen). Different budgets and trainable scopes remain part of the interpretation.


For the prespecified seed-42 comparison, the full-test accuracy difference is @@SEEDGAIN@@ percentage points, with a 95\% paired photo-group bootstrap interval [@@CILOW@@, @@CIHIGH@@] from 10,000 resamples (bootstrap seed 2026). Resampling same-source groups jointly prevents duplicate versions from being counted as independent photographs. On the 3,661-image unique manifest, there are @@BONLY@@ scratch-only correct and @@CONLY@@ frozen-only correct predictions. The two-sided exact McNemar test, implemented as a binomial test on discordant predictions, gives
\begin{IEEEeqnarray}{l}
@@PVALUE@@.
\label{eq:mcnemar}
\end{IEEEeqnarray} This is one prespecified comparison without multiplicity correction. Its inference is conditional on these fitted models and the fixed dataset split.

\begin{table}[t]
\caption{Mean accuracy over three seeds by species and under test deduplication (\%). Cats and dogs contain 1,183 and 2,486 full-test images; the unique set contains 3,661 images.}
\label{tab:subgroups}\centering
\begin{tabular}{lrrr}\toprule
Strategy & Cat & Dog & Unique-photo test\\\midrule
@@SUBGROUPROWS@@
\bottomrule\end{tabular}
\end{table}
Deduplication changes mean accuracy by @@SCRATCHDELT@@ points for scratch and @@FROZENDELT@@ for frozen (Table~\ref{tab:subgroups}). This quantifies sensitivity to within-test redundancy without replacing the official full-test protocol. Figure~\ref{fig:breeds} retains all 37 breeds rather than selecting favorable classes. Species and breed differences must be interpreted together with image content and per-class counts; a subgroup mean alone cannot identify a mechanism.


\subsection{Sensitivity to candidate retention}\label{subsec:retention}
After the main analysis, I repeat both strategies on the delete-11 version with the same three seeds, architecture, transforms, optimizer, epoch budgets and validation-loss selection. Validation and test membership are unchanged; training falls from 2,922 to 2,914 images because three of the eleven candidates were already quarantined. Figure~\ref{fig:learning}(c,d) shows all paired runs. Mean test accuracy falls from @@KEEP_SCRATCH@@\% to @@DELETE_SCRATCH@@\% for scratch and from @@KEEP_FROZEN@@\% to @@DELETE_FROZEN@@\% for frozen features: decreases of @@RETENTION_SCRATCH_DROP@@ and @@RETENTION_FROZEN_DROP@@ percentage points. All scratch runs decrease; the smaller frozen difference varies in direction across seeds. This exploratory comparison supports greater sensitivity of scratch training in these runs. Removing images also changes batch composition and optimization trajectories, so the differences do not identify a fixed causal benefit from eight photographs. I retain keep-11 as the primary analysis rather than selecting a data policy by test accuracy.

\subsection{Auditing errors and representations}
I inspect 20 seed-42 frozen-model mistakes: ten cat and ten dog errors selected at evenly spaced confidence ranks, with filename tie-breaking. Each is assigned a failure category and a visible-evidence note in the submitted audit CSV. This deliberately balanced qualitative sample spans confidence levels; its category frequencies describe these audited cases rather than the prevalence among all errors. The most frequent category is \emph{@@DOMINANT@@}, observed in @@DOMINANTN@@/20 cases. @@ERRORDESCRIPTION@@

The shared pooling/head structure supports an exact class-score decomposition. For the final-layer feature maps,
\begin{IEEEeqnarray}{l}
M_c(h,w) = \sum_k w_{ck}A_k(h,w), \label{eq:classmap}\\
z_c = \operatorname{mean}_{h,w} M_c(h,w)+b_c. \label{eq:classlogit}
\end{IEEEeqnarray}
I compare these coarse 7 by 7 maps with original images and the actual center crop. They show spatial contributions to a score, not causal explanations or verified anatomical localization. I also form class prototypes by averaging deterministic pooled \emph{training} features, then normalize prototypes and test features for cosine similarity. Among frozen-model test errors, @@PROTOTYPEFRACTION@@\% are closer to their predicted-class prototype than their true-class prototype. Mean within-species prototype cosine is @@CATCOSINE@@ for the 12 cat breeds and @@DOGCOSINE@@ for the 25 dog breeds: cat classes are more tightly grouped in this feature space, consistent with their lower subgroup accuracy. This is complementary evidence of representation overlap, not proof that proximity caused a particular mistake.

The dog subgroup also contains a concentrated failure mode: American Bulldog, American Pit Bull Terrier and Staffordshire Bull Terrier account for @@BULLYERRORS@@ of @@DOGERRORS@@ dog mistakes despite containing only @@BULLYN@@ of 2,486 dog test images. The largest directed confusion is pit bull to Staffordshire (@@PITSTAFF@@ images). These three breeds have 80, 80 and 82 training examples, respectively, so a large class-count deficit does not explain this concentration. The audited similar faces and clipped head cues provide a more specific explanation than overall imbalance.

\subsection{Practical implications}
Scratch training uses @@TIMERATIO@@ times the total local training and validation time of frozen training on average (60 versus 30 epochs); the frozen strategy updates 0.17\% of the parameters. Both inference networks retain the same backbone: batch-one synchronized median forward latency is @@SCRATCHLATENCY@@ ms for scratch and @@FROZENLATENCY@@ ms for frozen, measured after ten warm-ups over 100 repetitions. Hence fitting fewer parameters does not imply the same proportional inference-speed gain. Reading/preprocessing one image plus forward execution takes @@FROZENENDTOEND@@ ms for the frozen model, excluding checkpoint loading.

Deployment can introduce \emph{data/covariate shift}. Phone-camera illumination, framing, backgrounds and occlusion can change while the 37 label definitions remain fixed. The audited crop and visual-confusion cases motivate evaluating alternate framing and targeted pose/background augmentation on validation data. Mixed breeds or previously unseen breeds instead change the closed-set task and require an explicit unknown/abstention policy; softmax confidence alone is not a guarantee of correctness.

At 10--100 times the training scale, I would profile decoding and GPU utilization, then use parallel loaders, pinned-memory transfer, sharded storage and scheduled checkpointing. Frozen 512-dimensional FP32 features require about 5.7 MiB for the current training set or 571 MiB at 100 times its size, before identifiers and extra views. A feature cache could reduce repeated encoding cost, but one deterministic cache would change the current online-augmentation experiment; multi-view caching must declare and validate that change. For scratch learning, mixed precision and larger-batch scheduling are practical follow-ups rather than unmeasured speed claims. Pretraining cost and possible source-task semantic overlap remain external resources in this comparison.

\section{Conclusion}
I compare scratch learning and frozen ImageNet features with a common ResNet-18 on the audited dataset. @@CONCLUSIONRESULT@@ The photo-aware comparison and 20-case audit motivate improved framing and selective backbone adaptation. One split and simultaneous changes in initialization, trainable scope and training budget prevent isolating pretraining's causal effect. Future work should test those adaptations under the same validation protocol.

\newpage
\bibliographystyle{IEEEtran}
\bibliography{refs_verified}
\end{document}
'''
    replacements={
        'ABSTRACT':abstract.replace('%',r'\%'), 'IMBALANCE':f"{ranges['train'][1]/ranges['train'][0]:.3f}",
        'TRAINRANGE':f"{ranges['train'][0]}--{ranges['train'][1]}",
        'VALRANGE':f"{ranges['val'][0]}--{ranges['val'][1]}",
        'TESTRANGE':f"{ranges['test'][0]}--{ranges['test'][1]}",
        'RESULTROWS':'\n'.join(table_rows),'SUBGROUPROWS':'\n'.join(subgroup_rows),
        'KEEP_SCRATCH':f"{scratch['accuracy_mean']*100:.2f}",
        'DELETE_SCRATCH':f"{deleted_scratch['accuracy_mean']*100:.2f}",
        'KEEP_FROZEN':f"{frozen['accuracy_mean']*100:.2f}",
        'DELETE_FROZEN':f"{deleted_frozen['accuracy_mean']*100:.2f}",
        'RETENTION_SCRATCH_DROP':f"{(scratch['accuracy_mean']-deleted_scratch['accuracy_mean'])*100:.2f}",
        'RETENTION_FROZEN_DROP':f"{(frozen['accuracy_mean']-deleted_frozen['accuracy_mean'])*100:.2f}",
        'KEYFINDING':f"Frozen features give {abs(gain):.2f} percentage points {direction} mean test accuracy with only 18,981 trainable parameters.",
        'SCRATCHEPOCH':run42['scratch']['best_validation_epoch'],
        'FROZENEPOCH':run42['frozen']['best_validation_epoch'],
        'SEEDGAIN':f"{paired['full_test_accuracy_gain']*100:.2f}",
        'CILOW':f'{ci[0]:.2f}','CIHIGH':f'{ci[1]:.2f}',
        'BONLY':str(paired['scratch_only_correct_unique']),'CONLY':str(paired['frozen_only_correct_unique']),
        'PVALUE':ptext,
        'SCRATCHDELT':f"{(scratch['unique_accuracy_mean']-scratch['accuracy_mean'])*100:+.3f}",
        'FROZENDELT':f"{(frozen['unique_accuracy_mean']-frozen['accuracy_mean'])*100:+.3f}",
        'DOMINANT':escaped(dominant.replace('_',' ')),'DOMINANTN':str(dominant_n),
        'ERRORDESCRIPTION':error_description,
        'PROTOTYPEFRACTION':f"{features['fraction_errors_closer_to_predicted_prototype']*100:.1f}",
        'CATCOSINE':f"{features['cat_within_species_prototype_mean_cosine']:.3f}",
        'DOGCOSINE':f"{features['dog_within_species_prototype_mean_cosine']:.3f}",
        'BULLYERRORS':str(subgroup['bully_type_n_errors']), 'DOGERRORS':str(subgroup['dog_errors']),
        'BULLYN':str(subgroup['bully_type_n_test']),
        'PITSTAFF':str(subgroup['most_common_directed_confusions'][0]['n']),
        'TIMERATIO':f'{ratio:.2f}',
        'SCRATCHLATENCY':f"{benchmark['scratch']['forward_median_ms']:.2f}",
        'FROZENLATENCY':f"{benchmark['frozen']['forward_median_ms']:.2f}",
        'FROZENENDTOEND':f"{benchmark['frozen']['image_read_preprocess_and_forward_median_ms']:.2f}",
        'CONCLUSIONRESULT':f"The frozen strategy reaches {frozen['accuracy_mean']*100:.2f}\\% mean accuracy versus {scratch['accuracy_mean']*100:.2f}\\% for scratch training, with a substantially smaller trainable head.",
    }
    for key,value in replacements.items():
        text=text.replace('@@'+key+'@@',str(value))
    assert '@@' not in text
    report = ROOT / 'report'
    report.mkdir(parents=True, exist_ok=True)
    for name in ('IEEEtran.cls', 'IEEEtran.bst', 'refs_verified.bib'):
        target = report / name
        if not target.exists():
            shutil.copy2(ROOT.parent / 'Report' / name, target)
    (ROOT/'report'/'main.tex').write_text(text,encoding='utf-8')
    (results/'report_validation.json').write_text(json.dumps({
        'abstract_words':len(abstract.split()),'first_person':'singular',
        'template':'supplied unmodified IEEEtran.cls, journal mode; default title, author and abstract typography; body font and margins retained',
        'data_sources':['run_summary.csv','paired_statistics.json','error_review/audit_20_cases.csv','performance.json'],
        'no_placeholders':True},indent=2),encoding='utf-8')
    print('English manuscript generated; abstract:',len(abstract.split()),'words.')


if __name__=='__main__':
    main()
