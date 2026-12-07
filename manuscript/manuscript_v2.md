# Location leakage, not cascade architecture, explains apparent gains in camera-trap species classification

Fengrui Dong

Shandong Agricultural University, Tai'an 271000, Shandong, China

Corresponding author: Fengrui Dong, Shandong Agricultural University, Tai'an 271000, Shandong, China; e-mail: 2787840694@qq.com

---

## Abstract

Camera-trap classifiers are almost always trained and evaluated on image-level random splits, which place photographs from the same camera site in both the training and the test set. Because the vegetation, terrain and lighting of a site are nearly constant across its images, such splits allow a model to recognise the location rather than the animal. The size of this effect is rarely measured, because most studies report a single protocol. We re-examined an eight-species subset of the WCS Camera Traps dataset (25,933 images, 11–189 camera sites per species) under two evaluation protocols using one code base, one backbone (ResNet-18) and three random seeds. Moving from an image-level split to a camera-site-disjoint split reduced macro-F1 by 0.210 for a standard classifier and by 0.206 for a two-stage cascade. The loss was uneven across species: classes with 138–189 sites lost 0.03–0.04, whereas four classes with 18–49 sites lost 0.29–0.44. Under the corrected protocol, a class-balanced single-stage classifier at 320 px reached macro-F1 0.714, while the cascade reached only 0.645 — 0.038 below an unbalanced baseline (0.042 below it under the image-level protocol) and 0.069 below the matched single-stage model. The cascade was worse than the baseline under both protocols. The mechanism is the routing gate: stage one accepted 8% of non-elephant images as elephants, and these false positives were then forced into one of the two elephant classes, crushing precision for classes with 33–221 test images. Image-level splits do not merely inflate headline accuracy; they inflate it in a way that reverses the ranking of the methods being compared. We recommend that camera-trap studies report the number of independent sites behind every reported class and evaluate under a site-disjoint split before drawing architectural conclusions.

**Keywords**: camera trap; deep learning; species classification; data leakage; shortcut learning; model evaluation

---

## 1. Introduction

Camera traps have become a standard instrument in wildlife monitoring. A single project can accumulate millions of images, far more than any team can review by hand, and this backlog is one of the main practical obstacles in camera-trap studies [1]. Deep networks have largely removed the sorting bottleneck: a convolutional network trained on the 3.2-million-image Snapshot Serengeti dataset matched the accuracy of crowdsourced human annotators [2], and subsequent work extended the approach to counting, behaviour and deployment at continental scale, often in combination with citizen science [3,4].

These models carry a structural weakness that is easy to overlook. A camera trap occupies a single fixed position, so the background behind an animal — vegetation, soil, light, the shape of the trail — is nearly constant across all images it produces. A classifier can therefore reduce the task to recognising the site. Beery et al. [5] demonstrated on a purpose-built benchmark that models perform well at sites seen during training and poorly at new ones, and the WILDS benchmark [6] formalised this kind of real-world distribution shift as a standard evaluation target. The underlying phenomenon, in which a model exploits an incidental correlation that is present in the data but unrelated to the intended concept, is a specific case of shortcut learning [7].

In camera-trap datasets, the most common route by which this shortcut enters an analysis is the train/test split. Splitting by image rather than by camera site distributes images from a single location across all partitions, so that the test set shares the training set's scenery. Reported performance then reflects, in unknown proportion, the ability to recognise scenery. Because the shortcut operates through the background rather than through the foreground, it is invisible to accuracy alone and often survives casual inspection of the confusion matrix.

The size of this effect is rarely quantified. Most studies report a single protocol, so the reader has no way to know how much of a reported score came from the shortcut, and comparisons between competing methods inherit the same unknown offset. Where the phenomenon has been measured, it has usually been measured for one class or one small subset, which leaves open whether the inflation is uniform across a class-imbalanced label set or concentrated in its tail.

This paper reports a case in which we set out to improve minority-class recognition with a two-stage cascade, found through gradient-based explanation that our own model was not attending to the animals themselves, quantified the leakage with a camera-site-disjoint re-partitioning, and then found that the architectural advantage we had been pursuing did not survive the correction. Rather than report only the corrected leaderboard, we report the full factorial design — two evaluation protocols crossed with four classifier configurations, three seeds each — because that is what makes the size and the structure of the leakage visible.

We ask three questions. First, how much does a site-disjoint split change macro-F1, and is the change uniform across classes? Second, does the two-stage cascade retain any advantage once the split is corrected and the baseline is given the same class rebalancing? Third, if the cascade fails, by what mechanism does it fail?

---

## 2. Materials and methods

### 2.1 Dataset and species

We used images from the WCS Camera Traps dataset, distributed through the LILA BC repository [8]. From it we retained eight mammal species whose IUCN Red List status ranges from Near Threatened to Endangered: lion (*Panthera leo*) [9], Thomson's gazelle (*Eudorcas thomsonii*) [10], Beisa oryx (*Oryx beisa*) [11], gerenuk (*Litocranius walleri*) [12], tiger (*Panthera tigris*) [13], jaguar (*Panthera onca*) [14], Asian elephant (*Elephas maximus*) [15] and African elephant (*Loxodonta africana*) [16]. Eight video files (`.avi`) present in the source directories were excluded; the retained subset contains 25,933 images.

Class sizes are strongly skewed: 171 images for Thomson's gazelle at the low end and 13,383 for African elephant at the high end (Table 1). The number of distinct camera sites per class, recovered from the filename convention described below, ranges from 11 (Asian elephant) to 189 (jaguar), a 17-fold difference that turns out to be the single most informative descriptor of a class's behaviour under correction.

### 2.2 Camera-site metadata and site-level partitioning

Each filename in the WCS distribution follows the pattern `animals_XXXX_YYYY.jpg`, in which `XXXX` identifies the camera site and `YYYY` the image within that site. This pattern matched 100% of the 25,933 retained images, so site identity was available for every image without additional metadata.

We partitioned each class independently into training, validation and test sets at the level of whole camera sites, using a greedy algorithm that assigns each site — treated as an indivisible unit — to whichever partition currently has the lowest ratio of assigned to target image count, with targets of 70/10/20. Two corrections were applied after assignment: if a class with at least six sites received only one test site, the smallest training site was reassigned to test; and if the validation partition held less than 5% of a class's images, the smallest training site was reassigned to validation. No site was permitted to appear in more than one partition; this was verified independently of the algorithm by re-deriving site membership from filenames after writing the split to disk.

The resulting partitions contain 18,079 training, 2,679 validation and 5,175 test images. Per-class counts and site counts are given in Table 1. Two classes remain small on the test side — Thomson's gazelle has 33 test images from three sites — and we report them at class level rather than drawing conclusions from their aggregate contribution.

For the leaky protocol, the comparison condition, we used an image-level stratified random split of the same images (70/10/20), which reproduces the convention that site-disjoint splitting is intended to replace.

### 2.3 Classifier configurations

We compared four configurations chosen so that each step from one to the next adds a single factor:

1. **Baseline.** An eight-class ResNet-18 [17] pre-trained on ImageNet, fine-tuned end to end with standard cross-entropy, no class rebalancing.
2. **Single-stage, balanced (224 px).** The same network, trained with class-balanced sampling via a weighted random sampler (weights inversely proportional to class frequency), the sampling analogue of rebalancing losses for long-tailed label sets [20].
3. **Single-stage, balanced (320 px).** As above, at an input resolution of 320 × 320.
4. **Two-stage cascade.** Stage one is a seven-class ResNet-18 in which both elephant species are merged into a single super-category, trained with class-balanced sampling at 224 px. Stage two is a binary ResNet-18 (Asian versus African elephant) trained on elephant images only, with class-balanced sampling at 320 px. At inference, stage one labels the image; if the predicted class is the elephant super-category, stage two decides the subspecies.

The cascade is the configuration proposed in an earlier version of this study. Configurations 2 and 3 exist to separate the effects that the cascade combined: class rebalancing and input resolution.

### 2.4 Training protocol

All configurations were trained for a fixed 30 epochs with Adam (learning rate 1e-3, weight decay 1e-4) and cosine annealing, batch size 32, using the same augmentation (random resized crop to the target resolution with scale 0.8–1.0, horizontal flip, colour jitter ±0.2) except that the elephant sub-classifier used scale 0.7–1.0 with ±10° rotation and ±0.25 jitter, matching its earlier specification. Mixed precision (bfloat16) was used throughout.

We deliberately did **not** select the final model on validation performance. Five of the eight classes have a validation partition drawn from a single camera site, so checkpoint selection by validation accuracy amounts to choosing a model on one location and testing it on others — the same error the study is designed to expose. Every configuration is therefore evaluated using the model obtained after the last epoch, and the validation partition is used only to record learning curves.

Each configuration was trained with three seeds (42, 123, 2024), and we report mean ± standard deviation across seeds. With three seeds, standard deviations are descriptive rather than inferential; we do not attach p-values to differences between three-seed means.

### 2.5 Evaluation

Primary metric is macro-averaged F1 over the eight classes, because accuracy on this label distribution is dominated by African elephant (52% of test images) and is therefore insensitive to exactly the failure mode of interest. Accuracy is reported alongside it, and the discrepancy between the two is itself diagnostic.

For the cascade we additionally recorded routing statistics on the test set: the fraction of images forwarded to stage two, and stage one's recall and precision for the elephant super-category.

### 2.6 Analysis of background dependence

To ask whether the elephant sub-classifier bases its decision on the animal or on its surroundings, we applied two complementary probes to the trained binary classifier. Both are deliberately detector-free, so that the measurement does not inherit errors from an animal-localisation model.

*Occlusion sensitivity.* Each test image was perturbed by zeroing (i.e. replacing with the dataset mean colour after normalisation) a square region of fixed area. Three conditions occupy identical area and shape and differ only in position: a central box covering 25% of the image, an equal-area outer frame covering 25%, and a randomly placed box covering 25%. A fourth condition removed everything outside the central box (75% of the image) and is reported for reference only. Equal-area conditions are the informative ones: a drop under outer-frame masking that is not reproduced by central or random masking of the same area would indicate reliance on peripheral content, whereas a uniform absence of effect indicates that the evidence is not spatially localised.

*Gradient-weighted class activation mapping.* We computed Grad-CAM [18] on the layer-4 output of the same classifier for 120 randomly selected test images and measured the fraction of activation mass falling inside the central 50%-side box, which occupies 25% of the image. Under a spatially uniform attribution map this fraction would equal 0.25.

### 2.7 Leave-one-site-out analysis

The pooled accuracy of the elephant sub-classifier does not reveal how much of it rests on particular sites. We therefore held out each of the 11 Asian-elephant sites in turn, trained a fresh binary classifier on the remaining Asian-elephant images plus an equal number of randomly drawn African-elephant images, and evaluated on the held-out site (balanced with an equal number of African-elephant test images). This yields a per-site distribution of Asian-elephant recall rather than a single pooled number.

We note an important confound in this analysis, discussed in Section 4.4: Asian and African elephants occur on different continents, so the binary discrimination admits a strong habitat correlate that is present regardless of which individual site is held out.

---

## 3. Results

### 3.1 Camera-site splitting reduces macro-F1 by about 21 points

Under the image-level split, the baseline reached macro-F1 0.893 (SD 0.006) and accuracy 0.964; under the site-disjoint split the same configuration, same backbone and same seeds reached macro-F1 0.683 (SD 0.034) and accuracy 0.900 (Table 2, Figure 1). The cascade moved in the same direction and by almost the same amount, from 0.851 to 0.645. In other words, roughly one fifth of the reported macro-F1 in the conventional protocol is attributable to the split alone, and the magnitude is stable across two quite different classifiers.

The corresponding accuracy losses were much smaller (0.964 → 0.900, a drop of 0.064) than the macro-F1 losses (0.893 → 0.683, a drop of 0.210). This asymmetry is the first indication that the shortcut is not spread evenly over the label set: accuracy is dominated by the two classes that lose almost nothing, while macro-F1 weights all eight classes equally.

### 3.2 The inflation is concentrated in site-poor classes

Per-class F1 under the two protocols diverges sharply (Table 3, Figure 2). Jaguar (189 sites) and African elephant (138 sites) lost 0.032 and 0.042 respectively. Tiger (36 sites) lost 0.094 and Asian elephant (11 sites) lost 0.044. In contrast, lion (42 sites) lost 0.378, Beisa oryx (49 sites) lost 0.369, gerenuk (21 sites) lost 0.286 and Thomson's gazelle (18 sites) lost 0.436.

The four largest losses therefore all occur among the four classes with fewer than 50 sites, while the two classes with more than 100 sites are nearly unaffected. The relationship is not monotonic, however: the rank correlation between site count and loss is 0.45 and is not significant with eight classes (Spearman p = 0.26), and Asian elephant — the class with the fewest sites — is the clearest exception, losing less than tiger. We therefore treat the pattern as descriptive: the inflation is clearly not uniform, the largest effects fall on the site-poor tail, but site count alone does not predict the loss for every class.

### 3.3 The cascade does not survive the correction

Under the site-disjoint protocol the four configurations ordered as follows (Table 4, Figure 3): balanced single-stage at 320 px, 0.714 (SD 0.013); balanced single-stage at 224 px, 0.689 (SD 0.016); baseline, 0.683 (SD 0.034); cascade, 0.645 (SD 0.004).

Relative to the baseline, class rebalancing at 224 px gained 0.005 and the combination of rebalancing with a 320 px input gained 0.031. The cascade, despite incorporating both rebalancing and a 320 px sub-classifier, was 0.038 *below* the unbalanced baseline. Compared with the single-stage model that uses the same ingredients (balanced sampling, 320 px), the cascade lost 0.069.

The cascade also lost in the leaky protocol: 0.851 against 0.893, a difference of 0.042 (Figure 1). The direction is therefore the same under both protocols, and the earlier conclusion that the cascade outperformed the baseline by 0.037 — obtained with an unbalanced baseline and image-level splitting — is not reproduced once either of those conditions is changed.

A notable feature of Table 4 is the variance. The baseline varies by 0.034 across seeds and the two balanced single-stage models by 0.013–0.016, while the cascade varies by only 0.004. The cascade is not unstable; it is consistently and reproducibly worse.

### 3.4 The cascade fails at the routing gate

The cascade's stage one forwarded 52.0–52.6% of test images to stage two across seeds (Table 5), against a true elephant fraction of 52.9% — close enough that the aggregate rate conceals the error structure. Stage one's recall for the elephant super-category was 0.906–0.917, but its precision was only 0.919–0.921.

The consequence follows arithmetically. About 2,439 test images are non-elephant; a precision of 0.92 means roughly 8% of the images reaching stage two — approximately 220 images — are not elephants at all. Stage two assigns every image it receives to one of the two elephant species, so these images are irrevocably relabelled as elephants. Meanwhile, 8–9% of true elephants never reach stage two and are labelled with a non-elephant class by stage one.

For a class with 2,676 test images this is negligible. For a class with 60 test images, a handful of spurious assignments is decisive. The per-class comparison against the matched single-stage model makes this visible (Figure 4): the cascade lost 0.196 on gerenuk, 0.153 on Asian elephant, 0.135 on gazelle and 0.093 on Beisa oryx, while gaining 0.075 on tiger and being effectively unchanged on lion. The losses and gains are not distributed by class frequency but by class test-set size, which is what a gate that mislabels a roughly constant number of images per class would produce.

### 3.5 The confusion structure is dominated by a single attractor

Figure 5 shows row-normalised confusion matrices for the balanced single-stage model at 320 px and for the cascade. In both, the dominant off-diagonal is the African-elephant column. Under the single-stage model, 51% of lion test images, 23% of Beisa oryx, 18% of gerenuk and 16% of Thomson's gazelle were assigned to African elephant. The cascade does not relieve this; it worsens it for three of the four classes (lion 44%, gerenuk 22%, gazelle 33%) and simultaneously reduces Asian-elephant self-accuracy from 0.94 to 0.85.

The attractor is the expected behaviour of a classifier trained on a label distribution in which one class supplies more than half the data. Class-balanced sampling reduces its strength for some classes but does not remove it, and the cascade actively adds a second route into the elephant classes.

### 3.6 The elephant sub-task generalises across held-out sites

Holding out each of the 11 Asian-elephant sites in turn gave a mean recall of 0.974 (SD 0.076) for the binary Asian-versus-African discrimination (Figure 6). Ten of the eleven folds reached 0.98 or better; the single exception was site 0407, with 0.735.

This result contradicts the interpretation offered in the earlier version of this study, in which the Asian elephant subset was described as data-limited because only eight training sites remained after partitioning. The binary sub-task is in fact the most robust component of the pipeline, and the shortfall observed for Asian elephant in the full eight-class evaluation (F1 0.586 in the cascade) cannot be attributed to a shortage of sites in the sub-task. Section 3.4 identifies where it does come from.

### 3.7 Evidence is not localised to the animal region

The binary classifier reached 0.990 accuracy on the pooled elephant test set. Occluding 25% of each image changed this by −0.003 (central box), −0.013 (equal-area outer frame) and −0.002 (random box). Removing everything outside the central box — 75% of the image — changed accuracy by −0.012. There is no position whose removal is specifically damaging, and there is no position whose retention is necessary.

Grad-CAM told the same story in different units: the fraction of attribution mass inside the central 25%-area box was 0.216 (SD 0.066, median 0.209), close to the 0.25 expected under a spatially uniform map. Attention was neither concentrated on the central region nor visibly displaced toward any other.

Taken together, these probes indicate that the classifier's decision is supported by information distributed across the whole frame rather than by a localised animal region. The occlusion analysis is limited by a ceiling: with 0.990 baseline accuracy there is little headroom for any perturbation to reveal itself, so the absence of a localised effect is weaker evidence than it would be at a lower baseline. The Grad-CAM result is correspondingly the more informative of the two.

---

## 4. Discussion

### 4.1 Image-level splits overstate performance, and the overstatement is structured

The central quantitative result of this study is that switching from an image-level to a camera-site-disjoint split costs 0.21 macro-F1 — an order of magnitude larger than the 0.01–0.02 differences that frequently separate competing methods in this literature. A comparison conducted under the conventional protocol is therefore not merely optimistic in absolute terms; it is capable of ranking methods incorrectly, because the penalty is not applied uniformly. In our data the unbalanced baseline retained more of its leaky advantage than the cascade did, so the leaky protocol made the cascade look better than it was and the corrected protocol made it look worse than the baseline.

The asymmetry between accuracy and macro-F1 is worth stating explicitly. Accuracy fell by 0.064 and macro-F1 by 0.210 across the same change. A study that reports only accuracy, and that includes a class comprising more than half the data, can run an image-level split and observe an apparently modest degradation, concluding that the split hardly matters. The conclusion would be wrong for six of the eight classes.

### 4.2 Why the cascade failed

The cascade's design goal was to isolate a difficult sub-problem — separating two visually similar species — into a dedicated model, so that interventions applied to that sub-problem could not affect the remaining classes. The design achieves that isolation. What it does not achieve is a reduction in total error, because the gate that creates the isolation introduces its own.

The arithmetic in Section 3.4 is straightforward: a gate with 0.92 precision and 0.91 recall converts roughly 8% of non-elephant images into elephants and fails to route roughly 9% of elephants. For a majority class the resulting error is negligible; for a class with a few dozen test images it is a large fraction of the achievable score. The cascade therefore performs best on exactly the classes that least need help — jaguar and African elephant, both essentially unchanged — and worst on the small classes it was built to serve.

The comparison that makes this case is the matched single-stage model: same sampling, same resolution, same data, one model instead of two. It loses 0.069 less. Any benefit the cascade derives from specialisation is outweighed by routing error at the model's intended operating point.

### 4.3 What does help

Two factors improved performance under the corrected protocol, and neither is architectural. Class-balanced sampling at 224 px gained 0.005 in the aggregate, which on its own is within seed variation, but it redistributed performance markedly across classes: Thomson's gazelle rose from 0.448 to 0.546 and gerenuk from 0.580 to 0.611, while Asian elephant fell from 0.788 to 0.705 and African elephant from 0.931 to 0.901. Combining rebalancing with a 320 px input gained a further 0.025 in the aggregate, reaching 0.714; the per-class pattern was again uneven, with gerenuk reaching 0.697 and Beisa oryx 0.621 while Thomson's gazelle declined to 0.489.

Both factors are cheap and neither is novel. That is the point worth reporting: in a comparison where an architectural intervention was expected to carry the result, the interventions that carried it were sampling and input resolution. The uneven per-class response also indicates that no single configuration dominates: rebalancing helps the smallest classes at a measurable cost to the largest, and the aggregate metric hides a redistribution rather than a uniform improvement.

### 4.4 What the model is using

The occlusion and Grad-CAM probes are consistent with a classifier that draws on scene-level information distributed across the frame. This is compatible with reliance on habitat and background, but the present measurements do not establish it, for two reasons.

First, the probes are limited by saturation: at 0.990 accuracy on the binary task there is almost no headroom for a localised perturbation to demonstrate its importance. Second, and more fundamentally, the binary task itself is confounded. Every Asian-elephant image comes from Asia and every African-elephant image from Africa, so the discrimination can be solved — and, given the cross-site robustness of Section 3.6, plausibly is solved — by continent-level scenery rather than by ear shape or tusk morphology. The 0.974 leave-one-site-out recall should therefore be read as evidence that the model generalises across sites within a continent, not as evidence that it recognises elephants.

A detector-based analysis — cropping to the animal with a model such as MegaDetector [19] and repeating both the classification and the probes on cropped inputs — would discriminate between these accounts. We have not run it; it is the most informative next experiment.

### 4.5 Recommendations

Three practices follow directly from these results.

Report the number of independent sites behind every reported class. In this dataset the count ranges from 11 to 189, and it is the strongest single predictor of how much a class's score will move under correction. Our per-class site table (Table 1) took minutes to produce from filename metadata and would have told any reader immediately which classes to distrust.

Evaluate under a site-disjoint split, or report both protocols. Where the number of sites allows it (here, every class has at least 11), site-disjoint partitioning is straightforward and costs nothing but a retraining run.

Avoid selecting the final model on a validation partition drawn from few sites. In five of our eight classes the validation partition comprises a single site, which makes validation-based checkpoint selection a small-scale version of the problem being studied.

### 4.6 Limitations

The study uses a single dataset and a single backbone. ResNet-18 was chosen so that the comparison would isolate the factors of interest rather than model capacity, but a larger backbone or a transformer may respond differently to both the leakage and the routing analysis. Three seeds bound the precision of the reported standard deviations and are insufficient for inferential testing; we have not attached p-values to between-configuration differences.

The site-disjoint split's test partitions are small for two classes — Thomson's gazelle (33 images from 3 sites) and Asian elephant (60 images from 2 sites) — so their per-class F1 values carry substantial sampling uncertainty, and the Asian-elephant value in particular rests on two locations.

The occlusion and Grad-CAM probes are, as discussed, limited by a saturated binary task and by the absence of animal localisation. The interpretation of Section 4.4 is an argument about what the measurements are consistent with, not a demonstrated mechanism.

To keep the comparison interpretable we report exactly the four configurations that separate the factors of interest; earlier loss-based interventions tried during development (focal loss, centre loss and pairwise-separation loss) produced no stable improvement under any protocol and are not analysed here.

---

## 5. Conclusion

On an eight-species camera-trap subset, evaluating with a camera-site-disjoint split instead of an image-level random split reduced macro-F1 by 0.21 for both a standard classifier and a two-stage cascade. The loss was concentrated in classes with few camera sites: four classes with fewer than 50 sites lost between 0.29 and 0.44, while two classes with more than 100 sites lost less than 0.05.

Under the corrected protocol, the two-stage cascade that motivated the study performed worse than an unbalanced baseline (0.645 versus 0.683) and worse than a single-stage model with identical sampling and resolution (0.714), in both evaluation protocols. The failure is attributable to the routing gate, which admits about 8% of non-elephant images into a stage that cannot reject them.

The interventions that improved performance were the input resolution and, to a smaller degree, class-balanced sampling — neither architectural, both inexpensive. We suggest that camera-trap classification studies report per-class site counts and a site-disjoint evaluation before comparing architectures, because under the conventional protocol the leakage does not merely raise scores: it reorders them.

---

## Data and code availability

The WCS Camera Traps images are publicly available from LILA BC [8]. The site-level split manifest, training code, per-seed result files and figure-generation scripts supporting this study are available at https://github.com/DFR666/wcs-location-leakage and archived on Zenodo under the concept DOI https://doi.org/10.5281/zenodo.24948961 (version v1.0.0: https://doi.org/10.5281/zenodo.24948962). The split can be reconstructed from the filename convention described in Section 2.2; the complete site-to-partition assignment is provided as `site_assignment.csv`.

## Acknowledgements

This work received no specific funding from any agency in the public, commercial or not-for-profit sectors. The author declares no conflict of interest.

---

## References

1. Swanson, A., Kosmala, M., Lintott, C., Simpson, R., Smith, A. and Packer, C., Snapshot Serengeti, high-frequency annotated camera trap images of 40 mammalian species in an African savanna. *Sci. Data*, 2015, 2, 150026.
2. Norouzzadeh, M. S., Nguyen, A., Kosmala, M., Swanson, A., Palmer, M. S., Packer, C. and Clune, J., Automatically identifying, counting, and describing wild animals in camera-trap images with deep learning. *Proc. Natl. Acad. Sci. USA*, 2018, 115, E5716–E5725.
3. Willi, M., Pitman, R. T., Cardoso, A. W., Locke, C., Swanson, A., Boyer, A., Veldthuis, M. and Fortson, L., Identifying animal species in camera trap images using deep learning and citizen science. *Methods Ecol. Evol.*, 2019, 10, 80–91.
4. Tabak, M. A., Norouzzadeh, M. S., Wolfson, D. W., et al., Machine learning to classify animal species in camera trap images: applications in ecology. *Methods Ecol. Evol.*, 2019, 10, 585–590.
5. Beery, S., Van Horn, G. and Perona, P., Recognition in Terra Incognita. In *Computer Vision – ECCV 2018* (eds Ferrari, V., Hebert, M., Sminchisescu, C. and Weiss, Y.), Springer, Cham, 2018, pp. 456–473.
6. Koh, P. W., Sagawa, S., Marklund, H., et al., WILDS: a benchmark of in-the-wild distribution shifts. In *Proceedings of the 38th International Conference on Machine Learning*, PMLR, 2021, vol. 139, pp. 5637–5664.
7. Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M. and Wichmann, F. A., Shortcut learning in deep neural networks. *Nat. Mach. Intell.*, 2020, 2, 665–673.
8. Wildlife Conservation Society, WCS camera traps dataset. LILA BC (Labeled Information Library of Alexandria – Biology and Conservation), 2018, https://lila.science/datasets/wcscameratraps/
9. Nicholson, S., Bauer, H., Strampelli, P., et al., *Panthera leo*. In *The IUCN Red List of Threatened Species 2025*, IUCN, Gland, Switzerland, 2025, e.T15951A280792135.
10. IUCN SSC Antelope Specialist Group, *Eudorcas thomsonii*. In *The IUCN Red List of Threatened Species 2018*, IUCN, Gland, Switzerland, 2018, e.T8982A172360006.
11. IUCN SSC Antelope Specialist Group, *Oryx beisa*. In *The IUCN Red List of Threatened Species 2018*, IUCN, Gland, Switzerland, 2018, e.T15571A50191877.
12. IUCN SSC Antelope Specialist Group, *Litocranius walleri*. In *The IUCN Red List of Threatened Species 2016*, IUCN, Gland, Switzerland, 2016, e.T12142A50190292.
13. Goodrich, J., Wibisono, H., Miquelle, D., et al., *Panthera tigris*. In *The IUCN Red List of Threatened Species 2022*, IUCN, Gland, Switzerland, 2022, e.T15955A214862019.
14. Quigley, H., Foster, R., Petracca, L., et al., *Panthera onca*. In *The IUCN Red List of Threatened Species 2017*, IUCN, Gland, Switzerland, 2017, e.T15953A123791436.
15. Williams, C., Tiwari, S. K., Goswami, V. R., et al., *Elephas maximus*. In *The IUCN Red List of Threatened Species 2020*, IUCN, Gland, Switzerland, 2020, e.T7140A45818198.
16. Gobush, K. S., Edwards, C. T. T., Balfour, D., et al., *Loxodonta africana*. In *The IUCN Red List of Threatened Species 2022*, IUCN, Gland, Switzerland, 2022, e.T181008073A223031019.
17. He, K., Zhang, X., Ren, S. and Sun, J., Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, Las Vegas, NV, USA, 2016, pp. 770–778.
18. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D. and Batra, D., Grad-CAM: visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision*, Venice, Italy, 2017, pp. 618–626.
19. Schneider, S., Taylor, G. W. and Kremer, S. C., Deep learning object detection methods for ecological camera trap data. In *Proceedings of the 15th Conference on Computer and Robot Vision*, Toronto, Canada, 2018, pp. 321–328.
20. Cui, Y., Jia, M., Lin, T.-Y., Song, Y. and Belongie, S., Class-balanced loss based on effective number of samples. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, Long Beach, CA, USA, 2019, pp. 9260–9269.

---

## Tables

**Table 1.** Per-class image counts, camera-site counts and partition sizes under the site-disjoint split.

| Species | Total images | Sites | Train (img / sites) | Validation (img / sites) | Test (img / sites) |
|---|---|---|---|---|---|
| Jaguar | 9,433 | 189 | 6,602 / 135 | 944 / 17 | 1,887 / 37 |
| African elephant | 13,383 | 138 | 9,366 / 100 | 1,341 / 12 | 2,676 / 26 |
| Beisa oryx | 1,099 | 49 | 767 / 35 | 111 / 4 | 221 / 10 |
| Lion | 429 | 42 | 298 / 32 | 45 / 1 | 86 / 9 |
| Tiger | 312 | 36 | 215 / 28 | 35 / 1 | 62 / 7 |
| Gerenuk | 783 | 21 | 524 / 17 | 109 / 1 | 150 / 3 |
| Thomson's gazelle | 171 | 18 | 109 / 14 | 29 / 1 | 33 / 3 |
| Asian elephant | 323 | 11 | 198 / 8 | 65 / 1 | 60 / 2 |
| **All classes** | **25,933** | | **18,079** | **2,679** | **5,175** |

**Table 2.** Effect of the evaluation protocol on both classifiers. Mean ± SD across three seeds (42, 123, 2024).

| Model | Image-level split | Site-disjoint split | Change in macro-F1 |
|---|---|---|---|
| Baseline (ResNet-18, cross-entropy) | Acc 0.964 ± 0.002; macro-F1 0.893 ± 0.006 | Acc 0.900 ± 0.009; macro-F1 0.683 ± 0.034 | −0.210 |
| Two-stage cascade | Acc 0.948 ± 0.010; macro-F1 0.851 ± 0.026 | Acc 0.878 ± 0.002; macro-F1 0.645 ± 0.004 | −0.206 |

**Table 3.** Per-class F1 under each protocol (baseline configuration, mean of three seeds).

| Species | Sites | Image-level split | Site-disjoint split | Change |
|---|---|---|---|---|
| Jaguar | 189 | 0.985 | 0.953 | −0.032 |
| African elephant | 138 | 0.973 | 0.931 | −0.042 |
| Tiger | 36 | 0.886 | 0.792 | −0.094 |
| Asian elephant | 11 | 0.832 | 0.788 | −0.044 |
| Lion | 42 | 0.823 | 0.445 | −0.378 |
| Beisa oryx | 49 | 0.898 | 0.528 | −0.369 |
| Gerenuk | 21 | 0.866 | 0.580 | −0.286 |
| Thomson's gazelle | 18 | 0.885 | 0.448 | −0.436 |
| **Macro-F1** | | **0.893** | **0.683** | **−0.210** |

**Table 4.** Ablation under the site-disjoint protocol. Mean ± SD across three seeds.

| Configuration | Macro-F1 | Accuracy | Change vs baseline |
|---|---|---|---|
| Baseline (no rebalancing, 224 px) | 0.683 ± 0.034 | 0.900 ± 0.009 | — |
| + class balancing (224 px) | 0.689 ± 0.016 | 0.877 ± 0.003 | +0.005 |
| + class balancing (320 px) | 0.714 ± 0.013 | 0.915 ± 0.001 | +0.031 |
| Two-stage cascade (balancing, 224 + 320 px) | 0.645 ± 0.004 | 0.878 ± 0.002 | −0.038 |

**Table 5.** Cascade routing statistics on the site-disjoint test set, by seed.

| Seed | Fraction forwarded to stage two | Stage-1 elephant recall | Stage-1 elephant precision |
|---|---|---|---|
| 42 | 0.525 | 0.913 | 0.919 |
| 123 | 0.526 | 0.917 | 0.921 |
| 2024 | 0.520 | 0.906 | 0.921 |

---

## Figure legends

**Figure 1.** Macro-F1 under the two evaluation protocols for both classifiers. Bars show mean of three seeds, error bars show standard deviation. Values above each bar are marginal means; the white label inside each group is the change induced by moving to a site-disjoint split.

**Figure 2.** Per-class change in F1 between the image-level and site-disjoint protocols, ordered by the number of camera sites contributing to each class. The Spearman rank correlation between site count and change is 0.45 (p = 0.26, n = 8); Asian elephant, the class with the fewest sites, is the clearest departure from the trend.

**Figure 3.** Macro-F1 for the four configurations under the site-disjoint protocol, mean ± SD of three seeds. The dashed line marks the baseline. Each step from the baseline adds one factor except the cascade, which combines class balancing and a 320 px sub-classifier with a two-model architecture.

**Figure 4.** Per-class F1 under the site-disjoint protocol for the matched single-stage model (class balancing, 320 px) and the two-stage cascade. Numbers between points are the change attributable to the cascade. Negative values indicate classes in which the cascade did not help.

**Figure 5.** Row-normalised confusion matrices for the matched single-stage model (left) and the two-stage cascade (right) on the site-disjoint test set, accumulated over three seeds. The dominant off-diagonal is the African-elephant column in both panels.

**Figure 6.** Asian-elephant recall from leave-one-site-out cross-validation of the binary Asian-versus-African classifier. Each bar is one held-out site, labelled with the number of Asian-elephant test images it contributed; the dashed line is the mean across folds.

---

## Supplementary material

**Table S1.** Complete site-to-partition assignment for all eight classes, including the site identifier, image count and assigned partition for each camera site.
